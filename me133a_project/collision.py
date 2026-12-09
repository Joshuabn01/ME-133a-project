"""Conservative clearance checks for the URDF's boxes and finite cylinders."""

from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np

from me133a_project.robot_dynamics import IDENTITY, ZERO, origin


# An octagonal prism contributes two extra radial axes to the usual box axes.
DIAGONALS = np.array([[1., 1., 0.], [1., -1., 0.]]) / np.sqrt(2.)
MAX_SWEEP_DEPTH = 7
BEARING_TOLERANCE = 1e-5
COLLISION_DAMPING_DISTANCE = .12
COLLISION_BUFFER = .008


@dataclass(frozen=True)
class Primitive:
    link: str
    center: np.ndarray
    rotation: np.ndarray
    half: np.ndarray
    cylinder: bool


def read_shapes(robot):
    """Prefer collision tags and use the declared visual primitives where absent."""
    shapes, fallback = [], []
    for link in robot.findall('link'):
        name = link.get('name')
        elements = link.findall('collision')
        if not elements:
            elements = link.findall('visual')
            if elements:
                fallback.append(name)
        for element in elements:
            xyz, R = origin(element.find('origin'))
            geometry = element.find('geometry')
            shape = geometry[0] if geometry is not None and len(geometry) == 1 else None
            if shape is not None and shape.tag == 'box':
                half = np.array(shape.get('size').split(), dtype=float) / 2.
                cylinder = False
            elif shape is not None and shape.tag == 'cylinder':
                radius, length = map(float, (shape.get('radius'), shape.get('length')))
                half, cylinder = np.array([radius, radius, length / 2.]), True
            else:
                raise ValueError(f'{name}: collision checking requires a box or cylinder')
            if half.shape != (3,) or not np.all(np.isfinite(half) & (half > 0.)):
                raise ValueError(f'{name}: invalid collision primitive dimensions')
            shapes.append(Primitive(name, xyz, R, half, cylinder))
    return shapes, fallback


def support_radius(local_axes, half, cylinder):
    """Projected half-width of an exact box or a flat-ended cylinder."""
    box = np.sum(np.abs(local_axes) * half, axis=-1)
    tube = np.hypot(local_axes[..., 0], local_axes[..., 1]) * half[..., 0]
    tube += np.abs(local_axes[..., 2]) * half[..., 2]
    return np.where(cylinder, tube, box)


def support_point(direction, half, cylinder):
    """Local point on the supporting face in the supplied direction."""
    point = half * np.sign(np.where(np.abs(direction) > 1e-12, direction, 0.))
    radial = np.linalg.norm(direction[cylinder, :2], axis=1)
    point[cylinder, :2] = np.divide(
        half[cylinder, :1] * direction[cylinder, :2], radial[:, None],
        out=np.zeros((len(radial), 2)), where=radial[:, None] > 1e-12)
    return point


class CollisionModel:
    """Clearance of moving link pairs in the spacecraft frame."""

    def __init__(self, xml, model, joint_names, clearance):
        self.model = model
        self.joint_names = joint_names
        self.clearance = clearance
        self.influence = clearance + COLLISION_DAMPING_DISTANCE
        robot = ElementTree.fromstring(xml)
        self.shapes, self.visual_links = read_shapes(robot)
        if not self.shapes:
            raise ValueError('URDF contains no collision or visual primitives')
        self.centers = np.array([shape.center for shape in self.shapes])
        self.rotations = np.array([shape.rotation for shape in self.shapes])
        self.half = np.array([shape.half for shape in self.shapes])
        self.cylinders = np.array([shape.cylinder for shape in self.shapes])
        radii = np.linalg.norm(self.half, axis=1)
        radii[self.cylinders] = np.hypot(self.half[self.cylinders, 0], self.half[self.cylinders, 2])

        # Each coefficient bounds how far a shape point moves per radian (or metre)
        # at an upstream joint. Common upstream joints cancel in a relative motion.
        parents = {joint.child: (i, joint) for i, joint in enumerate(model.joints)}
        prismatic_travel = {}
        for element in robot.findall('joint'):
            if element.get('type') == 'prismatic':
                limits = element.find('limit')
                prismatic_travel[element.get('name')] = max(
                    abs(float(limits.get('lower'))), abs(float(limits.get('upper'))))
        levers = np.zeros((len(self.shapes), len(model.joints)))
        drivers = np.zeros((len(model.joints), len(joint_names)))
        for i, joint in enumerate(model.joints):
            if joint.kind != 'fixed':
                name, scale = (joint.name, 1.) if joint.mimic is None else joint.mimic[:2]
                drivers[i, joint_names.index(name)] = abs(scale)
        for i, shape in enumerate(self.shapes):
            reach = np.linalg.norm(shape.center) + radii[i]
            link = shape.link
            while link in parents:
                j, joint = parents[link]
                if joint.kind == 'prismatic':
                    levers[i, j] = 1.
                    reach += prismatic_travel[joint.name]
                elif joint.kind != 'fixed':
                    levers[i, j] = reach
                reach += np.linalg.norm(joint.position)
                link = joint.parent

        first, second = np.triu_indices(len(self.shapes), 1)
        a, b = levers[first], levers[second]
        relative = np.where((a > 0.) & (b > 0.), 0., a + b) @ drivers
        moving = np.any(relative > 0., axis=1)
        self.first, self.second = first[moving], second[moving]
        self.motion_bounds = relative[moving]

        # Exempt permanently mating surfaces at a shared joint. Coaxial bearings
        # keep their overlap as the joint rotates, unlike other adjacent parts.
        adjacent = {(j.parent, j.child): j for j in model.joints}
        possible = []
        for k, (i, j) in enumerate(zip(self.first, self.second)):
            a, b = self.shapes[i], self.shapes[j]
            joint = adjacent.get((a.link, b.link))
            if joint is None:
                a, b = b, a
                joint = adjacent.get((a.link, b.link))
            if joint is None:
                continue
            if joint.kind in ('revolute', 'continuous'):
                if (self.coaxial(a, joint.position, joint.rotation @ joint.axis)
                        or self.coaxial(b, ZERO, joint.axis)):
                    possible.append(k)
            elif joint.kind == 'prismatic' and joint.parent == 'link_ee':
                possible.append(k)  # The gripper beams slide against their own palm rail.
        possible = np.asarray(possible, dtype=int)
        neutral = model.link_frames({name: (0., 0.) for name in joint_names})
        gaps, _ = self.separations(self.poses(neutral), possible, BEARING_TOLERANCE)
        keep = np.ones(len(self.first), dtype=bool)
        keep[possible[gaps <= BEARING_TOLERANCE]] = False
        self.first, self.second = self.first[keep], self.second[keep]
        self.motion_bounds = self.motion_bounds[keep]
        self.pairs = np.arange(len(self.first))

    @staticmethod
    def coaxial(shape, pivot, axis):
        """Recognize the bearing cylinders, allowing for rounded URDF angles."""
        return (shape.cylinder
                and np.linalg.norm(np.cross(shape.rotation[:, 2], axis)) < BEARING_TOLERANCE
                and np.linalg.norm(np.cross(shape.center - pivot, axis)) < BEARING_TOLERANCE)

    def poses(self, frames):
        """Transform primitive origins and compute their exact world-axis bounds."""
        R = np.array([frames[shape.link].rotation for shape in self.shapes])
        p = np.array([frames[shape.link].position for shape in self.shapes])
        p += (R @ self.centers[..., None])[..., 0]
        R = R @ self.rotations
        extent = support_radius(R, self.half[:, None], self.cylinders[:, None])
        return p, R, extent

    def separations(self, poses, pairs, threshold):
        """Return conservative gap estimates and separating axes pointing from A to B."""
        p, R, extent = poses
        first, second = self.first[pairs], self.second[pairs]
        delta = p[second] - p[first]
        world_gaps = np.abs(delta) - extent[first] - extent[second]
        broad_axis = np.argmax(world_gaps, axis=1)
        gaps = world_gaps[np.arange(len(pairs)), broad_axis]
        normals = np.zeros_like(delta)
        close = gaps <= threshold
        if not np.any(close):
            return gaps, normals
        a, b = first[close], second[close]
        a_cols, b_cols = R[a].transpose(0, 2, 1), R[b].transpose(0, 2, 1)
        # Test the face normals and edge cross products of box/octagonal prism
        # proxies. Along any tested axis, use the actual primitive's support.
        a_axes = np.concatenate((a_cols, (DIAGONALS @ a_cols) * self.cylinders[a, None, None]), axis=1)
        b_axes = np.concatenate((b_cols, (DIAGONALS @ b_cols) * self.cylinders[b, None, None]), axis=1)
        cross = np.cross(a_axes[:, :, None], b_axes[:, None, :]).reshape(len(a), 25, 3)
        axes = np.concatenate((a_axes, b_axes, cross, delta[close, None],
                               IDENTITY[broad_axis[close], None]), axis=1)
        length = np.linalg.norm(axes, axis=2)
        valid = length > 1e-10
        axes /= np.where(valid, length, 1.)[..., None]
        signed = np.einsum('pai,pi->pa', axes, delta[close])
        separation = np.abs(signed)
        separation -= support_radius(axes @ R[a], self.half[a, None], self.cylinders[a, None])
        separation -= support_radius(axes @ R[b], self.half[b, None], self.cylinders[b, None])
        separation[~valid] = -np.inf
        row = np.arange(len(a))
        best = np.argmax(separation, axis=1)
        gaps[close] = separation[row, best]
        normals[close] = np.where(signed[row, best] >= 0., 1., -1.)[:, None] * axes[row, best]
        return gaps, normals

    def rate_constraints(self, frames, poses, gaps, normals, horizon):
        """Differentiate the nearby support gaps along their separating normals."""
        p, R, _ = poses
        near = self.pairs[gaps < self.influence]
        if not len(near):
            return np.empty((0, len(self.joint_names))), gaps[near]
        n = normals[near]
        contribution = []
        for i, side in ((self.first[near], 1.), (self.second[near], -1.)):
            links = [frames[self.shapes[j].link] for j in i]
            local = support_point(side * (n[:, None, :] @ R[i])[:, 0], self.half[i], self.cylinders[i])
            offset = p[i] + (R[i] @ local[..., None])[..., 0] - np.array([f.position for f in links])
            v = np.einsum('pi,pij->pj', n, np.array([f.velocity for f in links]))
            w = np.einsum('pi,pij->pj', np.cross(offset, n), np.array([f.angular for f in links]))
            contribution.append(v + w)
        rows = (contribution[1] - contribution[0]) * (self.motion_bounds[near] > 0.)
        minimum = -np.maximum(gaps[near] - self.clearance - COLLISION_BUFFER, 0.) / horizon
        return rows, minimum

    def safe_step(self, start, change, gaps):
        """Certify the whole interpolated step or reject uncertifiable motion."""
        travel = self.motion_bounds @ np.abs(change)
        uncertain = self.pairs[gaps < self.clearance + travel]
        return self._check_interval(start, change, travel, uncertain, 0)

    def _check_interval(self, start, change, travel, pairs, depth):
        if not len(pairs):
            return True
        half_step = change / 2.
        halfway = start + half_step
        frames = self.model.link_frames(dict(zip(self.joint_names, zip(halfway, np.zeros_like(halfway)))))
        required = self.clearance + travel[pairs] / 2.
        gaps, _ = self.separations(self.poses(frames), pairs, required)
        if np.any(gaps < self.clearance):
            return False
        uncertain = pairs[gaps < required]
        if not len(uncertain):
            return True
        if depth >= MAX_SWEEP_DEPTH:
            return False
        half_travel = travel / 2.
        return (self._check_interval(start, half_step, half_travel, uncertain, depth + 1)
                and self._check_interval(halfway, half_step, half_travel, uncertain, depth + 1))
