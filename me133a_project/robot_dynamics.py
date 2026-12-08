"""URDF tree kinematics, COM-relative tip Jacobian, and rigid-body momenta."""

from dataclasses import dataclass
from math import cos, sin
from xml.etree import ElementTree

import numpy as np


MOUNT = 'Base_SSRMS'
FRAME_ONLY = {'world', 'tip'}
ZERO = np.zeros(3)
IDENTITY = np.eye(3)


def rotation(axis, angle):
    """Rodrigues rotation about a unit axis."""
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return cos(angle) * IDENTITY + (1. - cos(angle)) * np.outer(axis, axis) + sin(angle) * skew


def origin(element):
    """Read a URDF origin with fixed-axis roll, pitch, and yaw."""
    if element is None:
        return ZERO, IDENTITY
    xyz = np.array(element.get('xyz', '0 0 0').split(), dtype=float)
    rpy = np.array(element.get('rpy', '0 0 0').split(), dtype=float)
    if xyz.shape != (3,) or rpy.shape != (3,) or not np.all(np.isfinite([xyz, rpy])):
        raise ValueError('URDF origin requires finite xyz and rpy three-vectors')
    roll, pitch, yaw = rpy
    return xyz, rotation(IDENTITY[2], yaw) @ rotation(IDENTITY[1], pitch) @ rotation(IDENTITY[0], roll)


def inertia_tensor(values):
    xx, xy, xz, yy, yz, zz = values
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def box_inertia(mass, size):
    squared = np.square(size)
    return mass / 12. * np.diag(sum(squared) - squared)


@dataclass(frozen=True)
class MassProperties:
    mass: float
    center: np.ndarray
    rotation: np.ndarray
    inertia: np.ndarray

    def with_mass(self, mass):
        """Keep the local COM and geometry while changing density uniformly."""
        return MassProperties(mass, self.center, self.rotation, self.inertia * (mass / self.mass))

    def validate(self, name):
        if (not np.isfinite(self.mass) or self.mass <= 0.
                or np.shape(self.center) != (3,) or not np.all(np.isfinite(self.center))
                or np.shape(self.inertia) != (3, 3) or not np.all(np.isfinite(self.inertia))
                or not np.allclose(self.inertia, self.inertia.T, atol=1e-12, rtol=0.)):
            raise ValueError(f'{name}: invalid mass, COM, or symmetric inertia tensor')
        moments = np.linalg.eigvalsh(self.inertia)
        if moments[0] <= 0. or moments[2] > moments[0] + moments[1] + 1e-9:
            raise ValueError(f'{name}: inertia must have positive moments satisfying the triangle inequality')
        return self


def finger_properties(mass, side):
    """Use the URDF finger beam and pad boxes at a shared effective density."""
    sizes = np.array([[.40, .05, .20], [.14, .02, .18]])
    centers = np.array([[.20, 0., 0.], [.32, side * .035, 0.]])
    volume = np.prod(sizes, axis=1)
    masses = mass * volume / volume.sum()
    center = masses @ centers / mass if mass > 0. else ZERO
    tensor = np.zeros((3, 3))
    for m, size, offset in zip(masses, sizes, centers - center):
        tensor += box_inertia(m, size) + m * ((offset @ offset) * IDENTITY - np.outer(offset, offset))
    return MassProperties(mass, center, IDENTITY, tensor)


def mass_properties(robot, estimates):
    """Prefer URDF inertials and require explicit estimates for missing physical links."""
    properties, sources = {}, {}
    for link in robot.findall('link'):
        name = link.get('name')
        if name in FRAME_ONLY:
            continue
        inertial = link.find('inertial')
        absent = inertial is None
        if not absent:
            try:
                mass = float(inertial.find('mass').get('value'))
                inertia = inertial.find('inertia')
                tensor = inertia_tensor([float(inertia.get('i' + term))
                                         for term in ('xx', 'xy', 'xz', 'yy', 'yz', 'zz')])
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f'{name}: incomplete URDF inertial declaration') from error
            absent = mass == 0. and not np.any(tensor)
        if absent:
            if name not in estimates:
                raise ValueError(f'{name}: missing physical inertial properties')
            properties[name], sources[name] = estimates[name].validate(name), 'estimate'
            continue
        center, R = origin(inertial.find('origin'))
        properties[name] = MassProperties(mass, center, R, tensor).validate(name)
        sources[name] = 'URDF'
    return properties, sources


@dataclass(frozen=True)
class Frame:
    """Pose and twist in common axes, with one twist column per unit rate during IK."""

    position: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray
    angular: np.ndarray


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    child: str
    kind: str
    position: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray
    mimic: tuple | None


@dataclass(frozen=True)
class Body:
    mass: float
    frame: Frame
    center: np.ndarray
    velocity: np.ndarray
    inertia: np.ndarray

    @classmethod
    def at_frame(cls, props, frame):
        offset = frame.rotation @ props.center
        R = frame.rotation @ props.rotation
        return cls(props.mass, frame, frame.position + offset,
                   frame.velocity + cross(frame.angular, offset), R @ props.inertia @ R.T)

    @property
    def linear(self):
        return self.mass * self.velocity

    @property
    def spin(self):
        return self.inertia @ self.frame.angular


def cross(a, b):
    """Cross product, also applied columnwise when a contains several joint rates."""
    ax, ay, az = a
    bx, by, bz = b
    return np.array([ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx])


@dataclass(frozen=True)
class ComKinematics:
    """Base-frame COM and its Jacobian, followed by the COM-relative tool pose and Jacobian."""

    center: np.ndarray
    Jcom: np.ndarray
    tip_from_com: np.ndarray
    rotation: np.ndarray
    jacobian: np.ndarray
    frames: dict[str, Frame]


class RobotDynamics:
    def __init__(self, xml, estimates):
        robot = ElementTree.fromstring(xml)
        self.properties, self.sources = mass_properties(robot, estimates)
        children = {}
        roots = {link.get('name') for link in robot.findall('link')}
        for item in robot.findall('joint'):
            kind = item.get('type')
            if kind not in ('fixed', 'revolute', 'continuous', 'prismatic'):
                raise ValueError(f'Unsupported diagnostic joint type {kind}')
            parent, child = (item.find(tag).get('link') for tag in ('parent', 'child'))
            roots.discard(child)
            position, R = origin(item.find('origin'))
            axis_element = item.find('axis')
            axis = np.array((axis_element.get('xyz') if axis_element is not None else '1 0 0')
                            .split(), dtype=float)
            norm = np.linalg.norm(axis)
            if not np.isfinite(norm) or norm == 0.:
                raise ValueError(f'{item.get("name")}: invalid joint axis')
            mimic = item.find('mimic')
            mapping = None if mimic is None else (
                mimic.get('joint'), float(mimic.get('multiplier', '1')), float(mimic.get('offset', '0')))
            joint = Joint(item.get('name'), parent, child, kind, position, R, axis / norm, mapping)
            children.setdefault(parent, []).append(joint)
        if len(roots) != 1:
            raise ValueError('URDF must have one root link')
        self.root = roots.pop()
        self.joints = []
        pending = [self.root]
        seen = {self.root}
        for parent in pending:
            for joint in children.get(parent, ()):
                if joint.child in seen:
                    raise ValueError(f'{joint.child}: URDF must have a unique path from the root')
                seen.add(joint.child)
                pending.append(joint.child)
                self.joints.append(joint)
        if not self.properties.keys() <= seen:
            raise ValueError('All physical URDF links must be reachable from the root')

    def open_reach_bound(self):
        """Bound the unloaded COM-to-tip distance with the prismatic fingers at zero travel."""
        mass = sum(p.mass for p in self.properties.values())
        # tip - COM is a weighted sum of link positions: +1 for the tip, -m/M
        # for each body. An edge translates every body in its child subtree.
        weights = {name: -p.mass/mass for name, p in self.properties.items()}
        offsets = {name: weights[name] * p.center for name, p in self.properties.items()}
        weights['tip'] = 1.
        for joint in reversed(self.joints):
            weight = weights.get(joint.child, 0.)
            offsets[joint.parent] = offsets.get(joint.parent, ZERO) + weight * joint.position
            weights[joint.parent] = weights.get(joint.parent, 0.) + weight
        # Each local offset can rotate, but its length is constant.
        return sum(np.linalg.norm(offset) for offset in offsets.values())

    def link_frames(self, joints, world=None):
        """Propagate link poses and twists given the URDF root's world pose and twist."""
        frames = {self.root: world if world is not None else Frame(ZERO, IDENTITY, ZERO, ZERO)}
        for joint in self.joints:
            parent = frames[joint.parent]
            offset = parent.rotation @ joint.position
            R = parent.rotation @ joint.rotation
            v_add, w_add = 0., 0.
            if joint.kind != 'fixed':
                if joint.mimic is None:
                    q, qdot = joints[joint.name]
                else:
                    source, scale, bias = joint.mimic
                    q, qdot = joints[source]
                    q, qdot = scale*q + bias, scale*qdot
                axis = R @ joint.axis
                if joint.kind == 'prismatic':
                    offset = offset + axis*q
                    v_add = np.multiply.outer(axis, qdot)
                else:
                    R = R @ rotation(joint.axis, q)
                    w_add = np.multiply.outer(axis, qdot)
            frames[joint.child] = Frame(parent.position + offset, R,
                                        parent.velocity + cross(parent.angular, offset) + v_add,
                                        parent.angular + w_add)
        return frames

    def sample(self, joints, world=None, tool_rod=None, rod=None):
        """Return link frames and the corresponding rigid bodies."""
        frames = self.link_frames(joints, world)
        bodies = {name: Body.at_frame(props, frames[name]) for name, props in self.properties.items()}
        if tool_rod is not None:
            tip = frames['tip']
            offset = tip.rotation @ tool_rod[:3, 3]
            frame = Frame(tip.position + offset, tip.rotation @ tool_rod[:3, :3],
                          tip.velocity + cross(tip.angular, offset), tip.angular)
            bodies['rod'] = Body.at_frame(rod, frame)
        return frames, bodies

    def com_kinematics(self, positions, tool_rod=None, rod=None):
        """Return analytic Jacobian columns in the order of the supplied joint positions."""
        # Twists are linear in the joint rates. Propagate one unit rate per column
        # in the same forward pass to get every link COM's geometric Jacobian.
        unit_rates = np.eye(len(positions))
        joints = {name: (q, rate) for (name, q), rate in zip(positions.items(), unit_rates)}
        fixed = np.zeros((3, len(positions)))
        frames, bodies = self.sample(joints, Frame(ZERO, IDENTITY, fixed, fixed), tool_rod, rod)
        mass = sum(body.mass for body in bodies.values())
        center = sum(body.mass * body.center for body in bodies.values()) / mass
        Jcom = sum(body.mass * body.velocity for body in bodies.values()) / mass
        tip = frames['tip']
        return ComKinematics(center, Jcom, tip.position - center, tip.rotation,
                             np.vstack((tip.velocity - Jcom, tip.angular)), frames)


def rod_properties(length, diameter, mass):
    radius = diameter / 2.
    transverse = mass * (3. * radius**2 + length**2) / 12.
    return MassProperties(mass, ZERO, IDENTITY,
                          np.diag([transverse, transverse, mass * radius**2 / 2.])).validate('rod')


@dataclass(frozen=True)
class Momentum:
    mass: float
    center: np.ndarray
    velocity: np.ndarray
    linear: np.ndarray
    spin_by_link: np.ndarray
    orbital_by_link: np.ndarray
    mount_angular: np.ndarray

    @property
    def angular(self):
        return (self.spin_by_link + self.orbital_by_link).sum(axis=0)


def momentum(bodies, mount=ZERO):
    """Compute component and total momenta about the aggregate COM and mounting origin."""
    bodies = tuple(bodies)
    masses = np.array([body.mass for body in bodies])
    positions = np.array([body.center for body in bodies])
    linear_by_link = np.array([body.linear for body in bodies])
    mass = masses.sum()
    center = masses @ positions / mass
    linear = linear_by_link.sum(axis=0)
    spin = np.array([body.spin for body in bodies])
    orbital = np.cross(positions - center, linear_by_link)
    mount_angular = (spin + orbital).sum(axis=0) + cross(center - mount, linear)
    return Momentum(mass, center, linear/mass, linear, spin, orbital, mount_angular)
