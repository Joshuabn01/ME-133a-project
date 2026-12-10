"""URDF bounding spheres and discrete collision checks in spacecraft coordinates."""

from itertools import product
from math import ceil, hypot
from xml.etree import ElementTree

import numpy as np

from me133a_project.robot_dynamics import MOUNT, origin


# The fingers slide on the palm on opposite sides of the tool. Their URDF
# travel leaves at least 70 mm between the pads and never reaches the wrist.
TOOL_LINKS = {'B8', 'link_ee', 'finger_left', 'finger_right'}


def slice_centers(length, count):
    """Center one slice on each point, from negative to positive along an axis."""
    spacing = length / count
    return (np.arange(count) + .5) * spacing - length / 2.


def box_spheres(size):
    """Cover a box with spheres around smaller boxes, including every corner."""
    short, middle, _ = np.sort(size)
    # Subdivide the wider faces of thin parts so spheres stay close to them.
    spacing = min(middle, max(.06, 1.5 * short))
    counts = np.ceil(size / spacing).astype(int)
    offsets = [slice_centers(length, count) for length, count in zip(size, counts)]
    return np.array(list(product(*offsets))), np.linalg.norm(size / counts) / 2.


def read_geometry(robot):
    """Read collision primitives, falling back to the existing visual geometry."""
    spheres, boxes = [], []
    for link in robot.findall('link'):
        name = link.get('name')
        for element in link.findall('collision') or link.findall('visual'):
            center, rotation = origin(element.find('origin'))
            shape = element.find('geometry')[0]
            if shape.tag == 'cylinder':
                radius, length = (float(shape.get(key)) for key in ('radius', 'length'))
                size = np.array([2. * radius, 2. * radius, length])
            elif shape.tag == 'box':
                size = np.array(shape.get('size').split(), dtype=float)
            else:
                raise ValueError(f'{name}: expected a URDF box or cylinder')
            if not np.all(np.isfinite(size) & (size > 0.)):
                raise ValueError(f'{name}: invalid collision primitive dimensions')

            if name == MOUNT:
                half = np.abs(rotation) @ (size / 2.)
                boxes.append((center, half))
            else:
                if shape.tag == 'cylinder':
                    count = ceil(length / radius)
                    offsets = slice_centers(length, count)[:, None] * (0., 0., 1.)
                    bound = hypot(radius, length / (2. * count))
                else:
                    offsets, bound = box_spheres(size)
                spheres.extend((name, point, bound) for point in center + offsets @ rotation.T)

    # The insulation layer already lies inside the structural panel.
    boxes = [(center, half) for i, (center, half) in enumerate(boxes)
             if not any(i != j and np.all(np.abs(center - other) + half <= extent)
                        for j, (other, extent) in enumerate(boxes))]
    return spheres, boxes


def box_clearance(offset, half):
    """Signed distance to a box, with offsets measured from the box center."""
    excess = np.abs(offset) - half
    outside = np.maximum(excess, 0.)
    distance = np.linalg.norm(outside, axis=-1)
    return distance + np.minimum(np.max(excess, axis=-1), 0.)


def box_normal(offset, half):
    """Outward direction through the closest face, edge, or corner."""
    outside = offset - np.clip(offset, -half, half)
    length = np.linalg.norm(outside, axis=-1, keepdims=True)
    # Inside the box, the least-negative excess identifies the nearest face.
    face = np.argmax(np.abs(offset) - half, axis=-1)
    direction = np.where(offset >= 0., 1., -1.)
    normal = np.eye(3)[face] * direction
    return np.divide(outside, length, out=normal, where=length > 0.)


def closest_pairs(gaps, link_pairs):
    """Select the smallest surface gap for each physical link pair."""
    order = np.argsort(gaps, kind='stable')
    _, closest = np.unique(link_pairs[order], axis=0, return_index=True)
    return order[closest]


class CollisionModel:
    def __init__(self, xml, model, joint_names, clearance, activation_distance, samples):
        self.model = model
        self.joint_names = joint_names
        self.clearance = clearance
        self.activation_distance = activation_distance
        self.fractions = np.linspace(0., 1., samples)
        spheres, boxes = read_geometry(ElementTree.fromstring(xml))
        links, centers, radii = zip(*spheres)
        self.links = tuple(dict.fromkeys(links))
        self.link_indices = np.array([self.links.index(link) for link in links])
        self.local_centers = np.array(centers)
        self.radii = np.array(radii)
        self.box_centers, self.box_half = (np.array(values) for values in zip(*boxes))

        # Fixed joints share a rigid group. Only pairs with relative motion
        # need a check, and the spacecraft is stationary in this frame.
        group = {model.root: model.root}
        for joint in model.joints:
            group[joint.child] = group[joint.parent] if joint.kind == 'fixed' else joint.child
        groups = np.array([group[link] for link in links])
        self.spacecraft_spheres = np.flatnonzero(groups != group[MOUNT])
        tool = np.array([link in TOOL_LINKS for link in links])
        check = (groups[:, None] != groups) & ~(tool[:, None] & tool)
        links = np.array(links)
        # A bearing sphere centered on the shared rotation axis has a constant
        # distance to every sphere on the other side of that joint.
        for joint in model.joints:
            if joint.kind not in ('revolute', 'continuous'):
                continue
            parent = np.flatnonzero(links == joint.parent)
            child = np.flatnonzero(links == joint.child)
            a = np.cross(self.local_centers[parent] - joint.position, joint.rotation @ joint.axis)
            b = np.cross(self.local_centers[child], joint.axis)
            # Allow for the rounded quarter turns in the URDF.
            on_axis_a = np.linalg.norm(a, axis=1) < 1e-5
            on_axis_b = np.linalg.norm(b, axis=1) < 1e-5
            check[np.ix_(parent, child)] &= ~(on_axis_a[:, None] | on_axis_b)
            check[np.ix_(child, parent)] &= ~(on_axis_b[:, None] | on_axis_a)
        self.first, self.second = np.nonzero(np.triu(check, k=1))
        self.pair_radii = self.radii[self.first] + self.radii[self.second]

    def centers(self, frames):
        positions = np.array([frames[link].position for link in self.links])[self.link_indices]
        rotations = np.array([frames[link].rotation for link in self.links])[self.link_indices]
        return positions + (rotations @ self.local_centers[..., None])[..., 0]

    def sphere_separations(self, centers, threshold):
        # The distance along one axis is a lower bound on center distance.
        x = centers[:, 0]
        close = np.abs(x[self.second] - x[self.first]) <= self.pair_radii + threshold
        first, second = self.first[close], self.second[close]
        delta = centers[second] - centers[first]
        distance = np.sqrt(np.einsum('ij,ij->i', delta, delta))
        return distance - self.pair_radii[close], delta, distance, first, second

    def box_separations(self, centers):
        offset = centers[self.spacecraft_spheres, None] - self.box_centers
        box_gaps = box_clearance(offset, self.box_half) - self.radii[self.spacecraft_spheres, None]
        return box_gaps, offset

    def minimum_clearance(self, frames, threshold=np.inf):
        """Find the minimum gap, skipping sphere pairs that cannot be below the threshold."""
        centers = self.centers(frames)
        sphere_gaps, *_ = self.sphere_separations(centers, threshold)
        box_gaps, _ = self.box_separations(centers)
        return min(sphere_gaps.min(initial=np.inf), box_gaps.min(initial=np.inf))

    def repulsion(self, frames):
        """Map one virtual force per nearby physical link pair to arm coordinates."""
        centers = self.centers(frames)
        sphere_gaps, delta, distance, first, second = self.sphere_separations(centers, self.activation_distance)
        near = np.flatnonzero(sphere_gaps < self.activation_distance)
        link_pairs = self.link_indices[np.column_stack((first[near], second[near]))]
        near = near[closest_pairs(sphere_gaps[near], link_pairs)]
        # Coincident centers have no unique normal. Use +X as a tie-break.
        normal = np.zeros_like(delta[near])
        normal[:, 0] = 1.
        lengths = distance[near, None]
        np.divide(delta[near], lengths, out=normal, where=lengths > 0.)
        force = (self.activation_distance - sphere_gaps[near, None]) * normal
        net = np.zeros_like(centers)
        np.add.at(net, first[near], -force)
        np.add.at(net, second[near], force)

        box_gaps, offset = self.box_separations(centers)
        sphere, box = np.nonzero(box_gaps < self.activation_distance)
        # Both boxes belong to the spacecraft, so each moving link gets one force.
        moving_links = self.link_indices[self.spacecraft_spheres[sphere]]
        closest = closest_pairs(box_gaps[sphere, box], moving_links)
        sphere, box = sphere[closest], box[closest]
        force = ((self.activation_distance - box_gaps[sphere, box, None])
                 * box_normal(offset[sphere, box], self.box_half[box]))
        np.add.at(net, self.spacecraft_spheres[sphere], force)

        # J_point = J_linear + J_angular × offset, one cross product per column.
        indices = np.flatnonzero(np.any(net, axis=1))
        links = [frames[self.links[self.link_indices[i]]] for i in indices]
        if not links:
            return np.zeros(len(self.joint_names) - 1)
        lever = centers[indices] - np.array([f.position for f in links])
        linear = np.array([f.velocity[:, :-1] for f in links])
        angular = np.array([f.angular[:, :-1] for f in links])
        jacobians = linear + np.cross(angular, lever[..., None], axis=1)
        return np.einsum('si,sij->j', net[indices], jacobians)

    def safe_step(self, start, change):
        """Check the sampled configurations, including both endpoints."""
        # Start with the proposed endpoint so many rejected steps exit early.
        for fraction in self.fractions[::-1]:
            configuration = start + fraction * change
            frames = self.model.link_frames(dict(zip(self.joint_names, zip(configuration, np.zeros_like(start)))))
            if self.minimum_clearance(frames, self.clearance) < self.clearance:
                return False
        return True
