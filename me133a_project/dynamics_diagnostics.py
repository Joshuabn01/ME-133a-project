"""Collect synchronized momentum samples and publish their RViz overlays."""

from collections import deque

import numpy as np
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from me133a_project.robot_dynamics import (
    Body, Frame, IDENTITY, MOUNT, MassProperties, RobotDynamics, box_inertia, cross,
    finger_properties, inertia_tensor, momentum, rod_properties,
)
from me133a_project.rod_motion import finite_parameter


SYSTEM_VECTORS = (
    ('arm_com', 'm'), ('spacecraft_arm_com', 'm'), ('system_com', 'm'),
    ('system_com_velocity', 'm_s'), ('com_displacement', 'm'),
    ('arm_linear_momentum', 'kg_m_s'), ('system_linear_momentum', 'kg_m_s'),
    ('arm_angular_momentum', 'kg_m2_s'), ('system_angular_momentum', 'kg_m2_s'),
    ('mount_angular_momentum', 'kg_m2_s'), ('system_spin', 'kg_m2_s'), ('system_orbital', 'kg_m2_s'),
    ('rod_linear_momentum', 'kg_m_s'), ('rod_spin', 'kg_m2_s'),
)
LINK_VECTORS = (('com', 'm'), ('linear', 'kg_m_s'), ('spin', 'kg_m2_s'), ('orbital', 'kg_m2_s'))


def vector_columns(prefix, units):
    return [f'{prefix}_{axis}_{units}' for axis in 'xyz']


class DynamicsDiagnostics:
    def __init__(self, node, xml, show, lifetime, joint_names, initial_positions):
        mass = finite_parameter(node, 'spacecraft_mass', 500.)
        center = finite_parameter(node, 'spacecraft_com', [0., 0., 0.])
        xx, yy, zz = box_inertia(mass, [1.5, 2., 1.]).diagonal()
        inertia = finite_parameter(node, 'spacecraft_inertia', [xx, 0., 0., yy, 0., zz])
        palm = finite_parameter(node, 'gripper_palm_mass', 20.)
        finger = finite_parameter(node, 'gripper_finger_mass', 6.)
        estimates = {
            MOUNT: MassProperties(mass, center, IDENTITY, inertia_tensor(inertia)),
            'link_ee': MassProperties(palm, np.array([.09, 0., 0.]), IDENTITY,
                                      box_inertia(palm, [.10, .62, .24])),
            'finger_left': finger_properties(finger, -1.),
            'finger_right': finger_properties(finger, 1.),
        }
        self.model = RobotDynamics(xml, estimates)
        self.joint_names = joint_names
        _, bodies = self.model.sample(dict(zip(joint_names, zip(initial_positions, np.zeros(len(joint_names))))))
        self.initial_center = momentum(bodies.values()).center
        self.names = [*bodies, 'rod']
        self.columns = [
            'dynamics_event', 'rod_in_system', 'arm_mass_kg', 'spacecraft_arm_mass_kg', 'system_mass_kg',
            'com_displacement_m', 'scenario_com_displacement_m', 'scenario_max_com_displacement_m',
            'system_linear_momentum_norm_kg_m_s', 'system_angular_momentum_norm_kg_m2_s',
            *[key for name, unit in SYSTEM_VECTORS for key in vector_columns(name, unit)],
            *[key for name in self.names for quantity, unit in LINK_VECTORS
              for key in vector_columns(f'link_{name}_{quantity}', unit)],
        ]
        self.included = False
        self.rod_shape = None
        self.start_trial()
        self.pub = node.create_publisher(MarkerArray, '/dynamics/markers', 5) if show else None
        if show:
            self.overlays = {key: node.declare_parameter('dynamics_show_' + key, True).value
                             for key in ('links', 'com', 'trail', 'linear', 'angular', 'text')}
            self.scales = {key: finite_parameter(node, 'dynamics_' + key, value)
                           for key, value in (
                               ('link_size', .17), ('com_size', .33), ('line_width', .045),
                               ('linear_scale', .045), ('angular_scale', .009), ('text_size', .36))}
            count = node.declare_parameter('dynamics_trail_points', 1200).value
            if min(self.scales.values()) <= 0. or count < 2:
                raise ValueError('Dynamics marker scales must be positive and trail must hold at least two points')
            self.trail = deque(maxlen=count)
            self.last_trail_center = None
            self.lifetime = lifetime

    def start_trial(self):
        self.scenario_center = None
        self.max_displacement = 0.

    def sample(self, positions, rates, rod, elapsed, tool, twist, removed):
        frames, bodies = self.model.sample(dict(zip(self.joint_names, zip(positions, rates))))
        mount = frames[MOUNT].position
        self.arm = momentum((body for name, body in bodies.items() if name != MOUNT), mount)
        self.bare = momentum(bodies.values(), mount)
        attached = not removed and rod.tool_rod is not None
        self.event = '' if attached == self.included else ('capture' if attached else 'release')
        self.included = attached
        if not removed:
            shape = (rod.rod_length, rod.rod_diameter, rod.rod_mass)
            if shape != self.rod_shape:
                self.rod_shape, self.rod_inertia = shape, rod_properties(*shape)
            T, v, w = rod.state(elapsed, tool, twist)
            bodies['rod'] = Body.at_frame(self.rod_inertia, Frame(T[:3, 3], T[:3, :3], v, w))
        self.rod = bodies.get('rod')
        self.system = momentum(bodies.values(), mount) if attached else self.bare
        self.bodies = bodies
        self.displacement = self.system.center - self.initial_center
        if self.scenario_center is None:
            self.scenario_center = self.system.center
        self.scenario_displacement = np.linalg.norm(self.system.center - self.scenario_center)
        self.max_displacement = max(self.max_displacement, np.linalg.norm(self.displacement))

    def csv_values(self):
        system = self.system
        P, H = system.linear, system.angular
        row = [
            self.event, self.included, self.arm.mass, self.bare.mass, system.mass,
            np.linalg.norm(self.displacement), self.scenario_displacement, self.max_displacement,
            np.linalg.norm(P), np.linalg.norm(H),
            *self.arm.center, *self.bare.center, *system.center, *system.velocity, *self.displacement,
            *self.arm.linear, *P, *self.arm.angular, *H, *system.mount_angular,
            *system.spin_by_link.sum(axis=0), *system.orbital_by_link.sum(axis=0),
            *(self.rod.linear if self.rod else [None] * 3), *(self.rod.spin if self.rod else [None] * 3),
        ]
        for index, name in enumerate(self.names):
            body = self.bodies.get(name)
            if body is None:
                row.extend([None] * 12)
            else:
                linear = body.linear
                if index < len(system.spin_by_link):
                    spin, orbital = system.spin_by_link[index], system.orbital_by_link[index]
                else:
                    spin, orbital = body.spin, cross(body.center - system.center, linear)
                row.extend([*body.center, *linear, *spin, *orbital])
        return row

    def status_text(self):
        def vector(values):
            return '(' + ', '.join(f'{value:.3f}' for value in values) + ')'

        P, H = self.system.linear, self.system.angular
        rod_status = 'attached' if self.included else ('free' if self.rod else 'cleared')
        return (f'\nFixed base   Rod {rod_status}   Mass {self.system.mass:.2f} kg'
                f'\nCOM {vector(self.system.center)} m   Displacement {np.linalg.norm(self.displacement):.3f} m'
                f'\nP {vector(P)} kg m/s   |P| {np.linalg.norm(P):.3f} kg m/s'
                f'\nH {vector(H)} kg m²/s   |H| {np.linalg.norm(H):.3f} kg m²/s')

    def publish(self, header):
        """Draw markers using world coordinates and stable namespace/ID pairs."""
        markers = []
        center = self.system.center
        blue, yellow = (.20, .50, 1.), (1., .86, .10)

        def point(value):
            return Point(x=float(value[0]), y=float(value[1]), z=float(value[2]))

        def marker(ns, ident, kind, rgb, width):
            m = Marker(header=header, ns=ns, id=ident, type=kind, action=Marker.ADD)
            m.pose.orientation.w = 1.
            m.scale.x = m.scale.y = m.scale.z = width
            m.color.r, m.color.g, m.color.b = rgb
            m.color.a = 1.
            m.lifetime.sec = self.lifetime
            markers.append(m)
            return m

        if self.overlays['links']:
            for i, name in enumerate(self.names):
                if name != 'rod':
                    m = marker('link_com', i, Marker.SPHERE, blue, self.scales['link_size'])
                    m.pose.position = point(self.bodies[name].center)
        if self.overlays['com']:
            m = marker('system_com', 0, Marker.SPHERE, yellow, self.scales['com_size'])
            m.pose.position = point(center)
            m = marker('system_com', 1, Marker.SPHERE, (.95, .95, .85), self.scales['com_size']*.65)
            m.pose.position = point(self.initial_center)
            m = marker('system_com', 2, Marker.LINE_LIST, yellow, self.scales['line_width'])
            m.points = [point(self.initial_center), point(center)]
        if self.overlays['trail']:
            if self.last_trail_center is None or np.linalg.norm(center - self.last_trail_center) > 1e-5:
                self.trail.append(point(center))
                self.last_trail_center = center
            if len(self.trail) >= 2:
                m = marker('com_trail', 0, Marker.LINE_STRIP, yellow, self.scales['line_width'])
                m.points = list(self.trail)
        for key, value, color in (('linear', self.system.linear, (.18, 1., .25)),
                                  ('angular', self.system.angular, (1., .20, .20))):
            if self.overlays[key]:
                width = self.scales['line_width']
                m = marker(key + '_momentum', 0, Marker.ARROW, color, width)
                if np.linalg.norm(value) <= 1e-10:
                    m.action = Marker.DELETE
                else:
                    m.scale.y, m.scale.z = 2.5*width, 4.*width
                    m.points = [point(center), point(center + self.scales[key + '_scale']*value)]
        if markers:
            self.pub.publish(MarkerArray(markers=markers))
