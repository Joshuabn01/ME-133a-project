"""Publish world-frame COM and Jacobian conditioning diagnostics."""

import numpy as np
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from me133a_project.parameters import finite_parameter
from me133a_project.robot_dynamics import Frame, IDENTITY, ZERO, RobotDynamics, momentum
from me133a_project.singularity import (
    CONDITIONING_POOR_SIGMA, CONDITIONING_WARNING_SIGMA, conditioning_color,
)


def status_text(metrics, system):
    """Format measurements from the same arm sample."""
    def vector(values):
        return '[' + ', '.join(f'{value:.3f}' for value in values) + ']'

    condition = (f'{metrics.condition_number:.2f}' if np.isfinite(metrics.condition_number)
                 else 'inf (singular)')
    return (f'Minimum Singular Value: {metrics.sigma_min:.3g}\n'
            f'Condition Number: {condition}\n'
            f'Manipulability: {metrics.manipulability:.3g}\n\n'
            f'System Mass: {system.mass:.2f} kg\n'
            f'COM Position: {vector(system.center)} m\n'
            f'COM Velocity: {vector(system.velocity)} m/s')


class DynamicsDiagnostics:
    def __init__(self, node, xml, lifetime, joint_names, estimates):
        self.model = RobotDynamics(xml, estimates)
        self.joint_names = joint_names
        self.rod_inertia = None
        self.pub = node.create_publisher(MarkerArray, '/dynamics/markers', 5)
        self.lifetime = lifetime
        self.poor = finite_parameter(node, 'conditioning_poor_sigma', CONDITIONING_POOR_SIGMA)
        self.warning = finite_parameter(node, 'conditioning_warning_sigma', CONDITIONING_WARNING_SIGMA)
        if not 0.0 < self.poor < self.warning:
            raise ValueError('Conditioning thresholds must satisfy 0 < poor < warning')
        self.com_size = finite_parameter(node, 'dynamics_com_size', .33)
        self.text_size = finite_parameter(node, 'dynamics_text_size', .45)
        if min(self.com_size, self.text_size) <= 0.:
            raise ValueError('Dynamics marker sizes must be positive')

    def publish(self, header, positions, rates, base_position, base_velocity, tool_rod, metrics):
        """Compute and draw both markers from the same published joint state."""
        base = Frame(base_position, IDENTITY, base_velocity, ZERO)
        joints = dict(zip(self.joint_names, zip(positions, rates)))
        _, bodies = self.model.sample(joints, base, tool_rod, self.rod_inertia)
        system = momentum(bodies.values())

        def point(value):
            return Point(x=float(value[0]), y=float(value[1]), z=float(value[2]))

        def marker(ns, kind, rgb, width):
            m = Marker(header=header, ns=ns, id=0, type=kind, action=Marker.ADD)
            m.pose.orientation.w = 1.
            m.scale.x = m.scale.y = m.scale.z = width
            m.color.r, m.color.g, m.color.b = rgb
            m.color.a = 1.
            m.lifetime.sec = self.lifetime
            return m

        dot = marker('system_com', Marker.SPHERE, (1., .86, .10), self.com_size)
        dot.pose.position = point(system.center)

        label = marker('measurements', Marker.TEXT_VIEW_FACING,
                       conditioning_color(metrics, self.poor, self.warning), self.text_size)
        label.pose.position = point([7.5, 0., 6.3])
        label.text = status_text(metrics, system)
        self.pub.publish(MarkerArray(markers=[dot, label]))
