import math

import numpy as np
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from std_msgs.msg import ColorRGBA
from utils.TransformHelpers import (
    Pose_from_T, Quaternion_from_quat, Roty, T_from_Rp, Twist_from_vw, quat_from_Quaternion
)
from visualization_msgs.msg import Marker

from me133a_project.grasp import GRASP_BAND_FRACTION, capture_transform, red_end_up


class RodSimulation:

    def __init__(self, node, time_scale):
        self.time_scale = time_scale
        self.translation_velocity = np.array([-0.2, 0.0, 0.0])
        self.translation_duration = 5.0
        self.initial_phase = 0.0
        self.spin_rate = 1.0  # rad per playback second about world Y
        self.rod_length = 1.50  # m
        self.rod_diameter = 0.12  # m
        self.rod_mass = 1.0  # kg
        self.tool_rod = None
        self.marker = self.create_rod_marker()
        self.pose_pub = node.create_publisher(PoseStamped, '/rod/pose', 10)
        self.twist_pub = node.create_publisher(TwistStamped, '/rod/twist', 10)
        self.marker_pub = node.create_publisher(Marker, '/rod/marker', 10)

    def reset(self, stop_position):
        """Start the next free rod at its original translation offset and spin phase."""
        self.stop_position = np.array(stop_position)
        self.initial_position = self.stop_position - self.translation_velocity * self.translation_duration
        self.tool_rod = None
        self.last_quaternion = None

    def remove_marker(self, header):
        """Remove the active target from RViz."""
        self.marker_pub.publish(Marker(
            header=header, ns=self.marker.ns, id=self.marker.id, action=Marker.DELETE
        ))

    def phase_at(self, elapsed):
        """Return the unwrapped angle of the free rod about world Y."""
        return self.initial_phase + self.spin_rate * elapsed

    def next_red_up(self, earliest):
        """Predict the next odd-pi crossing of the demo's positive world-Y spin."""
        turn = math.ceil((self.phase_at(earliest) - math.pi) / math.tau)
        return (math.pi + turn * math.tau - self.initial_phase) / self.spin_rate

    def create_rod_marker(self):
        """Build one colored surface in the rod frame, with local Z along its length."""
        marker = Marker()
        marker.ns = 'rod'
        marker.id = 0
        marker.type = Marker.TRIANGLE_LIST
        marker.action = Marker.ADD
        marker.scale.x = marker.scale.y = marker.scale.z = 1.0
        marker.color.a = 1.0
        # Keep the marker visible between updates on either timeline.
        marker.lifetime.sec = self.time_scale

        red = ColorRGBA(r=0.90, g=0.10, b=0.10, a=1.0)
        blue = ColorRGBA(r=0.16, g=0.40, b=1.0, a=1.0)
        gray = ColorRGBA(r=0.62, g=0.62, b=0.62, a=1.0)
        dark_gray = ColorRGBA(r=0.30, g=0.30, b=0.30, a=1.0)
        yellow = ColorRGBA(r=1.0, g=0.85, b=0.05, a=1.0)
        bands = (red, gray, dark_gray, gray, blue)
        grasp_half = GRASP_BAND_FRACTION / 2.0
        ring_heights = (-0.5, -0.4, -grasp_half, grasp_half, 0.4, 0.5)

        radius = self.rod_diameter / 2.0
        sectors = 32
        angles = [math.tau * i / sectors for i in range(sectors)]
        rings = [
            [
                Point(x=radius * math.cos(angle), y=radius * math.sin(angle),
                      z=height * self.rod_length)
                for angle in angles
            ]
            for height in ring_heights
        ]
        bottom = Point(z=-self.rod_length / 2.0)
        top = Point(z=self.rod_length / 2.0)
        for i in range(sectors):
            j = (i + 1) % sectors
            # Paint a single stripe around local +X on both gray bands.
            striped_sector = i < 2 or i >= sectors - 2
            for lower, upper, band_color in zip(rings, rings[1:], bands):
                color = yellow if striped_sector and band_color is gray else band_color
                marker.points.extend((lower[i], lower[j], upper[j],
                                      lower[i], upper[j], upper[i]))
                marker.colors.extend([color] * 6)

            marker.points.extend((bottom, rings[0][j], rings[0][i],
                                  top, rings[-1][i], rings[-1][j]))
            marker.colors.extend([red] * 3 + [blue] * 3)
        return marker

    def free_state(self, elapsed):
        """Return the free rod transform and world-frame twist at this sample."""
        translating = elapsed < self.translation_duration
        center = self.stop_position
        if translating:
            center = self.initial_position + self.translation_velocity * elapsed
        linear = self.translation_velocity if translating else np.zeros(3)
        return (T_from_Rp(Roty(self.phase_at(elapsed)), center),
                linear / self.time_scale, np.array([0.0, self.spin_rate / self.time_scale, 0.0]))

    def state(self, elapsed, world_tool, tool_twist):
        """Return the same free or attached world pose and twist used for publishing."""
        if self.tool_rod is None:
            return self.free_state(elapsed)
        world_rod = world_tool @ self.tool_rod
        angular = tool_twist[3:]
        offset = world_rod[:3, 3] - world_tool[:3, 3]
        return world_rod, tool_twist[:3] + np.cross(angular, offset), angular

    def try_capture(self, elapsed, world_tool, finger_travel):
        """Latch the measured relative pose on upright pad contact."""
        if self.tool_rod is None and finger_travel is not None:
            free_rod, _, _ = self.free_state(elapsed)
            if red_end_up(free_rod):
                self.tool_rod = capture_transform(
                    world_tool, free_rod, self.rod_length, self.rod_diameter, finger_travel
                )
                return self.tool_rod is not None
        return False

    def update(self, elapsed, header, world_tool, tool_twist, finger_travel=None):
        """Publish one sample and report whether the rod attached on this step."""
        captured = self.try_capture(elapsed, world_tool, finger_travel)
        self.publish(elapsed, header, world_tool, tool_twist, captured)
        return captured

    def publish(self, elapsed, header, world_tool, tool_twist, captured=False):
        """Publish the pose and twist for the current attachment state."""
        world_rod, linear, angular = self.state(elapsed, world_tool, tool_twist)

        pose = Pose_from_T(world_rod)
        quaternion = quat_from_Quaternion(pose.orientation)
        if self.tool_rod is None or captured:
            # Keep the original quaternion convention for the free spin.
            half_angle = self.phase_at(elapsed) / 2.0
            reference = (0.0, math.sin(half_angle), 0.0, math.cos(half_angle))
        else:
            reference = self.last_quaternion
        if np.dot(quaternion, reference) < 0.0:
            quaternion = -quaternion
            pose.orientation = Quaternion_from_quat(quaternion)
        self.last_quaternion = quaternion
        self.pose_pub.publish(PoseStamped(header=header, pose=pose))
        self.twist_pub.publish(TwistStamped(header=header, twist=Twist_from_vw(linear, angular)))

        # RViz applies this one rigid transform to the whole rod surface.
        self.marker.header = header
        self.marker.pose = pose
        self.marker_pub.publish(self.marker)
