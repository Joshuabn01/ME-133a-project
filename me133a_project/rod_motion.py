"""Forecast the free rod, attach it on contact, and publish its world state."""

import math

import numpy as np
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from std_msgs.msg import ColorRGBA
from utils.TransformHelpers import (
    Pose_from_T, Quaternion_from_quat, R_from_RPY, T_from_Rp, Twist_from_vw,
    quat_from_Quaternion,
)
from visualization_msgs.msg import Marker

from me133a_project.grasp import GRASP_BAND_FRACTION, ORIENTATION_TOLERANCE, capture_transform, red_end_up
from me133a_project.parameters import ROD_DIAMETER, ROD_LENGTH, ROD_MASS
from me133a_project.robot_dynamics import rotation


class RodSimulation:
    def __init__(self, node, time_scale):
        self.time_scale = time_scale
        self.rod_length = ROD_LENGTH
        self.rod_diameter = ROD_DIAMETER
        self.rod_mass = ROD_MASS[2]
        self.tool_rod = None
        self.marker = self.create_rod_marker()
        self.pose_pub = node.create_publisher(PoseStamped, '/rod/pose', 10)
        self.twist_pub = node.create_publisher(TwistStamped, '/rod/twist', 10)
        self.marker_pub = node.create_publisher(Marker, '/rod/marker', 10)

    def reset(self, position, rpy, velocity, axis, angular_speed):
        """Start an independent world trajectory for the next rod."""
        self.initial_position = position
        self.epoch_time = 0.
        self.epoch_position = position
        self.epoch_rotation = R_from_RPY(*rpy)
        self.rotation_axis = axis
        speed = np.linalg.norm(velocity)
        self.translation_axis = velocity / speed if speed > 0. else np.array([-1., 0., 0.])
        self.linear_velocity = velocity
        self.angular_speed = angular_speed
        self.tool_rod = None
        self.last_quaternion = None

    def remove_marker(self, header):
        """Remove the active target from RViz."""
        self.marker_pub.publish(Marker(
            header=header, ns=self.marker.ns, id=self.marker.id, action=Marker.DELETE
        ))

    def position_at(self, elapsed):
        return self.epoch_position + (elapsed - self.epoch_time) * self.time_scale * self.linear_velocity

    def orientation_at(self, elapsed):
        angle = (elapsed - self.epoch_time) * self.time_scale * self.angular_speed
        return rotation(self.rotation_axis, angle) @ self.epoch_rotation

    def set_speeds(self, elapsed, linear_speed, angular_speed):
        """Change velocity from the current pose, including when stopped."""
        velocity = self.translation_axis * linear_speed
        if (np.allclose(velocity, self.linear_velocity, rtol=0., atol=1e-14)
                and angular_speed == self.angular_speed):
            return False
        self.epoch_position = self.position_at(elapsed)
        self.epoch_rotation = self.orientation_at(elapsed)
        self.epoch_time = elapsed
        self.linear_velocity = velocity
        self.angular_speed = angular_speed
        return True

    def next_red_up(self, earliest, latest, tolerance):
        """Prefer peak red-end alignment, or enter the upward cone within the window."""
        red = -self.orientation_at(earliest)[:, 2]
        threshold = math.cos(tolerance)
        if self.angular_speed == 0.:
            return earliest if red[2] >= threshold - 1e-12 else None
        axis = self.rotation_axis
        parallel = axis * (axis @ red)
        # Rodrigues' formula gives the red axis height as parallel[2] + a cos(theta) + b sin(theta).
        a, b = red[2] - parallel[2], np.cross(axis, red)[2]
        amplitude = math.hypot(a, b)
        if parallel[2] + amplitude < threshold - 1e-12:
            return None
        if amplitude <= 1e-12:
            return earliest
        phase = math.atan2(b, a)
        angle = 0. if abs(phase) < 1e-12 else phase % math.tau
        spin = self.angular_speed * self.time_scale
        peak = earliest + angle / spin
        if peak <= latest:
            return peak
        if red[2] >= threshold - 1e-12:
            return earliest
        half_width = math.acos(np.clip((threshold - parallel[2]) / amplitude, -1., 1.))
        entry = earliest + (phase - half_width) % math.tau / spin
        return entry if entry <= latest else None

    def intercept_window(self, center, radius, earliest, latest):
        """Return the times for which the linear forecast lies inside the reach sphere."""
        if earliest > latest:
            return None
        offset = self.position_at(earliest) - center
        velocity = self.time_scale * self.linear_velocity
        a = velocity @ velocity
        c = offset @ offset - radius**2
        if a == 0.:
            return (earliest, latest) if c <= 0. else None
        b = velocity @ offset
        discriminant = b*b - a*c
        if discriminant < 0.:
            return None
        root = math.sqrt(discriminant)
        enter = max(earliest, earliest + (-b - root) / a)
        leave = min(latest, earliest + (-b + root) / a)
        return (enter, leave) if enter <= leave else None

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
        return (T_from_Rp(self.orientation_at(elapsed), self.position_at(elapsed)),
                self.linear_velocity, self.angular_speed * self.rotation_axis)

    def state(self, elapsed, world_tool, tool_twist):
        """Return the same free or attached world pose and twist used for publishing."""
        if self.tool_rod is None:
            return self.free_state(elapsed)
        world_rod = world_tool @ self.tool_rod
        angular = tool_twist[3:]
        offset = world_rod[:3, 3] - world_tool[:3, 3]
        return world_rod, tool_twist[:3] + np.cross(angular, offset), angular

    def try_capture(self, elapsed, world_tool, finger_travel, red_tolerance=None):
        """Latch the measured relative pose on upright pad contact."""
        if self.tool_rod is not None or finger_travel is None:
            return False
        free_rod, _, _ = self.free_state(elapsed)
        tolerance = ORIENTATION_TOLERANCE if red_tolerance is None else red_tolerance
        if not red_end_up(free_rod, tolerance):
            return False
        self.tool_rod = capture_transform(
            world_tool, free_rod, self.rod_length, self.rod_diameter, finger_travel)
        return self.tool_rod is not None

    def update(self, elapsed, header, world_tool, tool_twist, finger_travel=None):
        """Publish one sample and report whether the rod attached on this step."""
        captured = self.try_capture(elapsed, world_tool, finger_travel)
        self.publish(elapsed, header, world_tool, tool_twist)
        return captured

    def publish(self, elapsed, header, world_tool, tool_twist):
        """Publish the pose and twist for the current attachment state."""
        world_rod, linear, angular = self.state(elapsed, world_tool, tool_twist)

        pose = Pose_from_T(world_rod)
        quaternion = quat_from_Quaternion(pose.orientation)
        if self.last_quaternion is not None and np.dot(quaternion, self.last_quaternion) < 0.0:
            quaternion = -quaternion
            pose.orientation = Quaternion_from_quat(quaternion)
        self.last_quaternion = quaternion
        self.pose_pub.publish(PoseStamped(header=header, pose=pose))
        self.twist_pub.publish(TwistStamped(header=header, twist=Twist_from_vw(linear, angular)))

        # RViz applies this one rigid transform to the whole rod surface.
        self.marker.header = header
        self.marker.pose = pose
        self.marker_pub.publish(self.marker)
