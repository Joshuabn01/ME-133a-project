import math

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from std_msgs.msg import ColorRGBA, Header
from utils.TransformHelpers import (
    Pose_from_T, Quaternion_from_quat, Roty, T_from_Rp, Twist_from_vw, quat_from_Quaternion
)
from visualization_msgs.msg import Marker

from me133a_project.grasp import GRASP_BAND_FRACTION, capture_transform


class RodSimulation:

    SPIN_RATE = 1.0  # rad/s about world Y

    def __init__(self, node, stop_position=(0.3, 0.0, 0.4)):
        self.stop_position = np.array(stop_position, dtype=float)
        self.stop_position[1] = node.declare_parameter('y_offset', float(stop_position[1])).value
        self.rod_length = node.declare_parameter('rod_length', 1.50).value  # m
        self.rod_diameter = node.declare_parameter('rod_diameter', 0.12).value  # m
        # Nominal mass in kg for future dynamics. No material is assumed.
        self.rod_mass = node.declare_parameter('rod_mass', 1.0).value

        self.pose_pub = node.create_publisher(PoseStamped, '/rod/pose', 10)
        self.twist_pub = node.create_publisher(TwistStamped, '/rod/twist', 10)
        self.marker_pub = node.create_publisher(Marker, '/rod/marker', 10)
        self.marker = self.create_rod_marker()
        self.tool_rod = None
        self.last_quaternion = None

    def create_rod_marker(self):
        """Build one colored surface in the rod frame, with local Z along its length."""
        marker = Marker()
        marker.ns = 'rod'
        marker.id = 0
        marker.type = Marker.TRIANGLE_LIST
        marker.action = Marker.ADD
        marker.scale.x = marker.scale.y = marker.scale.z = 1.0
        marker.color.a = 1.0
        # Refresh at 50 Hz and clear the marker if the publisher stops.
        marker.lifetime.sec = 1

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

    def update(self, elapsed, header, world_tool=None, tool_twist=None, finger_travel=None):
        """Publish one sample and report whether the rod attached on this step."""
        captured = False
        if self.tool_rod is None:
            remaining = max(5.0 - elapsed, 0.0)
            center = self.stop_position + np.array([0.2 * remaining, 0.0, 0.0])
            world_rod = T_from_Rp(Roty(self.SPIN_RATE * elapsed), center)
            linear = np.array([-0.2 if remaining else 0.0, 0.0, 0.0])
            angular = np.array([0.0, self.SPIN_RATE, 0.0])
            if finger_travel is not None:
                self.tool_rod = capture_transform(
                    world_tool, world_rod, self.rod_length, self.rod_diameter, finger_travel
                )
                captured = self.tool_rod is not None

        if self.tool_rod is not None:
            world_rod = world_tool @ self.tool_rod
            angular = tool_twist[3:]
            offset = world_rod[:3, 3] - world_tool[:3, 3]
            linear = tool_twist[:3] + np.cross(angular, offset)

        pose = Pose_from_T(world_rod)
        quaternion = quat_from_Quaternion(pose.orientation)
        if self.tool_rod is None or captured:
            # Keep the original quaternion convention for the free spin.
            half_angle = self.SPIN_RATE * elapsed / 2.0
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
        return captured


class RodMotion(Node):

    def __init__(self):
        super().__init__('rod_motion')
        self.rod = RodSimulation(self)
        self.start_time = self.get_clock().now()
        self.timer = self.create_timer(0.02, self.update)

    def update(self):
        now = self.get_clock().now()
        elapsed = (now - self.start_time).nanoseconds / 1e9
        self.rod.update(elapsed, Header(stamp=now.to_msg(), frame_id='world'))


def main(args=None):
    rclpy.init(args=args)
    node = RodMotion()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
