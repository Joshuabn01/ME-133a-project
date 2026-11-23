import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TwistStamped
from visualization_msgs.msg import Marker


class RodMotion(Node):

    def __init__(self):
        super().__init__('rod_motion')
        self.y_offset = self.declare_parameter('y_offset', 0.0).value

        # Publishers for rod position, velocity, and visualization
        self.pose_pub = self.create_publisher(PoseStamped, '/rod/pose', 10)
        self.twist_pub = self.create_publisher(TwistStamped, '/rod/twist', 10)
        self.marker_pub = self.create_publisher(Marker, '/rod/marker', 10)

        # Record start time
        self.start_time = self.get_clock().now()

        # Update simulation at 50 Hz
        self.timer = self.create_timer(0.02, self.update)

    def update(self):

        now = self.get_clock().now()
        elapsed = (now - self.start_time).nanoseconds / 1e9

        # Rod translates for 5 seconds
        t = min(elapsed, 5.0)

        # Rod rotates at 1 rad/s about the Y-axis
        angle = elapsed

        # Position and orientation
        pose = PoseStamped()
        pose.header.stamp = now.to_msg()
        pose.header.frame_id = 'world'

        pose.pose.position.x = 1.3 - 0.2 * t
        pose.pose.position.y = self.y_offset
        pose.pose.position.z = 0.4

        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = math.sin(angle / 2.0)
        pose.pose.orientation.z = 0.0
        pose.pose.orientation.w = math.cos(angle / 2.0)

        self.pose_pub.publish(pose)

        # Linear and angular velocity
        twist = TwistStamped()
        twist.header = pose.header

        twist.twist.linear.x = -0.2 if elapsed < 5.0 else 0.0
        twist.twist.angular.y = 1.0

        self.twist_pub.publish(twist)

        # Rod visualization in RViz
        marker = Marker()
        marker.header = pose.header
        marker.ns = 'rod'
        marker.id = 0
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD

        marker.pose = pose.pose

        # Cylinder dimensions (meters)
        marker.scale.x = 0.04
        marker.scale.y = 0.04
        marker.scale.z = 0.60

        # Orange rod color
        marker.color.r = 0.95
        marker.color.g = 0.55
        marker.color.b = 0.20
        marker.color.a = 1.0

        self.marker_pub.publish(marker)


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
