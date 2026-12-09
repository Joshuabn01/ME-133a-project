"""Read the robot description and validate the arm order and limits."""

from time import monotonic

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from urdf_parser_py.urdf import Robot


def read_urdf(node):
    """Read the latched robot description with a finite startup timeout."""
    xml = None

    def receive(msg):
        nonlocal xml
        xml = msg.data

    qos = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
    subscription = node.create_subscription(String, '/robot_description', receive, qos)
    deadline = monotonic() + 15.0
    try:
        while xml is None and monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_subscription(subscription)
    if xml is None:
        raise TimeoutError('Timed out waiting for /robot_description')
    return xml


class KinematicChain:
    def __init__(self, node, base_frame, tip_frame, expected_joints):
        self.urdf_xml = read_urdf(node)
        joints = Robot.from_xml_string(self.urdf_xml).joints
        self.urdf_limits = {joint.name: joint.limit for joint in joints}
        moving = []
        frame = tip_frame
        visited = set()
        while frame != base_frame:
            parents = [joint for joint in joints if joint.child == frame]
            if len(parents) != 1 or frame in visited:
                raise ValueError(f'Invalid URDF chain from {base_frame} to {tip_frame}')
            visited.add(frame)
            joint = parents[0]
            if joint.type != 'fixed':
                moving.append(joint)
            frame = joint.parent
        moving.reverse()
        if [joint.name for joint in moving] != list(expected_joints):
            raise ValueError('URDF arm joint order does not match the controller')
        limits = []
        for joint in moving:
            if joint.type == 'continuous' or joint.limit is None:
                raise ValueError(f'{joint.name}: missing arm position limits')
            limits.append((joint.limit.lower, joint.limit.upper))
        self.position_limits = np.array(limits, dtype=float)
