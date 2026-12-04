"""Forward kinematics and geometric Jacobian for a chain in the robot URDF."""

import enum
from time import monotonic

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from urdf_parser_py.urdf import Robot
from utils.TransformHelpers import (
    R_from_T, Reye, Rotn, T_from_Rp, T_from_URDF_origin, Teye, cross, n_from_URDF_axis,
    p_from_T, pzero,
)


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
        raise TimeoutError('No robot URDF received on /robot_description in 15 seconds')
    return xml


class JointType(enum.Enum):
    FIXED = 0
    REVOLUTE = 1
    LINEAR = 2


class URDFStep:
    def __init__(self, joint):
        self.name = joint.name
        self.type = {
            'fixed': JointType.FIXED, 'revolute': JointType.REVOLUTE,
            'continuous': JointType.REVOLUTE, 'prismatic': JointType.LINEAR,
        }[joint.type]
        self.Tshift = Teye() if joint.origin is None else T_from_URDF_origin(joint.origin)
        self.nlocal = None
        self.limits = (-np.inf, np.inf)
        self.dof = None
        if self.type is not JointType.FIXED:
            axis = n_from_URDF_axis(joint.axis)
            magnitude = np.linalg.norm(axis)
            if not np.isfinite(magnitude) or magnitude == 0.0:
                raise ValueError(f'Invalid axis for URDF joint {self.name}')
            self.nlocal = axis / magnitude
            if joint.type != 'continuous' and joint.limit is not None:
                lower = -np.inf if joint.limit.lower is None else joint.limit.lower
                upper = np.inf if joint.limit.upper is None else joint.limit.upper
                self.limits = (lower, upper)


class KinematicChain:
    def __init__(self, node, baseframe, tipframe, expectedjointnames):
        self.urdf_xml = read_urdf(node)
        joints = Robot.from_xml_string(self.urdf_xml).joints
        self.urdf_limits = {joint.name: joint.limit for joint in joints}
        reversed_chain = []
        frame = tipframe
        visited = set()
        while frame != baseframe:
            parents = [joint for joint in joints if joint.child == frame]
            if len(parents) != 1 or frame in visited:
                raise ValueError(f'Cannot trace a unique URDF chain from {tipframe} to {baseframe}')
            visited.add(frame)
            joint = parents[0]
            reversed_chain.append(URDFStep(joint))
            frame = joint.parent
        self.chain = list(reversed(reversed_chain))
        moving = [step for step in self.chain if step.type is not JointType.FIXED]
        if [step.name for step in moving] != list(expectedjointnames):
            raise ValueError(f'URDF chain must match the arm joint order {list(expectedjointnames)}')
        for index, step in enumerate(moving):
            step.dof = index
        self.dofs = len(moving)
        self.position_limits = np.array([step.limits for step in moving])
        # Triangle-inequality bound on distance from the base to the tip.
        self.reach_bound = sum(
            np.linalg.norm(step.Tshift[:3, 3])
            + (max(abs(limit) for limit in step.limits) if step.type is JointType.LINEAR else 0.0)
            for step in self.chain
        )

    def fkin(self, q):
        """Return tip position, rotation, and the linear and angular Jacobian blocks."""
        if len(q) != self.dofs:
            raise ValueError(f'Expected {self.dofs} joint positions, received {len(q)}')
        transform = Teye()
        joints = []
        for step in self.chain:
            transform = transform @ step.Tshift
            if step.type is JointType.REVOLUTE:
                transform = transform @ T_from_Rp(Rotn(step.nlocal, q[step.dof]), pzero())
            elif step.type is JointType.LINEAR:
                transform = transform @ T_from_Rp(Reye(), step.nlocal * q[step.dof])
            if step.type is not JointType.FIXED:
                joints.append((step.type, p_from_T(transform), R_from_T(transform) @ step.nlocal))

        tip_position, tip_rotation = p_from_T(transform), R_from_T(transform)
        Jv = np.zeros((3, self.dofs))
        Jw = np.zeros((3, self.dofs))
        for i, (joint_type, origin, axis) in enumerate(joints):
            if joint_type is JointType.REVOLUTE:
                Jv[:, i] = cross(axis, tip_position - origin)
                Jw[:, i] = axis
            else:
                Jv[:, i] = axis
        return tip_position, tip_rotation, Jv, Jw
