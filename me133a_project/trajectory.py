"""Publish the arm, trajectory references, and synchronized rod simulation."""

import rclpy
import numpy as np
import tf2_ros

from math import pi, tau

from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.time import Time
from rosgraph_msgs.msg import Clock as ClockMessage
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from utils.TransformHelpers import (
    Pose_from_Rp, Rotn, Rotx, Roty, Rotz, T_from_Rp, Transform_from_Rp,
    Twist_from_vw, axisangle_from_R, eR, ep,
)
from utils.TrajectoryUtils import goto

from me133a_project.KinematicChain import KinematicChain
from me133a_project.dynamics_diagnostics import DynamicsDiagnostics, finite_parameter
from me133a_project.grasp import FINGER_TRAVEL_LIMIT, OPEN_PAD_GAP, capture_transform, grasp_ready
from me133a_project.inverse_kinematics import blended_inverse, integrate_limited
from me133a_project.robot_dynamics import IDENTITY, MOUNT
from me133a_project.rod_motion import RodSimulation
from me133a_project.scenarios import DEFAULT_DEMO_PAUSE, DEMO_SCENARIOS, UNREACHABLE_REACH_TARGET
from me133a_project.singularity import jacobian_metrics


APPROACH_TIME = 10.0
CLOSING_TIME = 2.0
STABILIZATION_TIME = 2.0
RELEASE_DURATION = 1.0
RESULT_HOLD_TIME = 1.0
RETREAT_DISTANCE = 0.60  # m along the direction away from the missed rod
RETREAT_DURATION = 2.0  # original trajectory seconds
MAX_REACH_ADVANCE = 2.20  # m past the prevalidated extension waypoint
TIMEOUT_BRAKE = 0.25  # playback seconds to slow the arm before an unsuccessful hold
# Stretch physical time to respect the URDF joint speed limits.
# RViz plays the stretched simulation at the original 100 Hz wall-clock rate.
TIME_SCALE = 50
REFERENCE_STEP = 0.01
SIMULATION_STEP = TIME_SCALE * REFERENCE_STEP
FEEDBACK_GAIN = 20.0 / TIME_SCALE


class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name):
        super().__init__(name)

        self.jointnames = [
            'Shoulder_Roll', 'Shoulder_Yaw', 'Shoulder_Pitch', 'Elbow_Pitch',
            'Wrist_Pitch', 'Wrist_Yaw', 'Wrist_Roll',
        ]

        # Set up the kinematic chain object.
        self.chain = KinematicChain(self, MOUNT, 'tip', self.jointnames)
        velocities = [getattr(self.chain.urdf_limits[name], 'velocity', None)
                      for name in self.jointnames]
        self.urdf_speed_limits = np.array([np.inf if value is None else value for value in velocities])
        finger_limit = self.chain.urdf_limits['Gripper_Finger']
        self.finger_speed_limit = finger_limit.velocity
        self.finger_travel_limit = min(FINGER_TRAVEL_LIMIT, finger_limit.upper)
        if (not np.all(self.urdf_speed_limits > 0.0)
                or not self.finger_speed_limit > 0.0 or finger_limit.lower > 0.0
                or self.finger_travel_limit <= 0.0):
            raise ValueError('Invalid URDF limits for the arm or gripper')

        # Define the matching initial joint/task positions.
        self.qd = np.radians(np.array([0, 0, -30, 60, -30, 0, 0]))
        lower, upper = self.chain.position_limits.T
        if not np.all((lower <= self.qd) & (self.qd <= upper)):
            raise ValueError('Home joint configuration is outside the URDF position limits')

        self.grip_open = 0.0
        self.last_grip = self.grip_open
        self.trial_start_tick = 0
        self.transition_tick = None
        self.trial_complete = False
        self.trial_index = 0
        self.capture_count = 0
        self.demo_pause = finite_parameter(self, 'demo_pause', DEFAULT_DEMO_PAUSE)
        if self.demo_pause <= 0.0:
            raise ValueError('demo_pause must be positive')

        self.rod = RodSimulation(self, TIME_SCALE)
        self.dynamics = DynamicsDiagnostics(
            self, self.chain.urdf_xml, TIME_SCALE, [*self.jointnames, 'Gripper_Finger'], self.rod
        )
        self.reach_bound = self.dynamics.model.open_reach_bound()
        initial_base = finite_parameter(self, 'initial_base_position', [0., 0., 0.])
        self.update_kinematics(base_position=initial_base)
        self.start_trial()

        self.pubclock = self.create_publisher(ClockMessage, '/clock', 10)
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        self.tick = -1
        self.timer = self.create_timer(REFERENCE_STEP, self.update,
                                       clock=Clock(clock_type=ClockType.STEADY_TIME))

    @property
    def base_position(self):
        return self.world_com - self.kin.center

    @property
    def tool_position(self):
        return self.world_com + self.kin.tip_from_com

    def update_kinematics(self, base_position=None):
        """Hold the world COM fixed between events. At a mass change, keep the base in place."""
        positions = dict(zip(self.dynamics.joint_names, [*self.qd, self.last_grip]))
        self.kin = self.dynamics.model.com_kinematics(
            positions, self.rod.tool_rod, self.dynamics.rod_inertia)
        if base_position is not None:
            self.world_com = base_position + self.kin.center

    def tool_state(self, qdot, grip_velocity):
        return (T_from_Rp(self.kin.rotation, self.tool_position),
                self.kin.jacobian @ np.r_[qdot, grip_velocity])

    def arm_metrics(self):
        J = self.kin.jacobian[:, :-1]  # The last column belongs to the commanded finger.
        return jacobian_metrics(J[:3], J[3:])

    def start_trial(self):
        """Start the next approach from the current joint configuration."""
        name, position, approach_y = DEMO_SCENARIOS[self.trial_index]
        self.t = 0.0
        self.trial_start_p, start_R = self.tool_position, self.kin.rotation
        self.pd, self.Rd = self.trial_start_p, start_R
        self.start_axis, self.start_angle = axisangle_from_R(Rotx(pi).T @ start_R)
        if self.start_angle > pi:
            self.start_angle -= tau
        self.capture_time = None
        self.close_started = None
        self.hold_reason = None
        self.failure_time = None
        self.rod_removed = False
        initial = self.arm_metrics()
        self.min_sigma = initial.sigma_min
        self.max_condition = initial.condition_number
        self.max_extension = np.linalg.norm(self.kin.tip_from_com)
        self.min_rod_distance = np.inf
        self.max_tracking_error = 0.0
        self.rod.reset(position)
        self.reach_only = np.linalg.norm(self.rod.stop_position - self.world_com) > self.reach_bound
        self.pgoal = np.array(UNREACHABLE_REACH_TARGET) if self.reach_only else self.rod.stop_position
        self.pregrasp = self.pgoal - np.array([0.0, 0.8 * approach_y, 0.0])
        self.grasp_yaw = approach_y * pi / 2.0

        # Arrive one full closure before an upright crossing. The missed reach
        # keeps its original duration and continues past its extension waypoint.
        opportunity = self.rod.next_red_up(APPROACH_TIME + CLOSING_TIME)
        if self.reach_only:
            self.T_MOVE = APPROACH_TIME
            self.phase_offset = tau * round(self.rod.phase_at(APPROACH_TIME) / tau)
        else:
            self.T_MOVE = opportunity - CLOSING_TIME
            self.phase_offset = self.rod.phase_at(opportunity)
        self.final_approach_time = 0.2 * self.T_MOVE
        self.T_END = self.T_MOVE + CLOSING_TIME + 2.0
        self.grip_closed = np.clip(
            (OPEN_PAD_GAP - self.rod.rod_diameter) / 2.0, 0.0, self.finger_travel_limit
        )
        self.scenario_summary = f'scenario={name} target={self.rod.stop_position.tolist()}'
        self.get_logger().info(f'{self.scenario_summary} status=started')
        if self.reach_only:
            self.get_logger().info(
                f'Rod beyond {self.reach_bound:.2f} m from COM; approaching via {self.pgoal.tolist()}'
            )

    def rod_grasp_orientation(self, elapsed):
        """Blend into rod-axis tracking and decelerate after attachment."""
        spin = self.rod.spin_rate
        approach_time = self.T_MOVE - self.final_approach_time
        yaw_blend, yaw_blend_rate = goto(min(elapsed, approach_time), approach_time, 0.0, 1.0)
        follow_until = self.T_END if self.capture_time is None else self.capture_time
        if elapsed <= follow_until:
            phase = self.rod.phase_at(elapsed) - self.phase_offset
            blend, blend_rate = goto(
                np.clip(elapsed - approach_time, 0.0, self.final_approach_time),
                self.final_approach_time, 0.0, 1.0)
            angle = blend * phase
            rate = blend_rate * phase + blend * spin
        else:
            t = min(elapsed - follow_until, STABILIZATION_TIME)
            angle = self.rod.phase_at(follow_until) - self.phase_offset
            # Brake early enough to leave wrist travel for the next folded reach.
            # Integrating this cubic rate preserves pose and spin at attachment.
            remaining = 1.0 - t / STABILIZATION_TIME
            rate = spin * remaining**3
            angle += spin * STABILIZATION_TIME * (1.0 - remaining**4) / 4.0

        # At a catch pi + angle equals the free rod phase modulo a full turn.
        # Tool +X points along the approach (+/- rod Y), tool Y closes the
        # pads across the band, and tool Z follows rod Z.
        rod_rotation = Roty(pi + angle)
        rod_to_tool = Rotz(pi - yaw_blend * self.grasp_yaw)
        rotation = rod_rotation @ rod_to_tool
        angular = np.array([0.0, rate, 0.0]) - yaw_blend_rate * self.grasp_yaw * rod_rotation[:, 2]
        if self.trial_index > 0:
            blend, blend_rate = yaw_blend, yaw_blend_rate
            angular -= blend_rate * self.start_angle * (rotation @ self.start_axis)
            rotation = rotation @ Rotn(self.start_axis, (1.0 - blend) * self.start_angle)
        return rotation, angular

    def approach_reference(self, elapsed):
        """Use two cubic segments for a straight final approach into the pads."""
        approach_time = self.T_MOVE - self.final_approach_time
        if elapsed < approach_time:
            start, end, duration = self.trial_start_p, self.pregrasp, approach_time
        else:
            start, end, duration = self.pregrasp, self.pgoal, self.final_approach_time
            elapsed -= approach_time
        s, sdot = goto(elapsed, duration, 0.0, 1.0)
        return start + (end - start) * s, (end - start) * sdot

    def arm_reference(self):
        """Return the current Cartesian and finger references."""
        grip = self.grip_open
        if self.t < self.T_MOVE:
            pd, vd = self.approach_reference(self.t)
        elif self.reach_only:
            direction = self.rod.stop_position - self.pgoal
            advance = direction * min(1.0, MAX_REACH_ADVANCE / np.linalg.norm(direction))
            duration = self.T_END - self.T_MOVE
            s, sdot = goto(min(self.t - self.T_MOVE, duration), duration, 0.0, 1.0)
            pd, vd = self.pgoal + s * advance, sdot * advance
        else:
            pd, vd = self.pgoal, np.zeros(3)
        close_started = self.close_started
        if close_started is not None and self.t >= close_started:
            tgripped = min(self.t - close_started, CLOSING_TIME)
            s, _ = goto(tgripped, CLOSING_TIME, 0.0, 1.0)
            grip = self.grip_open + (self.grip_closed - self.grip_open) * s
        Rd, wd = self.rod_grasp_orientation(self.t)
        return pd, vd / TIME_SCALE, Rd, wd / TIME_SCALE, grip

    def command_arm(self, pd, Rd, vd, wd, grip_velocity, speed_scale=1.0):
        """Apply Explicit Blending and integrate within the URDF bounds."""
        error = ep(pd - self.world_com, self.kin.tip_from_com)
        twist = np.r_[vd + FEEDBACK_GAIN * error, wd + FEEDBACK_GAIN * eR(Rd, self.kin.rotation)]
        J = self.kin.jacobian
        raw = blended_inverse(J[:, :-1]) @ (twist - J[:, -1] * grip_velocity)
        if not np.all(np.isfinite(raw)):
            raise FloatingPointError('nonfinite joint velocity')
        self.qd, qdot = integrate_limited(
            self.qd, raw, SIMULATION_STEP, self.urdf_speed_limits, self.chain.position_limits,
            speed_scale,
        )
        return qdot

    def move_finger(self, target):
        maximum_step = self.finger_speed_limit * SIMULATION_STEP
        previous = self.last_grip
        self.last_grip = np.clip(target, previous - maximum_step, previous + maximum_step)
        return (self.last_grip - previous) / SIMULATION_STEP

    def result_message(self, status):
        capture_time = 'none' if self.capture_time is None else f'{self.capture_time * TIME_SCALE:.1f} s'
        return (f'{self.scenario_summary} status={status} capture_time={capture_time} '
                f'min_sigma={self.min_sigma:.5f}')

    def hold_arm(self, status, reason):
        """Keep publishing the last valid command after a failed attempt."""
        self.hold_reason = status
        self.failure_time = self.t
        self.get_logger().warning(f'{self.result_message(status)} ({reason})')

    def finish_trial_if_ready(self):
        """Start release or recovery after a finite attempt, once per target."""
        if self.hold_reason is not None:
            if self.last_grip == self.grip_open and self.t < self.failure_time + RESULT_HOLD_TIME:
                return
        elif (self.capture_time is None
              or self.t < self.capture_time + STABILIZATION_TIME + RESULT_HOLD_TIME):
            return

        if self.reach_only:
            self.get_logger().info(
                f'{self.scenario_summary} min_sigma={self.min_sigma:.5f} '
                f'max_condition={self.max_condition:.2f} max_extension={self.max_extension:.3f} m '
                f'max_tracking_error={self.max_tracking_error:.4f} m '
                f'min_rod_distance={self.min_rod_distance:.3f} m'
            )
        self.transition_tick = self.tick
        self.transition_grip = self.last_grip
        self.retreat_start, self.retreat_rotation = self.tool_position, self.kin.rotation
        self.retreat_duration = RETREAT_DURATION if self.hold_reason else 0.0
        if self.hold_reason:
            away = self.retreat_start - self.rod.stop_position
            norm = np.linalg.norm(away)
            self.retreat_delta = RETREAT_DISTANCE * away / norm if norm > 1e-9 else np.zeros(3)

    def update_transition(self, header):
        """Release the marker and move slightly away from a failed grasp target."""
        elapsed = (self.tick - self.transition_tick) * REFERENCE_STEP
        s, _ = goto(min(elapsed, RELEASE_DURATION), RELEASE_DURATION, 0.0, 1.0)
        if elapsed >= RELEASE_DURATION and not self.rod_removed:
            self.rod.remove_marker(header)
            if self.rod.tool_rod is not None:
                self.rod.tool_rod = None
                self.update_kinematics(base_position=self.base_position)
            self.rod_removed = True
        grip_velocity = self.move_finger((1.0 - s) * self.transition_grip)
        pd, Rd, vd, wd = self.tool_position, self.kin.rotation, np.zeros(3), np.zeros(3)
        qdot = np.zeros_like(self.qd)
        if elapsed >= RELEASE_DURATION and self.retreat_duration > 0.0:
            t = min(elapsed - RELEASE_DURATION, self.retreat_duration)
            s, sdot = goto(t, self.retreat_duration, 0.0, 1.0)
            pd = self.retreat_start + s * self.retreat_delta
            Rd, vd = self.retreat_rotation, sdot * self.retreat_delta / TIME_SCALE
            try:
                qdot = self.command_arm(pd, Rd, vd, wd, grip_velocity)
            except (np.linalg.LinAlgError, FloatingPointError) as error:
                self.get_logger().warning(f'Retreat stopped at last valid pose ({error})')
                self.retreat_duration = 0.0

        self.pd, self.Rd = pd, Rd
        self.update_kinematics()
        self.publish_arm(header, qdot, vd, wd, grip_velocity)
        if not self.rod_removed and self.tick % 2 == 0:
            self.rod.publish(self.t, header, *self.tool_state(qdot, grip_velocity))
        if self.tick % 10 == 0 or elapsed == RELEASE_DURATION:
            self.publish_dynamics(header, qdot, grip_velocity, self.arm_metrics())

        if elapsed < RELEASE_DURATION + self.retreat_duration + self.demo_pause:
            return
        self.transition_tick = None
        self.trial_index += 1
        if self.trial_index < len(DEMO_SCENARIOS):
            self.trial_start_tick = self.tick + 1
            self.start_trial()
        else:
            self.trial_complete = True
            self.get_logger().info(
                f'Demo complete: {self.capture_count} captured, '
                f'{len(DEMO_SCENARIOS) - self.capture_count} unsuccessful'
            )

    def publish_arm(self, header, qdot, vd, wd, grip_velocity):
        """Publish arm state and Cartesian references with one shared stamp."""
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames + ['Gripper_Finger'],
            position=self.qd.tolist() + [self.last_grip],
            velocity=qdot.tolist() + [grip_velocity]))
        self.pubpose.publish(PoseStamped(header=header, pose=Pose_from_Rp(self.Rd, self.pd)))
        self.pubtwist.publish(TwistStamped(header=header, twist=Twist_from_vw(vd, wd)))
        self.tfbroad.sendTransform([
            TransformStamped(header=header, child_frame_id=MOUNT,
                             transform=Transform_from_Rp(IDENTITY, self.base_position)),
            TransformStamped(header=header, child_frame_id='desired',
                             transform=Transform_from_Rp(self.Rd, self.pd))])

    def publish_dynamics(self, header, qdot, grip_velocity, metrics):
        """Use the arm, fingers, and attached payload at this exact clock tick."""
        rates = np.r_[qdot, grip_velocity]
        self.dynamics.publish(header, np.r_[self.qd, self.last_grip], rates, self.base_position,
                              -self.kin.Jcom @ rates, self.rod.tool_rod, metrics)

    def update(self):
        # Fixed simulation step with one ROS timestamp for all outputs.
        self.tick += 1
        stamp = Time(nanoseconds=round((1.0 + self.tick * SIMULATION_STEP) * 1e9)).to_msg()
        self.pubclock.publish(ClockMessage(clock=stamp))
        header = Header(stamp=stamp, frame_id='world')
        if self.trial_complete:
            rates, zero = np.zeros_like(self.qd), np.zeros(3)
            self.publish_arm(header, rates, zero, zero, 0.0)
            if self.tick % 10 == 0:
                self.publish_dynamics(header, rates, 0., self.arm_metrics())
            return
        trial_tick = self.tick - self.trial_start_tick
        self.t = trial_tick * REFERENCE_STEP
        if self.transition_tick is not None:
            self.update_transition(header)
            return

        if self.hold_reason is None and self.capture_time is None and self.t > self.T_END:
            reason = ('reach ended with the rod outside the workspace' if self.reach_only
                      else 'grasp contact checks failed before the deadline')
            self.hold_arm('timeout', reason)

        qdot = np.zeros_like(self.qd)
        previous_grip = self.last_grip
        grip_velocity = 0.0
        if self.hold_reason is None:
            pd, vd, Rd, wd, grip = self.arm_reference()
            grip_velocity = self.move_finger(grip)
            speed_scale = 1.0
            if self.capture_time is None and self.t >= self.T_END - TIMEOUT_BRAKE:
                speed_scale, _ = goto(max(self.T_END - self.t, 0.0), TIMEOUT_BRAKE, 0.0, 1.0)
            try:
                qdot = self.command_arm(pd, Rd, vd, wd, grip_velocity, speed_scale)
            except (np.linalg.LinAlgError, FloatingPointError) as error:
                self.hold_arm('numerical_error', str(error))

        if self.hold_reason is not None:
            pd, Rd, vd, wd = self.tool_position, self.kin.rotation, np.zeros(3), np.zeros(3)
            self.last_grip, grip_velocity = previous_grip, 0.0

        self.pd, self.Rd = pd, Rd
        self.update_kinematics()
        world_tool, tool_twist = self.tool_state(qdot, grip_velocity)
        if self.rod.tool_rod is None:
            world_rod, rod_linear, rod_angular = self.rod.free_state(self.t)
        else:
            world_rod = world_tool @ self.rod.tool_rod
        distance = np.linalg.norm(world_rod[:3, 3] - self.tool_position)
        self.min_rod_distance = min(self.min_rod_distance, distance)

        closure_complete = False
        if self.hold_reason is None and self.capture_time is None and self.t >= self.T_MOVE:
            ready = (grasp_ready(world_tool, tool_twist, world_rod, rod_linear, rod_angular,
                                 Rd, wd, 1.0 / TIME_SCALE)
                     and capture_transform(world_tool, world_rod, self.rod.rod_length,
                                           self.rod.rod_diameter, self.grip_closed) is not None)
            if self.close_started is None and ready:
                self.close_started = self.t
            elif self.close_started is not None:
                if not ready:
                    self.hold_arm('alignment_lost', 'grasp readiness lost during closure')
                    self.last_grip, grip_velocity = previous_grip, 0.0
                    self.update_kinematics()
                    world_tool, tool_twist = self.tool_state(qdot, grip_velocity)
                else:
                    closure_complete = self.t + 1e-9 >= self.close_started + CLOSING_TIME

        captured = (closure_complete and self.last_grip == self.grip_closed
                    and self.rod.try_capture(self.t, world_tool, self.last_grip))
        if captured:
            self.update_kinematics(base_position=self.base_position)
            world_tool, tool_twist = self.tool_state(qdot, grip_velocity)
            self.capture_time = self.t
            self.capture_count += 1
        metrics = self.arm_metrics()
        self.min_sigma = min(self.min_sigma, metrics.sigma_min)
        self.max_condition = max(self.max_condition, metrics.condition_number)
        self.max_extension = max(self.max_extension, np.linalg.norm(self.kin.tip_from_com))
        self.max_tracking_error = max(self.max_tracking_error, np.linalg.norm(pd - self.tool_position))
        self.publish_arm(header, qdot, vd, wd, grip_velocity)
        if trial_tick % 2 == 0 or closure_complete:
            self.rod.publish(self.t, header, world_tool, tool_twist, captured)
        if captured:
            self.get_logger().info(
                f'{self.result_message("captured")} grasp_sigma={metrics.sigma_min:.5f}')
        if self.capture_time is not None and self.hold_reason is None:
            end = self.capture_time + STABILIZATION_TIME
            if (trial_tick - 1) * REFERENCE_STEP < end <= self.t:
                self.get_logger().info(self.result_message('stabilized'))

        if self.tick % 10 == 0 or self.capture_time == self.t:
            self.publish_dynamics(header, qdot, grip_velocity, metrics)
        self.finish_trial_if_ready()


def main(args=None):
    """Run the rod interception node until shutdown."""
    rclpy.init(args=args)
    trajectory = None
    try:
        trajectory = TrajectoryNode('trajectory')
        rclpy.spin(trajectory)
    except KeyboardInterrupt:
        pass
    finally:
        if trajectory is not None:
            trajectory.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
