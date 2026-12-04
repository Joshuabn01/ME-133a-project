"""Publish the arm, trajectory references, and synchronized rod simulation."""

import json

import rclpy
import numpy as np
import tf2_ros

from math import atan2, cos, isfinite, pi, sin, tau

from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.time import Time
from rosgraph_msgs.msg import Clock as ClockMessage
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from visualization_msgs.msg import Marker

from utils.TransformHelpers import (
    Pose_from_Rp, Rotn, Rotx, Roty, Rotz, T_from_Rp, Transform_from_Rp,
    Twist_from_vw, axisangle_from_R, eR, ep,
)
from utils.TrajectoryUtils import goto

from me133a_project.KinematicChain import KinematicChain
from me133a_project.dynamics_diagnostics import DynamicsDiagnostics
from me133a_project.grasp import FINGER_TRAVEL_LIMIT, OPEN_PAD_GAP, capture_transform, grasp_ready
from me133a_project.inverse_kinematics import integrate_limited, pseudoinverse_velocity
from me133a_project.rod_motion import RodSimulation, finite_parameter
from me133a_project.scenarios import (
    DEFAULT_DEMO_PAUSE, DEMO_SCENARIOS, SCENARIOS, UNREACHABLE_REACH_TARGET,
)
from me133a_project.singularity import (
    CHARACTERISTIC_LENGTH, CONDITIONING_POOR_SIGMA, CONDITIONING_WARNING_SIGMA,
    conditioning_color, jacobian_metrics, orientation_error_angle,
)
from me133a_project.trial_csv import TrialCsv


BASELINE_TARGET = (12.0, 3.0, 2.0)
DEFAULT_APPROACH_TIME = 10.0
DEFAULT_CLOSING_TIME = 2.0
RELEASE_DURATION = 1.0
RESULT_DISPLAY_TIME = 1.0
RETREAT_DISTANCE = 0.60  # m along the direction away from the missed rod
RETREAT_DURATION = 2.0  # original trajectory seconds
MAX_REACH_ADVANCE = 2.20  # m past the prevalidated extension waypoint
TIMEOUT_BRAKE = 0.25  # playback seconds to slow the arm before an unsuccessful hold
# Preserve the Phase 2 path and phase while respecting URDF speed limits.
# RViz plays the stretched simulation at the original 100 Hz wall-clock rate.
TIME_SCALE = 50
REFERENCE_STEP = 0.01
SIMULATION_STEP = TIME_SCALE * REFERENCE_STEP
FEEDBACK_GAIN = 20.0 / TIME_SCALE


class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name):
        super().__init__(name)

        self.jointnames=['Shoulder_Roll', 'Shoulder_Yaw', 'Shoulder_Pitch',
                   'Elbow_Pitch', 'Wrist_Pitch', 'Wrist_Yaw', 'Wrist_Roll']

        # Set up the kinematic chain object.
        self.chain = KinematicChain(self, 'world', 'tip', self.jointnames)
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
        self.q0 = np.radians(np.array([0, 0, -30, 60, -30, 0, 0]))
        lower, upper = self.chain.position_limits.T
        if not np.all((lower <= self.q0) & (self.q0 <= upper)):
            raise ValueError('Home joint configuration is outside the URDF position limits')

        self.grip_open   = 0.0
        self.grip_closed = self.finger_travel_limit
        self.rod = None
        self.capture_time = None
        self.hold_reason = None
        self.last_grip = self.grip_open
        self.qd = self.q0
        self.trial_start_tick = 0
        self.transition_tick = None
        self.trial_complete = False
        self.demo_trials = ()
        self.demo_results = []
        self.conditioning_poor = finite_parameter(self, 'conditioning_poor_sigma',
                                                  CONDITIONING_POOR_SIGMA)
        self.conditioning_warning = finite_parameter(self, 'conditioning_warning_sigma',
                                                     CONDITIONING_WARNING_SIGMA)
        if not 0.0 < self.conditioning_poor < self.conditioning_warning:
            raise ValueError('Conditioning thresholds must satisfy 0 < poor < warning')

        scenario = self.declare_parameter('scenario_name', 'baseline').value
        self.status_marker = Marker()
        self.status_marker.ns = 'scenario_status'
        self.status_label = None
        self.status_marker.type = Marker.TEXT_VIEW_FACING
        self.status_marker.pose.position.x = 7.5
        self.status_marker.pose.position.z = 4.5
        self.status_marker.pose.orientation.w = 1.0
        self.status_marker.scale.z = 0.45
        self.status_marker.color.r = self.status_marker.color.g = self.status_marker.color.b = 1.0
        self.status_marker.color.a = 1.0
        self.status_marker.lifetime.sec = TIME_SCALE
        if scenario == 'demo':
            self.demo_trials = DEMO_SCENARIOS
            self.demo_pause = finite_parameter(self, 'demo_pause', DEFAULT_DEMO_PAUSE)
            if self.demo_pause <= 0.0:
                raise ValueError('demo_pause must be positive')
            self.start_trial(self.demo_trials[0], SCENARIOS[self.demo_trials[0]])
        else:
            self.start_trial(scenario)


        log_csv = self.declare_parameter('log_csv', False).value
        log_dir = self.declare_parameter('log_dir', 'log/interception').value
        show_dynamics = self.declare_parameter('show_dynamics', True).value
        self.dynamics = None
        if show_dynamics or log_csv:
            self.dynamics = DynamicsDiagnostics(
                self, self.chain.urdf_xml, show_dynamics, TIME_SCALE,
                [*self.jointnames, 'Gripper_Finger'], np.r_[self.qd, self.last_grip],
            )
        self.csv_log = TrialCsv(log_dir, self.jointnames, self.dynamics.columns) if log_csv else None

        self.pubclock = self.create_publisher(ClockMessage, '/clock', 10)
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        self.tick = -1
        self.timer = self.create_timer(REFERENCE_STEP, self.update,
                                       clock=Clock(clock_type=ClockType.STEADY_TIME))

    def shutdown(self):
        """Flush the current trial before shutting down."""
        self.timer.cancel()
        if self.csv_log is not None:
            self.csv_log.close()
        self.destroy_node()

    def start_trial(self, name, overrides=None):
        """Reset trial-specific state, preserving the clock and publishers."""
        self.scenario_name = name
        self.t = 0.0
        self.trial_start_q = self.qd.copy()
        self.trial_start_p, start_R, Jv, Jw = self.chain.fkin(self.qd)
        self.pd, self.Rd = self.trial_start_p, start_R
        self.start_axis, self.start_angle = axisangle_from_R(Rotx(pi).T @ start_R)
        if self.start_angle > pi:
            self.start_angle -= tau
        self.blend_from_current = bool(self.demo_results)
        self.capture_time = None
        self.close_started = None
        self.hold_reason = None
        self.failure_time = None
        self.trial_complete = False
        self.rod_removed = False
        self.last_grip = self.grip_open
        initial = jacobian_metrics(Jv, Jw)
        self.min_sigma = initial.sigma_min
        self.max_condition = initial.condition_number
        self.max_extension = np.linalg.norm(self.trial_start_p)
        self.min_rod_distance = np.inf
        self.max_tracking_error = 0.0
        if self.rod is None:
            self.rod = RodSimulation(self, BASELINE_TARGET, overrides, time_scale=TIME_SCALE)
        else:
            self.rod.reset(self, BASELINE_TARGET, overrides)
        self.reach_only = np.linalg.norm(self.rod.stop_position) > self.chain.reach_bound
        self.pgoal = np.array(UNREACHABLE_REACH_TARGET) if self.reach_only else self.rod.stop_position
        self.configure_approach(overrides)
        self.reference_configuration = json.dumps({
            'start_joints': self.trial_start_q.tolist(), 'pregrasp': self.pregrasp.tolist(),
            'approach_direction': self.approach_direction.tolist(),
            'approach_s': self.T_MOVE * TIME_SCALE, 'closing_s': self.T_GRIP * TIME_SCALE,
            'stabilization_s': self.stabilization_time * TIME_SCALE,
            'rod_start': self.rod.initial_position.tolist(),
            'rod_target': self.rod.stop_position.tolist(), 'tool_target': self.pgoal.tolist(),
            'rod_velocity': (self.rod.translation_velocity / TIME_SCALE).tolist(),
            'rod_translation_s': self.rod.translation_duration * TIME_SCALE,
            'rod_phase': self.rod.initial_phase, 'rod_spin': self.rod.spin_rate / TIME_SCALE,
            'rod_length': self.rod.rod_length, 'rod_diameter': self.rod.rod_diameter,
        }, sort_keys=True)
        self.grip_closed = np.clip(
            (OPEN_PAD_GAP - self.rod.rod_diameter) / 2.0, 0.0, self.finger_travel_limit
        )
        self.scenario_summary = f'scenario={name} target={self.rod.stop_position.tolist()}'
        self.get_logger().info(f'{self.scenario_summary} status=started')
        if self.reach_only:
            self.get_logger().info(
                f'Unreachable rod beyond {self.chain.reach_bound:.2f} m; '
                f'approaching via {self.pgoal.tolist()}'
            )

    def configure_approach(self, overrides):
        """Read and validate the trajectory settings for the shared rod clock."""
        self.T_MOVE = finite_parameter(self, 'approach_duration', DEFAULT_APPROACH_TIME, overrides)
        self.T_GRIP = finite_parameter(self, 'gripper_closing_duration', DEFAULT_CLOSING_TIME, overrides)
        self.stabilization_time = finite_parameter(self, 'stabilization_duration', 2.0, overrides)
        distance = finite_parameter(self, 'pregrasp_distance', 0.8, overrides)
        if min(self.T_MOVE, self.T_GRIP, self.stabilization_time, distance) <= 0.0:
            raise ValueError('Approach, closing, stabilization, and pregrasp distance must be positive')
        if self.rod.translation_duration > self.T_MOVE:
            raise ValueError('rod_translation_duration must not exceed approach_duration')
        self.T_END = self.T_MOVE + self.T_GRIP + 2.0
        trial_horizon = self.T_END + self.stabilization_time
        if not isfinite(trial_horizon):
            raise ValueError('approach, closing, and stabilization durations must give a finite trial end')
        if not isfinite(self.rod.phase_at(trial_horizon)):
            raise ValueError('rod_initial_phase and rod_spin_rate must give a finite phase over the trial')

        direction = finite_parameter(self, 'approach_direction', [0.0, 1.0, 0.0], overrides)
        norm = np.linalg.norm(direction)
        if not isfinite(norm) or norm == 0.0:
            raise ValueError('approach_direction must be a nonzero finite direction')
        self.approach_direction = direction / norm
        self.pregrasp = self.pgoal - distance * self.approach_direction
        dx, dy, dz = self.approach_direction
        if self.rod.spin_rate != 0.0 and abs(dy) < 1e-6:
            raise ValueError('approach_direction must have a world Y component for a spinning rod')
        phase = self.rod.phase_at(self.T_MOVE)
        # Select the equivalent turn nearest to zero at arrival.
        self.phase_offset = tau * round(phase / tau)
        if self.rod.spin_rate == 0.0 and np.hypot(dx*cos(phase) - dz*sin(phase), dy) < 1e-6:
            raise ValueError('approach_direction must not be parallel to the rod axis')
        self.final_approach_time = 0.2 * self.T_MOVE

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
            t = min(elapsed - follow_until, self.stabilization_time)
            angle = self.rod.phase_at(follow_until) - self.phase_offset
            angle += spin * t * (1.0 - t / (2.0 * self.stabilization_time))
            rate = spin * (1.0 - t / self.stabilization_time)

        # In the spin frame, project the approach direction onto the rod's XY plane.
        # For a stationary rod, use its final frame during the orientation blend.
        dx, dy, dz = self.approach_direction
        projection_angle = angle if spin != 0.0 else self.rod.initial_phase
        local_x = dx * cos(projection_angle) - dz * sin(projection_angle)
        projection_rate = rate if spin != 0.0 else 0.0
        local_x_rate = -(dx * sin(projection_angle) + dz * cos(projection_angle)) * projection_rate
        target_yaw = atan2(dy, local_x)
        target_yaw_rate = -dy * local_x_rate / (local_x**2 + dy**2)
        yaw = yaw_blend * target_yaw
        yaw_rate = yaw_blend_rate * target_yaw + yaw_blend * target_yaw_rate
        spin_rotation = Roty(angle)
        rotation = spin_rotation @ Rotz(yaw) @ Rotx(pi)
        angular = np.array([0.0, rate, 0.0]) + yaw_rate * spin_rotation[:, 2]
        if self.blend_from_current:
            blend, blend_rate = goto(min(elapsed, approach_time), approach_time, 0.0, 1.0)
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
            tgripped = min(self.t - close_started, self.T_GRIP)
            s, _ = goto(tgripped, self.T_GRIP, 0.0, 1.0)
            grip = self.grip_open + (self.grip_closed - self.grip_open) * s
        Rd, wd = self.rod_grasp_orientation(self.t)
        return pd, vd / TIME_SCALE, Rd, wd / TIME_SCALE, grip

    def command_arm(self, p, R, Jv, Jw, pd, Rd, vd, wd, speed_scale=1.0):
        """Evaluate the pseudoinverse and integrate within the URDF bounds."""
        twist = np.r_[vd + FEEDBACK_GAIN * ep(pd, p), wd + FEEDBACK_GAIN * eR(Rd, R)]
        raw = pseudoinverse_velocity(Jv, Jw, twist)
        if not np.all(np.isfinite(raw)):
            raise FloatingPointError('nonfinite joint velocity')
        q, qdot, rate_limited, position_limited = integrate_limited(
            self.qd, raw, SIMULATION_STEP, self.urdf_speed_limits, self.chain.position_limits,
            speed_scale,
        )
        self.qd = q
        return qdot, raw, rate_limited, position_limited

    def move_finger(self, target):
        maximum_step = self.finger_speed_limit * SIMULATION_STEP
        previous = self.last_grip
        self.last_grip = np.clip(target, previous - maximum_step, previous + maximum_step)
        return (self.last_grip - previous) / SIMULATION_STEP

    def record_sample(self, qdot, vd, wd, tool_p, tool_R, tool_twist, metrics, grip_velocity,
                      raw_qdot, rate_saturated=False, position_saturated=False):
        """Log actual kinematics at the published arm sample, after capture checks."""
        if grip_velocity < 0.0:
            gripper_state = 'opening'
        elif grip_velocity > 0.0:
            gripper_state = 'closing'
        elif self.last_grip == self.grip_open:
            gripper_state = 'open'
        elif self.last_grip >= self.grip_closed:
            gripper_state = 'closed'
        else:
            gripper_state = 'holding_partial'
        capture_status = self.hold_reason or ('captured' if self.capture_time is not None else 'pending')
        row = [
            self.t * TIME_SCALE, self.scenario_name, *self.qd, *qdot,
            *raw_qdot, rate_saturated, position_saturated,
            *self.pd, *tool_p, np.linalg.norm(self.pd - tool_p),
            orientation_error_angle(self.Rd, tool_R), *vd, *wd, *tool_twist,
            *metrics.singular_values, metrics.sigma_min, metrics.sigma_max,
            metrics.condition_number, metrics.manipulability, metrics.rank, CHARACTERISTIC_LENGTH,
            gripper_state, self.last_grip, grip_velocity, capture_status,
            None if self.capture_time is None else self.capture_time * TIME_SCALE,
            self.reference_configuration, self.conditioning_poor, self.conditioning_warning,
            *self.urdf_speed_limits,
            'continuous' if self.demo_trials else 'independent',
            self.trial_status(), self.rod_distance,
            np.linalg.norm(tool_p), self.csv_log.run_id, self.tick * SIMULATION_STEP,
            *self.dynamics.csv_values(),
        ]
        path = self.csv_log.write(self.scenario_name, row)
        if path is not None:
            self.get_logger().info(f'Writing trial CSV to {path}')

    def result_message(self, status):
        capture_time = 'none' if self.capture_time is None else f'{self.capture_time * TIME_SCALE:.1f} s'
        return (f'{self.scenario_summary} status={status} capture_time={capture_time} '
                f'min_sigma={self.min_sigma:.5f}')

    def hold_arm(self, status, reason):
        """Keep publishing the last valid command after a failed attempt."""
        self.hold_reason = status
        self.failure_time = self.t
        self.get_logger().warning(f'{self.result_message(status)} ({reason})')

    def show_status(self, header, text, metrics=None):
        """Refresh one text marker on the existing rod marker topic."""
        if self.tick % 10 != 0 and self.status_label == text:
            return
        self.status_label = text
        marker = self.status_marker
        color = (1.0, 1.0, 1.0)
        if metrics is not None:
            color = conditioning_color(metrics, self.conditioning_poor, self.conditioning_warning)
            text += (f'\nMin sigma {metrics.sigma_min:.3g}   Condition {metrics.condition_number:.3g}'
                     f'\nManipulability {metrics.manipulability:.3g}')
        if self.dynamics is not None and self.dynamics.pub is not None and self.dynamics.overlays['text']:
            text += self.dynamics.status_text()
        marker.header = header
        marker.text = text
        marker.color.r, marker.color.g, marker.color.b = color
        self.rod.marker_pub.publish(marker)

    def trial_status(self):
        if self.transition_tick is not None:
            return 'RECOVER: ' + self.hold_reason if self.hold_reason else 'RELEASE'
        if self.hold_reason is not None:
            return 'TIMEOUT' if self.hold_reason == 'timeout' else f'Unsuccessful: {self.hold_reason}'
        if self.reach_only:
            return 'Unreachable interception: reaching toward workspace boundary'
        if self.capture_time is not None:
            elapsed = self.t - self.capture_time
            if 0.02 <= elapsed < self.stabilization_time:
                return 'STABILIZE'
            return f'CAPTURED at {self.capture_time * TIME_SCALE:.1f} s'
        if self.close_started is not None:
            return 'CLOSE'
        return 'APPROACH' if self.t < self.T_MOVE - self.final_approach_time else 'TRACK'

    def finish_trial_if_ready(self):
        """Start release or recovery after a finite attempt, once per target."""
        if self.hold_reason is not None:
            if self.last_grip == self.grip_open and self.t < self.failure_time + RESULT_DISPLAY_TIME:
                return
        elif (not self.demo_trials or self.capture_time is None
              or self.t < self.capture_time + self.stabilization_time + RESULT_DISPLAY_TIME):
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
        self.retreat_start, self.retreat_rotation, _, _ = self.chain.fkin(self.qd)
        self.retreat_duration = RETREAT_DURATION if self.hold_reason else 0.0
        if self.hold_reason:
            away = self.retreat_start - self.rod.stop_position
            norm = np.linalg.norm(away)
            self.retreat_delta = RETREAT_DISTANCE * away / norm if norm > 1e-9 else np.zeros(3)

    def update_transition(self, header):
        """Release the marker and move slightly away from a failed grasp target."""
        elapsed = (self.tick - self.transition_tick) * REFERENCE_STEP
        s, _ = goto(min(elapsed, RELEASE_DURATION), RELEASE_DURATION, 0.0, 1.0)
        grip_velocity = self.move_finger((1.0 - s) * self.transition_grip)
        p, R, Jv, Jw = self.chain.fkin(self.qd)
        pd, Rd, vd, wd = p, R, np.zeros(3), np.zeros(3)
        qdot = raw = np.zeros_like(self.qd)
        rate_limited = position_limited = False
        if elapsed >= RELEASE_DURATION:
            if not self.rod_removed:
                self.rod.remove_marker(header)
                self.rod.tool_rod = None
                self.rod_removed = True
            if self.retreat_duration > 0.0:
                t = min(elapsed - RELEASE_DURATION, self.retreat_duration)
                s, sdot = goto(t, self.retreat_duration, 0.0, 1.0)
                pd = self.retreat_start + s * self.retreat_delta
                Rd, vd = self.retreat_rotation, sdot * self.retreat_delta / TIME_SCALE
                try:
                    qdot, raw, rate_limited, position_limited = self.command_arm(
                        p, R, Jv, Jw, pd, Rd, vd, wd
                    )
                except (np.linalg.LinAlgError, FloatingPointError) as error:
                    self.get_logger().warning(f'Retreat stopped at last valid pose ({error})')
                    self.retreat_duration = 0.0

        self.pd, self.Rd = pd, Rd
        self.publish_arm(header, qdot, vd, wd, grip_velocity)
        p, R, Jv, Jw = self.chain.fkin(self.qd)
        twist = np.r_[Jv @ qdot, Jw @ qdot]
        tool = T_from_Rp(R, p)
        if not self.rod_removed and self.tick % 2 == 0:
            self.rod.update(self.t, header, tool, twist)
        self.observe_dynamics(header, qdot, grip_velocity, tool, twist)
        metrics = jacobian_metrics(Jv, Jw)
        if self.csv_log is not None:
            self.rod_distance = None
            self.record_sample(qdot, vd, wd, p, R, twist, metrics, grip_velocity,
                               raw, rate_limited, position_limited)
        self.show_status(header, f'{self.scenario_name} | pseudoinverse\n{self.trial_status()}', metrics)

        pause = self.demo_pause if self.demo_trials else 0.0
        if elapsed < RELEASE_DURATION + self.retreat_duration + pause:
            return
        self.transition_tick = None
        if self.csv_log is not None:
            self.csv_log.close()
        if self.dynamics is not None:
            self.dynamics.start_trial()
        if not self.demo_trials:
            self.trial_complete = True
            self.demo_summary = f'{self.scenario_name} | unsuccessful\nRecovery complete'
            return
        self.demo_results.append((
            self.scenario_name, self.hold_reason or 'captured',
            None if self.capture_time is None else self.capture_time * TIME_SCALE,
        ))
        if len(self.demo_results) < len(self.demo_trials):
            name = self.demo_trials[len(self.demo_results)]
            self.trial_start_tick = self.tick + 1
            self.start_trial(name, SCENARIOS[name])
        else:
            self.trial_complete = True
            captured = sum(reason == 'captured' for _, reason, _ in self.demo_results)
            missed = len(self.demo_results) - captured
            self.demo_summary = f'Demo complete\n{captured} captured, {missed} unsuccessful'
            self.get_logger().info(f'{self.demo_summary}: {self.demo_results}')

    def publish_arm(self, header, qdot, vd, wd, grip_velocity):
        """Publish arm state and Cartesian references with one shared stamp."""
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames + ['Gripper_Finger'],
            position=self.qd.tolist() + [self.last_grip],
            velocity=qdot.tolist() + [grip_velocity]))
        self.pubpose.publish(PoseStamped(header=header, pose=Pose_from_Rp(self.Rd, self.pd)))
        self.pubtwist.publish(TwistStamped(header=header, twist=Twist_from_vw(vd, wd)))
        self.tfbroad.sendTransform(TransformStamped(
            header=header, child_frame_id='desired',
            transform=Transform_from_Rp(self.Rd, self.pd)))

    def observe_dynamics(self, header, qdot, grip_velocity, tool, twist):
        """Sample the exact state sent to ROS after the membership change, if any."""
        if self.dynamics is None:
            return
        refresh = self.dynamics.pub is not None and self.tick % 10 == 0
        attached = not self.rod_removed and self.rod.tool_rod is not None
        if (self.csv_log is None and not refresh and self.dynamics.scenario_center is not None
                and attached == self.dynamics.included):
            return
        self.dynamics.sample(np.r_[self.qd, self.last_grip], np.r_[qdot, grip_velocity],
                             self.rod, self.t, tool, twist, self.rod_removed)
        if refresh:
            self.dynamics.publish(header)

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
                p, R, Jv, Jw = self.chain.fkin(self.qd)
                self.observe_dynamics(header, rates, 0., T_from_Rp(R, p), np.zeros(6))
                self.show_status(header, self.demo_summary + '\nPseudoinverse', jacobian_metrics(Jv, Jw))
            return
        trial_tick = self.tick - self.trial_start_tick
        self.t = trial_tick * REFERENCE_STEP
        if self.transition_tick is not None:
            self.update_transition(header)
            return

        (p, R, Jv, Jw) = self.chain.fkin(self.qd)
        if self.hold_reason is None and self.capture_time is None and self.t > self.T_END:
            reason = ('reach ended with the rod outside the workspace' if self.reach_only
                      else 'grasp contact checks failed before the deadline')
            self.hold_arm('timeout', reason)

        raw_qdot = qdot = np.zeros_like(self.qd)
        rate_saturated = position_saturated = False
        if self.hold_reason is None:
            pd, vd, Rd, wd, grip = self.arm_reference()
            speed_scale = 1.0
            if self.capture_time is None and self.t >= self.T_END - TIMEOUT_BRAKE:
                speed_scale, _ = goto(max(self.T_END - self.t, 0.0), TIMEOUT_BRAKE, 0.0, 1.0)
            try:
                qdot, raw_qdot, rate_saturated, position_saturated = self.command_arm(
                    p, R, Jv, Jw, pd, Rd, vd, wd, speed_scale
                )
            except (np.linalg.LinAlgError, FloatingPointError) as error:
                self.hold_arm('numerical_error', str(error))

        if self.hold_reason is not None:
            pd, Rd, vd, wd, grip = p, R, np.zeros(3), np.zeros(3), self.last_grip

        self.pd, self.Rd = pd, Rd
        tool_p, tool_R, tool_Jv, tool_Jw = self.chain.fkin(self.qd)
        tool_twist = np.r_[tool_Jv @ qdot, tool_Jw @ qdot]
        metrics = jacobian_metrics(tool_Jv, tool_Jw)
        self.min_sigma = min(self.min_sigma, metrics.sigma_min)
        self.max_condition = max(self.max_condition, metrics.condition_number)
        self.max_extension = max(self.max_extension, np.linalg.norm(tool_p))
        self.max_tracking_error = max(self.max_tracking_error, np.linalg.norm(pd - tool_p))
        world_tool = T_from_Rp(tool_R, tool_p)
        if self.rod.tool_rod is None:
            world_rod, rod_linear, rod_angular = self.rod.free_state(self.t)
        else:
            world_rod = world_tool @ self.rod.tool_rod
        self.rod_distance = np.linalg.norm(world_rod[:3, 3] - tool_p)
        self.min_rod_distance = min(self.min_rod_distance, self.rod_distance)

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
                    grip = self.last_grip
                else:
                    closure_complete = self.t + 1e-9 >= self.close_started + self.T_GRIP

        grip_velocity = self.move_finger(grip)
        self.publish_arm(header, qdot, vd, wd, grip_velocity)
        if trial_tick % 2 == 0 or closure_complete:
            finger = self.last_grip if closure_complete and self.last_grip == self.grip_closed else None
            if self.rod.update(self.t, header, world_tool, tool_twist, finger):
                self.capture_time = self.t
                self.get_logger().info(
                    f'{self.result_message("captured")} grasp_sigma={metrics.sigma_min:.5f}'
                )
        if self.capture_time is not None and self.hold_reason is None:
            end = self.capture_time + self.stabilization_time
            if (trial_tick - 1) * REFERENCE_STEP < end <= self.t:
                self.get_logger().info(self.result_message('stabilized'))

        self.observe_dynamics(header, qdot, grip_velocity, world_tool, tool_twist)
        if self.csv_log is not None:
            self.record_sample(qdot, vd, wd, tool_p, tool_R, tool_twist, metrics, grip_velocity,
                               raw_qdot, rate_saturated, position_saturated)
        self.show_status(header, f'{self.scenario_name} | pseudoinverse\n{self.trial_status()}', metrics)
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
            trajectory.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
