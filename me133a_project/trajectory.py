'''trajectory.py

   Node:        /trajectory
   Publish:     /joint_states           sensor_msgs/JointState
                /pose                   geometry_msgs.msg/PoseStamped
                /twist                  geometry_msgs.msg/TwistStamped

'''

import rclpy
import numpy as np
import tf2_ros

from math               import atan2, cos, isfinite, pi, sin, tau

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header
from visualization_msgs.msg import Marker

# Grab the Utilities
from utils.TransformHelpers     import *
from utils.TrajectoryUtils      import *

# Grab the general fkin from HW5 P6.
from me133a_project.KinematicChain     import KinematicChain
from me133a_project.grasp import FINGER_TRAVEL_LIMIT, OPEN_PAD_GAP
from me133a_project.rod_motion import RodSimulation, finite_parameter
from me133a_project.scenarios import DEFAULT_DEMO_PAUSE, SCENARIOS


JACOBIAN_LENGTH = 7.11  # Boom joint spacing in meters for the reported SVD.
BASELINE_TARGET = (12.0, 3.0, 2.0)
DEFAULT_APPROACH_TIME = 10.0
DEFAULT_CLOSING_TIME = 2.0
RESET_DURATION = 2.0
RESULT_DISPLAY_TIME = 1.0


#
#   Trajectory Generator Node Class
#
#   This inherits all the standard ROS node stuff, but adds an
#   update() method to be called regularly by an internal timer and a
#   shutdown method to stop the timer.
#
#   Arguments are the node name and a future object (to force a shutdown).
#
class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        # Define the list of joint names MATCHING THE JOINT NAMES IN THE URDF!
        self.jointnames=['Shoulder_Roll', 'Shoulder_Yaw', 'Shoulder_Pitch',
                   'Elbow_Pitch', 'Wrist_Pitch', 'Wrist_Yaw', 'Wrist_Roll']

        # Set up the kinematic chain object.
        self.chain = KinematicChain(self, 'world', 'tip', self.jointnames)

        # Define the matching initial joint/task positions.
        self.q0 = np.radians(np.array([0, 0, -30, 60, -30, 0, 0]))
        (self.p0, self.R0, initial_Jv, initial_Jw) = self.chain.fkin(self.q0)

        self.pgoal = np.array(BASELINE_TARGET)
        self.T_MOVE = DEFAULT_APPROACH_TIME
        self.T_GRIP = DEFAULT_CLOSING_TIME
        self.T_END = self.T_MOVE + self.T_GRIP + 2.0
        self.grip_open   = 0.0
        self.grip_closed = FINGER_TRAVEL_LIMIT
        self.rod = None
        self.capture_time = None
        self.hold_reason = None
        self.last_grip = self.grip_open
        self.qd = self.q0
        self.pd = self.p0
        self.Rd = self.R0
        self.trial_start_tick = 0
        self.reset_tick = None
        self.demo_trials = ()
        self.demo_results = []

        if self.declare_parameter('capture_rod', False).value:
            scenario = self.declare_parameter('scenario_name', 'baseline').value
            self.home_sigma = self.sigma_min(initial_Jv, initial_Jw)
            self.status_marker = Marker()
            self.status_marker.ns = 'scenario_status'
            self.status_marker.type = Marker.TEXT_VIEW_FACING
            self.status_marker.pose.position.x = 7.5
            self.status_marker.pose.position.z = 4.5
            self.status_marker.pose.orientation.w = 1.0
            self.status_marker.scale.z = 0.45
            self.status_marker.color.r = self.status_marker.color.g = self.status_marker.color.b = 1.0
            self.status_marker.color.a = 1.0
            self.status_marker.lifetime.sec = 1
            if scenario == 'demo':
                self.demo_trials = tuple(SCENARIOS)
                self.demo_pause = finite_parameter(self, 'demo_pause', DEFAULT_DEMO_PAUSE)
                if self.demo_pause <= 0.0:
                    raise ValueError('demo_pause must be positive')
                self.start_trial(self.demo_trials[0], SCENARIOS[self.demo_trials[0]])
            else:
                self.start_trial(scenario)

        self.lam = 20

        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint and task commands.  Also
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        # Wait for a connection to happen.  This isn't necessary, but
        # means we don't start until the rest of the system is ready.
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt    = 0.01                       # 100Hz.
        self.tick  = -1
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    def start_trial(self, name, overrides=None):
        """Reset trial-specific state, preserving the clock and publishers."""
        self.scenario_name = name
        self.t = 0.0
        self.qd, self.pd, self.Rd = self.q0.copy(), self.p0, self.R0
        self.capture_time = None
        self.hold_reason = None
        self.failure_time = None
        self.last_grip = self.grip_open
        self.min_sigma = self.home_sigma
        if self.rod is None:
            self.rod = RodSimulation(self, BASELINE_TARGET, overrides)
        else:
            self.rod.reset(self, BASELINE_TARGET, overrides)
        self.pgoal = self.rod.stop_position
        self.configure_approach(overrides)
        self.grip_closed = np.clip(
            (OPEN_PAD_GAP - self.rod.rod_diameter) / 2.0, 0.0, FINGER_TRAVEL_LIMIT
        )
        self.scenario_summary = f'scenario={name} target={self.pgoal.tolist()}'
        self.get_logger().info(f'{self.scenario_summary} status=started')
        if max(np.linalg.norm(self.pgoal), np.linalg.norm(self.pregrasp)) > self.chain.reach_bound:
            self.hold_arm('unreachable', f'target or pregrasp is beyond {self.chain.reach_bound:.2f} m')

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
        return rotation, angular

    def approach_reference(self, elapsed):
        """Use two cubic segments for a straight final approach into the pads."""
        start, end, duration = self.p0, self.pgoal, self.T_MOVE
        if self.rod is not None:
            approach_time = self.T_MOVE - self.final_approach_time
            if elapsed < approach_time:
                end, duration = self.pregrasp, approach_time
            else:
                start, duration = self.pregrasp, self.final_approach_time
                elapsed -= approach_time
        s, sdot = goto(elapsed, duration, 0.0, 1.0)
        return start + (end - start) * s, (end - start) * sdot

    def arm_reference(self):
        """Return the current Cartesian and finger references."""
        grip_velocity = 0.0
        if self.t < self.T_MOVE:
            pd, vd = self.approach_reference(self.t)
            grip = self.grip_open
            
        else:
            pd = self.pgoal
            vd = np.zeros(3)
            tgripped = min(self.t - self.T_MOVE, self.T_GRIP)
            (s1, s1dot) = goto(tgripped, self.T_GRIP, 0.0, 1.0)
            grip = self.grip_open + (self.grip_closed - self.grip_open)*s1
            if self.rod is not None:
                grip_velocity = (self.grip_closed - self.grip_open) * s1dot
        Rd, wd = (Reye(), np.zeros(3)) if self.rod is None else self.rod_grasp_orientation(self.t)
        return pd, vd, Rd, wd, grip, grip_velocity

    @staticmethod
    def sigma_min(Jv, Jw):
        """Measure conditioning without changing the controller Jacobian."""
        return np.linalg.svd(np.vstack((Jv / JACOBIAN_LENGTH, Jw)), compute_uv=False)[-1]

    def result_message(self, status):
        capture_time = 'none' if self.capture_time is None else f'{self.capture_time:.2f} s'
        return (f'{self.scenario_summary} status={status} capture_time={capture_time} '
                f'min_sigma={self.min_sigma:.5f}')

    def hold_arm(self, status, reason):
        """Keep publishing the last valid command after a failed attempt."""
        self.hold_reason = status
        self.failure_time = self.t
        self.get_logger().warning(f'{self.result_message(status)} ({reason})')

    def show_status(self, header, text):
        """Refresh one text marker on the existing rod marker topic."""
        marker = self.status_marker
        if self.tick % 10 == 0 or marker.text != text:
            marker.header = header
            marker.text = text
            self.rod.marker_pub.publish(marker)

    def trial_status(self):
        if self.hold_reason is not None:
            return f'Unsuccessful ({self.hold_reason.replace("_", " ")})'
        if self.capture_time is not None:
            since_capture = self.t - self.capture_time
            if min(0.4, self.stabilization_time / 2.0) <= since_capture < self.stabilization_time:
                return 'Stabilizing'
            return f'Captured at {self.capture_time:.2f} s'
        if self.t < self.T_MOVE - self.final_approach_time:
            return 'Approaching'
        if self.T_MOVE <= self.t < self.T_MOVE + self.T_GRIP:
            return 'Closing gripper'
        return 'Tracking'

    def finish_trial_if_ready(self, header):
        """Record the outcome and remove the rod before any reset motion."""
        if self.hold_reason is not None:
            if self.t < max(self.failure_time, self.rod.translation_duration) + RESULT_DISPLAY_TIME:
                return
        elif self.capture_time is None or self.t < (
            self.capture_time + self.stabilization_time + RESULT_DISPLAY_TIME
        ):
            return

        result = self.hold_reason or 'captured'
        self.demo_results.append((self.scenario_name, result, self.capture_time))
        self.rod.remove_marker(header)
        if len(self.demo_results) == len(self.demo_trials):
            captured = sum(status == 'captured' for _, status, _ in self.demo_results)
            missed = len(self.demo_results) - captured
            self.demo_summary = f'Demo complete\n{captured} captured, {missed} unsuccessful'
            details = []
            for name, status, time in self.demo_results:
                timestamp = 'none' if time is None else f'{time:.2f} s'
                details.append(f'{name}: {status}, capture_time={timestamp}')
            self.get_logger().info(f'Demo complete: {captured} captured, {missed} unsuccessful. '
                                   + '; '.join(details))
            self.show_status(header, self.demo_summary)
        else:
            self.reset_tick = self.tick
            self.reset_q = self.qd.copy()
            self.reset_grip = self.last_grip

    def update_reset(self, header):
        """Animate a simulated return to home, then start the next trial."""
        elapsed = (self.tick - self.reset_tick) * self.dt
        next_scenario = self.demo_trials[len(self.demo_results)]
        if elapsed >= RESET_DURATION + self.demo_pause:
            self.reset_tick = None
            self.trial_start_tick = self.tick
            self.start_trial(next_scenario, SCENARIOS[next_scenario])
            return False

        s, sdot = goto(min(elapsed, RESET_DURATION), RESET_DURATION, 0.0, 1.0)
        delta = self.q0 - self.reset_q
        grip_delta = self.grip_open - self.reset_grip
        self.qd = self.reset_q + s * delta
        self.last_grip = self.reset_grip + s * grip_delta
        qdot = sdot * delta
        self.pd, self.Rd, Jv, Jw = self.chain.fkin(self.qd)
        self.publish_arm(header, qdot, Jv @ qdot, Jw @ qdot, sdot * grip_delta)
        self.show_status(header, f'Next: {next_scenario}\nResetting independent trial (simulation)')
        return True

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

    def update(self):
        # Fixed simulation step with one ROS timestamp for all outputs.
        self.tick += 1
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id='world')
        if self.demo_trials and len(self.demo_results) == len(self.demo_trials):
            self.publish_arm(header, np.zeros_like(self.qd), np.zeros(3), np.zeros(3), 0.0)
            self.show_status(header, self.demo_summary)
            return
        if self.reset_tick is not None and self.update_reset(header):
            return
        trial_tick = self.tick - self.trial_start_tick
        self.t = trial_tick * self.dt

        if self.rod is None and self.t > self.T_END:
            self.future.set_result("Trajectory has ended")
            return

        (p, R, Jv, Jw) = self.chain.fkin(self.qd)
        if self.rod is not None and self.hold_reason is None:
            self.min_sigma = min(self.min_sigma, self.sigma_min(Jv, Jw))
            if self.capture_time is None and self.t > self.T_END:
                self.hold_arm('timeout', 'grasp contact checks failed before the deadline')

        if self.hold_reason is None:
            pd, vd, Rd, wd, grip, grip_velocity = self.arm_reference()
            p_ref, R_ref = (self.pd, self.Rd) if self.rod is None else (pd, Rd)
            xr = np.concatenate((vd + self.lam * ep(p_ref, p),
                                 wd + self.lam * eR(R_ref, R)))
            qcdot = np.linalg.pinv(np.vstack((Jv, Jw))) @ xr
            qc = self.qd + self.dt * qcdot
            if self.rod is not None:
                lower, upper = self.chain.position_limits.T
                if not np.all(np.isfinite(qc) & (lower <= qc) & (qc <= upper)):
                    self.hold_arm('joint_limit', 'next joint command is invalid or outside the URDF limits')

        if self.hold_reason is not None:
            qc, qcdot = self.qd, np.zeros_like(self.qd)
            pd, Rd = p, R
            vd, wd = np.zeros(3), np.zeros(3)
            grip, grip_velocity = self.last_grip, 0.0

        self.qd = qc
        self.pd = pd
        self.Rd = Rd
        self.last_grip = grip
        self.publish_arm(header, qcdot, vd, wd, grip_velocity)

        # Evaluate contact at the published joint state and use its timestamp
        # for the rod pose, twist and marker. Publish the rod at 50 Hz.
        if self.rod is not None and trial_tick % 2 == 0:
            tool_p, tool_R, tool_Jv, tool_Jw = self.chain.fkin(qc)
            tool_twist = np.vstack((tool_Jv, tool_Jw)) @ qcdot
            closing_finished = (
                self.hold_reason is None and self.T_MOVE + self.T_GRIP <= self.t <= self.T_END
            )
            if self.rod.update(
                self.t, header, T_from_Rp(tool_R, tool_p), tool_twist,
                finger_travel=grip if closing_finished else None
            ):
                self.capture_time = self.t
                grasp_sigma = self.sigma_min(tool_Jv, tool_Jw)
                self.min_sigma = min(self.min_sigma, grasp_sigma)
                self.get_logger().info(
                    f'{self.result_message("captured")} grasp_sigma={grasp_sigma:.5f}'
                )
        if self.capture_time is not None and self.hold_reason is None:
            end = self.capture_time + self.stabilization_time
            if (trial_tick - 1) * self.dt < end <= self.t:
                self.get_logger().info(self.result_message('stabilized'))
        if self.rod is not None:
            self.show_status(header, f'{self.scenario_name}\n{self.trial_status()}')
            if self.demo_trials:
                self.finish_trial_if_ready(header)


#
#  Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Initialize the trajectory generator node.
    trajectory = TrajectoryNode('trajectory', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the trajectory is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(trajectory, future)

    # Report the reason for shutting down.
    if future.done():
        trajectory.get_logger().info("Stopping: " + future.result())
    else:
        trajectory.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    trajectory.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
