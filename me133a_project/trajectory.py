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
from rcl_interfaces.msg import ParameterEvent, SetParametersResult
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from utils.TransformHelpers import (
    Pose_from_Rp, Rotn, Rotz, T_from_Rp, Transform_from_Rp,
    Twist_from_vw, axisangle_from_R, eR, ep,
)
from utils.TrajectoryUtils import goto

from me133a_project.KinematicChain import KinematicChain
from me133a_project.collision import CollisionModel
from me133a_project.dynamics_diagnostics import DynamicsDiagnostics
from me133a_project.grasp import (
    CONTACT_TOLERANCE, FINGER_TRAVEL_LIMIT, OPEN_PAD_GAP, grasp_ready, pad_gaps, red_end_up,
)
from me133a_project.inverse_kinematics import blended_inverse, constrained_rates, joint_velocity_bounds
from me133a_project.parameters import (
    ROD_ANGULAR_SPEED, ROD_LINEAR_SPEED, MassSettings, finite_parameter, in_range, rod_settings,
)
from me133a_project.robot_dynamics import IDENTITY, MOUNT, rod_properties
from me133a_project.rod_motion import RodSimulation
from me133a_project.scenarios import DEFAULT_DEMO_PAUSE, DEMO_SCENARIOS, UNREACHABLE_REACH_TARGET
from me133a_project.singularity import jacobian_metrics


APPROACH_TIME = 10.0
TRACKING_LEAD = 2.0  # Playback seconds budgeted for matching motion before the intercept.
PREGRASP_DISTANCE = .8  # m from the band along the gripper's approach axis
STABILIZATION_TIME = 2.0
RELEASE_DURATION = 1.0
RESULT_HOLD_TIME = 1.0
RETREAT_DISTANCE = 0.60  # m along the direction away from the missed rod
RETREAT_DURATION = 2.0  # original trajectory seconds
MAX_REACH_ADVANCE = 2.20  # m past the extension waypoint
INTERCEPT_HORIZON = 35.0  # playback seconds available to predict a catch
TIMEOUT_BRAKE = 0.25  # playback seconds to slow the arm before an unsuccessful hold
# Stretch physical time to respect the URDF joint speed limits.
# RViz plays the stretched simulation at the original 100 Hz wall-clock rate.
TIME_SCALE = 50
REFERENCE_STEP = 0.01
SIMULATION_STEP = TIME_SCALE * REFERENCE_STEP
FEEDBACK_GAIN = 20.0 / TIME_SCALE
BRAKING_HORIZON = 4.0 * SIMULATION_STEP
JOINT_CENTERING_RANGE = 1.3  # rad from either angle limit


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
        if (not np.all(np.isfinite(self.urdf_speed_limits) & (self.urdf_speed_limits > 0.0))
                or not self.finger_speed_limit > 0.0 or finger_limit.lower > 0.0
                or self.finger_travel_limit <= 0.0):
            raise ValueError('Invalid URDF limits for the arm or gripper')

        # Define the matching initial joint/task positions.
        self.home_q = np.radians(np.array([0, 0, -30, 60, -30, 0, 0]))
        lower, upper = self.chain.position_limits.T
        if (not np.all(np.isfinite(self.chain.position_limits))
                or not np.all((lower <= self.home_q) & (self.home_q <= upper))):
            raise ValueError('Home joint configuration requires finite and valid URDF position limits')

        self.grip_open = 0.0
        self.demo_pause = finite_parameter(self, 'demo_pause', DEFAULT_DEMO_PAUSE)
        if self.demo_pause <= 0.0:
            raise ValueError('demo_pause must be positive')

        self.rod = RodSimulation(self, TIME_SCALE)
        self.grip_closed = np.clip(
            (OPEN_PAD_GAP - self.rod.rod_diameter) / 2.0, 0.0, self.finger_travel_limit)
        # A rest-to-rest cubic peaks at 1.5 * stroke / duration. Round up to a whole step.
        stroke_time = 1.5 * (self.grip_closed - self.grip_open) / self.finger_speed_limit
        self.closing_time = REFERENCE_STEP * max(1, int(np.ceil(stroke_time / SIMULATION_STEP)))
        self.mass_settings = MassSettings(self, [name for name, _, _ in DEMO_SCENARIOS])
        self.rod_defaults = {
            name: rod_settings(self, name, position)
            for name, position, _ in DEMO_SCENARIOS
        }
        self.velocity_bounds = {
            'rod_linear_speed_override': ROD_LINEAR_SPEED,
            'rod_angular_speed_override': ROD_ANGULAR_SPEED,
        }
        for key, limits in self.velocity_bounds.items():
            requested = finite_parameter(self, key, -1., adjustable=True)
            if not in_range(requested, limits, override=True):
                raise ValueError(f'{key} must be -1 or within its speed range')
        self.red_tolerance = np.radians(finite_parameter(self, 'red_up_tolerance_deg', 5.))
        if not 0. < self.red_tolerance <= pi / 2:
            raise ValueError('red_up_tolerance_deg must be in (0, 90]')
        self.dynamics = DynamicsDiagnostics(
            self, self.chain.urdf_xml, TIME_SCALE, [*self.jointnames, 'Gripper_Finger'],
            self.mass_settings.estimates,
        )
        clearance = finite_parameter(self, 'collision_clearance', .012)
        if clearance < 0.:
            raise ValueError('collision_clearance must be nonnegative')
        self.collision = CollisionModel(self.chain.urdf_xml, self.dynamics.model,
                                        self.dynamics.joint_names, clearance)
        self.reach_bound = self.dynamics.model.open_reach_bound()
        self.initial_base = finite_parameter(self, 'initial_base_position', [0., 0., 0.])
        self.tick = -1
        self.reset_demo()
        home = self.collision.poses(self.kin.frames)
        gaps, _ = self.collision.separations(home, self.collision.pairs, clearance)
        if np.any(gaps < clearance):
            pair = np.argmin(gaps)
            a = self.collision.shapes[self.collision.first[pair]].link
            b = self.collision.shapes[self.collision.second[pair]].link
            raise ValueError(f'Home configuration lacks collision clearance between {a} and {b}')
        if self.collision.visual_links:
            self.get_logger().info('Using URDF visual primitives for links without collision tags')
        self.add_on_set_parameters_callback(self.validate_parameters)

        self.pubclock = self.create_publisher(ClockMessage, '/clock', 10)
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.control_pub = self.create_publisher(
            ParameterEvent, '~/control_state',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        self.create_service(Trigger, '~/restart', self.restart_demo)
        self.timer = self.create_timer(REFERENCE_STEP, self.update,
                                       clock=Clock(clock_type=ClockType.STEADY_TIME))

    def reset_demo(self):
        """Restart the scenario sequence from home while keeping ROS time monotonic."""
        self.qd = self.home_q.copy()
        self.last_grip = self.grip_open
        self.rod.tool_rod = None
        self.update_kinematics(base_position=self.initial_base)
        self.trial_start_tick = self.tick + 1
        self.transition_tick = None
        self.trial_complete = False
        self.trial_index = 0
        self.capture_count = 0
        self.start_trial()

    def restart_demo(self, request, response):
        self.reset_demo()
        response.success = True
        response.message = 'Demo restarted'
        return response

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

    def validate_parameters(self, parameters):
        """Validate slider values before storing the requested parameters."""
        for p in parameters:
            limits = self.mass_settings.bounds.get(p.name, self.velocity_bounds.get(p.name))
            if limits is not None and not in_range(p.value, limits, p.name.endswith('_override')):
                return SetParametersResult(successful=False, reason=f'{p.name} is out of range')
        return SetParametersResult(successful=True)

    def publish_control_state(self, stamp):
        """Report slider ranges and the requested and active values from one sample."""
        linear, angular = self.requested_speeds()
        mass = self.get_parameter('spacecraft_mass').value
        controls = {
            'rod_mass_override': (self.mass_settings.rod_mass(self.scenario_name), self.rod.rod_mass),
            'rod_angular_speed_override': (angular, self.rod.angular_speed),
            'rod_linear_speed_override': (linear, np.linalg.norm(self.rod.linear_velocity)),
            'spacecraft_mass': (mass, self.dynamics.model.properties[MOUNT].mass),
        }
        fields = {'scenario': self.scenario_name, 'demo_complete': self.trial_complete,
                  'base_default': self.mass_settings.base_default}
        for name, (requested, active) in controls.items():
            limits = self.mass_settings.bounds.get(name, self.velocity_bounds.get(name))
            fields.update({name: float(requested), name + '.active': float(active),
                           name + '.min': limits[0], name + '.max': limits[1]})
        self.control_pub.publish(ParameterEvent(
            stamp=stamp, node=self.get_fully_qualified_name(),
            new_parameters=[Parameter(name, value=value).to_parameter_msg()
                            for name, value in fields.items()]))

    def apply_base_mass(self):
        """Apply the requested mass at rest and preserve the current base position."""
        mass = self.get_parameter('spacecraft_mass').value
        model = self.dynamics.model
        if mass != model.properties[MOUNT].mass:
            base_position = self.base_position
            model.properties[MOUNT] = self.mass_settings.base_properties()
            self.reach_bound = model.open_reach_bound()
            self.update_kinematics(base_position=base_position)

    def start_trial(self):
        """Start the next approach from the current joint configuration."""
        name, _, self.approach_y = DEMO_SCENARIOS[self.trial_index]
        self.scenario_name = name
        self.apply_base_mass()
        self.rod.rod_mass = self.mass_settings.rod_mass(name)
        self.dynamics.rod_inertia = rod_properties(
            self.rod.rod_length, self.rod.rod_diameter, self.rod.rod_mass)
        self.t = 0.0
        self.trial_start_p = self.tool_position
        self.capture_time = None
        self.close_started = None
        self.hold_reason = None
        self.failure_time = None
        self.rod_removed = False
        self.safety_limited = False
        initial = self.arm_metrics()
        self.min_sigma = initial.sigma_min
        self.max_condition = initial.condition_number
        self.max_extension = np.linalg.norm(self.kin.tip_from_com)
        self.min_rod_distance = np.inf
        self.max_tracking_error = 0.0
        self.rod.reset(*self.rod_defaults[name])
        self.rod.set_speeds(0., *self.requested_speeds())
        self.plan_intercept(APPROACH_TIME)
        self.get_logger().info(f'{self.scenario_summary} status=started')
        if self.reach_only:
            self.get_logger().info(
                f'Rod beyond {self.reach_bound:.2f} m from COM; approaching via {self.pgoal.tolist()}'
            )

    def requested_speeds(self):
        """Resolve GUI speed overrides against this scenario's vector and spin."""
        defaults = self.rod_defaults[self.scenario_name]
        linear = self.get_parameter('rod_linear_speed_override').value
        angular = self.get_parameter('rod_angular_speed_override').value
        return (np.linalg.norm(defaults[2]) if linear == -1. else linear,
                defaults[4] if angular == -1. else angular)

    def plan_intercept(self, approach_duration, retry=False):
        """Choose an upright forecast inside the reach bound and set the approach timing."""
        speed = np.linalg.norm(self.rod.linear_velocity) * TIME_SCALE
        if speed > 0.:
            # Consider an earlier pass if the band would travel across the gripper opening.
            approach_duration = min(approach_duration, OPEN_PAD_GAP / speed)
        lead = max(TRACKING_LEAD, self.closing_time)
        earliest = self.t + approach_duration + lead
        latest = self.T_END - TIMEOUT_BRAKE if retry else self.t + INTERCEPT_HORIZON
        window = self.rod.intercept_window(self.world_com, self.reach_bound,
                                           self.t + REFERENCE_STEP + self.closing_time, latest)
        hit = None
        if window is not None:
            if earliest <= window[1]:
                hit = self.rod.next_red_up(max(earliest, window[0]), window[1], self.red_tolerance)
            if hit is None:
                # A rod may leave before the nominal approach finishes.
                hit = self.rod.next_red_up(*window, self.red_tolerance)
                if hit is not None:
                    lead = self.closing_time
        self.upright_available = hit is not None
        if retry:
            if hit is None:
                self.T_END = min(self.T_END, self.t + TIMEOUT_BRAKE)
                return
            # The central band admits a grasp from either side. Use the other
            # side on the next pass instead of winding the wrist another turn.
            self.approach_y *= -1
        self.reach_only = window is None
        self.plan_start = self.t
        self.approach_start_p = self.tool_position
        self.intercept_time = earliest if hit is None else hit
        self.T_MOVE = self.intercept_time - lead
        # A reachable attempt can use later upright windows until workspace exit or the
        # planning horizon. Keep the finite extension and retreat for a missed reach.
        self.T_END = (window[1] + TIMEOUT_BRAKE if self.upright_available
                      else self.intercept_time + TRACKING_LEAD)
        self.final_approach_time = .2 * (self.T_MOVE - self.plan_start)
        self.grasp_yaw = self.approach_y * pi / 2.
        self.pgoal = self.rod.position_at(self.intercept_time)
        self.scenario_summary = (f'scenario={self.scenario_name} '
                                 f'predicted_target={self.pgoal.tolist()}')
        if self.reach_only:
            direction = self.pgoal - self.world_com
            # Use the same extension length as the original missed-reach waypoint.
            length = min(np.linalg.norm(UNREACHABLE_REACH_TARGET - self.world_com),
                         .75 * self.reach_bound)
            self.pgoal = self.world_com + length * direction / np.linalg.norm(direction)
        self.rod_to_tool = Rotz(pi - self.grasp_yaw)
        self.reference_rod_rotation = self.rod.orientation_at(self.intercept_time)
        self.grasp_offset = PREGRASP_DISTANCE * self.approach_y * self.reference_rod_rotation[:, 1]
        self.approach_bend = self.elbow_approach_offset()
        start = self.reference_rod_rotation @ Rotz(pi)
        self.start_axis, self.start_angle = axisangle_from_R(start.T @ self.kin.rotation)
        if self.start_angle > pi:
            self.start_angle -= tau
        self.close_started = None
        self.pd, self.Rd = self.approach_start_p, self.kin.rotation
        self.previous_arm_rate = np.zeros_like(self.qd)

    def elbow_approach_offset(self):
        """Route an extending reach on the arm's existing elbow side if deeply folded."""
        split = self.T_MOVE - self.final_approach_time
        target = self.pgoal if self.reach_only else self.rod.position_at(split)
        start = self.approach_start_p - self.world_com
        end = target - self.grasp_offset - self.world_com
        chord = end - start
        length = np.linalg.norm(chord)
        if length < 1e-9 or np.linalg.norm(end) <= np.linalg.norm(start):
            return np.zeros(3)
        along = chord / length
        fraction = -(start @ along) / length
        if not 0. < fraction < 1.:
            return np.zeros(3)
        # Changes of grasp attitude in a tight fold can sweep a boom through the
        # mount. Bias the first segment toward the current elbow before turning.
        radius = min(.35 * self.reach_bound, .97 * np.linalg.norm(start))
        closest = start + fraction * chord
        elbow = self.kin.frames['B5'].position - self.kin.center
        elbow = elbow - along * (elbow @ along)
        if np.linalg.norm(closest) >= radius or np.linalg.norm(elbow) < 1e-9:
            return np.zeros(3)
        side = elbow / np.linalg.norm(elbow)
        # Solve ||closest + height * side|| = radius on the current elbow side.
        projection = closest @ side
        height = np.sqrt(projection**2 + radius**2 - closest @ closest) - projection
        return height * side / (4. * fraction * (1. - fraction))

    def rod_grasp_orientation(self, elapsed):
        """Blend into rod-axis tracking and decelerate after attachment."""
        spin = self.rod.angular_speed * TIME_SCALE
        split = self.T_MOVE - self.final_approach_time
        axis = self.rod.rotation_axis
        if elapsed < split:
            start = self.plan_start
            if np.any(self.approach_bend):
                start += .45 * (split - start)
            s, sd = goto(max(0., elapsed - start), split - start, 0., 1.)
            rotation = self.reference_rod_rotation @ Rotz(pi - s * self.grasp_yaw)
            angular = -sd * (self.grasp_yaw * rotation[:, 2]
                             + self.start_angle * (rotation @ self.start_axis))
            return rotation @ Rotn(self.start_axis, (1. - s) * self.start_angle), angular
        if elapsed < self.T_MOVE:
            s, sd = goto(elapsed - split, self.final_approach_time, 0., 1.)
            phase = spin * (elapsed - self.intercept_time)
            rotation = Rotn(axis, s * phase) @ self.reference_rod_rotation @ self.rod_to_tool
            return rotation, axis * (sd * phase + s * spin)
        if self.capture_time is None:
            return self.rod.orientation_at(elapsed) @ self.rod_to_tool, spin * axis

        remaining = max(1. - (elapsed - self.capture_time) / STABILIZATION_TIME, 0.)
        angle = spin * STABILIZATION_TIME * (1. - remaining**4) / 4.
        at_capture = self.rod.orientation_at(self.capture_time) @ self.rod_to_tool
        return Rotn(axis, angle) @ at_capture, spin * remaining**3 * axis

    def approach_reference(self, elapsed, rotation, angular):
        """Blend into the moving pregrasp, then close the gap relative to the rod."""
        target = self.pgoal if self.reach_only else self.rod.position_at(elapsed)
        velocity = np.zeros(3) if self.reach_only else self.rod.linear_velocity * TIME_SCALE
        split = self.T_MOVE - self.final_approach_time
        if elapsed < split:
            s, sdot = goto(elapsed - self.plan_start, split - self.plan_start, 0., 1.)
            delta = target - self.grasp_offset - self.approach_start_p
            position = self.approach_start_p + s * delta + 4. * s * (1. - s) * self.approach_bend
            rate = sdot * (delta + 4. * (1. - 2. * s) * self.approach_bend) + s * velocity
            return position, rate
        s, sdot = goto(elapsed - split, self.final_approach_time, 0., 1.)
        offset = PREGRASP_DISTANCE * rotation[:, 0]
        return (target - (1. - s) * offset,
                velocity + sdot * offset - (1. - s) * np.cross(angular, offset))

    def arm_reference(self):
        """Return the current Cartesian and finger references."""
        grip = self.grip_open
        Rd, wd = self.rod_grasp_orientation(self.t)
        if self.t < self.T_MOVE:
            pd, vd = self.approach_reference(self.t, Rd, wd)
        elif self.reach_only:
            direction = self.rod.position_at(self.T_END) - self.pgoal
            advance = direction * min(1.0, MAX_REACH_ADVANCE / np.linalg.norm(direction))
            duration = self.T_END - self.T_MOVE
            s, sdot = goto(min(self.t - self.T_MOVE, duration), duration, 0.0, 1.0)
            pd, vd = self.pgoal + s * advance, sdot * advance
        elif self.capture_time is None:
            pd, vd = self.rod.position_at(self.t), self.rod.linear_velocity * TIME_SCALE
        else:
            remaining = max(1. - (self.t - self.capture_time) / STABILIZATION_TIME, 0.)
            velocity = self.rod.linear_velocity * TIME_SCALE
            pd = self.capture_position + velocity * STABILIZATION_TIME * (1. - remaining**4) / 4.
            vd = velocity * remaining**3
        close_started = self.close_started
        if close_started is not None and self.t >= close_started:
            tgripped = min(self.t - close_started, self.closing_time)
            s, _ = goto(tgripped, self.closing_time, 0.0, 1.0)
            grip = self.grip_open + (self.grip_closed - self.grip_open) * s
        return pd, vd / TIME_SCALE, Rd, wd / TIME_SCALE, grip

    def command_arm(self, vd, wd, grip, speed_scale=1.0):
        """Apply Explicit Blending with a joint-limit and elbow preference in its nullspace."""
        # The measured pose is at the previous tick. Feedforward advances it to this
        # tick. Using the new target for feedback too adds a one-step tracking lead.
        error = ep(self.pd - self.world_com, self.kin.tip_from_com)
        twist = np.r_[vd + FEEDBACK_GAIN * error, wd + FEEDBACK_GAIN * eR(self.Rd, self.kin.rotation)]
        J = self.kin.jacobian
        inverse, nullspace = blended_inverse(J[:, :-1], return_nullspace=True)
        grip_rate = self.finger_rate(grip)
        # Correct the twist left over from the last achieved arm rate. Reapplying
        # the blended inverse to the entire twist from rest on every tick leaves
        # a steady tracking error along directions whose singular value is below gamma.
        previous = self.previous_arm_rate
        raw = previous + inverse @ (twist - J[:, :-1] @ previous - J[:, -1] * grip_rate)
        if not np.all(np.isfinite(raw)):
            raise FloatingPointError('nonfinite joint velocity')
        lower, upper = self.chain.position_limits.T
        near_lower = np.maximum(1. - (self.qd - lower) / JOINT_CENTERING_RANGE, 0.)
        near_upper = np.maximum(1. - (upper - self.qd) / JOINT_CENTERING_RANGE, 0.)
        posture = .5 * self.urdf_speed_limits * (near_lower**2 - near_upper**2)
        # Maintain some elbow bend unless the demo is deliberately extending.
        elbow = (self.qd[3] + pi) % tau - pi
        if not self.reach_only:
            posture[3] += .012 * np.tanh(elbow / .04) * max(1. - abs(elbow) / .3, 0.)**2
        raw += nullspace @ (posture - previous)
        scale = max(1., np.max(np.abs(raw) / self.urdf_speed_limits))
        lower, upper = joint_velocity_bounds(self.qd, self.urdf_speed_limits,
                                             self.chain.position_limits, BRAKING_HORIZON)
        rates = np.r_[speed_scale * raw / scale, grip_rate]
        return self.apply_motion(rates, lower * speed_scale, upper * speed_scale, nullspace)

    def finger_rate(self, target):
        """Propose the URDF-bounded finger rate without changing the state."""
        return float(np.clip((target - self.last_grip) / SIMULATION_STEP,
                             -self.finger_speed_limit, self.finger_speed_limit))

    def update_grasp(self, tool, twist, rod, linear, angular):
        """Start, retry, or finish closure using the measured pose and pad opening."""
        ready = grasp_ready(tool, twist, rod, linear, angular, rod[:3, :3] @ self.rod_to_tool,
                            1.0 / TIME_SCALE)
        gaps = pad_gaps(np.linalg.solve(tool, rod), self.rod.rod_length,
                        self.rod.rod_diameter, self.last_grip) if ready else None
        if gaps is None or np.min(gaps) < -CONTACT_TOLERANCE:
            self.close_started = None
        elif self.close_started is None and self.last_grip == self.grip_open:
            finish = self.t + self.closing_time
            if (finish <= self.T_END - TIMEOUT_BRAKE
                    and red_end_up(self.rod.free_state(finish)[0], self.red_tolerance)):
                self.close_started = self.t
        elif self.close_started is not None:
            if self.last_grip == self.grip_closed:
                if self.rod.try_capture(self.t, tool, self.last_grip, self.red_tolerance):
                    return True
                self.close_started = None
            elif (self.t >= self.close_started + self.closing_time
                  and not red_end_up(rod, self.red_tolerance)):
                self.close_started = None
        return False

    def apply_motion(self, preferred, arm_lower, arm_upper, nullspace):
        """Certify the joint and finger motion before committing either position."""
        if not np.any(preferred):
            return np.zeros_like(self.qd), 0.
        col = self.collision
        poses = col.poses(self.kin.frames)
        gaps, normals = col.separations(poses, col.pairs, col.influence)
        rows, minimum = col.rate_constraints(self.kin.frames, poses, gaps, normals, BRAKING_HORIZON)
        grip_rate = preferred[-1]
        lower, upper = np.r_[arm_lower, min(0., grip_rate)], np.r_[arm_upper, max(0., grip_rate)]
        rates = constrained_rates(preferred, lower, upper, nullspace, rows, minimum)
        if not np.all(np.isfinite(rates)):
            raise FloatingPointError('nonfinite constrained joint velocity')
        self.safety_limited |= bool(np.max(np.abs(rates - preferred)) > 1e-6)
        current = np.r_[self.qd, self.last_grip]
        for _ in range(8):
            change = SIMULATION_STEP * rates
            if col.safe_step(current, change, gaps):
                proposed = current + change
                self.qd, self.last_grip = proposed[:-1], proposed[-1]
                actual = (proposed - current) / SIMULATION_STEP
                return actual[:-1], actual[-1]
            self.safety_limited = True
            rates *= .5
        return np.zeros_like(self.qd), 0.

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
            away = self.retreat_start - self.rod.position_at(self.t)
            norm = np.linalg.norm(away)
            self.retreat_delta = RETREAT_DISTANCE * away / norm if norm > 1e-9 else np.zeros(3)

    def update_transition(self, header):
        """Release the marker and move slightly away from a failed grasp target."""
        elapsed = (self.tick - self.transition_tick) * REFERENCE_STEP
        trial_done = elapsed >= RELEASE_DURATION + self.retreat_duration + self.demo_pause
        s, _ = goto(min(elapsed, RELEASE_DURATION), RELEASE_DURATION, 0.0, 1.0)
        if elapsed >= RELEASE_DURATION and not self.rod_removed:
            self.rod.remove_marker(header)
            if self.rod.tool_rod is not None:
                self.rod.tool_rod = None
                self.update_kinematics(base_position=self.base_position)
            self.rod_removed = True
        grip = (1.0 - s) * self.transition_grip
        pd, Rd, vd, wd = self.tool_position, self.kin.rotation, np.zeros(3), np.zeros(3)
        qdot = np.zeros_like(self.qd)
        grip_velocity = 0.
        if elapsed >= RELEASE_DURATION and self.retreat_duration > 0.0 and not trial_done:
            t = min(elapsed - RELEASE_DURATION, self.retreat_duration)
            s, sdot = goto(t, self.retreat_duration, 0.0, 1.0)
            pd = self.retreat_start + s * self.retreat_delta
            Rd, vd = self.retreat_rotation, sdot * self.retreat_delta / TIME_SCALE
            try:
                qdot, grip_velocity = self.command_arm(vd, wd, grip)
            except (np.linalg.LinAlgError, FloatingPointError) as error:
                self.get_logger().warning(f'Retreat stopped at last valid pose ({error})')
                self.retreat_duration = 0.0
        else:
            qdot, grip_velocity = self.apply_motion(
                np.r_[qdot, self.finger_rate(grip)], qdot, qdot, np.zeros((len(qdot), len(qdot))))

        self.pd, self.Rd = pd, Rd
        self.previous_arm_rate = qdot
        self.update_kinematics()
        self.publish_arm(header, qdot, vd, wd, grip_velocity)
        if not self.rod_removed and self.tick % 2 == 0:
            self.rod.publish(self.t, header, *self.tool_state(qdot, grip_velocity))
        if self.tick % 10 == 0 or elapsed == RELEASE_DURATION:
            self.publish_dynamics(header, qdot, grip_velocity, self.arm_metrics())

        if not trial_done:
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
        if self.tick % 20 == 0:
            self.publish_control_state(stamp)
        if self.trial_complete:
            self.apply_base_mass()
            rates, zero = np.zeros_like(self.qd), np.zeros(3)
            self.publish_arm(header, rates, zero, zero, 0.0)
            if self.tick % 10 == 0:
                self.publish_dynamics(header, rates, 0., self.arm_metrics())
            return
        trial_tick = self.tick - self.trial_start_tick
        self.t = trial_tick * REFERENCE_STEP
        if not self.rod_removed and self.rod.tool_rod is None:
            changed = self.rod.set_speeds(self.t, *self.requested_speeds())
            if changed and self.hold_reason is None and self.transition_tick is None:
                self.plan_intercept(np.clip(self.T_MOVE - self.t, 2., APPROACH_TIME))
            elif (self.hold_reason is None and self.transition_tick is None
                  and self.upright_available and self.close_started is None
                  and self.intercept_time < self.t < self.T_END - TIMEOUT_BRAKE):
                # A stationary upright rod has no cone exit. Give that approach a
                # full stroke past the forecast to establish contact before retrying.
                if (self.t >= self.intercept_time + self.closing_time
                        or not red_end_up(self.rod.free_state(self.t)[0], self.red_tolerance)):
                    self.plan_intercept(max(self.final_approach_time, TRACKING_LEAD), retry=True)
        if self.transition_tick is not None:
            self.update_transition(header)
            return

        if self.hold_reason is None and self.capture_time is None and self.t > self.T_END:
            if self.reach_only:
                reason = 'reach ended with the rod outside the workspace'
            elif not self.upright_available:
                reason = 'no remaining red-up opportunity in the reachable time window'
            else:
                reason = 'no valid grasp before workspace exit or planning horizon'
            if self.safety_limited and not self.reach_only:
                reason += ' with joint or clearance constraints active'
            self.hold_arm('timeout', reason)

        qdot = np.zeros_like(self.qd)
        grip_velocity = 0.0
        if self.hold_reason is None:
            pd, vd, Rd, wd, grip = self.arm_reference()
            speed_scale = 1.0
            if self.capture_time is None and self.t >= self.T_END - TIMEOUT_BRAKE:
                speed_scale, _ = goto(max(self.T_END - self.t, 0.0), TIMEOUT_BRAKE, 0.0, 1.0)
            try:
                qdot, grip_velocity = self.command_arm(vd, wd, grip, speed_scale)
            except (np.linalg.LinAlgError, FloatingPointError) as error:
                self.hold_arm('numerical_error', str(error))

        if self.hold_reason is not None:
            pd, Rd, vd, wd = self.tool_position, self.kin.rotation, np.zeros(3), np.zeros(3)

        self.pd, self.Rd = pd, Rd
        self.previous_arm_rate = qdot
        self.update_kinematics()
        world_tool, tool_twist = self.tool_state(qdot, grip_velocity)
        captured = False
        if self.rod.tool_rod is None:
            world_rod, rod_linear, rod_angular = self.rod.free_state(self.t)
            if (self.hold_reason is None and self.upright_available
                    and self.T_MOVE <= self.t <= self.T_END - TIMEOUT_BRAKE):
                captured = self.update_grasp(world_tool, tool_twist, world_rod, rod_linear, rod_angular)
        else:
            world_rod = world_tool @ self.rod.tool_rod
        distance = np.linalg.norm(world_rod[:3, 3] - self.tool_position)
        self.min_rod_distance = min(self.min_rod_distance, distance)

        if captured:
            self.update_kinematics(base_position=self.base_position)
            world_tool, tool_twist = self.tool_state(qdot, grip_velocity)
            self.capture_time = self.t
            self.capture_position = self.rod.position_at(self.t)
            self.capture_count += 1
        metrics = self.arm_metrics()
        self.min_sigma = min(self.min_sigma, metrics.sigma_min)
        self.max_condition = max(self.max_condition, metrics.condition_number)
        self.max_extension = max(self.max_extension, np.linalg.norm(self.kin.tip_from_com))
        self.max_tracking_error = max(self.max_tracking_error, np.linalg.norm(pd - self.tool_position))
        self.publish_arm(header, qdot, vd, wd, grip_velocity)
        if trial_tick % 2 == 0 or captured:
            self.rod.publish(self.t, header, world_tool, tool_twist)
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
