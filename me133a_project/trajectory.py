'''trajectory.py

   Node:        /trajectory
   Publish:     /joint_states           sensor_msgs/JointState
                /pose                   geometry_msgs.msg/PoseStamped
                /twist                  geometry_msgs.msg/TwistStamped

'''

import rclpy
import numpy as np
import tf2_ros

from math               import pi, tau

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header

# Grab the Utilities
from utils.TransformHelpers     import *
from utils.TrajectoryUtils      import *

# Grab the general fkin from HW5 P6.
from me133a_project.KinematicChain     import KinematicChain
from me133a_project.grasp import FINGER_TRAVEL_LIMIT, OPEN_PAD_GAP
from me133a_project.rod_motion import RodSimulation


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
        (self.p0, self.R0, _, _) = self.chain.fkin(self.q0)

        # Define the other points.
        self.pgoal = np.array([12.0, 3.0, 2.0])

        self.T_MOVE = 10.0
        self.T_GRIP = 2.0
        self.T_END  = self.T_MOVE + self.T_GRIP + 2.0
        self.grip_open   = 0.0
        self.grip_closed = FINGER_TRAVEL_LIMIT
        self.rod = None
        self.capture_time = None
        self.final_approach_time = 2.0
        self.stabilization_time = 2.0
        if self.declare_parameter('capture_rod', False).value:
            # Move the existing demo rod path to the arm's reachable goal.
            self.rod = RodSimulation(self, stop_position=self.pgoal)
            self.pgoal = self.rod.stop_position
            # Approach along world Y, normal to the rod's swept plane.
            self.pregrasp = self.pgoal - np.array([0.0, 0.8, 0.0])
            self.grip_closed = np.clip(
                (OPEN_PAD_GAP - self.rod.rod_diameter) / 2.0, 0.0, FINGER_TRAVEL_LIMIT
            )
        
        self.qd = self.q0
        self.pd = self.p0
        self.Rd = self.R0
        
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

    def rod_grasp_orientation(self, elapsed):
        """Blend into rod-axis tracking and decelerate after attachment."""
        spin = self.rod.SPIN_RATE
        approach_time = self.T_MOVE - self.final_approach_time
        yaw, yaw_rate = goto(min(elapsed, approach_time), approach_time, 0.0, pi / 2.0)
        if self.capture_time is None:
            t = min(elapsed, self.T_END)
            # Near the end of the approach, blend into the rod's current phase.
            blend, blend_rate = goto(
                min(max(t - approach_time, 0.0), self.final_approach_time),
                self.final_approach_time, 0.0, 1.0
            )
            phase = spin * t - 2.0 * tau
            angle = blend * phase
            rate = blend_rate * phase + blend * spin if elapsed < self.T_END else 0.0
        else:
            t = min(elapsed - self.capture_time, self.stabilization_time)
            angle = spin * (self.capture_time + t - t*t / (2.0 * self.stabilization_time))
            angle -= 2.0 * tau
            rate = spin * (1.0 - t / self.stabilization_time)

        # Once yaw reaches 90 degrees, tool X is along world Y. Spin then
        # tracks the rod axis while leaving the approach direction fixed.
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


    # Update - send a new joint command every time step.
    def update(self):
        # Fixed simulation step with one ROS timestamp for all outputs.
        self.tick += 1
        self.t = self.tick * self.dt
        now = self.get_clock().now()

        ##############################################################

        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.

        # The attached demo keeps publishing the held pose after stabilization.
        if self.rod is None and self.t > self.T_END:
            self.future.set_result("Trajectory has ended")
            return

        # Decide which phase we are in:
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

        (p, R, Jv, Jw) = self.chain.fkin(self.qd)
        if self.rod is None:
            Rd, wd = Reye(), np.zeros(3)
            vr = vd + self.lam * ep(self.pd, p)
            wr = wd + self.lam * eR(self.Rd, R)
        else:
            Rd, wd = self.rod_grasp_orientation(self.t)
            vr = vd + self.lam * ep(pd, p)
            wr = wd + self.lam * eR(Rd, R)
        
        xr = np.concatenate((vr, wr))
        J = np.vstack((Jv, Jw))
        
        qddot = np.linalg.pinv(J) @ xr
        qd = self.qd + self.dt * qddot
        
        qcdot = qddot
        qc = qd
        
        self.qd = qd
        self.pd = pd
        self.Rd = Rd

        ##############################################################
        # Finish by publishing the data (joint and task commands).
        #  qc and qcdot = Joint Commands  as  /joint_states  to view/plot
        #  pd and Rd    = Task pos/orient as  /pose & TF     to view/plot
        #  vd and wd    = Task velocities as  /twist         to      plot
        header=Header(stamp=now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames + ['Gripper_Finger'],
            position=qc.tolist() + [grip],
            velocity=qcdot.tolist() + [grip_velocity]))
        self.pubpose.publish(PoseStamped(
            header=header,
            pose=Pose_from_Rp(Rd,pd)))
        self.pubtwist.publish(TwistStamped(
            header=header,
            twist=Twist_from_vw(vd,wd)))
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired',
            transform=Transform_from_Rp(Rd,pd)))

        # Evaluate contact at the published joint state and use its timestamp
        # for the rod pose, twist and marker. Publish the rod at 50 Hz.
        if self.rod is not None and self.tick % 2 == 0:
            tool_p, tool_R, tool_Jv, tool_Jw = self.chain.fkin(qc)
            tool_twist = np.vstack((tool_Jv, tool_Jw)) @ qcdot
            closing_finished = self.T_MOVE + self.T_GRIP <= self.t <= self.T_END
            if self.rod.update(
                self.t, header, T_from_Rp(tool_R, tool_p), tool_twist,
                finger_travel=grip if closing_finished else None
            ):
                self.capture_time = self.t
                self.get_logger().info(f'Rod captured at t={self.t:.2f} s')
            elif self.t == self.T_END and self.capture_time is None:
                self.get_logger().warning('Rod not captured: grasp contact checks failed')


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
