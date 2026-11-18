'''trajectory.py

   Node:        /trajectory
   Publish:     /joint_states           sensor_msgs/JointState
                /pose                   geometry_msgs.msg/PoseStamped
                /twist                  geometry_msgs.msg/TwistStamped

'''

import rclpy
import numpy as np
import tf2_ros

from math               import pi, sin, cos, acos, atan2, sqrt, fmod, exp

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
        self.jointnames=['theta1','theta2','theta3','theta4','theta5','theta6']

        # Set up the kinematic chain object.
        self.chain = KinematicChain(self, 'world', 'tip', self.jointnames)

        # Define the matching initial joint/task positions.
        self.q0 = np.radians(np.array([0, 90, -90, 0, 0, 0]))
        #self.p0 = np.array([0.0, 0.55, 1.0])
        #self.R0 = Reye()
        (self.p0, self.R0, _, _) = self.chain.fkin(self.q0)

        # Define the other points.
        self.pleft  = np.array([0.3, 0.5, 0.15])
        self.pright = np.array([-0.3, 0.5, 0.15])
        self.plift = np.array([0.0, 0.0, 0.3])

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
        self.t     = -self.dt                   # Seconds since start
        self.now   = self.get_clock().now()     # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()


    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        ##############################################################

        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.

        # Stop everything after 11s - makes the graphing nicer.
        if self.t > 8.0:
            self.future.set_result("Trajectory has ended")
            return

        # Decide which phase we are in:
        if self.t < 3.0:
            if self.t < 1.0:
                (s0, s0dot) = goto(self.t, 1.0, 0.0, 1.0)

                pd = self.p0 + (self.pright + self.plift - self.p0) * s0
                vd =           (self.pright + self.plift - self.p0) * s0dot
            else:
                (s0, s0dot) = goto(self.t - 1, 2.0, 0.0, 1.0)

                pd = self.pright+self.plift + -self.plift * s0
                vd = -self.plift * s0dot

            Rd = Reye()
            wd = np.zeros(3)

        else:
            t1 = (self.t - 3.0) % 5.0

            if t1 < 0.8:  
                (s0, s0dot) = goto(t1, 0.8, 0, 1.0)
                pd = self.pright + self.plift * s0
                vd = self.plift * s0dot
                
                Rd = Reye()
                wd = np.zeros(3)
            
            elif t1 < 1.6: 
                (s0, s0dot) = goto(t1-0.8, 0.8, 0, 1.0)
                pd = self.pright+self.plift + (self.pleft - self.pright) * s0
                vd = (self.pleft - self.pright) * s0dot
                
                Rd = Rotx(-pi/2 * s0) @ Roty(-pi/2 * s0)
                wd = nx() * (-pi/2 * s0dot) + Rotx(-pi/2 * s0) @ ny() * (-pi/2 * s0dot)
                
            elif t1 < 2.4: 
                (s0, s0dot) = goto(t1-1.6, 0.8, 0, 1.0)
                pd = self.pleft+self.plift - self.plift * s0
                vd = -self.plift * s0dot
                
                Rd = Rotx(-pi/2) @ Roty(-pi/2)
                wd = np.zeros(3)
                
            elif t1 < 3.2: 
                (s0, s0dot) = goto(t1-2.4, 0.8, 0, 1.0)
                pd = self.pleft + self.plift * s0
                vd = self.plift * s0dot
                
                Rd = Rotx(-pi/2) @ Roty(-pi/2)
                wd = np.zeros(3)
                
            elif t1 < 4.0: 
                (s0, s0dot) = goto(t1-3.2, 0.8, 0, 1.0)
                pd = self.pleft+self.plift + (self.pright - self.pleft) * s0
                vd = (self.pright - self.pleft) * s0dot
                
                Rd = Rotx(-pi/2 * (1 - s0)) @ Roty(-pi/2 * (1 - s0))
                wd = nx() * (pi/2 * s0dot) + Rotx(-pi/2 * (1 - s0)) @ ny() * (pi/2 * s0dot)
                
            else: 
                (s0, s0dot) = goto(t1-4.0, 1.0, 0, 1.0)
                pd = self.pright+self.plift - self.plift * s0
                vd = -self.plift * s0dot

                Rd = Reye()
                wd = np.zeros(3)
                        
        
        (p, R, Jv, Jw) = self.chain.fkin(self.qd)
        
        vr = vd + self.lam * ep(self.pd, p)
        wr = wd + self.lam * eR(self.Rd, R)
        
        xr = np.concatenate((vr, wr))
        J = np.vstack((Jv, Jw))
        
        qddot = np.linalg.inv(J) @ xr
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
        header=Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=qc.tolist(),
            velocity=qcdot.tolist()))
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
