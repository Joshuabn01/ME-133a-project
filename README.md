# ME-133a-project

The Canadarm2 on a translating spacecraft visits the nominal, lateral, near, far, unreachable,
and baseline rod locations in that order. Each approach starts at
the arm's current pose. At the unreachable rod the arm extends, times out,
retreats about 0.60 m, and continues to the baseline catch.

## Build and launch on Ubuntu 24.04 with ROS 2 Jazzy

The dockable RViz plugin builds alongside the Python simulation using
`ament_cmake`. Install the build dependencies in the VM once.

```bash
sudo apt update
sudo apt install qtbase5-dev ros-jazzy-ament-cmake-python ros-jazzy-ament-cmake-pytest \
  ros-jazzy-pluginlib ros-jazzy-rclcpp ros-jazzy-rcl-interfaces ros-jazzy-rviz-common
```

The commands assume the VirtualBox share `VM` is mounted at `/media/sf_VM`,
the workspace is `~/robotws`, and the course `utils` package is in that
workspace. Use a fresh Bash terminal. The destination below is a dedicated
mirror of this package. Preview the synchronization to see which destination
files it will replace or delete.

```bash
src=/media/sf_VM/ME-133a-project
ws="$HOME/robotws"
dst="$ws/src/ME-133a-project"
sync_package() {
  [[ -f "$src/package.xml" && "$(realpath -m "$dst")" == "$ws/src/ME-133a-project" &&
     "$(realpath "$src")" != "$(realpath -m "$dst")" ]] || return 1
  mkdir -p -- "$dst" || return 1
  rsync -av --delete --exclude='.git' --filter='H __pycache__/' \
    --filter='H /.pytest_cache/' --filter='H /build/' --filter='H /install/' \
    --filter='H /log/' "$@" -- "$src/" "$dst/"
}
sync_package --dry-run
```

After reviewing the preview, run the following in the same terminal.
The package-specific clean rebuild clears obsolete installed executables
and launch files from the standard isolated colcon install.

```bash
sync_package &&
  cd "$ws" &&
  source /opt/ros/jazzy/setup.bash &&
  rm -rf -- "$ws/build/me133a_project" "$ws/install/me133a_project" &&
  colcon build --symlink-install --packages-up-to me133a_project &&
  source install/setup.bash
python3 -m pytest -q "$dst/test/test_demo.py" "$dst/test/test_grasp.py" \
  "$dst/test/test_inverse_kinematics.py" "$dst/test/test_robot_dynamics.py" \
  "$dst/test/test_singularity.py"
ros2 launch me133a_project canadarm.launch.py
```

The terminal reports each capture or failed attempt and the final count.
RViz continues displaying the final state until you press Ctrl+C.

## Moving rods and interception

The six rods enter the scene one at a time and translate and rotate
simultaneously. Positions below are in world metres. The unreachable row
gives its starting point. The other rows give forecast targets at 785.4 s
of simulated time.

| Scenario | X | Y | Z | Purpose |
| --- | ---: | ---: | ---: | --- |
| Nominal | 9.0 | 4.0 | 3.0 | First catch |
| Lateral | 8.0 | 8.0 | 2.0 | Reach sideways along world +Y |
| Near | 2.0 | 1.55 | 0.7 | Fold the arm for a close catch |
| Far | 14.0 | 3.0 | 2.0 | Extend forward |
| Unreachable | 19.0 | 3.0 | 2.0 | Attempt an extension and retreat after timing out |
| Baseline | 9.0 | 4.0 | 3.5 | Catch after the retreat |

From a world pose $(p_0,R_0)$ at time $t_0$, the forecast is
$p(t)=p_0+(t-t_0)v$ and $R(t)=\operatorname{Rot}(a,\omega(t-t_0))R_0$,
with world velocity $v$, unit world axis $a$, and angular speed $\omega$.
A speed edit takes the pose at the edit as the next $(p_0,R_0,t_0)$ and
replans from the current arm configuration.

Within the planning horizon, the controller solves the quadratic
$\|p(t)-C\|^2\le r_{\max}^2$ to bound the times available for capture. The
world Z component of the red-end direction $u=-R\hat z$ has the form
$c+A\cos\theta+B\sin\theta$. Rodrigues' formula gives
$c=[a(a\cdot u_0)]_z$, $A=(u_0-a(a\cdot u_0))_z$, and $B=(a\times u_0)_z$.
The peak occurs at $\theta=\operatorname{atan2}(B,A)$ modulo a turn.
The predictor prefers an alignment peak within the reach window and
can use the edge of the upward cone if the peak is outside the window.
For faster rods, the approach planner considers an earlier pass when the band
would travel across the 0.43 m open gripper during the nominal approach. It
normally budgets 100 simulated seconds to match the rod's motion before the
chosen upright time. If the rod exits sooner, the planner also checks earlier
passes with enough time for the finger stroke. After a missed pass, the arm
can approach the band from the other
side on a later pass. Retries share the original workspace exit time and
35-playback-second planning horizon.

The final approach closes the gap from the moving pregrasp pose to the rod's
central band. A rotating approach offset $r$ contributes $\omega\times r$
to the desired tip velocity. At the band center the offset is zero. During
closure the arm follows the free rod's world linear and angular velocity.
Pose feedback uses the last reference and measured pose at the same instant.
The controller evaluates the twist produced by the previous achieved joint
rates at the current COM-relative Jacobian, then applies Explicit Blending
to the remaining twist error. The gain at `gamma = 1.0` is `s` below the
threshold and `1 / s` at or above it.

Writing $B$ for the blended inverse and $N$ for the arm task's nullspace
projector, the requested arm rate before limits is
$q'_p+B(v_d+Ke-J_a q'_p-J_f q'_f)+N(q'_{posture}-q'_p)$.
Here $q'_p$ is the last achieved arm rate, $q'_f$ is the commanded finger
rate, and $J_a,J_f$ are the arm and finger columns of the COM-relative
Jacobian. The nullspace term retains the existing elbow and joint-limit preferences.

The fingers begin closing when the band fits inside the opening, pose and
relative speed meet the grasp tolerances, and the rod is forecast to be red-up
at the end of the stroke. The 155 mm cubic stroke takes 5 simulated seconds
(ten steps) under the 0.05 m/s finger limit. A loss of alignment reopens the
fingers while the controller continues tracking. For zero-spin trials, set
the rod's initial pitch to π to start red-up. The default zero RPY points red down.

Capture requires both pad contacts, a closed gripper, at most 10 mm grasp-point
separation, 5° orientation error, 0.0016 m/s relative linear speed, and
0.003 rad/s relative angular speed in simulated time. The free rod's red end
must also lie inside the configured world-up cone at attachment. The measured tip-to-rod
transform then carries the rod through stabilization and release. During the
two playback seconds of stabilization (100 simulated seconds), the linear and
angular rates decay cubically, leaving wrist travel for the following folded
approach. The reference timeline is stretched
by 50 to respect the URDF's 0.0698132 rad/s arm limit. All ROS stamps and velocities use simulated time.

## Joint limits and collision clearance

The controller reads each arm joint's angle and speed limits from the URDF.
For an angle $q$ with stops $l,u$ and speed limit $v_{\max}$, the allowed rate
is between $\max(-v_{\max},(l-q)/T)$ and
$\min(v_{\max},(u-q)/T)$, with $T=4\Delta t$ (2 simulated seconds).
This reduces outward speed as the joint approaches a stop. It also keeps
the integrated step inside the angle range. A smooth joint-centering
preference acts in the task nullspace within 1.3 rad of a stop. A small
preference for elbow bend also acts in that nullspace during capture
approaches. The COM-relative task still uses Explicit Blending at
`gamma = 1.0`.

Collision checking uses URDF collision tags when available. The supplied
robot has no such tags, so its existing box and cylinder visuals supply
the geometry at their declared link-local poses. The checked pairs
include spacecraft-to-arm and arm-to-arm geometry, including the gripper
fingers. The exclusions cover rigidly joined parts, permanently mating
surfaces at coaxial joint bearings, and the fingers' own palm rail
contacts. Remaining shapes on adjacent links are checked as well.

For a unit axis $n$ pointing between shapes, subtracting their projected
half widths from the projected center separation gives a certified lower
bound on distance whenever the result is positive. The checker first
uses axis-aligned bounds, then tries face and edge axes using exact box and
finite-cylinder projections. This can conservatively reject a close pass.
Near a surface the controller limits closing speed using the gap's
linearized rate. It prefers changes in the true task nullspace so the arm
can continue tracking while adjusting its configuration.

Before applying a step, the checker bounds each pair's relative motion
using its reach from the moving joints. If a gap at the middle of a step
exceeds the requested clearance plus that pair's maximum travel from the
middle, the whole interval is safe. Uncertain intervals are bisected.
The controller reduces the step or holds if it cannot certify the path.
Pair distances are evaluated in the spacecraft frame because its world
translation is common to both shapes.

A reach from a tight fold can sweep the upper boom through the mount
while turning the gripper. When an extending approach would take a direct
path deep inside the workspace, its first segment bends toward the
current elbow side and starts the grasp turn later in that segment.
At the closest point $d$ on the straight segment, measured from the COM,
the bend height $h$ solves $\|d+h e\|=r$, where $e$ points toward the elbow
perpendicular to the segment and $r$ is the planned radius.
The final approach and moving rod forecast still determine the grasp.
A blocked attempt can time out and run the existing retreat and
transition from the last safe configuration.

`collision_clearance` is a startup ROS parameter in metres. It defaults
to **0.012 m** and must be nonnegative and compatible with the initial
pose. For example, set `collision_clearance: 0.015` under
`/trajectory.ros__parameters` in the optional `params_file`. The controller
also uses an internal 8 mm braking buffer. Rod contact is evaluated by
the grasp checks.

## RViz controls and settings

The **Simulation Controls** dock loads with the demo. Drag and release a
slider or use the arrow keys. A queued value shows **pending** alongside the
currently applied value. **Restore defaults** clears the rod overrides and
restores the spacecraft mass from launch.

Press **Restart demo** during a run or after it finishes to return the arm and
spacecraft to their starting pose and replay all six scenarios. All four sliders
remain available after completion. The panel submits pending edits before
restarting, so the first rod uses the selected masses and speeds.

| Slider | Default | Range | Applies |
| --- | ---: | ---: | --- |
| Rod mass | 1 kg per rod | 0.1–25 kg | At the next rod |
| Rod angular velocity | 0.0200 rad/s | 0–0.0400 rad/s | To a free rod at the next update |
| Rod translational velocity | 0.0010 m/s | 0–0.0080 m/s | To a free rod at the next update |
| Spacecraft base mass | 500 kg | 100–2000 kg | Between rods or after the demo parks |

Rod sliders set overrides that carry into subsequent trials. Angular edits
preserve the configured world rotation axis. Translation edits preserve the
configured velocity direction, with world −X used if the configured vector
is zero. An attached rod follows the gripper. Speed edits made during that
interval apply on the next free rod. The panel uses
`/trajectory/set_parameters_atomically` and displays the simulation's
reported values from `/trajectory/control_state`.

Use `params_file:=/absolute/path/settings.yaml` to select startup settings.
Defaults and bounds are in `me133a_project/parameters.py`, with target points
and approach sides in `me133a_project/scenarios.py`. Under
`/trajectory.ros__parameters`, each `rods.<name>` accepts the following
fields.

| Field | Default and units |
| --- | --- |
| `mass` | 1.0 kg |
| `initial_position` | The table point plus 0.7854 m along +X for reachable rods. The unreachable rod starts at the table point. |
| `initial_rpy` | `[0.0, 0.0, 0.0]` in radians, fixed-axis roll, pitch, yaw |
| `linear_velocity` | `[-0.001, 0.0, 0.0]` m/s in world axes. The unreachable rod uses +X. |
| `rotation_axis` | `[0.0, 1.0, 0.0]` in world axes, normalized on input |
| `angular_speed` | 0.0200 rad/s |

`red_up_tolerance_deg` defaults to 5.0° and accepts values in (0°, 90°].
For example, launch with this file to give the lateral rod a different
mass and direction.

```yaml
/trajectory:
  ros__parameters:
    spacecraft_mass: 650.0
    red_up_tolerance_deg: 5.0
    rods:
      lateral:
        mass: 3.0
        initial_position: [8.8, 8.0, 2.0]
        initial_rpy: [0.0, 0.0, 0.0]
        linear_velocity: [-0.001, -0.0002, 0.0]
        rotation_axis: [0.0, 1.0, 0.0]
        angular_speed: 0.020
```

## Diagnostics

The RViz text shows the minimum singular value, condition number, and
manipulability of the COM-relative arm Jacobian with its linear rows divided by 7.11 m, then system mass,
COM position, COM velocity, and angular momentum. Numerical rank loss gives
an infinite condition number. The text turns yellow below a minimum singular
value of 0.18 and red below 0.10 or on rank loss. A yellow sphere marks the
current COM. A red arrow starts there and shows angular momentum about the
instantaneous system COM. At rest the arrow disappears. The text and
markers refresh at 10 Hz playback and on attachment or release.

## Phase 1 kinematics

The spacecraft translates along three world axes and holds its attitude fixed.
Let $b$ be the world position of the spacecraft origin, and let $r_i(q)$ be the
position of body $i$'s COM measured from that origin. The base and world axes
are parallel. The coordinates $q$ include the seven arm joints and one finger
command, which drives both prismatic fingers. The free rod follows its own
world trajectory and joins the system only while attached.

With total mass $M=\sum_i m_i$, the base-frame COM is
$c(q)=\sum_i m_i r_i(q)/M$. The world COM is $C=b+c(q)$. For a fixed set of
bodies with zero initial linear momentum and zero net external force,
$M\dot C=0$. Consequently $b=C-c(q)$ and $\dot b=-J_c\dot q$, where
$J_c=\sum_i m_i J_i/M$ and $J_i=\partial r_i/\partial q$. Evaluating the
position constraint directly avoids integration drift.

For a joint axis $a$ through $o$, its column in a downstream point Jacobian
is $a\times(r_i-o)$ for a revolute joint and $a$ for a prismatic joint.
An upstream point has a zero column. The code obtains all columns in one
tree traversal by propagating unit joint rates. A point offset $d$ from a
link origin has velocity $v+\omega\times d$. This accounts for the URDF
inertial offsets and the rod's measured offset from the tip.

For a base-frame tip position $r_e$, the COM-relative position is $r_e-c$.
Its linear Jacobian is $J_{v,e}-J_c$. Fixed base attitude leaves the tip's
angular Jacobian $J_{\omega,e}$ unchanged. The controller compares a world
target $p_d$ expressed as $p_d-C$ with $r_e-c$. It subtracts the twist due
to the commanded finger rate before solving for the seven arm rates. The
equal, mirrored fingers cancel in the COM derivative for this URDF.
RViz uses the dynamic `world → Base_SSRMS` transform and world-stamped tool
references, rod poses and diagnostics.

The spacecraft mount starts at the world origin **(0, 0, 0) m**. In the home
configuration the unloaded system COM is approximately **(6.30, 0.62, −0.83) m**.
The unloaded open-gripper reach bound is 12.70 m from the COM. To get this
bound, write $r_e-c$ as a sum of link-local offsets rotated into base axes.
A joint displacement has
coefficient 1 in $r_e$ if it is on the tip path and coefficient equal to its
downstream mass fraction in $c$. Group the offsets in each link frame and sum
their lengths by the triangle inequality. The unreachable rod starts about
13.22 m from the default COM and moves farther away. The arm extends along
the forecast direction and retreats when its attempt times out.

On capture and release, the node preserves $b$ and forms the new anchor
$C_{\rm new}=b+c_{\rm new}(q)$ at the same joint pose. The base, tool and
surviving bodies stay in place. Adding a rod at $p_r$ changes the **physical
centroid of the selected bodies** by $m_r(p_r-C)/(M+m_r)$. The yellow marker
shows this membership change. The model assumes zero total linear momentum
in each interval, including after attaching a translating rod. Attachment
uses the measured pose, and release removes the
rod as in the original demo. Capture impulses, release recoil, base rotation
and rotational momentum exchange are outside this translational model.

Diagnostics recompute every body's world COM position $p_i=b+r_i$, velocity
$v_i=\dot b+J_i\dot q$, angular velocity and world-oriented COM inertia
$I_i^W=R_i I_i R_i^T$. The displayed COM velocity is $\sum_i m_i v_i/M$.
Angular momentum about the system COM is
$H_C=\sum_i [I_i^W\omega_i+(p_i-C)\times m_i v_i]$.
About the mount it is $H_b=H_C+(C-b)\times\sum_i m_i v_i$. Holding base
attitude can require a reaction torque, so $H_C$ can vary during motion.

The following VM commands run the numerical and control-loop checks in a
terminal that has sourced the built workspace.

```bash
cd ~/robotws/src/ME-133a-project
python3 -m pytest -q test/test_robot_dynamics.py test/test_demo.py test/test_inverse_kinematics.py
```

### Mass and inertia audit

COM coordinates are in each link frame in metres. Inertia is about the
component COM in kg·m², ordered `[xx, xy, xz, yy, yz, zz]` with the entries
mirrored across the diagonal. All inertial frame roll, pitch, and yaw values
are zero. An incoming and outgoing joint are listed for each link.

| Component | Mass (kg) | Local COM (m) | Inertia terms | Incoming → outgoing joints | Source |
|---|---:|---|---|---|---|
| Base_SSRMS | 500 | (0, 0, 0) | (208.333, 0, 0, 135.417, 0, 260.417) | root → dummyBaseJoint | Estimated spacecraft surrogate |
| B1 | 243.66 | (0.67945, 0, 0) | (9.336, 0, 0, 44.413, 0, 44.413) | dummyBaseJoint → Shoulder_Roll | URDF |
| B2 | 105.98 | (0, 0, 0.3513) | (12.19, 0, 0, 12.13, 0, 3.061) | Shoulder_Roll → Shoulder_Yaw | URDF |
| B3 | 105.98 | (0, −0.2846, 0) | (8.088, 0, 0, 3.061, 0, 8.446) | Shoulder_Yaw → Shoulder_Pitch | URDF |
| B4 | 314.88 | (3.555, 0, 0) | (15.41, 49.52, 0, 2094.71, 0, 2103.19) | Shoulder_Pitch → Elbow_Pitch | URDF |
| B5 | 279.20 | (3.555, 0, 0) | (9.522, −39.95, 0, 1966.28, 0, 1966.28) | Elbow_Pitch → Wrist_Pitch | URDF |
| B6 | 105.98 | (0, −0.2846, 0) | (8.305, 0, 0, 3.061, 0, 8.0386) | Wrist_Pitch → Wrist_Yaw | URDF |
| B7 | 105.98 | (0, 0, −0.3513) | (12.13, 0, 0, 12.13, 0, 3.061) | Wrist_Yaw → Wrist_Roll | URDF |
| B8 | 243.66 | (0.67945, 0, 0) | (9.336, 0, 0, 44.41, 0, 44.41) | Wrist_Roll → joint_ee_fixed | URDF |
| link_ee | 20 | (0.09, 0, 0) | (0.73667, 0, 0, 0.11267, 0, 0.65733) | joint_ee_fixed → finger joints and joint_tip_fixed | Estimated palm |
| finger_left | 6 | (0.21343, −0.00392, 0) | (0.02144, 0.00250, 0, 0.10031, 0, 0.08259) | Gripper_Finger → none | Estimated two boxes |
| finger_right | 6 | (0.21343, 0.00392, 0) | (0.02144, −0.00250, 0, 0.10031, 0, 0.08259) | Gripper_Finger_Mirror → none | Estimated two boxes |
| Rod | 1 | (0, 0, 0) | (0.1884, 0, 0, 0.1884, 0, 0.0018) | Attached to tip during capture | Uniform solid cylinder |

The eight URDF tensors pass positive-definiteness and principal-moment triangle
checks. Their frame conventions, granularity, and source data still warrant
review before predicting spacecraft motion. The fixed B1 counts in the arm.
`world` is the external inertial frame and `tip` is a massless URDF frame. The URDF base is a mounting
panel without inertials. Its 1.5 × 2 × 1 m box approximates a 500 kg bus and
mount as a single body. Insulation and fixture visuals add no separate masses.
The 20 kg palm uses rail-box inertia and includes the flange by assumption.
Each 6 kg finger splits its mass between the beam and pad boxes by volume and
uses the parallel-axis theorem. URDF inertials take precedence when present.
Default arm mass is **1537.32 kg**, combined mass **2037.32 kg**, and attached
mass **2038.32 kg**.

The rod's local Z axis runs along its length, with
`Ixx = Iyy = m(3r² + L²)/12` and `Izz = mr²/2`.
At unchanged geometry, inertia scales as $I(m)=(m/m_{\rm ref})I_{\rm ref}$.
For identical unloaded arm motion the spacecraft's COM offset about its
own mount is constant, so only the arm contributes to $c(q_0)-c(q)$.
Increasing base mass increases the denominator of that difference and
reduces the counter-translation. The attached rod contributes its scaled
inertia and its actual mass and COM to all the kinematics and diagnostics.
Queued base mass changes apply after release with the arm stopped. The
simulation uses the same re-anchoring as at capture to preserve the pose.

The optional `params_file` launch argument accepts a ROS parameter file for
`/trajectory`. It can override the spacecraft mass, COM, inertia, palm and
finger mass estimates, or the sizes and scale of the displayed markers.
`spacecraft_inertia` takes six values at the 500 kg reference mass in the
order given in the table.
`initial_base_position` sets the startup world position of the mount in metres.
`demo_pause` sets the playback pause between targets.
