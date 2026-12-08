# ME-133a-project

The Canadarm2 on a translating spacecraft visits the nominal, lateral, near, far, unreachable,
and baseline rod locations in that order. Each approach starts at
the arm's current pose. At the unreachable rod the arm extends, times out,
retreats about 0.60 m, and continues to the baseline catch.

## Build and launch on Ubuntu 24.04 with ROS 2 Jazzy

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
colcon test --packages-select me133a_project
colcon test-result --verbose
ros2 launch me133a_project canadarm.launch.py
```

The terminal reports each capture or failed attempt and the final count.
RViz continues displaying the final state until you press Ctrl+C.

## Interception and display

The six rods enter the scene one at a time. Their intercept positions are in
world metres.

| Scenario | X | Y | Z | Purpose |
| --- | ---: | ---: | ---: | --- |
| Nominal | 9.0 | 4.0 | 3.0 | First catch |
| Lateral | 8.0 | 8.0 | 2.0 | Reach sideways along world +Y |
| Near | 2.0 | 1.55 | 0.7 | Fold the arm for a close catch |
| Far | 14.0 | 3.0 | 2.0 | Extend forward |
| Unreachable | 19.0 | 3.0 | 2.0 | Attempt an extension and retreat after timing out |
| Baseline | 11.0 | 2.0 | 3.0 | Catch after the retreat |

The rod translates for 5 playback seconds and spins at 1 rad/s about world Y.
The red cap lies on rod-local −Z. With the existing initial phase, red points
up at odd multiples of π. The controller predicts the first such crossing
that leaves time for the approach and two-second gripper closure. Its final
approach brings the URDF tip (the midpoint between the pads) to the rod's
central grasp band. The desired tip +X points along the approach direction
and tip Y spans the gap between the fingers. The controller tracks this
rod-relative orientation through closure using Explicit Blending on the
COM-relative geometric Jacobian. With `gamma = 1.0`, the gain is `s` below
the threshold and `1 / s` at or above it.

Capture requires both pad contacts, a closed gripper, at most 10 mm grasp-point
separation, 5° orientation error, 0.0016 m/s relative linear speed, and
0.003 rad/s angular tracking error in simulated time. The free rod's red end
must also be within 5° of world +Z at attachment. The measured tip-to-rod
transform then carries the rod through stabilization and release. During the
two-second stabilization the angular rate decays cubically, leaving wrist
travel for the following folded approach. The reference timeline is stretched
by 50 to respect the URDF's 0.0698132 rad/s arm limit. All ROS stamps and velocities use simulated time.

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
their lengths by the triangle inequality. The unreachable rod is about
13.22 m from the COM, and the arm approaches it via the extension waypoint
`(15, 3, 1) m`.

On capture and release, the node preserves $b$ and forms the new anchor
$C_{\rm new}=b+c_{\rm new}(q)$ at the same joint pose. The base, tool and
surviving bodies stay in place. Adding a rod at $p_r$ changes the **physical
centroid of the selected bodies** by $m_r(p_r-C)/(M+m_r)$. The yellow marker
shows this membership change. The model assumes zero total linear momentum
in each interval. The free rod has finished translating before contact.
Attachment uses the measured pose, and release removes the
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

The optional `params_file` launch argument accepts a ROS parameter file for
`/trajectory`. It can override the spacecraft mass, COM, inertia, palm and
finger mass estimates, or the sizes and scale of the displayed markers.
`spacecraft_inertia` takes six values in the order given in the table.
`initial_base_position` sets the startup world position of the mount in metres.
`demo_pause` sets the playback pause between targets.
