# ME-133a-project

The fixed-base Canadarm2 visits the nominal, lateral, near, far, unreachable,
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

The rod translates for 5 playback seconds and spins at 1 rad/s about world Y.
The red cap lies on rod-local −Z. With the existing initial phase, red points
up at odd multiples of π. The controller predicts the first such crossing
that leaves time for the approach and two-second gripper closure. Its final
approach brings the URDF tip (the midpoint between the pads) to the rod's
central grasp band. The desired tip +X points along the approach direction
and tip Y spans the gap between the fingers. The controller tracks this
rod-relative orientation through closure using Explicit Blending on the geometric Jacobian.
The threshold is the default `gamma` in `me133a_project/inverse_kinematics.py`.
Singular values below it receive gain `s / gamma²`. All others receive `1 / s`.

Capture requires both pad contacts, a closed gripper, at most 10 mm grasp-point
separation, 5° orientation error, 0.0016 m/s relative linear speed, and
0.003 rad/s angular tracking error in simulated time. The free rod's red end
must also be within 5° of world +Z at attachment. The measured tip-to-rod
transform then carries the rod through stabilization and release. During the
two-second stabilization the angular rate decays cubically, leaving wrist
travel for the following folded approach. The reference timeline is stretched
by 50 to respect the URDF's 0.0698132 rad/s arm limit. All ROS stamps and velocities use simulated time.

The RViz text shows the minimum singular value, condition number, and
manipulability of the scaled Jacobian `[Jv / 7.11 m; Jw]`, then system mass,
COM position, COM velocity, and angular momentum. Numerical rank loss gives
an infinite condition number. The text turns yellow below a minimum singular
value of 0.18 and red below 0.10 or on rank loss. A yellow sphere marks the
current COM. A red arrow starts there and shows angular momentum about the
instantaneous system COM. At rest the arrow disappears. The text and
markers refresh at 10 Hz playback and on attachment or release.

## Grounded dynamics

The dynamics tree uses the published joint positions and velocities, including
both mirrored prismatic fingers. Link COM positions, velocities, and inertia
tensors are expressed in world axes. The system includes the spacecraft mount,
arm, and gripper, plus the rod while attached. COM velocity is total linear
momentum divided by system mass. Displayed angular momentum sums each link's
spin and orbital contributions, `I_world omega + (r_link - r_COM) × (m v_link)`.
The existing dynamics model also evaluates momentum about the mount.

### Mass and inertia audit

COM coordinates are in each link frame in metres. Inertia is about the
component COM in kg·m², ordered `[xx, xy, xz, yy, yz, zz]` with the entries
mirrored across the diagonal. All inertial frame roll, pitch, and yaw values
are zero. An incoming and outgoing joint are listed for each link.

| Component | Mass (kg) | Local COM (m) | Inertia terms | Incoming → outgoing joints | Source |
|---|---:|---|---|---|---|
| Base_SSRMS | 500 | (0, 0, 0) | (208.333, 0, 0, 135.417, 0, 260.417) | placement → dummyBaseJoint | Estimated spacecraft surrogate |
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
`world` and `tip` are massless reference frames. The URDF base is a mounting
panel without inertials. Its 1.5 × 2 × 1 m box approximates a 500 kg bus and
mount as a single body. Insulation and fixture visuals add no separate masses.
The 20 kg palm uses rail-box inertia and includes the flange by assumption.
Each 6 kg finger splits its mass between the beam and pad boxes by volume and
uses the parallel-axis theorem. URDF inertials take precedence when present.
Default arm mass is **1537.32 kg**, combined mass **2037.32 kg**, and attached
mass **2038.32 kg**.

The rod's local Z axis runs along its length, with
`Ixx = Iyy = m(3r² + L²)/12` and `Izz = mr²/2`. Attachment and release
change system membership kinematically. The fixed mount can supply external
reactions throughout the demonstration.

The optional `params_file` launch argument accepts a ROS parameter file for
`/trajectory`. It can override the spacecraft mass, COM, inertia, palm and
finger mass estimates, or the sizes and scale of the displayed markers.
`spacecraft_inertia` takes six values in the order given in the table.
`demo_pause` sets the playback pause between targets.
