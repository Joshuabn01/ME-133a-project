# ME-133a-project

The fixed-base Canadarm2 intercepts spinning rods using the seven arm joints
and one mirrored gripper command. The demo begins at the nominal target,
clears each rod after stabilization, and approaches the next rod from the
current arm pose. It makes one unsuccessful reach, retreats about 0.60 m
with a Cartesian reference, then attempts the baseline target.

## Build on Ubuntu 24.04 with ROS 2 Jazzy

Place this package and the course `utils` package under `~/robotws/src`.
If you synchronize a separate checkout into your workspace, preview the
deletions before syncing. The commands below assume the destination is
`~/robotws/src/ME-133a-project`. Change that one path if your copy uses a
different folder name.

```bash
read -erp 'Ubuntu path to the feature/axel-development checkout: ' SOURCE_REPO
sync_me133a() {
  local src dst src_root
  src=$(realpath -e -- "$SOURCE_REPO") || return 1
  src_root=$(realpath -e -- "$HOME/robotws/src") || return 1
  dst=$(realpath -e -- "$HOME/robotws/src/ME-133a-project") || return 1
  [[ $(dirname -- "$dst") == "$src_root" && "$src" != "$dst" ]] || return 1
  [[ $(git -C "$src" branch --show-current) == feature/axel-development ]] || return 1
  grep -Fq '<name>me133a_project</name>' "$src/package.xml" || return 1
  grep -Fq '<name>me133a_project</name>' "$dst/package.xml" || return 1
  rsync -av --delete --exclude='.git' --exclude='__pycache__/' \
    --exclude='build/' --exclude='install/' --exclude='log/' \
    --exclude='*.csv' --exclude='*_diagnostics.png' --exclude='*_joints.png' \
    --exclude='*_dynamics*.png' \
    "$@" -- "$src/" "$dst/"
}
sync_me133a --dry-run
```

After reviewing the preview, run in the same terminal.

```bash
sync_me133a
cd ~/robotws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to me133a_project
source install/setup.bash
```

## Run and record trials

```bash
ros2 launch me133a_project canadarm.launch.py scenario:=demo log_csv:=true log_dir:="$PWD/log/demo"
ros2 launch me133a_project canadarm.launch.py scenario:=baseline
ros2 launch me133a_project canadarm.launch.py scenario:=nominal
ros2 launch me133a_project canadarm.launch.py scenario:=far
ros2 launch me133a_project canadarm.launch.py scenario:=near
ros2 launch me133a_project canadarm.launch.py scenario:=lateral
ros2 launch me133a_project canadarm.launch.py scenario:=unreachable
```

Run one command at a time. Individual scenarios start at home. The demo order
is nominal, lateral, near, far, unreachable, baseline. To record an individual
trial, add `log_csv:=true log_dir:="$PWD/log/individual"`. Wait for the
terminal to report stabilization or for recovery to finish before stopping.
Use `demo_pause:=1.0` to set the pause between rods in playback seconds.
`canadarm_view.launch.py` provides manual joint controls for model inspection.

The original path, rod phase, and timings use a reference timeline. The
simulation stretches that timeline by 50 to fit the URDF's 0.0698132 rad/s arm
rate limit. RViz plays it back 50 times faster than simulated time. All ROS
stamps, published velocities, and CSV timestamps use simulated time, so a catch
around 12 seconds of playback appears near 600 seconds in the CSV. The
integrated rod spin is 0.02 rad/s about world Y and the arm and rod use the same
clock. The standalone `rod_motion` executable retains its original timing.

The gripper starts closing after the two pad faces can meet the central band
and the tool is within 10 mm, 5°, 0.0016 m/s, and 0.003 rad/s of the moving
grasp frame. Those correspond to coincident grasp point geometry, the
existing 5° pad alignment, and the previous speed tolerances converted to
simulated units. The tool point is the URDF `tip` at the pad midpoint. The rod
point is the center of its grasp band. The controller checks readiness
throughout closure. Attachment and release in RViz are kinematic.

The display uses `[Jv / 7.11 m; Jw]` for the six singular values and colors
the status red below 0.10, yellow below 0.18, and green at or above 0.18.
Numerical rank loss also displays red. The thresholds can be overridden with
`conditioning_poor_sigma` and `conditioning_warning_sigma`.

## Plot a recorded trial

```bash
sudo apt install python3-matplotlib
UNREACHABLE_CSV=$(ls -t "$PWD"/log/demo/unreachable_*.csv | head -n 1)
python3 ~/robotws/src/ME-133a-project/scripts/plot_trial.py "$UNREACHABLE_CSV" \
  --output-dir "$PWD/log/plots"
```

Run the plotter once per CSV. It saves a diagnostics figure and a joint figure
with recorded rate limits, conditioning thresholds, and the capture time if
one occurred. It plots failed attempts through recovery. CSVs and generated
figures are ignored by Git.

## Phase 4 grounded dynamics

The robot stays fixed at the URDF mount. After arm integration and the rod's
capture/release decision, the diagnostic tree propagates poses and twists from
the published joint state, including both prismatic fingers via the URDF
mimic multiplier. Link COM positions, velocities, inertia tensors, and
momentum vectors are expressed in `world`. For each link,
`r = p_link + R_link r_local`, `v = v_link + omega × (r - p_link)`,
`I_world = R_world_inertial I_local R_world_inertial^T`, and `P = m v`.
The aggregate COM and its velocity are mass-weighted. Angular momentum about
point `a` is the sum of `I_world omega + (r - a) × P` over the same members.
The report uses the arm COM for arm-only angular momentum and the combined
COM or fixed `Base_SSRMS` origin for system angular momentum.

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
| Rod | 1 | (0, 0, 0) | (0.1884, 0, 0, 0.1884, 0, 0.0018) | Attached to tip during capture | Configurable solid cylinder |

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

The rod uses local Z along its length, with `Ixx = Iyy = m(3r² + L²)/12`
and `Izz = mr²/2`. Its logged free momentum is separate from the spacecraft
aggregate. Capture adds the rod using the published attached pose and twist.
Release clears it from the aggregate. The event rows record membership changes
and the post-event state. A change in mass, COM, or momentum on those rows
includes a kinematic membership change. The mount can supply external
reactions throughout the run. These diagnostics describe momentum. Actuator
torques, contact impulses, and base reaction motion require a dynamics model.

### Visualization and configuration

```bash
ros2 launch me133a_project canadarm.launch.py scenario:=demo show_dynamics:=true
ros2 launch me133a_project canadarm.launch.py scenario:=demo show_dynamics:=false
```

The overlay updates at 10 Hz playback. CSV logging samples at the full control
rate. The trail and initial reference persist
between targets. RViz's **Grounded dynamics** display exposes marker
namespaces, and RobotModel alpha starts at 0.65 so internal COM markers show
through the robot. Set alpha to 1 for an opaque model. The existing scenario
text also displays mass, COM, and momentum when overlays are enabled.

Use `params_file:=/absolute/path/dynamics.yaml` with this YAML structure to
override any listed parameter. Omitted fields keep their defaults. Demo motion
still uses the named presets.

```yaml
trajectory:
  ros__parameters:
    spacecraft_mass: 500.0
    spacecraft_com: [0.0, 0.0, 0.0]
    gripper_palm_mass: 20.0
    gripper_finger_mass: 6.0
    dynamics_show_links: true
    dynamics_show_com: true
    dynamics_show_trail: true
    dynamics_show_linear: true
    dynamics_show_angular: true
    dynamics_show_text: true
    dynamics_link_size: 0.17
    dynamics_com_size: 0.33
    dynamics_line_width: 0.045
    dynamics_text_size: 0.36
    dynamics_linear_scale: 0.045
    dynamics_angular_scale: 0.009
    dynamics_trail_points: 1200
```

Optional `spacecraft_inertia` takes six values in the order listed in the mass
table. By default the inertia is recomputed from the configured spacecraft mass
and box dimensions. Marker sizes are in metres. The independent arrow scales
are metres per unit of displayed SI momentum. At zero momentum the arrow is
removed. Non-finite or physically invalid inertial values fail at startup.

### Capture a new run and plot its dynamics

```bash
cd ~/robotws
mkdir -p "$PWD/log"
RUN_DIR=$(mktemp -d "$PWD/log/phase4.XXXXXX")
ros2 launch me133a_project canadarm.launch.py scenario:=demo show_dynamics:=true \
  log_csv:=true log_dir:="$RUN_DIR"
# After "Demo complete", stop the launch with Ctrl+C.
python3 ~/robotws/src/ME-133a-project/scripts/plot_trial.py --dynamics \
  --output-dir "$RUN_DIR/plots" "$RUN_DIR"/*.csv
```

Use a single CSV for an independent scenario or all the CSVs from one demo.
The script produces COM, momentum, and link contribution figures and one CSV
summary with a row per scenario. Time-series panels use `global_time_s`.
`simulation_time_s` remains relative to the current trial. `run_id` identifies
files from the same launch. The link orbital terms use the combined COM,
including for the free-rod diagnostic column. The free rod is excluded from
the link contribution plot until capture. `log_csv:=true` records dynamics
even with overlays hidden. Set both switches to false to bypass analysis.
