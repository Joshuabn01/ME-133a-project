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
