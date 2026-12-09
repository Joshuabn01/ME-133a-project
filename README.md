# ME133a Canadarm2 Demo

The Canadarm2 intercepts translating and rotating rods while its spacecraft
translates to keep the system center of mass fixed between mass changes.
The spacecraft attitude stays fixed. RViz shows the robot, rod, system center
of mass, and measurements of Jacobian conditioning and center-of-mass motion.

## Build and launch

Use Ubuntu 24.04 with ROS 2 Jazzy Desktop, colcon, NumPy, Qt 5, and the course
`utils` package in the same ROS workspace. Install the extra build and sync
tools in the VM if needed.

```bash
sudo apt install rsync python3-colcon-common-extensions python3-numpy qtbase5-dev \
  ros-jazzy-ament-cmake ros-jazzy-ament-cmake-python ros-jazzy-urdfdom-py
```

These commands use the VirtualBox share mounted at `/media/sf_VM` and the
workspace `~/robotws`. The destination must be this package's dedicated mirror.
Run the preview first to see which files `rsync --delete` will remove.

```bash
src=/media/sf_VM/ME-133a-project
ws="$HOME/robotws"
dst="$ws/src/ME-133a-project"
sync_package() {
  [[ -f "$src/package.xml" && "$(realpath -m "$dst")" == "$dst" &&
     "$(realpath "$src")" != "$dst" && ! -e "$dst/.git" && ! -L "$dst/.git" ]] || return 1
  mkdir -p -- "$dst" || return 1
  rsync -av --delete --exclude='.git' --exclude='.vscode/' \
    --filter='H __pycache__/' --filter='H /.pytest_cache/' \
    --filter='H /build/' --filter='H /install/' --filter='H /log/' "$@" -- "$src/" "$dst/"
}
sync_package --dry-run
```

After checking the preview, run the build and launch in the same terminal.

```bash
sync_package &&
  cd "$ws" &&
  source /opt/ros/jazzy/setup.bash &&
  colcon build --symlink-install --packages-up-to me133a_project &&
  source install/setup.bash &&
  ros2 launch me133a_project canadarm.launch.py
```

## Six-scenario demonstration

The arm visits **nominal → lateral → near → far → unreachable → baseline**
from its current pose at each transition. It closes on the reachable rods
with the red end up, stabilizes each rod, and releases it. At the unreachable
rod it extends, times out, and retreats about 0.60 m before the last catch.
The terminal reports each outcome and the final capture count.

## Controls

| RViz slider | Default | Range | Applies |
| --- | --- | --- | --- |
| Rod mass | 1 kg | 0.1–25 kg | Next rod |
| Rod angular velocity | 0.020 rad/s | 0–0.040 rad/s | Next update for a free rod |
| Rod translational velocity | 0.001 m/s | 0–0.008 m/s | Next update for a free rod |
| Spacecraft base mass | 500 kg | 100–2000 kg | Between rods or after the demo ends |

Speed changes preserve the current rod pose and its configured motion axes.
**Restore defaults** clears rod overrides and restores the startup spacecraft
mass. **Restart demo** applies pending edits and starts from home.

Use `params_file:=/absolute/path/settings.yaml` with the launch command to
set startup values under `/trajectory.ros__parameters`. Each `rods.<scenario>`
supports `mass`, `initial_position`, `initial_rpy`, `linear_velocity`,
`rotation_axis`, and `angular_speed`. Position, velocity, and rotation axis
use world coordinates. Angles are in radians except `red_up_tolerance_deg`.
`spacecraft_mass`, `demo_pause`, `collision_clearance`,
`collision_activation_distance`, `collision_repulsion_gain`, and the
conditioning thresholds can also be set in the YAML file. See `parameters.py`
and `scenarios.py` for the defaults.

## Source files

- `trajectory.py` runs the scenario sequence, interception controller, and gripper.
- `rod_motion.py` predicts and draws the rod. `grasp.py` checks alignment and pad contact.
- `KinematicChain.py` reads the URDF and arm limits. `robot_dynamics.py` computes
  link kinematics and the COM-relative Jacobian.
- `inverse_kinematics.py` applies Explicit Blending and rate limits.
  `collision.py` derives arm and gripper spheres from the URDF and keeps the
  spacecraft in its own box coordinates. Virtual repulsion feeds the IK null
  space using the closest contact per physical link pair. Each attempted step
  checks all relevant pairs at ten configurations, including both endpoints.
  Clearance between samples can vary.
- `singularity.py` and `dynamics_diagnostics.py` compute and display the RViz measurements.
- `rviz/control_panel.cpp` connects the RViz sliders and restart button to ROS.
