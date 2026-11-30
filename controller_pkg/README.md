# Paved-road navigation

Run one instance of `my_controller`. The installed `road_follower` command
is an alias for the same node. Both commands use `navigation_node.py`; the
earlier controller and banner prototype are still in the source tree for
reference.

## Run in Gazebo

Build the workspace, then start the official environment from one terminal.

```bash
cd ~/2026_competition_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch my_robot_bringup my_robot.launch.py
```

In a second terminal, source ROS and the workspace again. Do not run teleop or
another controller while this node owns `/cmd_vel`. For a short practice run
with no scoring messages, use:

```bash
ros2 run controller_pkg my_controller --ros-args \
  -p mission.scoring_enabled:=false -p mission.duration:=20.0 -p mission.debug_hz:=5.0
```

Omit the debug setting for a headless run. The debug windows show the
candidate or selected pavement mask, projected centre samples, steering
target, linear and angular commands, confidence, and mission state.

With scoring enabled (the default), the node waits for the tracker subscriber
and three distinct, confident camera frames. It publishes
`team,password,0,NA` to start and `team,password,-1,NA` to stop. Supply the
team credentials and leave the duration at its 240-second default for a
competition run. Use a local parameter file with restricted permissions for
real credentials.

```yaml
competition_controller:
  ros__parameters:
    use_sim_time: true
    mission.team_id: YOUR_TEAM
    mission.password: YOUR_PASSWORD
```

```bash
ros2 run controller_pkg my_controller --ros-args --params-file /path/to/team.yaml
```

## Design and safety behavior

- **Perception** uses HSV saturation and value to segment gray asphalt in the
  lower image at 480 pixels wide. Opening removes speckle and closing fills
  small gaps. A vertical closing also joins pavement across thin transverse
  markings. Connected components need foreground support. Each sampled row
  contributes the centre of a contiguous run. A single clipped edge can
  contribute a reduced-weight centre using the nominal pavement width. A
  fully clipped row can support continuity once visible edges establish a
  fit. At close bends, farther edge samples can guide the robot if the same
  pavement component fills the foreground.
- **Geometry** projects row centres into the camera's local ground plane
  using the horizontal FOV and height. Near points estimate lateral bearing.
  A weighted quadratic fit estimates the preview tangent and curvature.
  Short visible segments use a linear fit for heading. Coverage, distance
  span, and fit residual contribute to confidence.
- **Control** prioritizes near-field lateral centering. A local tangent
  supplies most of the heading correction, with a smaller contribution from
  the farther road heading. The controller runs PD
  steering. The derivative is filtered and updates on new image stamps.
  Curvature slows the approach. Full curvature feedforward is applied once
  the local tangent confirms the turn.
  Curvature, steering demand and confidence scale forward speed within the
  configured limits. Normal commands are rate-limited in simulation time.
- **Mission** starts in `READY`. A brief confidence dip with visible road
  starts braking toward 0.065 m/s, using the last commanded steering for
  up to 0.18 s. A sustained dip or a frame with no detectable road sends
  zero in `ROAD_LOST`. For a sustained loss, `RECOVER` pivots first in the
  last reliable steering direction, then the other way, within a fixed time
  limit. The robot stops rotating while it confirms three consecutive
  frames with at least five valid road rows. In `REJOIN_ROAD`, the robot
  tracks at up to 0.065 m/s for 0.65 s. If the fit fails during the rejoin,
  recovery resumes within the original deadline.
  A recovery timeout latches `FINISHED`, which sends zero and ends the run.
  Stale camera data or a stalled clock causes a zero command and
  `CAMERA_HOLD` during an active round. Fresh, confident frames can release
  the hold. A backward clock jump ends the round. Timeout and graceful
  shutdown also command zero and send a scoring stop if a round started.
- **ROS** uses `use_sim_time` and `/clock` for mission timing. A steady-clock
  timer runs the watchdog even if simulation time freezes. The only sensor
  subscription is `/camera/image_raw`. The only simulation command and scoring
  outputs are `/cmd_vel` and `/score_tracker`. Jazzy rclpy also emits its
  standard ROS parameter metadata on `/parameter_events`.

`paved_road.py`, `motion_control.py`, and `mission.py` can be tested without
ROS. Add a terrain-specific detector alongside `RoadDetector` and select it
at the mission level. Future clue recognition and board alignment can supply
observations and a separate mission state. Approved LiDAR can supply an
obstacle observation and motion constraint. Keep these behind the same
mission decisions, watchdog, and final command publisher.

## Capture and test

Capture original-resolution PNGs using camera simulation timestamps. The
utility exits after saving the requested number of frames. It publishes no
simulation commands and can run while the controller is active.

```bash
ros2 run controller_pkg capture_frames --ros-args \
  -p output_dir:=/tmp/fizz-captures -p count:=30 -p interval:=0.5
```

Run the focused regression tests from the package directory.

```bash
cd ~/2026_competition_ws/src/ENPH353_Final_Competition/controller_pkg
python3 -m pytest -q test/test_navigation.py
```

In Gazebo, start with the default spawn and a short practice duration. Inspect
the mask and centre samples before raising speed. Pause and resume the
simulator and check the command output with `ros2 topic echo /cmd_vel`.
During a long pause, the steady-clock watchdog should publish zero. After
resuming, the robot should wait for confident fresh frames. Stop the
controller with Ctrl+C to exercise graceful shutdown.

In an earlier 25-second server-only test using the official world and
camera/velocity bridge, the controller negotiated the first paved bend and crosswalk
and stopped at the configured time limit. It cleared the first bend without
recovery at the tuned confidence thresholds and reacquired the road after
dropouts near the crosswalk. A local scoring subscriber observed the start
and stop messages. The full course and obstacle avoidance remain unvalidated.

## Parameters to tune on live frames

All startup defaults are in `navigation_config.py`. Use `-p group.name:=value`
or a ROS parameter file and restart the node between changes.
The default confidence thresholds are 0.50 to start, 0.30 to keep tracking,
and 0.39 to start rejoining after recovery. The nominal speed ceiling is
0.33 m/s. Confidence, curvature, and steering demand reduce the target
speed below that ceiling.
For repeated `ROAD_LOST` messages, compare the logged confidence and valid
row count with the mask. If the mask omits pavement or the points jump across
markings, tune the detector before changing steering gains.

| Group | Parameters to check |
| --- | --- |
| Perception | `saturation_max`, `value_min`, `value_max`, `roi_top`, `sample_bottom`, `morphology_size`, `marking_gap_size`, `road_width_m`, and `fit_residual_m` under shadows, road-edge clipping, and turns. Recalibrate `camera_height_m` and `horizontal_fov_deg` if the camera changes. |
| Motion | `centering_weight`, `heading_weight`, `preview_weight`, `kp`, `kd`, and `curvature_feedforward` for corner entry and centering. Tune `max_speed`, `min_speed`, `max_yaw_rate`, acceleration/deceleration, and the curvature and steering slowdowns together. |
| Mission | `tracking_confidence`, `acquire_confidence`, `reacquire_confidence`, and `acquire_frames` against missed and false detections. Adjust `loss_delay`, `recovery_first_sweep`, `recovery_duration`, `motion.recovery_yaw_rate`, and the camera/clock watchdog timeouts with the measured simulator real-time factor. |

The geometry assumes level pavement and a level camera. Dark shadows,
gray objects, road splits, occlusion, steep slopes, and sharp turns can
break the estimate. Recovery is an in-place search based on camera history
and can end the run even when pavement is visible outside its search arc.
There is no NPC avoidance, route planning, clue scoring, or off-road
navigation. The watchdog runs inside this process. A hard crash or forced
kill can prevent issuance of the final zero command. Close or pause Gazebo
if that happens.
