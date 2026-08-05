# control_module

Vehicle control module for Team 404NotDrive.

## Inputs

- `/planning/trajectory` (`nav_msgs/msg/Path` MVP compatibility): planned reference path.
- `/state/ego` (`nav_msgs/msg/Odometry` MVP compatibility): ego pose and velocity.

The course interface describes `notdrive_msgs/Trajectory` and `notdrive_msgs/EgoState`.
Those custom messages are not present in this workspace yet, so this package uses standard ROS2
messages while keeping the same semantics.

## Output

- `/anicar/mux/ackermann_cmd_mux/input/path_follow`
  (`ackermann_msgs/msg/AckermannDriveStamped`)

Published fields:

- `drive.steering_angle`
- `drive.speed`
- `drive.acceleration`
- `drive.jerk`

## Structure

- `controller.cpp`: combines lateral and longitudinal control.
- `stanley_controller.cpp`: default lateral controller using segment projection, heading error,
  lateral error, and curvature feedforward.
- `pure_pursuit_controller.cpp`: look-ahead point selection and steering command.
- `speed_controller.cpp`: PID speed tracking with acceleration and jerk limits.
- `controller_node.cpp`: ROS2 subscriptions, command publishing, freshness checks, debug output.

## Run

```bash
source install/setup.bash
ros2 launch control_module controller.launch.py
```
