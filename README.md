# KAL Autonomous Driving Stack

An end-to-end ROS 2 autonomous-driving stack developed for the Kognitive Automobile Lab at Karlsruhe Institute of Technology (KIT).

The system combines camera-based perception, a bird's-eye-view scene model, trajectory planning, and closed-loop vehicle control to drive an Anicar around the KAL track, avoid obstacles, and handle cone corridors.

## Demo

https://github.com/user-attachments/assets/5a99c14d-d32e-41ae-846c-24a423be6973

## What We Built

- Lane perception from an RGB-D camera with a map prior
- YOLO-based obstacle and traffic-cone detection
- A time-aligned BEV scene model for lanes, obstacles, cones, and vehicle state
- Finite-state planning for lane following, obstacle avoidance, and cone corridors
- Trajectory generation with Stanley lateral control and PID speed control
- ROS 2 launch files and custom messages connecting the complete pipeline

## System Architecture

![System architecture](assets/System_architecture.png)

The pipeline turns camera, depth, map, and vehicle-state inputs into a fused local scene. The planner selects the appropriate behavior and generates a trajectory, which the controller converts into Ackermann steering and speed commands.

## Repository Structure

```text
kal_ws/src/
├── kal_perception/                 Lane and object perception
├── my_perception_ros_tool/         ROS 2 perception node
├── bev_planning_bridge/            BEV scene fusion and behavior bridge
├── kal_trajectory_planner/         Trajectory generation
├── kal_trajectory_planner_ros_tool/ROS 2 planner integration
├── control_module/                 Stanley and PID vehicle control
├── perception_msgs/                Custom perception messages
├── map_recorder/                   Map and perception recording tools
└── kal/                            KAL meta package and visualization
```

## Build and Run

The project targets ROS 2 Jazzy and C++17. It also requires OpenCV and ONNX Runtime 1.26.0. The ONNX Runtime headers are included under `third_party/onnxruntime/include`; install the matching runtime library before building:

```bash
mkdir -p third_party/YOLOP
python3 -m venv third_party/YOLOP/.venv
source third_party/YOLOP/.venv/bin/activate
python -m pip install onnxruntime==1.26.0
```

```bash
cd kal_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch bev_planning_bridge run.launch.py
```

The vehicle-specific launch setup expects the Anicar ROS interfaces, camera topics, and transforms used in the KAL environment.

## Project Management

We developed the system in three stages: individual module prototypes, perception/planning/control integration, and full-system tuning with corner-case testing on the vehicle.

![Project management timeline](assets/Project_management.png)

## Team

Team **404NotDrive** — Kognitive Automobile Lab, Karlsruhe Institute of Technology.

![Team 404NotDrive](assets/Team.png)
