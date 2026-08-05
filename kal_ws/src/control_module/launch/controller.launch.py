from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

import os


def generate_launch_description():
    package_share = get_package_share_directory("control_module")
    default_params = os.path.join(package_share, "config", "controller.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=default_params),
        DeclareLaunchArgument("trajectory_topic", default_value="/trajectory"),
        DeclareLaunchArgument("ego_state_topic", default_value="/state/ego"),
        DeclareLaunchArgument("map_frame", default_value="map"),
        DeclareLaunchArgument("vehicle_frame", default_value="vehicle_rear_axle"),
        DeclareLaunchArgument("lateral_controller_type", default_value="stanley"),
        DeclareLaunchArgument(
            "command_topic",
            default_value="/anicar/mux/ackermann_cmd_mux/input/path_follow",
        ),
        Node(
            package="control_module",
            executable="controller_node",
            name="control_module",
            output="screen",
            parameters=[
                LaunchConfiguration("params_file"),
                {
                    "trajectory_topic": LaunchConfiguration("trajectory_topic"),
                    "ego_state_topic": LaunchConfiguration("ego_state_topic"),
                    "command_topic": LaunchConfiguration("command_topic"),
                    "map_frame": LaunchConfiguration("map_frame"),
                    "vehicle_frame": LaunchConfiguration("vehicle_frame"),
                    "lateral_controller_type": LaunchConfiguration("lateral_controller_type"),
                },
            ],
        ),
    ])
