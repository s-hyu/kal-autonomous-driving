from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

import os


def generate_launch_description():
    package_share = get_package_share_directory("control_module")
    default_params = os.path.join(package_share, "config", "controller.yaml")
    rviz_config = os.path.join(package_share, "rviz", "control_module.rviz")

    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=default_params),
        DeclareLaunchArgument("fixture_file", default_value="control_map_localization_test_input.json"),
        DeclareLaunchArgument("case_duration", default_value="3.0"),
        DeclareLaunchArgument("publish_rate", default_value="10.0"),
        DeclareLaunchArgument("lateral_controller_type", default_value="stanley"),
        Node(
            package="control_module",
            executable="controller_node",
            name="control_module",
            output="screen",
            parameters=[
                LaunchConfiguration("params_file"),
                {"lateral_controller_type": LaunchConfiguration("lateral_controller_type")},
            ],
        ),
        Node(
            package="control_module",
            executable="fixture_trajectory_publisher.py",
            name="fixture_trajectory_publisher",
            output="screen",
            parameters=[{
                "fixture_file": LaunchConfiguration("fixture_file"),
                "case_duration": LaunchConfiguration("case_duration"),
                "publish_rate": LaunchConfiguration("publish_rate"),
            }],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", rviz_config],
        ),
    ])
