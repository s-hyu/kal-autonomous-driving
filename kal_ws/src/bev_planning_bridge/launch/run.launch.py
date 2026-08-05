from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("enable_obstacle_avoidance", default_value="true"),
            DeclareLaunchArgument("enable_cone_corridor", default_value="true"),
            DeclareLaunchArgument("lateral_controller_type", default_value="stanley"),
            DeclareLaunchArgument("speed_max", default_value="1.0"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [
                            FindPackageShare("bev_planning_bridge"),
                            "launch",
                            "vehicle_stack.launch.py",
                        ]
                    )
                ),
                launch_arguments={
                    "enable_obstacle_avoidance": LaunchConfiguration("enable_obstacle_avoidance"),
                    "enable_cone_corridor": LaunchConfiguration("enable_cone_corridor"),
                    "lateral_controller_type": LaunchConfiguration("lateral_controller_type"),
                    "speed_max": LaunchConfiguration("speed_max"),
                }.items(),
            )
        ]
    )
