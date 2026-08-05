from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource

from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    # --- user-overridable knobs at meta level
    path_file = LaunchConfiguration('path_file')
    path_topic = LaunchConfiguration('path_topic')

    map_frame = LaunchConfiguration('map_frame')
    vehicle_frame = LaunchConfiguration('vehicle_frame')

    input_path_topic = LaunchConfiguration('input_path_topic')
    trajectory_topic = LaunchConfiguration('trajectory_topic')

    # --- locate sub-launches
    path_gen_share = get_package_share_directory('path_generator_ros_tool')
    planner_share = get_package_share_directory('kal_trajectory_planner_ros_tool')
    controller_share = get_package_share_directory('kal_controller_ros_tool')

    path_pub_launch = os.path.join(path_gen_share, 'launch', 'path_publisher.launch.py')
    planner_launch = os.path.join(planner_share, 'launch', 'trajectory_planner.launch.py')
    controller_launch = os.path.join(controller_share, 'launch', 'controller.launch.py')  

    # If you want kal to provide a default path.yaml shipped in kal/res:
    kal_share = get_package_share_directory('kal')
    kal_default_path = os.path.join(kal_share, 'res', 'path_test1.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('path_file', default_value=kal_default_path),
        DeclareLaunchArgument('path_topic', default_value='/input_path'),

        DeclareLaunchArgument('input_path_topic', default_value='/input_path'),
        DeclareLaunchArgument('trajectory_topic', default_value='/trajectory'),

        DeclareLaunchArgument('map_frame', default_value='map'),
        DeclareLaunchArgument('vehicle_frame', default_value='vehicle_rear_axle'),

        # 1) path publisher
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(path_pub_launch),
            launch_arguments={
                'path_file': path_file,
                'path_topic': path_topic,
            }.items()
        ),

        # 2) trajectory planner 
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(planner_launch),
            launch_arguments={
                'input_path_topic': input_path_topic,
                'planned_trajectory_topic': trajectory_topic,
                # optional: 'params_file': '...'(keep default inside package)
            }.items()
        ),

        # 3) controller
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(controller_launch),
            launch_arguments={
                'map_frame': map_frame,
                'vehicle_frame': vehicle_frame,
                'trajectory_topic': trajectory_topic,
                # optional: 'params_file': '...'(keep default inside package)
            }.items()
        ),
    ])

