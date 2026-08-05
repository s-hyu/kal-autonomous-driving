from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_share = get_package_share_directory('kal_trajectory_planner_ros_tool')

    default_params = os.path.join(pkg_share, 'config', 'trajectory_planner_params.yml')

    params_file = LaunchConfiguration('params_file')
    right_lane_centerline_topic = LaunchConfiguration('right_lane_centerline_topic')
    left_lane_centerline_topic = LaunchConfiguration('left_lane_centerline_topic')
    global_right_lane_centerline_topic = LaunchConfiguration('global_right_lane_centerline_topic')
    global_left_lane_centerline_topic = LaunchConfiguration('global_left_lane_centerline_topic')
    cone_corridor_topic = LaunchConfiguration('cone_corridor_topic')
    obstacles_topic = LaunchConfiguration('obstacles_topic')
    odom_topic = LaunchConfiguration('odom_topic')
    planned_trajectory_topic = LaunchConfiguration('planned_trajectory_topic')

    container = ComposableNodeContainer(
        name='kal_planner_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[
            ComposableNode(
                package='kal_trajectory_planner_ros_tool',
                plugin='kal_trajectory_planner_ros_tool::TrajectoryPlannerNode',
                name='planning',
                parameters=[
                    params_file,
                    # optional selective overrides can go here later as dict:
                    # {'desired_speed': LaunchConfiguration('desired_speed')}
                    {'map_frame': LaunchConfiguration('map_frame'),
                     'vehicle_frame': LaunchConfiguration('vehicle_frame'),
                     'lane_input_timeout_s': LaunchConfiguration('lane_input_timeout_s'),
                     'use_global_map_reference': LaunchConfiguration('use_global_map_reference')}
                ],
                remappings=[
                    ('input_path', right_lane_centerline_topic),
                    ('left_lane_centerline', left_lane_centerline_topic),
                    ('global_right_lane_centerline', global_right_lane_centerline_topic),
                    ('global_left_lane_centerline', global_left_lane_centerline_topic),
                    ('cone_corridor_centerline', cone_corridor_topic),
                    ('obstacles', obstacles_topic),
                    ('odom', odom_topic),
                    ('planned_trajectory', planned_trajectory_topic),
                    ('planning_state', LaunchConfiguration('planning_state_topic')),
                ],
            ),
        ],
        output='screen'
    )

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('right_lane_centerline_topic', default_value='/scene/right_lane_centerline'),
        DeclareLaunchArgument('left_lane_centerline_topic', default_value='/scene/left_lane_centerline'),
        DeclareLaunchArgument('global_right_lane_centerline_topic', default_value='/map_prior/right_lane_centerline'),
        DeclareLaunchArgument('global_left_lane_centerline_topic', default_value='/map_prior/left_lane_centerline'),
        DeclareLaunchArgument('cone_corridor_topic', default_value='/scene/cone_corridor_centerline'),
        DeclareLaunchArgument('obstacles_topic', default_value='/scene/obstacles'),
        DeclareLaunchArgument('odom_topic', default_value='/anicar/odom'),
        DeclareLaunchArgument('planned_trajectory_topic', default_value='/trajectory'),
        DeclareLaunchArgument('planning_state_topic', default_value='/planning/state'),
        DeclareLaunchArgument('lane_input_timeout_s', default_value='1.5'),
        DeclareLaunchArgument('use_global_map_reference', default_value='true'),
        DeclareLaunchArgument('map_frame', default_value='map'),
        DeclareLaunchArgument('vehicle_frame', default_value='vehicle_rear_axle'),
        container
    ])
