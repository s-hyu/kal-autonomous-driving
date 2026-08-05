from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare


def topic_if_enabled(name, enabled_topic, disabled_topic):
    value = LaunchConfiguration(name)
    return PythonExpression([
        "'",
        enabled_topic,
        "' if '",
        value,
        "'.lower() in ['1', 'true', 'yes', 'on'] else '",
        disabled_topic,
        "'",
    ])


def generate_launch_description():
    obstacle_topic_for_planning = topic_if_enabled(
        "enable_obstacle_avoidance", "/scene/obstacles", "/disabled/obstacles"
    )
    cone_topic_for_planning = topic_if_enabled(
        "enable_cone_corridor",
        "/scene/cone_corridor_centerline",
        "/disabled/cone_corridor_centerline",
    )

    planner_params = PathJoinSubstitution([
        FindPackageShare("kal_trajectory_planner_ros_tool"),
        "config",
        "trajectory_planner_params.yml",
    ])
    controller_params = PathJoinSubstitution([
        FindPackageShare("control_module"),
        "config",
        "controller.yaml",
    ])
    map_prior_csv = PathJoinSubstitution([
        FindPackageShare("bev_planning_bridge"),
        "config",
        "lane_map_boundaries.csv",
    ])

    perception_node = Node(
        package="my_perception_ros_tool",
        executable="perception_node",
        name="my_perception_node",
        output="screen",
        parameters=[
            {
                "color_topic": "/camera_front/color/image_raw/compressed",
                "depth_topic": "/camera_front/depth/image_rect_raw",
                "output_topic": "/perception/perception_msg",
                "viz_topic": "/perception/perception_img",
                "viz_mode": "img",
                "enable_lane_yolop_seed": False,
                "enable_obj_detection": True,
                "obj_detect_interval": 6,
                "map_frame": "map",
                "rear_frame": "vehicle_rear_axle",
            }
        ],
    )

    bev_fusion = Node(
        package="bev_planning_bridge",
        executable="bev_planning_bridge_node",
        name="bev_planning_bridge",
        output="screen",
        parameters=[
            {
                "perception_result_topic": "/perception/perception_msg",
                "depth_topic": "/camera_front/depth/image_rect_raw",
                "depth_aligned_to_color": False,
                "right_lane_topic": "/scene/right_lane_centerline",
                "left_lane_topic": "/scene/left_lane_centerline",
                "right_boundary_topic": "/scene/right_boundary",
                "left_boundary_topic": "/scene/left_boundary",
                "divider_topic": "/scene/divider",
                "cone_corridor_topic": "/scene/cone_corridor_centerline",
                "cone_corridor_visual_topic": "/scene/cone_corridor_preview",
                "cone_corridor_left_boundary_topic": "/scene/cone_corridor_left_boundary",
                "cone_corridor_right_boundary_topic": "/scene/cone_corridor_right_boundary",
                "cone_corridor_dbscan_inliers_topic": "/scene/cone_corridor_dbscan_inliers",
                "cone_corridor_mst_cluster_a_topic": "/scene/cone_corridor_mst_cluster_a",
                "cone_corridor_mst_cluster_b_topic": "/scene/cone_corridor_mst_cluster_b",
                "cones_map_topic": "/scene/cones",
                "obstacles_topic": "/scene/obstacles",
                "detection_debug_topic": "/scene/debug_detection_state",
                "map_frame": "map",
                "vehicle_frame": "vehicle_rear_axle",
                "borrow_lane_offset_m": 0.40,
                "min_valid_lane_frames": 2,
                "min_cone_pairs": 2,
                "lane_hold_seconds": 1.0,
                "obstacle_hold_seconds": 0.5,
                "obstacle_track_gate_m": 0.45,
                "obstacle_track_smoothing_alpha": 0.8,
                "obstacle_track_min_hits": 1,
                "obstacle_track_min_confirm_time_s": 0.0,
                "obstacle_track_max_publish_stale_s": 0.2,
                "filter_obstacles_by_right_lane": True,
                "obstacle_lane_inner_tolerance_m": 0.05,
                "obstacle_lane_outer_tolerance_m": 0.01,
                "obstacle_filter_lookahead_m": 3.0,
                "obstacle_filter_behind_m": 0.10,
                "obstacle_max_map_lateral_error_m": 0.12,
                "map_track_occupancy_resolution_m": 0.05,
                "use_depth_map_obstacle_gate": True,
                "obstacle_depth_min_m": 0.30,
                "obstacle_depth_max_m": 5.00,
                "cone_depth_max_m": 3.00,
                "obstacle_depth_min_pixels": 20,
                "obstacle_depth_bbox_overlap_min_ratio": 0.05,
                "obstacle_projection_pixel_gate": 90.0,
                "obstacle_depth_interval_margin_m": 0.25,
                "obstacle_depth_projection_radius_px": 10,
                "enable_depth_only_forward_obstacle": False,
                "depth_only_obstacle_min_pixels": 60,
                "depth_only_obstacle_foreground_margin_m": 0.15,
                "obstacle_cluster_min_pixels": 80,
                "obstacle_cluster_morph_kernel": 3,
                "obstacle_cluster_max_count": 4,
                "yolo_cluster_iou_or_pixel_gate": 25.0,
                "cone_hold_seconds": 0.3,
                "cone_corridor_hold_seconds": 0.3,
                "cone_corridor_min_length_m": 0.35,
                "cone_corridor_max_entrance_forward_m": 3.0,
                "cone_corridor_activation_distance_m": 2.5,
                "cone_boundary_min_points": 3,
                "map_only_publish_rate_hz": 30.0,
                "use_map_prior": True,
                "map_only_mode": True,
                "map_prior_csv_path": map_prior_csv,
                "map_boundary_gate_m": 0.08,
                "map_local_lookahead_m": 2.5,
                "map_local_behind_m": 0.2,
                "min_map_boundary_support_points": 5,
            }
        ],
    )

    planning = ComposableNodeContainer(
        name="kal_planner_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        output="screen",
        composable_node_descriptions=[
            ComposableNode(
                package="kal_trajectory_planner_ros_tool",
                plugin="kal_trajectory_planner_ros_tool::TrajectoryPlannerNode",
                name="planning",
                parameters=[
                    planner_params,
                    {
                        "map_frame": "map",
                        "vehicle_frame": "vehicle_rear_axle",
                        "use_global_map_reference": True,
                    },
                ],
                remappings=[
                    ("input_path", "/scene/right_lane_centerline"),
                    ("left_lane_centerline", "/scene/left_lane_centerline"),
                    ("global_right_lane_centerline", "/map_prior/right_lane_centerline"),
                    ("global_left_lane_centerline", "/map_prior/left_lane_centerline"),
                    ("cone_corridor_centerline", cone_topic_for_planning),
                    ("obstacles", obstacle_topic_for_planning),
                    ("odom", "/anicar/odom"),
                    ("planned_trajectory", "/trajectory"),
                    ("planning_state", "/planning/state"),
                ],
            ),
        ],
    )

    control = Node(
        package="control_module",
        executable="controller_node",
        name="control_module",
        output="screen",
        parameters=[
            controller_params,
            {
                "trajectory_topic": "/trajectory",
                "ego_state_topic": "/anicar/odom",
                "command_topic": "/anicar/mux/ackermann_cmd_mux/input/path_follow",
                "map_frame": "map",
                "vehicle_frame": "vehicle_rear_axle",
                "lateral_controller_type": LaunchConfiguration("lateral_controller_type"),
                "speed_max": LaunchConfiguration("speed_max"),
            },
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("enable_obstacle_avoidance", default_value="true"),
            DeclareLaunchArgument("enable_cone_corridor", default_value="true"),
            DeclareLaunchArgument("lateral_controller_type", default_value="stanley"),
            DeclareLaunchArgument("speed_max", default_value="1.0"),
            perception_node,
            bev_fusion,
            planning,
            control,
        ]
    )
