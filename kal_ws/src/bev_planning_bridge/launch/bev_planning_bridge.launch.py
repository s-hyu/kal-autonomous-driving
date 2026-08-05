from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "perception_result_topic", default_value="/perception/perception_msg"
            ),
            DeclareLaunchArgument(
                "depth_topic", default_value="/camera_front/depth/image_rect_raw"
            ),
            DeclareLaunchArgument("depth_aligned_to_color", default_value="false"),
            DeclareLaunchArgument("right_lane_topic", default_value="/scene/right_lane_centerline"),
            DeclareLaunchArgument("left_lane_topic", default_value="/scene/left_lane_centerline"),
            DeclareLaunchArgument("right_boundary_topic", default_value="/scene/right_boundary"),
            DeclareLaunchArgument("left_boundary_topic", default_value="/scene/left_boundary"),
            DeclareLaunchArgument("divider_topic", default_value="/scene/divider"),
            DeclareLaunchArgument(
                "cone_corridor_topic", default_value="/scene/cone_corridor_centerline"
            ),
            DeclareLaunchArgument(
                "cone_corridor_visual_topic", default_value="/scene/cone_corridor_preview"
            ),
            DeclareLaunchArgument(
                "cone_corridor_left_boundary_topic",
                default_value="/scene/cone_corridor_left_boundary",
            ),
            DeclareLaunchArgument(
                "cone_corridor_right_boundary_topic",
                default_value="/scene/cone_corridor_right_boundary",
            ),
            DeclareLaunchArgument(
                "cone_corridor_dbscan_inliers_topic",
                default_value="/scene/cone_corridor_dbscan_inliers",
            ),
            DeclareLaunchArgument(
                "cone_corridor_mst_cluster_a_topic",
                default_value="/scene/cone_corridor_mst_cluster_a",
            ),
            DeclareLaunchArgument(
                "cone_corridor_mst_cluster_b_topic",
                default_value="/scene/cone_corridor_mst_cluster_b",
            ),
            DeclareLaunchArgument("cones_map_topic", default_value="/scene/cones"),
            DeclareLaunchArgument("obstacles_topic", default_value="/scene/obstacles"),
            DeclareLaunchArgument(
                "detection_debug_topic", default_value="/scene/debug_detection_state"
            ),
            DeclareLaunchArgument("map_frame", default_value="map"),
            DeclareLaunchArgument("vehicle_frame", default_value="vehicle_rear_axle"),
            DeclareLaunchArgument("borrow_lane_offset_m", default_value="0.40"),
            DeclareLaunchArgument("min_valid_lane_frames", default_value="2"),
            DeclareLaunchArgument("min_cone_pairs", default_value="2"),
            DeclareLaunchArgument("lane_hold_seconds", default_value="1.0"),
            DeclareLaunchArgument("obstacle_hold_seconds", default_value="0.5"),
            DeclareLaunchArgument("obstacle_track_gate_m", default_value="0.45"),
            DeclareLaunchArgument("obstacle_track_smoothing_alpha", default_value="0.8"),
            DeclareLaunchArgument("obstacle_track_min_hits", default_value="1"),
            DeclareLaunchArgument("obstacle_track_min_confirm_time_s", default_value="0.0"),
            DeclareLaunchArgument("obstacle_track_max_publish_stale_s", default_value="0.2"),
            DeclareLaunchArgument("filter_obstacles_by_right_lane", default_value="true"),
            DeclareLaunchArgument("obstacle_lane_inner_tolerance_m", default_value="0.05"),
            DeclareLaunchArgument("obstacle_lane_outer_tolerance_m", default_value="0.01"),
            DeclareLaunchArgument("obstacle_filter_lookahead_m", default_value="3.0"),
            DeclareLaunchArgument("obstacle_filter_behind_m", default_value="0.10"),
            DeclareLaunchArgument("obstacle_max_map_lateral_error_m", default_value="0.12"),
            DeclareLaunchArgument("map_track_occupancy_resolution_m", default_value="0.05"),
            DeclareLaunchArgument("use_depth_map_obstacle_gate", default_value="true"),
            DeclareLaunchArgument("obstacle_depth_min_m", default_value="0.30"),
            DeclareLaunchArgument("obstacle_depth_max_m", default_value="5.00"),
            DeclareLaunchArgument("cone_depth_max_m", default_value="3.00"),
            DeclareLaunchArgument("obstacle_depth_min_pixels", default_value="20"),
            DeclareLaunchArgument("obstacle_depth_bbox_overlap_min_ratio", default_value="0.05"),
            DeclareLaunchArgument("obstacle_projection_pixel_gate", default_value="90.0"),
            DeclareLaunchArgument("obstacle_depth_interval_margin_m", default_value="0.25"),
            DeclareLaunchArgument("obstacle_depth_projection_radius_px", default_value="10"),
            DeclareLaunchArgument("enable_depth_only_forward_obstacle", default_value="false"),
            DeclareLaunchArgument("depth_only_obstacle_min_pixels", default_value="60"),
            DeclareLaunchArgument(
                "depth_only_obstacle_foreground_margin_m", default_value="0.15"
            ),
            DeclareLaunchArgument("obstacle_cluster_min_pixels", default_value="80"),
            DeclareLaunchArgument("obstacle_cluster_morph_kernel", default_value="3"),
            DeclareLaunchArgument("obstacle_cluster_max_count", default_value="4"),
            DeclareLaunchArgument("yolo_cluster_iou_or_pixel_gate", default_value="25.0"),
            DeclareLaunchArgument("cone_hold_seconds", default_value="0.3"),
            DeclareLaunchArgument("cone_corridor_hold_seconds", default_value="0.3"),
            DeclareLaunchArgument("cone_corridor_min_length_m", default_value="0.35"),
            DeclareLaunchArgument("cone_corridor_max_entrance_forward_m", default_value="3.0"),
            DeclareLaunchArgument("cone_corridor_activation_distance_m", default_value="2.5"),
            DeclareLaunchArgument("cone_boundary_min_points", default_value="3"),
            DeclareLaunchArgument("map_only_publish_rate_hz", default_value="30.0"),
            DeclareLaunchArgument("use_map_prior", default_value="true"),
            DeclareLaunchArgument("map_only_mode", default_value="true"),
            DeclareLaunchArgument(
                "map_prior_csv_path",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("bev_planning_bridge"),
                        "config",
                        "lane_map_boundaries.csv",
                    ]
                ),
            ),
            DeclareLaunchArgument("map_boundary_gate_m", default_value="0.08"),
            DeclareLaunchArgument("map_local_lookahead_m", default_value="2.5"),
            DeclareLaunchArgument("map_local_behind_m", default_value="0.2"),
            DeclareLaunchArgument("min_map_boundary_support_points", default_value="5"),
            Node(
                package="bev_planning_bridge",
                executable="bev_planning_bridge_node",
                name="bev_planning_bridge",
                output="screen",
                parameters=[
                    {
                        "perception_result_topic": LaunchConfiguration(
                            "perception_result_topic"
                        ),
                        "depth_topic": LaunchConfiguration("depth_topic"),
                        "depth_aligned_to_color": LaunchConfiguration("depth_aligned_to_color"),
                        "right_lane_topic": LaunchConfiguration("right_lane_topic"),
                        "left_lane_topic": LaunchConfiguration("left_lane_topic"),
                        "right_boundary_topic": LaunchConfiguration("right_boundary_topic"),
                        "left_boundary_topic": LaunchConfiguration("left_boundary_topic"),
                        "divider_topic": LaunchConfiguration("divider_topic"),
                        "cone_corridor_topic": LaunchConfiguration("cone_corridor_topic"),
                        "cone_corridor_visual_topic": LaunchConfiguration(
                            "cone_corridor_visual_topic"
                        ),
                        "cone_corridor_left_boundary_topic": LaunchConfiguration(
                            "cone_corridor_left_boundary_topic"
                        ),
                        "cone_corridor_right_boundary_topic": LaunchConfiguration(
                            "cone_corridor_right_boundary_topic"
                        ),
                        "cone_corridor_dbscan_inliers_topic": LaunchConfiguration(
                            "cone_corridor_dbscan_inliers_topic"
                        ),
                        "cone_corridor_mst_cluster_a_topic": LaunchConfiguration(
                            "cone_corridor_mst_cluster_a_topic"
                        ),
                        "cone_corridor_mst_cluster_b_topic": LaunchConfiguration(
                            "cone_corridor_mst_cluster_b_topic"
                        ),
                        "cones_map_topic": LaunchConfiguration("cones_map_topic"),
                        "obstacles_topic": LaunchConfiguration("obstacles_topic"),
                        "detection_debug_topic": LaunchConfiguration("detection_debug_topic"),
                        "map_frame": LaunchConfiguration("map_frame"),
                        "vehicle_frame": LaunchConfiguration("vehicle_frame"),
                        "borrow_lane_offset_m": LaunchConfiguration("borrow_lane_offset_m"),
                        "min_valid_lane_frames": LaunchConfiguration("min_valid_lane_frames"),
                        "min_cone_pairs": LaunchConfiguration("min_cone_pairs"),
                        "lane_hold_seconds": LaunchConfiguration("lane_hold_seconds"),
                        "obstacle_hold_seconds": LaunchConfiguration("obstacle_hold_seconds"),
                        "obstacle_track_gate_m": LaunchConfiguration("obstacle_track_gate_m"),
                        "obstacle_track_smoothing_alpha": LaunchConfiguration(
                            "obstacle_track_smoothing_alpha"
                        ),
                        "obstacle_track_min_hits": LaunchConfiguration(
                            "obstacle_track_min_hits"
                        ),
                        "obstacle_track_min_confirm_time_s": LaunchConfiguration(
                            "obstacle_track_min_confirm_time_s"
                        ),
                        "obstacle_track_max_publish_stale_s": LaunchConfiguration(
                            "obstacle_track_max_publish_stale_s"
                        ),
                        "filter_obstacles_by_right_lane": LaunchConfiguration(
                            "filter_obstacles_by_right_lane"
                        ),
                        "obstacle_lane_inner_tolerance_m": LaunchConfiguration(
                            "obstacle_lane_inner_tolerance_m"
                        ),
                        "obstacle_lane_outer_tolerance_m": LaunchConfiguration(
                            "obstacle_lane_outer_tolerance_m"
                        ),
                        "obstacle_filter_lookahead_m": LaunchConfiguration(
                            "obstacle_filter_lookahead_m"
                        ),
                        "obstacle_filter_behind_m": LaunchConfiguration(
                            "obstacle_filter_behind_m"
                        ),
                        "obstacle_max_map_lateral_error_m": LaunchConfiguration(
                            "obstacle_max_map_lateral_error_m"
                        ),
                        "map_track_occupancy_resolution_m": LaunchConfiguration(
                            "map_track_occupancy_resolution_m"
                        ),
                        "use_depth_map_obstacle_gate": LaunchConfiguration(
                            "use_depth_map_obstacle_gate"
                        ),
                        "obstacle_depth_min_m": LaunchConfiguration("obstacle_depth_min_m"),
                        "obstacle_depth_max_m": LaunchConfiguration("obstacle_depth_max_m"),
                        "cone_depth_max_m": LaunchConfiguration("cone_depth_max_m"),
                        "obstacle_depth_min_pixels": LaunchConfiguration(
                            "obstacle_depth_min_pixels"
                        ),
                        "obstacle_depth_bbox_overlap_min_ratio": LaunchConfiguration(
                            "obstacle_depth_bbox_overlap_min_ratio"
                        ),
                        "obstacle_projection_pixel_gate": LaunchConfiguration(
                            "obstacle_projection_pixel_gate"
                        ),
                        "obstacle_depth_interval_margin_m": LaunchConfiguration(
                            "obstacle_depth_interval_margin_m"
                        ),
                        "obstacle_depth_projection_radius_px": LaunchConfiguration(
                            "obstacle_depth_projection_radius_px"
                        ),
                        "enable_depth_only_forward_obstacle": LaunchConfiguration(
                            "enable_depth_only_forward_obstacle"
                        ),
                        "depth_only_obstacle_min_pixels": LaunchConfiguration(
                            "depth_only_obstacle_min_pixels"
                        ),
                        "depth_only_obstacle_foreground_margin_m": LaunchConfiguration(
                            "depth_only_obstacle_foreground_margin_m"
                        ),
                        "obstacle_cluster_min_pixels": LaunchConfiguration(
                            "obstacle_cluster_min_pixels"
                        ),
                        "obstacle_cluster_morph_kernel": LaunchConfiguration(
                            "obstacle_cluster_morph_kernel"
                        ),
                        "obstacle_cluster_max_count": LaunchConfiguration(
                            "obstacle_cluster_max_count"
                        ),
                        "yolo_cluster_iou_or_pixel_gate": LaunchConfiguration(
                            "yolo_cluster_iou_or_pixel_gate"
                        ),
                        "cone_hold_seconds": LaunchConfiguration("cone_hold_seconds"),
                        "cone_corridor_hold_seconds": LaunchConfiguration(
                            "cone_corridor_hold_seconds"
                        ),
                        "cone_corridor_min_length_m": LaunchConfiguration(
                            "cone_corridor_min_length_m"
                        ),
                        "cone_corridor_max_entrance_forward_m": LaunchConfiguration(
                            "cone_corridor_max_entrance_forward_m"
                        ),
                        "cone_corridor_activation_distance_m": LaunchConfiguration(
                            "cone_corridor_activation_distance_m"
                        ),
                        "cone_boundary_min_points": LaunchConfiguration(
                            "cone_boundary_min_points"
                        ),
                        "map_only_publish_rate_hz": LaunchConfiguration(
                            "map_only_publish_rate_hz"
                        ),
                        "use_map_prior": LaunchConfiguration("use_map_prior"),
                        "map_only_mode": LaunchConfiguration("map_only_mode"),
                        "map_prior_csv_path": LaunchConfiguration("map_prior_csv_path"),
                        "map_boundary_gate_m": LaunchConfiguration("map_boundary_gate_m"),
                        "map_local_lookahead_m": LaunchConfiguration("map_local_lookahead_m"),
                        "map_local_behind_m": LaunchConfiguration("map_local_behind_m"),
                        "min_map_boundary_support_points": LaunchConfiguration(
                            "min_map_boundary_support_points"
                        ),
                    }
                ],
            ),
        ]
    )
