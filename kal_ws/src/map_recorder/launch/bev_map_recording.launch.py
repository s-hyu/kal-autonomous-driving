from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def package_launch(package, filename):
    return PythonLaunchDescriptionSource(
        PathJoinSubstitution([FindPackageShare(package), "launch", filename])
    )


def generate_launch_description():
    camera_compressed_topic = LaunchConfiguration("camera_compressed_topic")
    depth_topic = LaunchConfiguration("depth_topic")
    perception_result_topic = LaunchConfiguration("perception_result_topic")
    perception_viz_topic = LaunchConfiguration("perception_viz_topic")
    perception_viz_mode = LaunchConfiguration("perception_viz_mode")
    enable_object_detection = LaunchConfiguration("enable_object_detection")
    yolo_frame_stride = LaunchConfiguration("yolo_frame_stride")
    map_frame = LaunchConfiguration("map_frame")
    vehicle_frame = LaunchConfiguration("vehicle_frame")
    right_lane_topic = LaunchConfiguration("right_lane_topic")
    left_lane_topic = LaunchConfiguration("left_lane_topic")
    right_boundary_topic = LaunchConfiguration("right_boundary_topic")
    left_boundary_topic = LaunchConfiguration("left_boundary_topic")
    divider_topic = LaunchConfiguration("divider_topic")
    cone_corridor_topic = LaunchConfiguration("cone_corridor_topic")
    output_csv = LaunchConfiguration("output_csv")
    odom_topic = LaunchConfiguration("odom_topic")
    odom_csv = LaunchConfiguration("odom_csv")
    record_topics = LaunchConfiguration("record_topics")

    perception_node = Node(
        package="my_perception_ros_tool",
        executable="perception_node",
        name="my_perception_node",
        output="screen",
        parameters=[
            {
                "color_topic": camera_compressed_topic,
                "depth_topic": depth_topic,
                "output_topic": perception_result_topic,
                "viz_topic": perception_viz_topic,
                "viz_mode": perception_viz_mode,
                "enable_lane_yolop_seed": True,
                "force_lane_yolop_seed": True,
                "enable_obj_detection": ParameterValue(enable_object_detection, value_type=bool),
                "obj_detect_interval": ParameterValue(yolo_frame_stride, value_type=int),
                "map_frame": map_frame,
                "rear_frame": vehicle_frame,
            }
        ],
    )

    bev_fusion = IncludeLaunchDescription(
        package_launch("bev_planning_bridge", "bev_planning_bridge.launch.py"),
        launch_arguments={
            "perception_result_topic": perception_result_topic,
            "right_lane_topic": right_lane_topic,
            "left_lane_topic": left_lane_topic,
            "right_boundary_topic": right_boundary_topic,
            "left_boundary_topic": left_boundary_topic,
            "divider_topic": divider_topic,
            "cone_corridor_topic": cone_corridor_topic,
            "map_frame": map_frame,
            "vehicle_frame": vehicle_frame,
        }.items(),
    )

    path_recorder_node = Node(
        package="map_recorder",
        executable="path_csv_recorder",
        name="path_csv_recorder",
        output="screen",
        parameters=[
            {
                "output_csv": output_csv,
                "topics": record_topics,
            }
        ],
    )

    odom_recorder_node = Node(
        package="map_recorder",
        executable="odom_csv_recorder",
        name="odom_csv_recorder",
        output="screen",
        parameters=[
            {
                "input_topic": odom_topic,
                "output_csv": odom_csv,
            }
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "camera_compressed_topic",
                default_value="/camera_front/color/image_raw/compressed",
            ),
            DeclareLaunchArgument("depth_topic", default_value="/camera_front/depth/image_rect_raw"),
            DeclareLaunchArgument("perception_result_topic", default_value="/perception/perception_msg"),
            DeclareLaunchArgument("perception_viz_topic", default_value="/perception/perception_img"),
            DeclareLaunchArgument("perception_viz_mode", default_value="rear"),
            DeclareLaunchArgument("enable_object_detection", default_value="false"),
            DeclareLaunchArgument("yolo_frame_stride", default_value="3"),
            DeclareLaunchArgument("map_frame", default_value="map"),
            DeclareLaunchArgument("vehicle_frame", default_value="vehicle_rear_axle"),
            DeclareLaunchArgument("right_lane_topic", default_value="/scene/right_lane_centerline"),
            DeclareLaunchArgument("left_lane_topic", default_value="/scene/left_lane_centerline"),
            DeclareLaunchArgument("right_boundary_topic", default_value="/scene/right_boundary"),
            DeclareLaunchArgument("left_boundary_topic", default_value="/scene/left_boundary"),
            DeclareLaunchArgument("divider_topic", default_value="/scene/divider"),
            DeclareLaunchArgument(
                "cone_corridor_topic", default_value="/scene/cone_corridor_centerline"
            ),
            DeclareLaunchArgument(
                "record_topics",
                default_value="/scene/left_boundary,/scene/right_boundary",
            ),
            DeclareLaunchArgument("output_csv", default_value="~/lane_map_paths.csv"),
            DeclareLaunchArgument("odom_topic", default_value="/anicar/odom"),
            DeclareLaunchArgument("odom_csv", default_value="~/vehicle_trajectory.csv"),
            perception_node,
            bev_fusion,
            path_recorder_node,
            odom_recorder_node,
        ]
    )
