#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <opencv2/imgproc.hpp>
#include <perception_msgs/msg/cubic_model.hpp>
#include <perception_msgs/msg/perception_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/utils.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace {

struct Point2
{
  double x = 0.0;
  double y = 0.0;
};

struct OccupancyGrid2D
{
  double origin_x = 0.0;
  double origin_y = 0.0;
  double resolution = 0.05;
  int width = 0;
  int height = 0;
  std::vector<uint8_t> data;
};

struct ObstacleTrack
{
  geometry_msgs::msg::Pose pose;
  rclcpp::Time first_seen{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_seen{0, 0, RCL_ROS_TIME};
  int hits = 0;
  int missed_frames = 0;
  bool matched_this_frame = false;
};

struct ProjectedMapSample
{
  Point2 map_point;
  cv::Point pixel;
  double forward_m = 0.0;
};

struct ObstacleClusterCandidate
{
  geometry_msgs::msg::Pose pose;
  cv::Rect bbox;
  cv::Point2d centroid;
  int pixels = 0;
  double vehicle_x = 0.0;
  bool associated_obstacle = false;
  bool associated_cone = false;
};

struct ConeBoundaryPoint
{
  geometry_msgs::msg::Pose pose;
  double s = 0.0;
};

struct LineModel
{
  double point_x = 0.0;
  double point_y = 0.0;
  double dir_x = 1.0;
  double dir_y = 0.0;
  std::vector<int> inliers;
};

double pathLength(const nav_msgs::msg::Path & path)
{
  double length = 0.0;
  for (std::size_t index = 1; index < path.poses.size(); ++index) {
    const auto & previous = path.poses[index - 1].pose.position;
    const auto & current = path.poses[index].pose.position;
    length += std::hypot(current.x - previous.x, current.y - previous.y);
  }
  return length;
}

double evaluateCubicModel(const perception_msgs::msg::CubicModel & model, double x)
{
  if (!model.valid || model.knots.size() < 2 || model.coeffs.size() < 4) {
    return 0.0;
  }
  std::size_t segment = 0;
  if (x >= model.knots.back()) {
    segment = model.knots.size() - 2;
  } else if (x > model.knots.front()) {
    segment = static_cast<std::size_t>(
      std::upper_bound(model.knots.begin(), model.knots.end(), x) - model.knots.begin() - 1);
  }
  const std::size_t coeff_index = 4 * segment;
  if (coeff_index + 3 >= model.coeffs.size()) {
    return 0.0;
  }
  const double t = x - model.knots[segment];
  return ((model.coeffs[coeff_index] * t + model.coeffs[coeff_index + 1]) * t +
    model.coeffs[coeff_index + 2]) * t + model.coeffs[coeff_index + 3];
}

double pathYaw(const nav_msgs::msg::Path & path, std::size_t index)
{
  if (path.poses.size() < 2) {
    return 0.0;
  }
  const auto & current = path.poses[index].pose.position;
  const auto & other = index + 1 < path.poses.size()
    ? path.poses[index + 1].pose.position
    : path.poses[index - 1].pose.position;
  const double direction = index + 1 < path.poses.size() ? 1.0 : -1.0;
  return std::atan2(direction * (other.y - current.y), direction * (other.x - current.x));
}

nav_msgs::msg::Path cubicModelToRearPath(
  const perception_msgs::msg::CubicModel & model,
  const std_msgs::msg::Header & header,
  const std::string & frame_id,
  int sample_count)
{
  nav_msgs::msg::Path path;
  path.header = header;
  path.header.frame_id = frame_id;
  if (!model.valid || model.x_max <= model.x_min || sample_count < 2) {
    return path;
  }
  path.poses.reserve(static_cast<std::size_t>(sample_count));
  for (int index = 0; index < sample_count; ++index) {
    const double ratio = static_cast<double>(index) / static_cast<double>(sample_count - 1);
    const double x = model.x_min + ratio * (model.x_max - model.x_min);
    const double y = evaluateCubicModel(model, x);
    if (!std::isfinite(x) || !std::isfinite(y)) {
      continue;
    }
    geometry_msgs::msg::PoseStamped pose;
    pose.header = path.header;
    pose.pose.position.x = x;
    pose.pose.position.y = y;
    pose.pose.orientation.w = 1.0;
    path.poses.push_back(pose);
  }
  for (std::size_t index = 0; index < path.poses.size(); ++index) {
    const double yaw = pathYaw(path, index);
    path.poses[index].pose.orientation.z = std::sin(0.5 * yaw);
    path.poses[index].pose.orientation.w = std::cos(0.5 * yaw);
  }
  return path;
}

nav_msgs::msg::Path offsetPath(const nav_msgs::msg::Path & source, double left_offset_m)
{
  nav_msgs::msg::Path result = source;
  for (std::size_t index = 0; index < result.poses.size(); ++index) {
    const double yaw = pathYaw(source, index);
    result.poses[index].pose.position.x += -std::sin(yaw) * left_offset_m;
    result.poses[index].pose.position.y += std::cos(yaw) * left_offset_m;
  }
  return result;
}

nav_msgs::msg::Path pointsToPath(
  const std::vector<Point2> & points,
  const std::string & frame_id,
  const rclcpp::Time & stamp)
{
  nav_msgs::msg::Path path;
  path.header.frame_id = frame_id;
  path.header.stamp = stamp;
  path.poses.reserve(points.size());
  for (const auto & point : points) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = path.header;
    pose.pose.position.x = point.x;
    pose.pose.position.y = point.y;
    pose.pose.orientation.w = 1.0;
    path.poses.push_back(pose);
  }
  for (std::size_t index = 0; index < path.poses.size(); ++index) {
    const double yaw = pathYaw(path, index);
    path.poses[index].pose.orientation.z = std::sin(0.5 * yaw);
    path.poses[index].pose.orientation.w = std::cos(0.5 * yaw);
  }
  return path;
}

void orientPathForward(nav_msgs::msg::Path & path, bool forward_increasing)
{
  if (!forward_increasing) {
    std::reverse(path.poses.begin(), path.poses.end());
  }
  for (std::size_t index = 0; index < path.poses.size(); ++index) {
    const double yaw = pathYaw(path, index);
    path.poses[index].pose.orientation.x = 0.0;
    path.poses[index].pose.orientation.y = 0.0;
    path.poses[index].pose.orientation.z = std::sin(0.5 * yaw);
    path.poses[index].pose.orientation.w = std::cos(0.5 * yaw);
  }
}

}  // namespace

class BevPlanningBridgeNode : public rclcpp::Node
{
public:
  BevPlanningBridgeNode()
  : Node("bev_planning_bridge"),
    tf_buffer_(std::make_shared<tf2_ros::Buffer>(get_clock())),
    tf_listener_(std::make_shared<tf2_ros::TransformListener>(*tf_buffer_))
  {
    perception_result_topic_ =
      declare_parameter<std::string>("perception_result_topic", "/perception/perception_msg");
    depth_topic_ =
      declare_parameter<std::string>("depth_topic", "/camera_front/depth/image_rect_raw");
    depth_aligned_to_color_ =
      declare_parameter<bool>("depth_aligned_to_color", false);
    right_lane_topic_ =
      declare_parameter<std::string>("right_lane_topic", "/scene/right_lane_centerline");
    left_lane_topic_ =
      declare_parameter<std::string>("left_lane_topic", "/scene/left_lane_centerline");
    right_boundary_topic_ =
      declare_parameter<std::string>("right_boundary_topic", "/scene/right_boundary");
    left_boundary_topic_ =
      declare_parameter<std::string>("left_boundary_topic", "/scene/left_boundary");
    divider_topic_ = declare_parameter<std::string>("divider_topic", "/scene/divider");
    cone_corridor_topic_ =
      declare_parameter<std::string>("cone_corridor_topic", "/scene/cone_corridor_centerline");
    cone_corridor_visual_topic_ =
      declare_parameter<std::string>("cone_corridor_visual_topic", "/scene/cone_corridor_preview");
    cone_corridor_left_boundary_topic_ =
      declare_parameter<std::string>(
        "cone_corridor_left_boundary_topic", "/scene/cone_corridor_left_boundary");
    cone_corridor_right_boundary_topic_ =
      declare_parameter<std::string>(
        "cone_corridor_right_boundary_topic", "/scene/cone_corridor_right_boundary");
    cone_corridor_dbscan_inliers_topic_ =
      declare_parameter<std::string>(
        "cone_corridor_dbscan_inliers_topic", "/scene/cone_corridor_dbscan_inliers");
    cone_corridor_mst_cluster_a_topic_ =
      declare_parameter<std::string>(
        "cone_corridor_mst_cluster_a_topic", "/scene/cone_corridor_mst_cluster_a");
    cone_corridor_mst_cluster_b_topic_ =
      declare_parameter<std::string>(
        "cone_corridor_mst_cluster_b_topic", "/scene/cone_corridor_mst_cluster_b");
    cones_map_topic_ = declare_parameter<std::string>("cones_map_topic", "/scene/cones");
    obstacles_topic_ = declare_parameter<std::string>("obstacles_topic", "/scene/obstacles");
    detection_debug_topic_ =
      declare_parameter<std::string>("detection_debug_topic", "/scene/debug_detection_state");
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    vehicle_frame_ = declare_parameter<std::string>("vehicle_frame", "vehicle_rear_axle");
    borrow_lane_offset_m_ = declare_parameter<double>("borrow_lane_offset_m", 0.40);
    cone_pair_max_forward_delta_m_ =
      declare_parameter<double>("cone_pair_max_forward_delta_m", 0.75);
    min_lane_points_ = declare_parameter<int>("min_lane_points", 4);
    min_cone_pairs_ = declare_parameter<int>("min_cone_pairs", 2);
    min_valid_lane_frames_ = declare_parameter<int>("min_valid_lane_frames", 2);
    min_lane_path_length_m_ = declare_parameter<double>("min_lane_path_length_m", 0.30);
    min_lane_point_spacing_m_ = declare_parameter<double>("min_lane_point_spacing_m", 0.02);
    lane_hold_seconds_ = declare_parameter<double>("lane_hold_seconds", 1.0);
    obstacle_hold_seconds_ = declare_parameter<double>("obstacle_hold_seconds", 0.5);
    obstacle_track_gate_m_ = declare_parameter<double>("obstacle_track_gate_m", 0.45);
    obstacle_track_smoothing_alpha_ = declare_parameter<double>("obstacle_track_smoothing_alpha", 0.35);
    obstacle_track_min_hits_ = declare_parameter<int>("obstacle_track_min_hits", 2);
    obstacle_track_min_confirm_time_s_ =
      declare_parameter<double>("obstacle_track_min_confirm_time_s", 0.12);
    obstacle_track_max_publish_stale_s_ =
      declare_parameter<double>("obstacle_track_max_publish_stale_s", 0.35);
    filter_obstacles_by_right_lane_ = declare_parameter<bool>("filter_obstacles_by_right_lane", true);
    obstacle_lane_inner_tolerance_m_ =
      declare_parameter<double>("obstacle_lane_inner_tolerance_m", 0.05);
    obstacle_lane_outer_tolerance_m_ =
      declare_parameter<double>("obstacle_lane_outer_tolerance_m", 0.01);
    obstacle_filter_lookahead_m_ =
      declare_parameter<double>("obstacle_filter_lookahead_m", 3.0);
    obstacle_filter_behind_m_ =
      declare_parameter<double>("obstacle_filter_behind_m", 0.10);
    obstacle_max_map_lateral_error_m_ =
      declare_parameter<double>("obstacle_max_map_lateral_error_m", 0.12);
    map_track_occupancy_resolution_m_ =
      declare_parameter<double>("map_track_occupancy_resolution_m", 0.05);
    use_depth_map_obstacle_gate_ = declare_parameter<bool>("use_depth_map_obstacle_gate", true);
    obstacle_depth_min_m_ = declare_parameter<double>("obstacle_depth_min_m", 0.30);
    obstacle_depth_max_m_ = declare_parameter<double>("obstacle_depth_max_m", 5.00);
    cone_depth_max_m_ = declare_parameter<double>("cone_depth_max_m", 3.00);
    obstacle_depth_min_pixels_ = declare_parameter<int>("obstacle_depth_min_pixels", 20);
    obstacle_depth_bbox_overlap_min_ratio_ =
      declare_parameter<double>("obstacle_depth_bbox_overlap_min_ratio", 0.05);
    obstacle_projection_pixel_gate_ =
      declare_parameter<double>("obstacle_projection_pixel_gate", 90.0);
    obstacle_depth_interval_margin_m_ =
      declare_parameter<double>("obstacle_depth_interval_margin_m", 0.25);
    obstacle_depth_projection_radius_px_ =
      declare_parameter<int>("obstacle_depth_projection_radius_px", 10);
    enable_depth_only_forward_obstacle_ =
      declare_parameter<bool>("enable_depth_only_forward_obstacle", false);
    depth_only_obstacle_min_pixels_ =
      declare_parameter<int>("depth_only_obstacle_min_pixels", 60);
    depth_only_obstacle_foreground_margin_m_ =
      declare_parameter<double>("depth_only_obstacle_foreground_margin_m", 0.15);
    obstacle_cluster_min_pixels_ =
      declare_parameter<int>("obstacle_cluster_min_pixels", 80);
    obstacle_cluster_morph_kernel_ =
      declare_parameter<int>("obstacle_cluster_morph_kernel", 3);
    obstacle_cluster_max_count_ =
      declare_parameter<int>("obstacle_cluster_max_count", 4);
    yolo_cluster_iou_or_pixel_gate_ =
      declare_parameter<double>("yolo_cluster_iou_or_pixel_gate", 25.0);
    cone_hold_seconds_ = declare_parameter<double>("cone_hold_seconds", 0.3);
    cone_corridor_hold_seconds_ =
      declare_parameter<double>("cone_corridor_hold_seconds", 0.3);
    cone_corridor_min_length_m_ =
      declare_parameter<double>("cone_corridor_min_length_m", 0.35);
    cone_corridor_max_entrance_forward_m_ =
      declare_parameter<double>("cone_corridor_max_entrance_forward_m", 3.0);
    cone_corridor_activation_distance_m_ =
      declare_parameter<double>("cone_corridor_activation_distance_m", 2.5);
    cone_corridor_entrance_extension_m_ =
      declare_parameter<double>("cone_corridor_entrance_extension_m", 0.0);
    cone_boundary_min_points_ = declare_parameter<int>("cone_boundary_min_points", 3);
    map_only_publish_rate_hz_ =
      declare_parameter<double>("map_only_publish_rate_hz", 30.0);
    perception_lane_samples_ = declare_parameter<int>("perception_lane_samples", 30);
    use_map_prior_ = declare_parameter<bool>("use_map_prior", true);
    map_only_mode_ = declare_parameter<bool>("map_only_mode", false);
    map_prior_csv_path_ = declare_parameter<std::string>("map_prior_csv_path", "");
    map_boundary_gate_m_ = declare_parameter<double>("map_boundary_gate_m", 0.08);
    map_local_lookahead_m_ = declare_parameter<double>("map_local_lookahead_m", 2.5);
    map_local_behind_m_ = declare_parameter<double>("map_local_behind_m", 0.2);
    min_map_boundary_support_points_ =
      declare_parameter<int>("min_map_boundary_support_points", 5);

    right_lane_pub_ = create_publisher<nav_msgs::msg::Path>(right_lane_topic_, 5);
    left_lane_pub_ = create_publisher<nav_msgs::msg::Path>(left_lane_topic_, 5);
    right_boundary_pub_ = create_publisher<nav_msgs::msg::Path>(right_boundary_topic_, 5);
    left_boundary_pub_ = create_publisher<nav_msgs::msg::Path>(left_boundary_topic_, 5);
    divider_pub_ = create_publisher<nav_msgs::msg::Path>(divider_topic_, 5);
    cone_corridor_pub_ = create_publisher<nav_msgs::msg::Path>(cone_corridor_topic_, 5);
    cone_corridor_visual_pub_ =
      create_publisher<nav_msgs::msg::Path>(cone_corridor_visual_topic_, 5);
    cone_corridor_left_boundary_pub_ =
      create_publisher<nav_msgs::msg::Path>(cone_corridor_left_boundary_topic_, 5);
    cone_corridor_right_boundary_pub_ =
      create_publisher<nav_msgs::msg::Path>(cone_corridor_right_boundary_topic_, 5);
    cone_corridor_dbscan_inliers_pub_ =
      create_publisher<sensor_msgs::msg::PointCloud2>(cone_corridor_dbscan_inliers_topic_, 5);
    cone_corridor_mst_cluster_a_pub_ =
      create_publisher<sensor_msgs::msg::PointCloud2>(cone_corridor_mst_cluster_a_topic_, 5);
    cone_corridor_mst_cluster_b_pub_ =
      create_publisher<sensor_msgs::msg::PointCloud2>(cone_corridor_mst_cluster_b_topic_, 5);
    cones_map_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(cones_map_topic_, 5);
    obstacles_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(obstacles_topic_, 5);
    detection_debug_pub_ = create_publisher<std_msgs::msg::String>(detection_debug_topic_, 10);
    const auto map_qos = rclcpp::QoS(1).transient_local().reliable();
    map_prior_outer_pub_ =
      create_publisher<nav_msgs::msg::Path>("/map_prior/outer_boundary", map_qos);
    map_prior_inner_pub_ =
      create_publisher<nav_msgs::msg::Path>("/map_prior/inner_boundary", map_qos);
    map_prior_divider_pub_ =
      create_publisher<nav_msgs::msg::Path>("/map_prior/divider", map_qos);
    map_prior_outer_lane_pub_ =
      create_publisher<nav_msgs::msg::Path>("/map_prior/outer_lane_centerline", map_qos);
    map_prior_inner_lane_pub_ =
      create_publisher<nav_msgs::msg::Path>("/map_prior/inner_lane_centerline", map_qos);
    map_prior_right_lane_pub_ =
      create_publisher<nav_msgs::msg::Path>("/map_prior/right_lane_centerline", map_qos);
    map_prior_left_lane_pub_ =
      create_publisher<nav_msgs::msg::Path>("/map_prior/left_lane_centerline", map_qos);

    perception_result_sub_ = create_subscription<perception_msgs::msg::PerceptionResult>(
      perception_result_topic_, 10,
      std::bind(&BevPlanningBridgeNode::perceptionResultCallback, this, std::placeholders::_1));
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
      depth_topic_, rclcpp::SensorDataQoS(),
      std::bind(&BevPlanningBridgeNode::depthCallback, this, std::placeholders::_1));

    if (use_map_prior_) {
      map_prior_loaded_ = loadMapPrior(map_prior_csv_path_);
      if (!map_prior_loaded_) {
        RCLCPP_WARN(
          get_logger(),
          "Map prior requested but not loaded; BEV bridge will keep realtime lane output.");
      } else {
        publishMapPriorDebug();
      }
    }

    map_prior_debug_timer_ = create_wall_timer(
      std::chrono::seconds(1), std::bind(&BevPlanningBridgeNode::publishMapPriorDebug, this));
    const double map_period_s = 1.0 / std::max(1.0, map_only_publish_rate_hz_);
    map_only_timer_ = create_wall_timer(
      std::chrono::duration<double>(map_period_s),
      std::bind(&BevPlanningBridgeNode::publishMapOnlyLocalScene, this));

    RCLCPP_INFO(
      get_logger(),
      "BEV fusion started: perception=%s map_frame=%s map_prior=%s map_only=%s",
      perception_result_topic_.c_str(),
      map_frame_.c_str(),
      mapPriorReady() ? map_prior_csv_path_.c_str() : "off",
      map_only_mode_ ? "true" : "false");
  }

private:
  void depthCallback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    try {
      const auto cv_ptr = cv_bridge::toCvShare(msg);
      latest_depth_image_ = cv_ptr->image.clone();
      latest_depth_header_ = msg->header;
    } catch (const cv_bridge::Exception & ex) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Depth cv_bridge failed: %s", ex.what());
    }
  }

  void perceptionResultCallback(const perception_msgs::msg::PerceptionResult::SharedPtr msg)
  {
    const auto observed_left = perceptionCurveToMapPath(msg->left_boundary, msg->header);
    const auto observed_right = perceptionCurveToMapPath(msg->right_boundary, msg->header);
    publishSelectedBoundaries(observed_left, observed_right, msg->header);
    publishPerceptionLanes(*msg, observed_left, observed_right);
    if (msg->object_detection_ran) {
      pending_detection_result_ = *msg;
    }
    if (pending_detection_result_ &&
      exactDetectionTransformAvailable(pending_detection_result_->header))
    {
      publishPerceptionDetections(*pending_detection_result_);
      pending_detection_result_.reset();
      return;
    }
    republishLastProjectedDetections(msg->header);
  }

  void publishMapOnlyLocalScene()
  {
    if (!map_only_mode_ || !mapPriorReady()) {
      return;
    }

    std_msgs::msg::Header header;
    header.stamp = now();
    header.frame_id = map_frame_;
    nav_msgs::msg::Path map_left;
    nav_msgs::msg::Path map_right;
    nav_msgs::msg::Path map_divider;
    if (!localMapBoundaryPaths(header, map_left, map_right, map_divider)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Map-only mode is enabled but local map lane publication failed.");
      return;
    }

    nav_msgs::msg::Path right_lane = midpointPath(map_right, map_divider, header);
    right_lane = normalizeLanePath(right_lane);
    nav_msgs::msg::Path left_lane = midpointPath(map_left, map_divider, header);
    left_lane = normalizeLanePath(left_lane);
    if (right_lane.poses.empty()) {
      return;
    }

    left_boundary_pub_->publish(map_left);
    right_boundary_pub_->publish(map_right);
    divider_pub_->publish(map_divider);
    right_lane_pub_->publish(right_lane);
    left_lane_pub_->publish(left_lane);
    last_right_lane_ = right_lane;
    last_left_lane_ = left_lane;
    last_lane_detection_time_ = now();
    consecutive_valid_lane_frames_ = std::max(1, min_valid_lane_frames_);
  }

  nav_msgs::msg::Path perceptionCurveToMapPath(
    const perception_msgs::msg::CubicModel & model,
    const std_msgs::msg::Header & header)
  {
    nav_msgs::msg::Path path;
    path.header = header;
    path.header.frame_id = map_frame_;
    if (!model.valid) {
      return path;
    }
    const auto rear_path = cubicModelToRearPath(model, header, vehicle_frame_, perception_lane_samples_);
    path = transformPath(rear_path);
    if (!path.poses.empty()) {
      path = removeNearDuplicatePoints(path);
    }
    return path;
  }

  void publishPerceptionLanes(
    const perception_msgs::msg::PerceptionResult & msg,
    const nav_msgs::msg::Path & observed_left_boundary,
    const nav_msgs::msg::Path & observed_right_boundary)
  {
    if (publishMapPriorLanesIfAvailable(
        observed_left_boundary, observed_right_boundary, msg.header))
    {
      return;
    }

    nav_msgs::msg::Path detected_right;
    if (!msg.lane_skipped && msg.right_lane_center.valid) {
      const auto rear_right = cubicModelToRearPath(
        msg.right_lane_center, msg.header, vehicle_frame_, perception_lane_samples_);
      detected_right = transformPath(rear_right);
      detected_right = normalizeLanePath(detected_right);
    }

    const bool valid = static_cast<int>(detected_right.poses.size()) >= min_lane_points_;
    consecutive_valid_lane_frames_ = valid ? consecutive_valid_lane_frames_ + 1 : 0;

    nav_msgs::msg::Path right;
    nav_msgs::msg::Path left;
    right.header = msg.header;
    right.header.frame_id = map_frame_;
    left.header = right.header;
    if (consecutive_valid_lane_frames_ >= std::max(1, min_valid_lane_frames_)) {
      right = detected_right;
      if (msg.left_lane_center.valid) {
        const auto rear_left = cubicModelToRearPath(
          msg.left_lane_center, msg.header, vehicle_frame_, perception_lane_samples_);
        left = transformPath(rear_left);
        left = normalizeLanePath(left);
      }
      if (left.poses.empty()) {
        left = offsetPath(right, borrow_lane_offset_m_);
      }
      last_right_lane_ = right;
      last_left_lane_ = left;
      last_lane_detection_time_ = now();
    } else if (
      !last_right_lane_.poses.empty() &&
      (now() - last_lane_detection_time_).seconds() <= lane_hold_seconds_)
    {
      right = last_right_lane_;
      left = last_left_lane_;
      right.header = msg.header;
      right.header.frame_id = map_frame_;
      left.header = right.header;
      for (auto & pose : right.poses) {
        pose.header = right.header;
      }
      for (auto & pose : left.poses) {
        pose.header = left.header;
      }
    } else {
      last_right_lane_.poses.clear();
      last_left_lane_.poses.clear();
    }
    right_lane_pub_->publish(right);
    left_lane_pub_->publish(left);
  }

  void publishPerceptionDetections(const perception_msgs::msg::PerceptionResult & msg)
  {
    geometry_msgs::msg::PoseArray cones;
    geometry_msgs::msg::PoseArray obstacles;
    cones.header = msg.header;
    cones.header.frame_id = vehicle_frame_;
    obstacles.header = msg.header;
    obstacles.header.frame_id = map_frame_;

    for (const auto & detection : msg.detections) {
      geometry_msgs::msg::Pose pose;
      if (detection.class_id == 0) {
        if (!detectionToVehicleDepthPose(detection, pose)) {
          continue;
        }
        cones.poses.push_back(pose);
      }
    }

    geometry_msgs::msg::Pose pose;
    if (obstacleDetectionToMapPose(msg.header, msg.detections, pose) ||
      depthForegroundObstacleToMapPose(msg.header, msg.detections, pose))
    {
      obstacles.poses.push_back(pose);
    }

    last_projected_obstacles_ = obstacles;
    last_projected_cones_ = transformPoseArray(cones);
    publishMapObstacles(last_projected_obstacles_);
    publishMapCones(last_projected_cones_, true);
    publishDetectionDebug();
  }

  bool exactDetectionTransformAvailable(const std_msgs::msg::Header & header)
  {
    try {
      tf_buffer_->lookupTransform(
        map_frame_, vehicle_frame_, rclcpp::Time(header.stamp),
        tf2::durationFromSec(0.05));
      return true;
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "New detections have no exact TF at their timestamp; keeping the last map result: %s",
        ex.what());
      return false;
    }
  }

  void republishLastProjectedDetections(const std_msgs::msg::Header & header)
  {
    auto obstacles = last_projected_obstacles_;
    auto cones = last_projected_cones_;
    obstacles.header = header;
    obstacles.header.frame_id = map_frame_;
    cones.header = obstacles.header;
    publishMapObstacles(obstacles);
    publishMapCones(cones, false);
    publishDetectionDebug();
  }

  bool detectionToVehicleDepthPose(
    const perception_msgs::msg::Detection & detection,
    geometry_msgs::msg::Pose & pose) const
  {
    if (!std::isfinite(detection.depth_m) ||
      detection.depth_m < obstacle_depth_min_m_ ||
      detection.depth_m > cone_depth_max_m_)
    {
      return false;
    }

    double vehicle_x = 0.0;
    double vehicle_y = 0.0;
    double vehicle_z = 0.0;
    if (!colorDetectionDepthToVehiclePoint(detection, vehicle_x, vehicle_y, vehicle_z)) {
      return false;
    }

    pose.position.x = vehicle_x;
    pose.position.y = vehicle_y;
    (void)vehicle_z;
    pose.position.z = 0.0;
    pose.orientation.w = 1.0;
    return true;
  }

  bool obstacleDetectionToMapPose(
    const std_msgs::msg::Header & header,
    const std::vector<perception_msgs::msg::Detection> & detections,
    geometry_msgs::msg::Pose & pose)
  {
    bool found = false;
    geometry_msgs::msg::Pose best_pose;
    double best_forward = std::numeric_limits<double>::infinity();

    for (const auto & detection : detections) {
      if (detection.class_id != 1) {
        continue;
      }
      if (!std::isfinite(detection.depth_m) ||
        detection.depth_m < obstacle_depth_min_m_ ||
        detection.depth_m > obstacle_depth_max_m_)
      {
        continue;
      }

      double vehicle_x = 0.0;
      double vehicle_y = 0.0;
      double vehicle_z = 0.0;
      if (!colorDetectionDepthToVehiclePoint(detection, vehicle_x, vehicle_y, vehicle_z)) {
        continue;
      }

      geometry_msgs::msg::PoseStamped vehicle_pose;
      vehicle_pose.header = header;
      vehicle_pose.header.frame_id = vehicle_frame_;
      vehicle_pose.pose.position.x = vehicle_x;
      vehicle_pose.pose.position.y = vehicle_y;
      vehicle_pose.pose.position.z = vehicle_z;
      vehicle_pose.pose.orientation.w = 1.0;

      geometry_msgs::msg::PoseStamped map_pose;
      if (!transformPose(vehicle_pose, map_pose)) {
        continue;
      }
      if (vehicle_x < best_forward) {
        best_forward = vehicle_x;
        best_pose = map_pose.pose;
        best_pose.position.z = 0.0;
        best_pose.orientation.w = 1.0;
        found = true;
      }
    }

    if (!found) {
      return false;
    }
    pose = best_pose;
    return true;
  }

  bool depthForegroundObstacleToMapPose(
    const std_msgs::msg::Header & header,
    const std::vector<perception_msgs::msg::Detection> & detections,
    geometry_msgs::msg::Pose & pose)
  {
    if (latest_depth_image_.empty() || !mapPriorReady()) {
      return false;
    }

    cv::Mat lane_mask;
    cv::Mat depth_min_image;
    cv::Mat depth_max_image;
    std::vector<ProjectedMapSample> samples;
    if (!buildRightLaneDepthGate(
        header, latest_depth_image_.size(), lane_mask, depth_min_image, depth_max_image, samples) ||
      lane_mask.empty() || samples.empty())
    {
      return false;
    }

    cv::Mat foreground = cv::Mat::zeros(latest_depth_image_.size(), CV_8UC1);
    for (int row = 0; row < latest_depth_image_.rows; ++row) {
      const auto * mask_row = lane_mask.ptr<uint8_t>(row);
      const auto * max_row = depth_max_image.ptr<float>(row);
      auto * foreground_row = foreground.ptr<uint8_t>(row);
      for (int col = 0; col < latest_depth_image_.cols; ++col) {
        if (mask_row[col] == 0 || !std::isfinite(max_row[col])) {
          continue;
        }

        const double measured_depth_m = depthMetersAt(row, col);
        if (measured_depth_m < obstacle_depth_min_m_ ||
          measured_depth_m > obstacle_depth_max_m_)
        {
          continue;
        }

        double ground_x = 0.0;
        double ground_y = 0.0;
        if (!depthPixelToVehicleGround(row, col, ground_x, ground_y)) {
          continue;
        }

        // A right-lane pixel whose measured depth is significantly shorter
        // than the ground intersection is an above-ground object candidate.
        const double expected_ground_depth_m = vehicleGroundToCameraDepth(ground_x, ground_y);
        if (!std::isfinite(expected_ground_depth_m)) {
          continue;
        }
        if (measured_depth_m + depth_only_obstacle_foreground_margin_m_ >=
          expected_ground_depth_m)
        {
          continue;
        }
        if (measured_depth_m > static_cast<double>(max_row[col]) +
          obstacle_depth_interval_margin_m_)
        {
          continue;
        }
        foreground_row[col] = 255;
      }
    }

    const int kernel_size = obstacle_cluster_morph_kernel_ % 2 == 0
      ? obstacle_cluster_morph_kernel_ + 1
      : obstacle_cluster_morph_kernel_;
    if (kernel_size >= 3) {
      const auto kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(kernel_size, kernel_size));
      cv::morphologyEx(foreground, foreground, cv::MORPH_OPEN, kernel);
      cv::morphologyEx(foreground, foreground, cv::MORPH_CLOSE, kernel);
    }

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int label_count = cv::connectedComponentsWithStats(
      foreground, labels, stats, centroids, 8, CV_32S);
    if (label_count <= 1) {
      return false;
    }

    std::vector<ObstacleClusterCandidate> candidates;
    candidates.reserve(static_cast<std::size_t>(std::max(0, label_count - 1)));
    const int min_pixels = std::max(obstacle_cluster_min_pixels_, depth_only_obstacle_min_pixels_);
    for (int label = 1; label < label_count; ++label) {
      const int pixel_count = stats.at<int>(label, cv::CC_STAT_AREA);
      if (pixel_count < min_pixels) {
        continue;
      }

      const cv::Rect bbox(
        stats.at<int>(label, cv::CC_STAT_LEFT),
        stats.at<int>(label, cv::CC_STAT_TOP),
        stats.at<int>(label, cv::CC_STAT_WIDTH),
        stats.at<int>(label, cv::CC_STAT_HEIGHT));
      std::vector<cv::Point3d> points;
      points.reserve(static_cast<std::size_t>(pixel_count));
      for (int row = bbox.y; row < bbox.y + bbox.height; ++row) {
        const auto * label_row = labels.ptr<int>(row);
        for (int col = bbox.x; col < bbox.x + bbox.width; ++col) {
          if (label_row[col] != label) {
            continue;
          }
          const double measured_depth_m = depthMetersAt(row, col);
          double vehicle_x = 0.0;
          double vehicle_y = 0.0;
          double vehicle_z = 0.0;
          if (depthPixelToVehiclePoint(row, col, measured_depth_m, vehicle_x, vehicle_y, vehicle_z)) {
            points.emplace_back(vehicle_x, vehicle_y, vehicle_z);
          }
        }
      }
      if (static_cast<int>(points.size()) < min_pixels) {
        continue;
      }

      std::sort(points.begin(), points.end(), [](const auto & lhs, const auto & rhs) {
          return lhs.x < rhs.x;
        });
      const std::size_t robust_count = std::max<std::size_t>(
        1, std::min(points.size(), std::max<std::size_t>(5, points.size() / 4)));
      double sum_x = 0.0;
      double sum_y = 0.0;
      double sum_z = 0.0;
      for (std::size_t index = 0; index < robust_count; ++index) {
        sum_x += points[index].x;
        sum_y += points[index].y;
        sum_z += points[index].z;
      }

      geometry_msgs::msg::PoseStamped vehicle_pose;
      vehicle_pose.header = header;
      vehicle_pose.header.frame_id = vehicle_frame_;
      vehicle_pose.pose.position.x = sum_x / static_cast<double>(robust_count);
      vehicle_pose.pose.position.y = sum_y / static_cast<double>(robust_count);
      vehicle_pose.pose.position.z = sum_z / static_cast<double>(robust_count);
      vehicle_pose.pose.orientation.w = 1.0;

      geometry_msgs::msg::PoseStamped map_pose;
      if (!transformPose(vehicle_pose, map_pose)) {
        continue;
      }

      ObstacleClusterCandidate candidate;
      candidate.pose = map_pose.pose;
      candidate.pose.position.z = 0.0;
      candidate.pose.orientation.w = 1.0;
      candidate.bbox = bbox;
      candidate.centroid = cv::Point2d(
        centroids.at<double>(label, 0), centroids.at<double>(label, 1));
      candidate.pixels = static_cast<int>(points.size());
      candidate.vehicle_x = vehicle_pose.pose.position.x;
      associateClusterWithDetections(candidate, detections);
      candidates.push_back(candidate);
    }

    if (candidates.empty()) {
      return false;
    }

    std::sort(candidates.begin(), candidates.end(), [](const auto & lhs, const auto & rhs) {
        if (lhs.associated_obstacle != rhs.associated_obstacle) {
          return lhs.associated_obstacle;
        }
        if (std::abs(lhs.vehicle_x - rhs.vehicle_x) > 1e-3) {
          return lhs.vehicle_x < rhs.vehicle_x;
        }
        return lhs.pixels > rhs.pixels;
      });

    const bool has_obstacle_detection = anyObstacleDetection(detections);
    const bool has_cone_detection = anyConeDetection(detections);
    const int max_count = std::max(1, obstacle_cluster_max_count_);
    const int consider_count = std::min(max_count, static_cast<int>(candidates.size()));
    const ObstacleClusterCandidate * selected = nullptr;
    for (int index = 0; index < consider_count; ++index) {
      const auto & candidate = candidates[static_cast<std::size_t>(index)];
      if (candidate.associated_cone) {
        continue;
      }
      if (candidate.associated_obstacle ||
        (enable_depth_only_forward_obstacle_ && (has_obstacle_detection || !has_cone_detection)))
      {
        selected = &candidate;
        break;
      }
    }
    if (selected == nullptr) {
      return false;
    }

    pose.position.x = selected->pose.position.x;
    pose.position.y = selected->pose.position.y;
    pose.position.z = 0.0;
    pose.orientation.w = 1.0;
    return true;
  }

  void associateClusterWithDetections(
    ObstacleClusterCandidate & candidate,
    const std::vector<perception_msgs::msg::Detection> & detections) const
  {
    if (!depth_aligned_to_color_) {
      return;
    }
    if (latest_depth_image_.cols <= 0 || latest_depth_image_.rows <= 0) {
      return;
    }
    const double color_u = candidate.centroid.x;
    const double color_v = candidate.centroid.y;
    for (const auto & detection : detections) {
      const double x_min = detection.center_u_px - 0.5 * detection.width;
      const double x_max = detection.center_u_px + 0.5 * detection.width;
      const double y_min = detection.center_v_px - 0.5 * detection.height;
      const double y_max = detection.center_v_px + 0.5 * detection.height;
      const double dx = std::max({x_min - color_u, 0.0, color_u - x_max});
      const double dy = std::max({y_min - color_v, 0.0, color_v - y_max});
      const double distance_px = std::hypot(dx, dy);
      if (distance_px > yolo_cluster_iou_or_pixel_gate_) {
        continue;
      }
      if (detection.class_id == 0) {
        candidate.associated_cone = true;
      } else if (detection.class_id == 1) {
        candidate.associated_obstacle = true;
      }
    }
  }

  bool anyConeDetection(const std::vector<perception_msgs::msg::Detection> & detections) const
  {
    return std::any_of(detections.begin(), detections.end(), [](const auto & detection) {
        return detection.class_id == 0;
      });
  }

  bool anyObstacleDetection(const std::vector<perception_msgs::msg::Detection> & detections) const
  {
    return std::any_of(detections.begin(), detections.end(), [](const auto & detection) {
        return detection.class_id == 1;
      });
  }

  double depthMetersAt(int row, int col) const
  {
    if (latest_depth_image_.type() == CV_16UC1) {
      return static_cast<double>(latest_depth_image_.at<uint16_t>(row, col)) / 1000.0;
    }
    if (latest_depth_image_.type() == CV_32FC1) {
      return static_cast<double>(latest_depth_image_.at<float>(row, col));
    }
    return std::numeric_limits<double>::quiet_NaN();
  }

  bool colorDetectionDepthToVehiclePoint(
    const perception_msgs::msg::Detection & detection,
    double & x,
    double & y,
    double & z) const
  {
    // Use YOLO bbox centerline angle in the color optical frame plus the
    // measured bbox depth. The static transform is extracted from mybag0519
    // /tf_static:
    // vehicle_rear_axle -> vehicle_front_axle -> camera_front_link ->
    // camera_front_color_frame -> camera_front_color_optical_frame.
    // This deliberately does not use the bbox bottom ground homography.
    constexpr double fx = 642.2431030273438;
    constexpr double fy = 641.6702270507812;
    constexpr double cx = 648.546630859375;
    constexpr double cy = 359.7590637207031;
    constexpr double c_x = 0.2976023787856;
    constexpr double c_y = 0.0001135465771746;
    constexpr double c_z = 0.1348319451209;
    constexpr double r00 = 0.002992744244174;
    constexpr double r01 = -0.0006763565679012;
    constexpr double r02 = 0.9999952930008;
    constexpr double r10 = -0.9844363178704;
    constexpr double r11 = 0.1757149443567;
    constexpr double r12 = 0.003065026507833;
    constexpr double r20 = -0.1757161903174;
    constexpr double r21 = -0.9844408569698;
    constexpr double r22 = -0.0001399600809334;

    const double depth_m = detection.depth_m;
    if (!std::isfinite(depth_m) || depth_m <= 0.0) {
      return false;
    }
    const double u = detection.center_u_px;
    const double v = detection.center_v_px;
    if (!std::isfinite(u) || !std::isfinite(v)) {
      return false;
    }

    const double camera_x = (u - cx) / fx * depth_m;
    const double camera_y = (v - cy) / fy * depth_m;
    const double camera_z = depth_m;
    x = c_x + r00 * camera_x + r01 * camera_y + r02 * camera_z;
    y = c_y + r10 * camera_x + r11 * camera_y + r12 * camera_z;
    z = c_z + r20 * camera_x + r21 * camera_y + r22 * camera_z;
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && x > 0.05;
  }

  bool buildRightLaneDepthGate(
    const std_msgs::msg::Header & header,
    const cv::Size & depth_size,
    cv::Mat & mask,
    cv::Mat & depth_min_image,
    cv::Mat & depth_max_image,
    std::vector<ProjectedMapSample> & samples)
  {
    mask = cv::Mat::zeros(depth_size, CV_8UC1);
    depth_min_image = cv::Mat(depth_size, CV_32FC1, cv::Scalar(std::numeric_limits<float>::infinity()));
    depth_max_image = cv::Mat(depth_size, CV_32FC1, cv::Scalar(-std::numeric_limits<float>::infinity()));
    samples.clear();
    if (depth_size.width <= 0 || depth_size.height <= 0) {
      return false;
    }

    nav_msgs::msg::Path map_left;
    nav_msgs::msg::Path map_right;
    nav_msgs::msg::Path map_divider;
    if (!localMapBoundaryPaths(header, map_left, map_right, map_divider) ||
      map_right.poses.size() < 2 || map_divider.poses.size() != map_right.poses.size())
    {
      return false;
    }

    std::vector<cv::Point> right_pixels;
    std::vector<cv::Point> divider_pixels;
    right_pixels.reserve(map_right.poses.size());
    divider_pixels.reserve(map_divider.poses.size());
    samples.reserve(map_right.poses.size());

    for (std::size_t index = 0; index < map_right.poses.size(); ++index) {
      cv::Point right_pixel;
      cv::Point divider_pixel;
      double unused_depth = 0.0;
      if (!mapPoseToDepthPixelAndRange(map_right.poses[index], depth_size, right_pixel, unused_depth) ||
        !mapPoseToDepthPixelAndRange(map_divider.poses[index], depth_size, divider_pixel, unused_depth))
      {
        continue;
      }
      right_pixels.push_back(right_pixel);
      divider_pixels.push_back(divider_pixel);

      const auto & right = map_right.poses[index].pose.position;
      const auto & divider = map_divider.poses[index].pose.position;
      geometry_msgs::msg::PoseStamped center_pose;
      center_pose.header = header;
      center_pose.header.frame_id = map_frame_;
      center_pose.pose.position.x = 0.5 * (right.x + divider.x);
      center_pose.pose.position.y = 0.5 * (right.y + divider.y);
      center_pose.pose.orientation.w = 1.0;
      cv::Point center_pixel;
      double center_depth = 0.0;
      if (mapPoseToDepthPixelAndRange(center_pose, depth_size, center_pixel, center_depth)) {
        double forward_m = 0.0;
        (void)forwardCoordinateInVehicle(center_pose, forward_m);
        samples.push_back(
          {{center_pose.pose.position.x, center_pose.pose.position.y}, center_pixel, forward_m});
      }

      constexpr int kLateralSamples = 9;
      for (int lateral_index = 0; lateral_index < kLateralSamples; ++lateral_index) {
        const double ratio =
          static_cast<double>(lateral_index) / static_cast<double>(kLateralSamples - 1);
        geometry_msgs::msg::PoseStamped lane_pose;
        lane_pose.header = header;
        lane_pose.header.frame_id = map_frame_;
        lane_pose.pose.position.x = (1.0 - ratio) * right.x + ratio * divider.x;
        lane_pose.pose.position.y = (1.0 - ratio) * right.y + ratio * divider.y;
        lane_pose.pose.orientation.w = 1.0;
        cv::Point pixel;
        double depth_m = 0.0;
        if (mapPoseToDepthPixelAndRange(lane_pose, depth_size, pixel, depth_m)) {
          updateDepthIntervalImages(pixel, depth_m, depth_min_image, depth_max_image);
        }
      }
    }

    if (right_pixels.size() < 2 || divider_pixels.size() < 2 || samples.empty()) {
      return false;
    }

    std::vector<cv::Point> polygon;
    polygon.reserve(right_pixels.size() + divider_pixels.size());
    polygon.insert(polygon.end(), right_pixels.begin(), right_pixels.end());
    polygon.insert(polygon.end(), divider_pixels.rbegin(), divider_pixels.rend());
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));
    cv::Mat finite_gate = cv::Mat::zeros(depth_size, CV_8UC1);
    for (int row = 0; row < depth_size.height; ++row) {
      const auto * min_row = depth_min_image.ptr<float>(row);
      const auto * max_row = depth_max_image.ptr<float>(row);
      auto * gate_row = finite_gate.ptr<uint8_t>(row);
      for (int col = 0; col < depth_size.width; ++col) {
        if (std::isfinite(min_row[col]) && std::isfinite(max_row[col])) {
          gate_row[col] = 255;
        }
      }
    }
    cv::bitwise_and(mask, finite_gate, mask);
    return cv::countNonZero(mask) > 0;
  }

  void updateDepthIntervalImages(
    const cv::Point & pixel,
    double depth_m,
    cv::Mat & depth_min_image,
    cv::Mat & depth_max_image)
  {
    if (!std::isfinite(depth_m)) {
      return;
    }
    const int radius = std::max(1, obstacle_depth_projection_radius_px_);
    const int x_min = std::max(0, pixel.x - radius);
    const int x_max = std::min(depth_min_image.cols - 1, pixel.x + radius);
    const int y_min = std::max(0, pixel.y - radius);
    const int y_max = std::min(depth_min_image.rows - 1, pixel.y + radius);
    for (int row = y_min; row <= y_max; ++row) {
      auto * min_row = depth_min_image.ptr<float>(row);
      auto * max_row = depth_max_image.ptr<float>(row);
      for (int col = x_min; col <= x_max; ++col) {
        const double distance_px = std::hypot(
          static_cast<double>(col - pixel.x), static_cast<double>(row - pixel.y));
        if (distance_px > static_cast<double>(radius)) {
          continue;
        }
        min_row[col] = std::min(min_row[col], static_cast<float>(depth_m));
        max_row[col] = std::max(max_row[col], static_cast<float>(depth_m));
      }
    }
  }

  bool mapPoseToDepthPixelAndRange(
    const geometry_msgs::msg::PoseStamped & map_pose,
    const cv::Size & depth_size,
    cv::Point & pixel,
    double & depth_m)
  {
    geometry_msgs::msg::PoseStamped vehicle_pose;
    if (!transformPoseToFrame(map_pose, vehicle_frame_, vehicle_pose)) {
      return false;
    }
    const double x = vehicle_pose.pose.position.x;
    const double y = vehicle_pose.pose.position.y;
    if (!std::isfinite(x) || !std::isfinite(y) || x <= 0.05) {
      return false;
    }
    depth_m = vehicleGroundToCameraDepth(x, y);
    if (!std::isfinite(depth_m)) {
      return false;
    }

    return vehicleGroundToDepthPixel(x, y, depth_size, pixel);
  }

  bool vehicleGroundToColorPixel(double x, double y, double & u, double & v) const
  {
    // Same homography as kal_perception::H_GROUND_TO_IMG. It maps
    // vehicle_rear_axle ground coordinates (x forward, y left) to raw color
    // image pixels (u column, v row).
    const double h00 = 640.43;
    const double h01 = -640.879;
    const double h02 = -133.371;
    const double h10 = 244.946;
    const double h11 = 0.325923;
    const double h12 = 100.862;
    const double h20 = 0.985321;
    const double h21 = 0.00210109;
    const double h22 = -0.205221;
    const double denom = h20 * x + h21 * y + h22;
    if (std::abs(denom) <= 1e-9) {
      return false;
    }
    u = (h00 * x + h01 * y + h02) / denom;
    v = (h10 * x + h11 * y + h12) / denom;
    return std::isfinite(u) && std::isfinite(v);
  }

  double vehicleGroundToCameraDepth(double x, double y) const
  {
    // Z-depth in camera_front_depth_optical_frame. The static transform chain
    // is extracted from mybag0519 /tf_static:
    // vehicle_rear_axle -> vehicle_front_axle -> camera_front_link ->
    // camera_front_depth_frame -> camera_front_depth_optical_frame.
    // For a ground point (x, y, z=0) in vehicle_rear_axle coordinates,
    // camera_z ~= x - 0.2385 m. This avoids raw-depth/color-image scaling.
    constexpr double r31 = 1.0;
    constexpr double r32 = -3.56161178e-11;
    constexpr double tz = -0.2385;
    const double depth_m = r31 * x + r32 * y + tz;
    return depth_m > 0.0 ? depth_m : std::numeric_limits<double>::quiet_NaN();
  }

  bool depthPixelIntrinsics(double & fx, double & fy, double & cx, double & cy) const
  {
    if (depth_aligned_to_color_) {
      fx = 642.2431030273438;
      fy = 641.6702270507812;
      cx = 648.546630859375;
      cy = 359.7590637207031;
      return latest_depth_image_.empty() ||
             (latest_depth_image_.cols == 1280 && latest_depth_image_.rows == 720);
    }
    fx = 437.2070617675781;
    fy = 437.2070617675781;
    cx = 430.8087463378906;
    cy = 251.06884765625;
    return latest_depth_image_.empty() ||
           (latest_depth_image_.cols == 848 && latest_depth_image_.rows == 480);
  }

  bool vehicleGroundToDepthPixel(
    double x,
    double y,
    const cv::Size & depth_size,
    cv::Point & pixel) const
  {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    if (!depthPixelIntrinsics(fx, fy, cx, cy)) {
      return false;
    }

    // camera_front_depth_optical_frame <- vehicle_rear_axle, extracted once
    // from /tf_static. Rows are camera optical x/right, y/down, z/forward.
    constexpr double r00 = -2.22044605e-16;
    constexpr double r01 = -0.9848077530286;
    constexpr double r10 = 2.05103434e-10;
    constexpr double r11 = 0.1736481775740;
    constexpr double r20 = 1.0;
    constexpr double r21 = -3.56161178e-11;
    constexpr double tx = 0.02344250447249;
    constexpr double ty = 0.1329490466589;
    constexpr double tz = -0.2385;

    const double camera_x = r00 * x + r01 * y + tx;
    const double camera_y = r10 * x + r11 * y + ty;
    const double camera_z = r20 * x + r21 * y + tz;
    if (!std::isfinite(camera_z) || camera_z <= 1e-6) {
      return false;
    }

    const int u = static_cast<int>(std::lround(fx * camera_x / camera_z + cx));
    const int v = static_cast<int>(std::lround(fy * camera_y / camera_z + cy));
    if (u < 0 || u >= depth_size.width || v < 0 || v >= depth_size.height) {
      return false;
    }
    pixel = cv::Point(u, v);
    return true;
  }

  bool depthPixelToVehicleGround(int row, int col, double & x, double & y) const
  {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    if (!depthPixelIntrinsics(fx, fy, cx, cy)) {
      return false;
    }
    const double u = static_cast<double>(col) + 0.5;
    const double v = static_cast<double>(row) + 0.5;
    const double ray_x = (u - cx) / fx;
    const double ray_y = (v - cy) / fy;
    constexpr double c_x = 0.2385;
    constexpr double c_y = 0.0;
    constexpr double c_z = 0.135;
    // vehicle_rear_axle <- camera_front_depth_optical_frame, extracted once
    // from /tf_static. Columns are camera optical x/right, y/down, z/forward
    // expressed in vehicle coordinates.
    constexpr double r00 = -2.22044605e-16;
    constexpr double r01 = 2.05103434e-10;
    constexpr double r02 = 1.0;
    constexpr double r10 = -0.9848077530286;
    constexpr double r11 = 0.1736481775740;
    constexpr double r12 = -3.56161178e-11;
    constexpr double r20 = -0.1736481775740;
    constexpr double r21 = -0.9848077530286;
    constexpr double r22 = 2.01987444e-10;
    const double dir_x = r00 * ray_x + r01 * ray_y + r02;
    const double dir_y = r10 * ray_x + r11 * ray_y + r12;
    const double dir_z = r20 * ray_x + r21 * ray_y + r22;
    if (std::abs(dir_z) <= 1e-9) {
      return false;
    }
    const double t = -c_z / dir_z;
    if (t <= 0.0) {
      return false;
    }
    x = c_x + t * dir_x;
    y = c_y + t * dir_y;
    return std::isfinite(x) && std::isfinite(y) && x > 0.05;
  }

  bool depthPixelToVehiclePoint(
    int row,
    int col,
    double depth_m,
    double & x,
    double & y,
    double & z) const
  {
    if (!std::isfinite(depth_m) || depth_m <= 0.0 ||
      latest_depth_image_.cols <= 0 || latest_depth_image_.rows <= 0)
    {
      return false;
    }

    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    if (!depthPixelIntrinsics(fx, fy, cx, cy) || fx <= 1e-9 || fy <= 1e-9) {
      return false;
    }

    const double u = static_cast<double>(col) + 0.5;
    const double v = static_cast<double>(row) + 0.5;
    const double camera_x = (u - cx) / fx * depth_m;
    const double camera_y = (v - cy) / fy * depth_m;
    const double camera_z = depth_m;

    constexpr double c_x = 0.2385;
    constexpr double c_y = 0.0;
    constexpr double c_z = 0.135;
    constexpr double r00 = -2.22044605e-16;
    constexpr double r01 = 2.05103434e-10;
    constexpr double r02 = 1.0;
    constexpr double r10 = -0.9848077530286;
    constexpr double r11 = 0.1736481775740;
    constexpr double r12 = -3.56161178e-11;
    constexpr double r20 = -0.1736481775740;
    constexpr double r21 = -0.9848077530286;
    constexpr double r22 = 2.01987444e-10;

    x = c_x + r00 * camera_x + r01 * camera_y + r02 * camera_z;
    y = c_y + r10 * camera_x + r11 * camera_y + r12 * camera_z;
    z = c_z + r20 * camera_x + r21 * camera_y + r22 * camera_z;
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
  }

  bool colorPixelToVehicleGround(double u, double v, double & x, double & y) const
  {
    // Inverse of vehicleGroundToColorPixel().
    const cv::Matx33d h(
      640.43, -640.879, -133.371,
      244.946, 0.325923, 100.862,
      0.985321, 0.00210109, -0.205221);
    const cv::Vec3d ground = h.inv() * cv::Vec3d(u, v, 1.0);
    if (std::abs(ground[2]) <= 1e-9) {
      return false;
    }
    x = ground[0] / ground[2];
    y = ground[1] / ground[2];
    return std::isfinite(x) && std::isfinite(y) && x > 0.05;
  }

  nav_msgs::msg::Path midpointPath(
    const nav_msgs::msg::Path & left,
    const nav_msgs::msg::Path & right,
    const std_msgs::msg::Header & header)
  {
    nav_msgs::msg::Path divider;
    divider.header = header;
    divider.header.frame_id = map_frame_;
    const std::size_t count = std::min(left.poses.size(), right.poses.size());
    divider.poses.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header = divider.header;
      pose.pose.position.x = 0.5 * (left.poses[index].pose.position.x + right.poses[index].pose.position.x);
      pose.pose.position.y = 0.5 * (left.poses[index].pose.position.y + right.poses[index].pose.position.y);
      pose.pose.position.z = 0.5 * (left.poses[index].pose.position.z + right.poses[index].pose.position.z);
      pose.pose.orientation.w = 1.0;
      divider.poses.push_back(pose);
    }
    for (std::size_t index = 0; index < divider.poses.size(); ++index) {
      const double yaw = pathYaw(divider, index);
      divider.poses[index].pose.orientation.z = std::sin(0.5 * yaw);
      divider.poses[index].pose.orientation.w = std::cos(0.5 * yaw);
    }
    return divider;
  }

  void publishSelectedBoundaries(
    const nav_msgs::msg::Path & observed_left,
    const nav_msgs::msg::Path & observed_right,
    const std_msgs::msg::Header & header)
  {
    nav_msgs::msg::Path left = observed_left;
    nav_msgs::msg::Path right = observed_right;
    nav_msgs::msg::Path map_left;
    nav_msgs::msg::Path map_right;
    nav_msgs::msg::Path map_divider;
    bool using_map_boundaries = false;
    if (mapPriorReady() && localMapBoundaryPaths(header, map_left, map_right, map_divider) &&
      (map_only_mode_ || !observationsAgreeWithMap(observed_left, observed_right)))
    {
      left = map_left;
      right = map_right;
      using_map_boundaries = true;
    }
    auto divider = using_map_boundaries ? map_divider : midpointPath(left, right, header);
    left_boundary_pub_->publish(left);
    right_boundary_pub_->publish(right);
    divider_pub_->publish(divider);
  }

  bool publishMapPriorLanesIfAvailable(
    const nav_msgs::msg::Path & observed_left,
    const nav_msgs::msg::Path & observed_right,
    const std_msgs::msg::Header & header)
  {
    if (!mapPriorReady()) {
      return false;
    }

    nav_msgs::msg::Path map_left;
    nav_msgs::msg::Path map_right;
    nav_msgs::msg::Path map_divider;
    if (!localMapBoundaryPaths(header, map_left, map_right, map_divider)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Map prior is loaded but no local map boundary could be selected.");
      return false;
    }

    nav_msgs::msg::Path selected_left = map_left;
    nav_msgs::msg::Path selected_right = map_right;
    nav_msgs::msg::Path divider = map_divider;
    const bool observation_ok = !map_only_mode_ && observationsAgreeWithMap(observed_left, observed_right);
    if (observation_ok) {
      selected_left = observed_left;
      selected_right = observed_right;
      divider = midpointPath(selected_left, selected_right, header);
    }

    nav_msgs::msg::Path right_lane = midpointPath(selected_right, divider, header);
    right_lane = normalizeLanePath(right_lane);
    nav_msgs::msg::Path left_lane = midpointPath(selected_left, divider, header);
    left_lane = normalizeLanePath(left_lane);

    if (right_lane.poses.empty()) {
      return false;
    }

    last_right_lane_ = right_lane;
    last_left_lane_ = left_lane;
    last_lane_detection_time_ = now();
    consecutive_valid_lane_frames_ = std::max(1, min_valid_lane_frames_);
    right_lane_pub_->publish(right_lane);
    left_lane_pub_->publish(left_lane);
    RCLCPP_DEBUG(
      get_logger(), "Map prior lane output: observation_ok=%s right_points=%zu",
      observation_ok ? "true" : "false", right_lane.poses.size());
    return true;
  }

  bool observationsAgreeWithMap(
    const nav_msgs::msg::Path & observed_left,
    const nav_msgs::msg::Path & observed_right)
  {
    if (!mapPriorReady()) {
      return true;
    }
    nav_msgs::msg::Path map_left;
    nav_msgs::msg::Path map_right;
    nav_msgs::msg::Path map_divider;
    if (!localMapBoundaryPaths(observed_left.header, map_left, map_right, map_divider)) {
      return false;
    }
    const auto divider_points = pathToPoints(map_divider);
    const int left_support = boundarySupportCount(observed_left, pathToPoints(map_left), divider_points);
    const int right_support = boundarySupportCount(observed_right, pathToPoints(map_right), divider_points);
    const bool ok =
      left_support >= min_map_boundary_support_points_ &&
      right_support >= min_map_boundary_support_points_;
    RCLCPP_DEBUG(
      get_logger(), "Map prior support: left=%d right=%d min=%d ok=%s",
      left_support, right_support, min_map_boundary_support_points_, ok ? "true" : "false");
    return ok;
  }

  int boundarySupportCount(
    const nav_msgs::msg::Path & observed,
    const std::vector<Point2> & map_boundary,
    const std::vector<Point2> & map_divider) const
  {
    if (map_boundary.empty() || map_boundary.size() != map_divider.size()) {
      return 0;
    }

    int count = 0;
    for (const auto & pose : observed.poses) {
      if (isBoundaryPointInsideGate(pose.pose.position, map_boundary, map_divider)) {
        ++count;
      }
    }
    return count;
  }

  bool isBoundaryPointInsideGate(
    const geometry_msgs::msg::Point & observed,
    const std::vector<Point2> & map_boundary,
    const std::vector<Point2> & map_divider) const
  {
    std::size_t nearest_index = 0;
    double best_distance = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < map_boundary.size(); ++index) {
      const double distance =
        std::hypot(observed.x - map_boundary[index].x, observed.y - map_boundary[index].y);
      if (distance < best_distance) {
        best_distance = distance;
        nearest_index = index;
      }
    }

    const auto & boundary = map_boundary[nearest_index];
    const auto & divider = map_divider[nearest_index];
    const double inward_x = divider.x - boundary.x;
    const double inward_y = divider.y - boundary.y;
    const double inward_norm = std::hypot(inward_x, inward_y);
    if (inward_norm <= 1e-6) {
      return false;
    }

    const double signed_inward =
      ((observed.x - boundary.x) * inward_x + (observed.y - boundary.y) * inward_y) /
      inward_norm;

    // Outside of the physical track boundary gets zero tolerance. A small epsilon avoids
    // rejecting points due only to floating point noise.
    constexpr double kOutsideEpsilonM = 1e-3;
    if (signed_inward < -kOutsideEpsilonM) {
      return false;
    }

    return signed_inward <= map_boundary_gate_m_;
  }

  std::vector<Point2> pathToPoints(const nav_msgs::msg::Path & path) const
  {
    std::vector<Point2> points;
    points.reserve(path.poses.size());
    for (const auto & pose : path.poses) {
      points.push_back({pose.pose.position.x, pose.pose.position.y});
    }
    return points;
  }

  bool currentVehiclePose(
    const std_msgs::msg::Header & header,
    Point2 & position,
    double & yaw)
  {
    geometry_msgs::msg::PoseStamped vehicle_origin;
    vehicle_origin.header = header;
    vehicle_origin.header.frame_id = vehicle_frame_;
    vehicle_origin.pose.orientation.w = 1.0;

    geometry_msgs::msg::PoseStamped map_pose;
    if (!transformPose(vehicle_origin, map_pose)) {
      return false;
    }
    position = {map_pose.pose.position.x, map_pose.pose.position.y};
    yaw = tf2::getYaw(map_pose.pose.orientation);
    return std::isfinite(position.x) && std::isfinite(position.y) && std::isfinite(yaw);
  }

  double lateralSide(const Point2 & ego, double yaw, const Point2 & point) const
  {
    const double heading_x = std::cos(yaw);
    const double heading_y = std::sin(yaw);
    return heading_x * (point.y - ego.y) - heading_y * (point.x - ego.x);
  }

  bool initializeMapDirection(const Point2 & ego, double yaw)
  {
    if (map_direction_initialized_) {
      return true;
    }
    if (!mapPriorReady()) {
      return false;
    }

    std::size_t nearest_index = 0;
    double best_distance = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < map_centerline_.size(); ++index) {
      const double distance =
        std::hypot(map_centerline_[index].x - ego.x, map_centerline_[index].y - ego.y);
      if (distance < best_distance) {
        best_distance = distance;
        nearest_index = index;
      }
    }

    const double outer_side = lateralSide(ego, yaw, map_outer_boundary_[nearest_index]);
    const double inner_side = lateralSide(ego, yaw, map_inner_boundary_[nearest_index]);
    map_outer_is_right_ = outer_side < inner_side;
    const std::size_t previous_index =
      nearest_index == 0 ? map_centerline_.size() - 1 : nearest_index - 1;
    const std::size_t next_index = (nearest_index + 1) % map_centerline_.size();
    const double tangent_x = map_centerline_[next_index].x - map_centerline_[previous_index].x;
    const double tangent_y = map_centerline_[next_index].y - map_centerline_[previous_index].y;
    const double heading_dot = tangent_x * std::cos(yaw) + tangent_y * std::sin(yaw);
    map_index_forward_increasing_ = heading_dot >= 0.0;
    map_direction_initialized_ = true;
    buildMapRightLaneOccupancyGrid();
    RCLCPP_INFO(
      get_logger(),
      "Initialized map driving direction: %s boundary is vehicle-right, map index %s is forward "
      "(nearest_index=%zu, outer_side=%.3f, inner_side=%.3f, heading_dot=%.3f)",
      map_outer_is_right_ ? "outer" : "inner",
      map_index_forward_increasing_ ? "increasing" : "decreasing",
      nearest_index, outer_side, inner_side, heading_dot);
    return true;
  }

  bool localMapBoundaryPaths(
    const std_msgs::msg::Header & header,
    nav_msgs::msg::Path & left,
    nav_msgs::msg::Path & right,
    nav_msgs::msg::Path & divider)
  {
    left.header = header;
    left.header.frame_id = map_frame_;
    right.header = left.header;
    divider.header = left.header;
    if (!mapPriorReady() || map_outer_boundary_.size() != map_inner_boundary_.size()) {
      return false;
    }

    Point2 ego;
    double ego_yaw = 0.0;
    if (!currentVehiclePose(header, ego, ego_yaw)) {
      return false;
    }
    if (!initializeMapDirection(ego, ego_yaw)) {
      return false;
    }

    std::size_t nearest_index = 0;
    double best_distance = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < map_centerline_.size(); ++index) {
      const double distance =
        std::hypot(map_centerline_[index].x - ego.x, map_centerline_[index].y - ego.y);
      if (distance < best_distance) {
        best_distance = distance;
        nearest_index = index;
      }
    }

    const double max_arc_m = map_local_lookahead_m_ + 1.0;
    const double min_forward_m = -std::min(map_local_behind_m_, 0.05);
    double arc_m = 0.0;
    std::size_t previous_index = nearest_index;
    for (std::size_t step = 0; step < map_centerline_.size(); ++step) {
      const std::size_t index = map_index_forward_increasing_
        ? (nearest_index + step) % map_centerline_.size()
        : (nearest_index + map_centerline_.size() - step) % map_centerline_.size();
      if (step > 0) {
        arc_m += std::hypot(
          map_centerline_[index].x - map_centerline_[previous_index].x,
          map_centerline_[index].y - map_centerline_[previous_index].y);
      }
      previous_index = index;
      if (arc_m > max_arc_m) {
        break;
      }

      geometry_msgs::msg::PoseStamped center_pose;
      center_pose.header = header;
      center_pose.header.frame_id = map_frame_;
      center_pose.pose.position.x = map_centerline_[index].x;
      center_pose.pose.position.y = map_centerline_[index].y;
      center_pose.pose.orientation.w = 1.0;
      double forward_m = 0.0;
      if (!forwardCoordinateInVehicle(center_pose, forward_m)) {
        return false;
      }
      if (forward_m < min_forward_m || forward_m > map_local_lookahead_m_) {
        continue;
      }
      const auto & outer = map_outer_boundary_[index];
      const auto & inner = map_inner_boundary_[index];
      const Point2 left_point = map_outer_is_right_ ? inner : outer;
      const Point2 right_point = map_outer_is_right_ ? outer : inner;

      geometry_msgs::msg::PoseStamped left_pose;
      left_pose.header = left.header;
      left_pose.pose.position.x = left_point.x;
      left_pose.pose.position.y = left_point.y;
      left_pose.pose.orientation.w = 1.0;
      left.poses.push_back(left_pose);

      geometry_msgs::msg::PoseStamped right_pose;
      right_pose.header = right.header;
      right_pose.pose.position.x = right_point.x;
      right_pose.pose.position.y = right_point.y;
      right_pose.pose.orientation.w = 1.0;
      right.poses.push_back(right_pose);

      geometry_msgs::msg::PoseStamped divider_pose;
      divider_pose.header = divider.header;
      divider_pose.pose.position.x = map_centerline_[index].x;
      divider_pose.pose.position.y = map_centerline_[index].y;
      divider_pose.pose.orientation.w = 1.0;
      divider.poses.push_back(divider_pose);
    }

    for (std::size_t index = 0; index < left.poses.size(); ++index) {
      const double left_yaw = pathYaw(left, index);
      left.poses[index].pose.orientation.z = std::sin(0.5 * left_yaw);
      left.poses[index].pose.orientation.w = std::cos(0.5 * left_yaw);
      const double right_yaw = pathYaw(right, index);
      right.poses[index].pose.orientation.z = std::sin(0.5 * right_yaw);
      right.poses[index].pose.orientation.w = std::cos(0.5 * right_yaw);
      const double divider_yaw = pathYaw(divider, index);
      divider.poses[index].pose.orientation.z = std::sin(0.5 * divider_yaw);
      divider.poses[index].pose.orientation.w = std::cos(0.5 * divider_yaw);
    }
    return static_cast<int>(left.poses.size()) >= min_lane_points_ &&
           static_cast<int>(right.poses.size()) >= min_lane_points_ &&
           static_cast<int>(divider.poses.size()) >= min_lane_points_;
  }

  bool loadMapPrior(const std::string & csv_path)
  {
    if (csv_path.empty()) {
      RCLCPP_WARN(get_logger(), "map_prior_csv_path is empty.");
      return false;
    }

    std::ifstream file(csv_path);
    if (!file.is_open()) {
      RCLCPP_WARN(get_logger(), "Cannot open map prior CSV: %s", csv_path.c_str());
      return false;
    }

    std::string line;
    if (!std::getline(file, line)) {
      return false;
    }

    std::vector<Point2> outer;
    std::vector<Point2> inner;
    while (std::getline(file, line)) {
      std::stringstream stream(line);
      std::string boundary;
      std::string index;
      std::string x_text;
      std::string y_text;
      if (!std::getline(stream, boundary, ',') ||
        !std::getline(stream, index, ',') ||
        !std::getline(stream, x_text, ',') ||
        !std::getline(stream, y_text, ','))
      {
        continue;
      }
      try {
        Point2 point{std::stod(x_text), std::stod(y_text)};
        if (boundary == "outer_boundary") {
          outer.push_back(point);
        } else if (boundary == "inner_boundary") {
          inner.push_back(point);
        }
      } catch (const std::exception &) {
        continue;
      }
    }

    if (outer.size() < 2 || outer.size() != inner.size()) {
      RCLCPP_WARN(
        get_logger(), "Invalid map prior CSV: outer=%zu inner=%zu", outer.size(), inner.size());
      return false;
    }

    map_outer_boundary_ = std::move(outer);
    map_inner_boundary_ = std::move(inner);
    buildMapTrackPolygon();
    map_centerline_.clear();
    map_centerline_.reserve(map_outer_boundary_.size());
    for (std::size_t index = 0; index < map_outer_boundary_.size(); ++index) {
      map_centerline_.push_back(
        {0.5 * (map_outer_boundary_[index].x + map_inner_boundary_[index].x),
         0.5 * (map_outer_boundary_[index].y + map_inner_boundary_[index].y)});
    }
    RCLCPP_INFO(
      get_logger(),
      "Loaded map prior CSV: %s points=%zu gate=%.3f m (outer/inner physical boundaries)",
      csv_path.c_str(), map_centerline_.size(), map_boundary_gate_m_);
    return true;
  }

  void publishMapPriorDebug()
  {
    if (!mapPriorReady()) {
      return;
    }
    const auto stamp = now();
    auto outer = pointsToPath(map_outer_boundary_, map_frame_, stamp);
    auto inner = pointsToPath(map_inner_boundary_, map_frame_, stamp);
    auto divider = pointsToPath(map_centerline_, map_frame_, stamp);

    std::vector<Point2> inner_lane;
    std::vector<Point2> outer_lane;
    inner_lane.reserve(map_centerline_.size());
    outer_lane.reserve(map_centerline_.size());
    for (std::size_t index = 0; index < map_centerline_.size(); ++index) {
      inner_lane.push_back(
        {0.5 * (map_inner_boundary_[index].x + map_centerline_[index].x),
         0.5 * (map_inner_boundary_[index].y + map_centerline_[index].y)});
      outer_lane.push_back(
        {0.5 * (map_outer_boundary_[index].x + map_centerline_[index].x),
         0.5 * (map_outer_boundary_[index].y + map_centerline_[index].y)});
    }
    auto inner_lane_path = pointsToPath(inner_lane, map_frame_, stamp);
    auto outer_lane_path = pointsToPath(outer_lane, map_frame_, stamp);
    const bool outer_is_right = map_direction_initialized_ && map_outer_is_right_;
    auto right_lane = outer_is_right ? outer_lane_path : inner_lane_path;
    auto left_lane = outer_is_right ? inner_lane_path : outer_lane_path;
    if (map_direction_initialized_) {
      orientPathForward(right_lane, map_index_forward_increasing_);
      orientPathForward(left_lane, map_index_forward_increasing_);
    }

    map_prior_outer_pub_->publish(outer);
    map_prior_inner_pub_->publish(inner);
    map_prior_divider_pub_->publish(divider);
    map_prior_outer_lane_pub_->publish(outer_lane_path);
    map_prior_inner_lane_pub_->publish(inner_lane_path);
    if (map_direction_initialized_) {
      map_prior_right_lane_pub_->publish(right_lane);
      map_prior_left_lane_pub_->publish(left_lane);
    }
  }

  bool mapPriorReady() const
  {
    return use_map_prior_ && map_prior_loaded_ &&
           map_outer_boundary_.size() == map_inner_boundary_.size() &&
           map_outer_boundary_.size() == map_centerline_.size();
  }

  void buildMapTrackPolygon()
  {
    map_track_polygon_.clear();
    map_track_polygon_.reserve(map_outer_boundary_.size() + map_inner_boundary_.size());
    for (const auto & point : map_outer_boundary_) {
      map_track_polygon_.push_back(point);
    }
    for (auto it = map_inner_boundary_.rbegin(); it != map_inner_boundary_.rend(); ++it) {
      map_track_polygon_.push_back(*it);
    }
    buildOccupancyGrid(map_track_polygon_, map_track_occupancy_grid_);
  }

  bool isPointInsideMapTrackPolygon(const Point2 & point) const
  {
    if (map_track_polygon_.size() < 3) {
      return false;
    }

    bool inside = false;
    for (std::size_t i = 0, j = map_track_polygon_.size() - 1;
      i < map_track_polygon_.size();
      j = i++)
    {
      const auto & a = map_track_polygon_[i];
      const auto & b = map_track_polygon_[j];
      const bool crosses_y = (a.y > point.y) != (b.y > point.y);
      if (!crosses_y) {
        continue;
      }
      const double x_intersection =
        (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x;
      if (point.x < x_intersection) {
        inside = !inside;
      }
    }
    return inside;
  }

  void buildMapRightLaneOccupancyGrid()
  {
    map_right_lane_polygon_.clear();
    map_right_lane_occupancy_grid_ = OccupancyGrid2D{};
    if (!mapPriorReady() || !map_direction_initialized_) {
      return;
    }

    const auto & right_boundary = map_outer_is_right_ ? map_outer_boundary_ : map_inner_boundary_;
    map_right_lane_polygon_.reserve(right_boundary.size() + map_centerline_.size());
    for (const auto & point : right_boundary) {
      map_right_lane_polygon_.push_back(point);
    }
    for (auto it = map_centerline_.rbegin(); it != map_centerline_.rend(); ++it) {
      map_right_lane_polygon_.push_back(*it);
    }
    buildOccupancyGrid(map_right_lane_polygon_, map_right_lane_occupancy_grid_);
  }

  bool isPointInsidePolygon(const Point2 & point, const std::vector<Point2> & polygon) const
  {
    if (polygon.size() < 3) {
      return false;
    }

    bool inside = false;
    for (std::size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
      const auto & a = polygon[i];
      const auto & b = polygon[j];
      const bool crosses_y = (a.y > point.y) != (b.y > point.y);
      if (!crosses_y) {
        continue;
      }
      const double x_intersection =
        (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x;
      if (point.x < x_intersection) {
        inside = !inside;
      }
    }
    return inside;
  }

  void buildOccupancyGrid(
    const std::vector<Point2> & polygon,
    OccupancyGrid2D & grid) const
  {
    grid = OccupancyGrid2D{};
    if (polygon.size() < 3) {
      return;
    }

    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    for (const auto & point : polygon) {
      min_x = std::min(min_x, point.x);
      min_y = std::min(min_y, point.y);
      max_x = std::max(max_x, point.x);
      max_y = std::max(max_y, point.y);
    }

    const double resolution = std::max(0.01, map_track_occupancy_resolution_m_);
    const double padding = resolution;
    grid.origin_x = min_x - padding;
    grid.origin_y = min_y - padding;
    grid.resolution = resolution;
    grid.width =
      std::max(1, static_cast<int>(std::ceil((max_x - min_x + 2.0 * padding) / resolution)));
    grid.height =
      std::max(1, static_cast<int>(std::ceil((max_y - min_y + 2.0 * padding) / resolution)));
    grid.data.assign(
      static_cast<std::size_t>(grid.width) *
      static_cast<std::size_t>(grid.height),
      0u);

    for (int y = 0; y < grid.height; ++y) {
      for (int x = 0; x < grid.width; ++x) {
        const Point2 cell_center{
          grid.origin_x + (static_cast<double>(x) + 0.5) * resolution,
          grid.origin_y + (static_cast<double>(y) + 0.5) * resolution};
        if (isPointInsidePolygon(cell_center, polygon)) {
          grid.data[
            static_cast<std::size_t>(y) *
            static_cast<std::size_t>(grid.width) +
            static_cast<std::size_t>(x)] = 1u;
        }
      }
    }
  }

  void publishDetectionDebug()
  {
    std_msgs::msg::String msg;
    std::ostringstream stream;
    stream
      << "raw_obstacles=" << debug_raw_obstacles_
      << " transformed_obstacles=" << debug_transformed_obstacles_
      << " filtered_obstacles=" << debug_filtered_obstacles_
      << " selected_obstacles=" << debug_selected_obstacles_
      << " tracked_obstacles=" << debug_tracked_obstacles_
      << " raw_cones=" << debug_raw_cones_
      << " rail_a=" << debug_cone_rail_a_
      << " rail_b=" << debug_cone_rail_b_
      << " corridor_points=" << debug_corridor_points_
      << " corridor_valid=" << (debug_corridor_valid_ ? "true" : "false")
      << " rejected_reason=" << debug_rejected_reason_;
    msg.data = stream.str();
    detection_debug_pub_->publish(msg);
  }

  void publishObstacles(const geometry_msgs::msg::PoseArray & source)
  {
    debug_raw_obstacles_ = source.poses.size();
    auto measurements = transformPoseArray(source);
    debug_transformed_obstacles_ = measurements.poses.size();
    measurements = filterObstacleMeasurements(measurements);
    debug_filtered_obstacles_ = measurements.poses.size();
    measurements = selectSingleObstacleMeasurement(measurements);
    debug_selected_obstacles_ = measurements.poses.size();
    updateObstacleTracks(measurements);
    const auto tracked = trackedObstacles(source.header);
    debug_tracked_obstacles_ = tracked.poses.size();
    obstacles_pub_->publish(tracked);
  }

  void publishMapObstacles(const geometry_msgs::msg::PoseArray & source)
  {
    debug_raw_obstacles_ = source.poses.size();
    geometry_msgs::msg::PoseArray measurements = source;
    measurements.header.frame_id = map_frame_;
    debug_transformed_obstacles_ = measurements.poses.size();
    measurements = filterObstacleMeasurements(measurements);
    debug_filtered_obstacles_ = measurements.poses.size();
    measurements = selectSingleObstacleMeasurement(measurements);
    debug_selected_obstacles_ = measurements.poses.size();
    // Depth foreground already measures obstacle position in map frame. Do not
    // publish stale tracked obstacles here; otherwise a missed frame can keep a
    // vehicle-relative obstacle alive and make it appear to move with ego. The
    // planner latches the obstacle pose once avoidance is triggered.
    obstacle_tracks_.clear();
    debug_tracked_obstacles_ = measurements.poses.size();
    obstacles_pub_->publish(measurements);
  }

  geometry_msgs::msg::PoseArray filterObstacleMeasurements(
    const geometry_msgs::msg::PoseArray & measurements)
  {
    if (!filter_obstacles_by_right_lane_) {
      return measurements;
    }

    geometry_msgs::msg::PoseArray filtered;
    filtered.header = measurements.header;
    filtered.header.frame_id = map_frame_;
    for (const auto & pose : measurements.poses) {
      if (isObstacleInFilterRegion(pose, measurements.header)) {
        filtered.poses.push_back(pose);
      }
    }

    if (measurements.poses.size() != filtered.poses.size()) {
      RCLCPP_DEBUG(
        get_logger(), "Obstacle map occupancy filter kept %zu/%zu measurements",
        filtered.poses.size(), measurements.poses.size());
    }
    return filtered;
  }

  geometry_msgs::msg::PoseArray selectSingleObstacleMeasurement(
    const geometry_msgs::msg::PoseArray & measurements)
  {
    if (measurements.poses.size() <= 1) {
      return measurements;
    }

    geometry_msgs::msg::PoseArray selected;
    selected.header = measurements.header;
    selected.header.frame_id = map_frame_;

    std::size_t best_index = 0;
    double best_forward = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < measurements.poses.size(); ++index) {
      geometry_msgs::msg::PoseStamped stamped;
      stamped.header = measurements.header;
      stamped.header.frame_id = map_frame_;
      stamped.pose = measurements.poses[index];

      double forward_m = 0.0;
      if (forwardCoordinateInVehicle(stamped, forward_m) &&
        forward_m >= -std::max(0.0, obstacle_filter_behind_m_) &&
        forward_m < best_forward)
      {
        best_forward = forward_m;
        best_index = index;
      }
    }

    selected.poses.push_back(measurements.poses[best_index]);
    return selected;
  }

  bool isObstacleInFilterRegion(
    const geometry_msgs::msg::Pose & pose,
    const std_msgs::msg::Header & header)
  {
    geometry_msgs::msg::PoseStamped stamped;
    stamped.header = header;
    stamped.header.frame_id = map_frame_;
    stamped.pose = pose;

    double forward_m = 0.0;
    if (!forwardCoordinateInVehicle(stamped, forward_m)) {
      return false;
    }
    if (forward_m < -std::max(0.0, obstacle_filter_behind_m_) ||
      forward_m > std::max(0.1, obstacle_filter_lookahead_m_))
    {
      return false;
    }

    if (mapPriorReady()) {
      if (!map_direction_initialized_) {
        Point2 ego;
        double ego_yaw = 0.0;
        if (!currentVehiclePose(header, ego, ego_yaw) || !initializeMapDirection(ego, ego_yaw)) {
          return false;
        }
      }
      return isObstacleBaseCircleInsideMapRightLane({pose.position.x, pose.position.y});
    }

    if (last_right_lane_.poses.size() >= 2) {
      return isPointNearPath({pose.position.x, pose.position.y}, last_right_lane_,
        std::max(0.05, borrow_lane_offset_m_ * 0.5 + obstacle_lane_inner_tolerance_m_));
    }
    return true;
  }

  bool isPointInsideMapRightLane(const Point2 & point) const
  {
    if (!mapPriorReady() || map_centerline_.empty()) {
      return true;
    }

    std::size_t nearest_index = 0;
    double best_distance = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < map_centerline_.size(); ++index) {
      const double distance =
        std::hypot(point.x - map_centerline_[index].x, point.y - map_centerline_[index].y);
      if (distance < best_distance) {
        best_distance = distance;
        nearest_index = index;
      }
    }

    const Point2 & divider = map_centerline_[nearest_index];
    const Point2 & right_boundary = map_outer_is_right_
      ? map_outer_boundary_[nearest_index]
      : map_inner_boundary_[nearest_index];
    const double inward_x = divider.x - right_boundary.x;
    const double inward_y = divider.y - right_boundary.y;
    const double lane_width = std::hypot(inward_x, inward_y);
    if (lane_width <= 1e-6) {
      return false;
    }

    const double signed_inward =
      ((point.x - right_boundary.x) * inward_x + (point.y - right_boundary.y) * inward_y) /
      lane_width;
    if (signed_inward < -std::max(0.0, obstacle_lane_outer_tolerance_m_)) {
      return false;
    }
    if (signed_inward > lane_width + std::max(0.0, obstacle_lane_inner_tolerance_m_)) {
      return false;
    }
    const double lane_center_offset = std::abs(signed_inward - 0.5 * lane_width);
    if (lane_center_offset > 0.5 * lane_width + std::max(0.0, obstacle_max_map_lateral_error_m_)) {
      return false;
    }
    return true;
  }

  bool isPointNearPath(
    const Point2 & point,
    const nav_msgs::msg::Path & path,
    double max_distance_m) const
  {
    double best_distance = std::numeric_limits<double>::infinity();
    for (const auto & pose : path.poses) {
      const auto & path_point = pose.pose.position;
      best_distance = std::min(best_distance, std::hypot(point.x - path_point.x, point.y - path_point.y));
    }
    return best_distance <= max_distance_m;
  }

  void updateObstacleTracks(const geometry_msgs::msg::PoseArray & measurements)
  {
    const auto current_time = now();
    for (auto & track : obstacle_tracks_) {
      track.matched_this_frame = false;
    }

    for (const auto & measurement : measurements.poses) {
      const int best_index = nearestObstacleTrack(measurement);
      if (best_index >= 0) {
        auto & track = obstacle_tracks_[static_cast<std::size_t>(best_index)];
        const double alpha = std::clamp(obstacle_track_smoothing_alpha_, 0.0, 1.0);
        track.pose.position.x =
          (1.0 - alpha) * track.pose.position.x + alpha * measurement.position.x;
        track.pose.position.y =
          (1.0 - alpha) * track.pose.position.y + alpha * measurement.position.y;
        track.pose.position.z =
          (1.0 - alpha) * track.pose.position.z + alpha * measurement.position.z;
        track.pose.orientation = measurement.orientation;
        track.last_seen = current_time;
        track.hits += 1;
        track.missed_frames = 0;
        track.matched_this_frame = true;
      } else {
        ObstacleTrack track;
        track.pose = measurement;
        track.first_seen = current_time;
        track.last_seen = current_time;
        track.hits = 1;
        track.matched_this_frame = true;
        obstacle_tracks_.push_back(track);
      }
    }

    for (auto & track : obstacle_tracks_) {
      if (!track.matched_this_frame) {
        track.missed_frames += 1;
      }
    }

    obstacle_tracks_.erase(
      std::remove_if(
        obstacle_tracks_.begin(), obstacle_tracks_.end(),
        [&](const auto & track) {
          return (current_time - track.last_seen).seconds() > obstacle_hold_seconds_;
        }),
      obstacle_tracks_.end());
  }

  int nearestObstacleTrack(const geometry_msgs::msg::Pose & measurement) const
  {
    int best_index = -1;
    double best_distance = obstacle_track_gate_m_;
    for (std::size_t index = 0; index < obstacle_tracks_.size(); ++index) {
      if (obstacle_tracks_[index].matched_this_frame) {
        continue;
      }
      const auto & tracked = obstacle_tracks_[index].pose.position;
      const double distance =
        std::hypot(measurement.position.x - tracked.x, measurement.position.y - tracked.y);
      if (distance < best_distance) {
        best_distance = distance;
        best_index = static_cast<int>(index);
      }
    }
    return best_index;
  }

  geometry_msgs::msg::PoseArray trackedObstacles(const std_msgs::msg::Header & header) const
  {
    geometry_msgs::msg::PoseArray output;
    output.header = header;
    output.header.frame_id = map_frame_;
    const int min_hits = std::max(1, obstacle_track_min_hits_);
    const rclcpp::Time current_time = now();
    const double min_confirm_time_s = std::max(0.0, obstacle_track_min_confirm_time_s_);
    const double max_stale_s =
      std::clamp(obstacle_track_max_publish_stale_s_, 0.0, obstacle_hold_seconds_);
    for (const auto & track : obstacle_tracks_) {
      if (track.hits < min_hits) {
        continue;
      }
      if ((track.last_seen - track.first_seen).seconds() < min_confirm_time_s) {
        continue;
      }
      if ((current_time - track.last_seen).seconds() > max_stale_s) {
        continue;
      }
      output.poses.push_back(track.pose);
    }
    return output;
  }

  void rememberCones(const geometry_msgs::msg::PoseArray & detections)
  {
    if (detections.poses.empty()) {
      return;
    }

    last_cones_.header = detections.header;
    last_cones_.header.frame_id = map_frame_;
    for (const auto & detection : detections.poses) {
      last_cones_.poses.push_back(detection);
    }
  }

  bool isPointInsideMapTrack(const Point2 & point) const
  {
    if (!mapPriorReady()) {
      return false;
    }
    return isPointInsideMapTrackPolygon(point);
  }

  bool isPointInsideOccupancyGrid(const Point2 & point, const OccupancyGrid2D & grid) const
  {
    if (grid.data.empty()) {
      return false;
    }
    const int x = static_cast<int>(
      std::floor((point.x - grid.origin_x) / grid.resolution));
    const int y = static_cast<int>(
      std::floor((point.y - grid.origin_y) / grid.resolution));
    if (x < 0 || y < 0 || x >= grid.width || y >= grid.height) {
      return false;
    }
    return grid.data[
      static_cast<std::size_t>(y) *
      static_cast<std::size_t>(grid.width) +
      static_cast<std::size_t>(x)] != 0u;
  }

  bool isObstacleBaseCircleInsideMapRightLane(const Point2 & center) const
  {
    constexpr double kObstacleBaseRadiusM = 0.03;
    constexpr int kObstacleBaseCircleSamples = 16;
    if (!isPointInsideOccupancyGrid(center, map_right_lane_occupancy_grid_)) {
      return false;
    }

    for (int index = 0; index < kObstacleBaseCircleSamples; ++index) {
      const double angle =
        2.0 * M_PI * static_cast<double>(index) / static_cast<double>(kObstacleBaseCircleSamples);
      const Point2 sample{
        center.x + kObstacleBaseRadiusM * std::cos(angle),
        center.y + kObstacleBaseRadiusM * std::sin(angle)};
      if (!isPointInsideOccupancyGrid(sample, map_right_lane_occupancy_grid_)) {
        return false;
      }
    }
    return true;
  }

  bool isConeInsideMapTrackEnough(const Point2 & center) const
  {
    constexpr double kConeBaseRadiusM = 0.065;
    constexpr int kConeBaseCircleSamples = 16;
    if (!isPointInsideMapTrack(center)) {
      return false;
    }

    for (int index = 0; index < kConeBaseCircleSamples; ++index) {
      const double angle =
        2.0 * M_PI * static_cast<double>(index) / static_cast<double>(kConeBaseCircleSamples);
      const Point2 sample{
        center.x + kConeBaseRadiusM * std::cos(angle),
        center.y + kConeBaseRadiusM * std::sin(angle)};
      if (!isPointInsideMapTrack(sample)) {
        return false;
      }
    }
    return true;
  }

  bool hasConeInsideMapTrack(const geometry_msgs::msg::PoseArray & cones) const
  {
    if (!mapPriorReady()) {
      return false;
    }

    for (const auto & cone : cones.poses) {
      if (isConeInsideMapTrackEnough({cone.position.x, cone.position.y})) {
        return true;
      }
    }
    return false;
  }

  bool hasConeInsideMapTrack() const
  {
    return hasConeInsideMapTrack(last_cones_);
  }

  bool projectPointToMapCenterlineS(
    const Point2 & point,
    double & projected_s,
    double & total_length) const
  {
    if (!mapPriorReady() || map_centerline_.size() < 2) {
      return false;
    }

    total_length = 0.0;
    for (std::size_t index = 0; index < map_centerline_.size(); ++index) {
      const auto & a = map_centerline_[index];
      const auto & b = map_centerline_[(index + 1) % map_centerline_.size()];
      total_length += std::hypot(b.x - a.x, b.y - a.y);
    }
    if (total_length <= 1e-6) {
      return false;
    }

    double best_distance = std::numeric_limits<double>::infinity();
    double accumulated_s = 0.0;
    for (std::size_t index = 0; index < map_centerline_.size(); ++index) {
      const auto & a = map_centerline_[index];
      const auto & b = map_centerline_[(index + 1) % map_centerline_.size()];
      const double dx = b.x - a.x;
      const double dy = b.y - a.y;
      const double segment_length = std::hypot(dx, dy);
      if (segment_length <= 1e-6) {
        continue;
      }
      const double ratio = std::clamp(
        ((point.x - a.x) * dx + (point.y - a.y) * dy) /
        (segment_length * segment_length),
        0.0, 1.0);
      const double projected_x = a.x + ratio * dx;
      const double projected_y = a.y + ratio * dy;
      const double distance = std::hypot(point.x - projected_x, point.y - projected_y);
      if (distance < best_distance) {
        best_distance = distance;
        projected_s = accumulated_s + ratio * segment_length;
        if (projected_s >= total_length) {
          projected_s = 0.0;
        }
      }
      accumulated_s += segment_length;
    }
    return std::isfinite(best_distance);
  }

  double forwardDistanceAlongMapCenterline(double from_s, double to_s, double total_length) const
  {
    if (total_length <= 1e-6) {
      return std::numeric_limits<double>::infinity();
    }
    double distance = map_index_forward_increasing_ ? to_s - from_s : from_s - to_s;
    while (distance < 0.0) {
      distance += total_length;
    }
    while (distance >= total_length) {
      distance -= total_length;
    }
    return distance;
  }

  bool hasConeInsideMapTrackWithinActivationDistance(
    const geometry_msgs::msg::PoseArray & cones,
    const std_msgs::msg::Header & header)
  {
    if (!mapPriorReady()) {
      return false;
    }

    Point2 ego;
    double ego_yaw = 0.0;
    if (!currentVehiclePose(header, ego, ego_yaw) || !initializeMapDirection(ego, ego_yaw)) {
      return false;
    }

    double ego_s = 0.0;
    double map_length = 0.0;
    if (!projectPointToMapCenterlineS(ego, ego_s, map_length)) {
      return false;
    }

    const double activation_distance = std::max(0.0, cone_corridor_activation_distance_m_);
    if (!cone_corridor_activation_cone_locked_) {
      for (const auto & cone : cones.poses) {
        const Point2 cone_point{cone.position.x, cone.position.y};
        if (isConeInsideMapTrackEnough(cone_point)) {
          locked_cone_corridor_activation_cone_ = cone_point;
          cone_corridor_activation_cone_locked_ = true;
          break;
        }
      }
    }
    if (!cone_corridor_activation_cone_locked_) {
      return false;
    }

    double cone_s = 0.0;
    double unused_length = 0.0;
    if (!projectPointToMapCenterlineS(
        locked_cone_corridor_activation_cone_, cone_s, unused_length))
    {
      return false;
    }
    const double distance = forwardDistanceAlongMapCenterline(ego_s, cone_s, map_length);
    return distance <= activation_distance;
  }

  bool nearestBoundaryProjection(
    const geometry_msgs::msg::Point & point,
    const nav_msgs::msg::Path & boundary,
    const nav_msgs::msg::Path & divider,
    double & nearest_distance,
    double & nearest_s) const
  {
    if (boundary.poses.empty() || boundary.poses.size() != divider.poses.size()) {
      return false;
    }
    nearest_distance = std::numeric_limits<double>::infinity();
    nearest_s = 0.0;
    if (boundary.poses.size() == 1) {
      const auto & candidate = boundary.poses.front().pose.position;
      nearest_distance = std::hypot(point.x - candidate.x, point.y - candidate.y);
      return std::isfinite(nearest_distance);
    }

    double divider_s = 0.0;
    for (std::size_t index = 1; index < boundary.poses.size(); ++index) {
      const auto & a = boundary.poses[index - 1].pose.position;
      const auto & b = boundary.poses[index].pose.position;
      const double dx = b.x - a.x;
      const double dy = b.y - a.y;
      const double length_sq = dx * dx + dy * dy;
      const double ratio = length_sq <= 1e-9
        ? 0.0
        : std::clamp(((point.x - a.x) * dx + (point.y - a.y) * dy) / length_sq, 0.0, 1.0);
      const double projected_x = a.x + ratio * dx;
      const double projected_y = a.y + ratio * dy;
      const double distance = std::hypot(point.x - projected_x, point.y - projected_y);
      const auto & divider_a = divider.poses[index - 1].pose.position;
      const auto & divider_b = divider.poses[index].pose.position;
      const double divider_segment_length =
        std::hypot(divider_b.x - divider_a.x, divider_b.y - divider_a.y);
      if (distance < nearest_distance) {
        nearest_distance = distance;
        nearest_s = divider_s + ratio * divider_segment_length;
      }
      divider_s += divider_segment_length;
    }
    return std::isfinite(nearest_distance);
  }

  void sortAndDeduplicateBoundaryPoints(std::vector<ConeBoundaryPoint> & points) const
  {
    std::sort(
      points.begin(), points.end(),
      [](const ConeBoundaryPoint & lhs, const ConeBoundaryPoint & rhs) {
        return lhs.s < rhs.s;
      });

    constexpr double kMinBoundaryPointSpacingM = 0.05;
    std::vector<ConeBoundaryPoint> filtered;
    filtered.reserve(points.size());
    for (const auto & point : points) {
      if (!filtered.empty() && std::abs(point.s - filtered.back().s) < kMinBoundaryPointSpacingM) {
        const double previous_weight = 0.5;
        filtered.back().pose.position.x =
          previous_weight * (filtered.back().pose.position.x + point.pose.position.x);
        filtered.back().pose.position.y =
          previous_weight * (filtered.back().pose.position.y + point.pose.position.y);
        filtered.back().pose.position.z = 0.0;
        continue;
      }
      filtered.push_back(point);
    }
    points = std::move(filtered);
  }

  nav_msgs::msg::Path boundaryPathFromConePoints(
    const std_msgs::msg::Header & header,
    const std::vector<ConeBoundaryPoint> & points) const
  {
    nav_msgs::msg::Path path;
    path.header = header;
    path.header.frame_id = map_frame_;
    path.poses.reserve(points.size());
    for (const auto & point : points) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header = path.header;
      pose.pose = point.pose;
      pose.pose.position.z = 0.0;
      pose.pose.orientation.w = 1.0;
      path.poses.push_back(pose);
    }
    for (std::size_t index = 0; index < path.poses.size(); ++index) {
      const double yaw = pathYaw(path, index);
      path.poses[index].pose.orientation.z = std::sin(0.5 * yaw);
      path.poses[index].pose.orientation.w = std::cos(0.5 * yaw);
    }
    return path;
  }

  bool interpolateConeBoundary(
    const std::vector<ConeBoundaryPoint> & points,
    double s,
    geometry_msgs::msg::Point & output) const
  {
    if (points.empty()) {
      return false;
    }
    if (s <= points.front().s) {
      output = points.front().pose.position;
      output.z = 0.0;
      return true;
    }
    if (s >= points.back().s) {
      output = points.back().pose.position;
      output.z = 0.0;
      return true;
    }

    for (std::size_t index = 1; index < points.size(); ++index) {
      if (s > points[index].s) {
        continue;
      }
      const auto & previous = points[index - 1];
      const auto & current = points[index];
      const double denom = current.s - previous.s;
      if (denom <= 1e-6) {
        output = current.pose.position;
        output.z = 0.0;
        return true;
      }
      const double ratio = std::clamp((s - previous.s) / denom, 0.0, 1.0);
      output.x = (1.0 - ratio) * previous.pose.position.x + ratio * current.pose.position.x;
      output.y = (1.0 - ratio) * previous.pose.position.y + ratio * current.pose.position.y;
      output.z = 0.0;
      return true;
    }
    return false;
  }

  double cross2d(const geometry_msgs::msg::Point & a,
                 const geometry_msgs::msg::Point & b,
                 const geometry_msgs::msg::Point & c) const
  {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  }

  bool segmentsIntersect(
    const geometry_msgs::msg::Point & a,
    const geometry_msgs::msg::Point & b,
    const geometry_msgs::msg::Point & c,
    const geometry_msgs::msg::Point & d) const
  {
    const double ab_c = cross2d(a, b, c);
    const double ab_d = cross2d(a, b, d);
    const double cd_a = cross2d(c, d, a);
    const double cd_b = cross2d(c, d, b);
    return (ab_c * ab_d < 0.0) && (cd_a * cd_b < 0.0);
  }

  bool boundariesIntersect(
    const nav_msgs::msg::Path & left,
    const nav_msgs::msg::Path & right) const
  {
    if (left.poses.size() < 2 || right.poses.size() < 2) {
      return false;
    }
    for (std::size_t left_index = 1; left_index < left.poses.size(); ++left_index) {
      const auto & left_a = left.poses[left_index - 1].pose.position;
      const auto & left_b = left.poses[left_index].pose.position;
      for (std::size_t right_index = 1; right_index < right.poses.size(); ++right_index) {
        const auto & right_a = right.poses[right_index - 1].pose.position;
        const auto & right_b = right.poses[right_index].pose.position;
        if (segmentsIntersect(left_a, left_b, right_a, right_b)) {
          return true;
        }
      }
    }
    return false;
  }

  bool interpolatePathPointAndTangent(
    const nav_msgs::msg::Path & path,
    double s,
    geometry_msgs::msg::Point & point,
    double & tangent_x,
    double & tangent_y) const
  {
    if (path.poses.empty()) {
      return false;
    }
    if (path.poses.size() == 1) {
      point = path.poses.front().pose.position;
      tangent_x = 1.0;
      tangent_y = 0.0;
      return true;
    }

    double accumulated_s = 0.0;
    for (std::size_t index = 1; index < path.poses.size(); ++index) {
      const auto & a = path.poses[index - 1].pose.position;
      const auto & b = path.poses[index].pose.position;
      const double dx = b.x - a.x;
      const double dy = b.y - a.y;
      const double segment_length = std::hypot(dx, dy);
      if (segment_length <= 1e-6) {
        continue;
      }
      if (s <= accumulated_s + segment_length || index + 1 == path.poses.size()) {
        const double ratio = std::clamp((s - accumulated_s) / segment_length, 0.0, 1.0);
        point.x = a.x + ratio * dx;
        point.y = a.y + ratio * dy;
        point.z = 0.0;
        tangent_x = dx / segment_length;
        tangent_y = dy / segment_length;
        return true;
      }
      accumulated_s += segment_length;
    }
    return false;
  }

  geometry_msgs::msg::Pose poseAtGateFrame(
    const geometry_msgs::msg::Point & origin,
    double tangent_x,
    double tangent_y,
    double outward_x,
    double outward_y,
    double u,
    double v) const
  {
    geometry_msgs::msg::Pose pose;
    pose.position.x = origin.x + u * tangent_x + v * outward_x;
    pose.position.y = origin.y + u * tangent_y + v * outward_y;
    pose.position.z = 0.0;
    pose.orientation.w = 1.0;
    return pose;
  }

  nav_msgs::msg::Path pathFromGateSamples(
    const std_msgs::msg::Header & header,
    const std::vector<ConeBoundaryPoint> & samples) const
  {
    auto path = boundaryPathFromConePoints(header, samples);
    for (std::size_t index = 0; index < path.poses.size(); ++index) {
      const double yaw = pathYaw(path, index);
      path.poses[index].pose.orientation.z = std::sin(0.5 * yaw);
      path.poses[index].pose.orientation.w = std::cos(0.5 * yaw);
    }
    return path;
  }

  std::vector<int> dbscanConeInliers(const std::vector<Point2> & points) const
  {
    constexpr double kDbscanEpsM = 0.35;
    constexpr int kDbscanMinPoints = 4;
    std::vector<int> labels(points.size(), -2);
    int cluster_id = 0;

    const auto neighbors = [&](std::size_t seed) {
        std::vector<int> result;
        for (std::size_t index = 0; index < points.size(); ++index) {
          if (std::hypot(points[index].x - points[seed].x, points[index].y - points[seed].y) <=
            kDbscanEpsM)
          {
            result.push_back(static_cast<int>(index));
          }
        }
        return result;
      };

    for (std::size_t index = 0; index < points.size(); ++index) {
      if (labels[index] != -2) {
        continue;
      }
      auto seeds = neighbors(index);
      if (static_cast<int>(seeds.size()) < kDbscanMinPoints) {
        labels[index] = -1;
        continue;
      }
      labels[index] = cluster_id;
      for (std::size_t cursor = 0; cursor < seeds.size(); ++cursor) {
        const int seed = seeds[cursor];
        if (labels[static_cast<std::size_t>(seed)] == -1) {
          labels[static_cast<std::size_t>(seed)] = cluster_id;
        }
        if (labels[static_cast<std::size_t>(seed)] != -2) {
          continue;
        }
        labels[static_cast<std::size_t>(seed)] = cluster_id;
        auto expanded = neighbors(static_cast<std::size_t>(seed));
        if (static_cast<int>(expanded.size()) >= kDbscanMinPoints) {
          seeds.insert(seeds.end(), expanded.begin(), expanded.end());
        }
      }
      ++cluster_id;
    }

    std::vector<int> inliers;
    for (std::size_t index = 0; index < labels.size(); ++index) {
      if (labels[index] >= 0) {
        inliers.push_back(static_cast<int>(index));
      }
    }
    return inliers;
  }

  bool splitConeInliersMst(
    const std::vector<Point2> & points,
    const std::vector<int> & inliers,
    std::vector<int> & cluster_a,
    std::vector<int> & cluster_b) const
  {
    cluster_a.clear();
    cluster_b.clear();
    if (inliers.size() < 2) {
      return false;
    }

    struct MstEdge
    {
      int a = 0;
      int b = 0;
      double distance = 0.0;
    };

    const std::size_t count = inliers.size();
    std::vector<bool> in_tree(count, false);
    std::vector<double> best_distance(count, std::numeric_limits<double>::infinity());
    std::vector<int> parent(count, -1);
    std::vector<MstEdge> mst_edges;
    mst_edges.reserve(count - 1);
    best_distance[0] = 0.0;

    for (std::size_t step = 0; step < count; ++step) {
      std::size_t selected = count;
      double selected_distance = std::numeric_limits<double>::infinity();
      for (std::size_t index = 0; index < count; ++index) {
        if (!in_tree[index] && best_distance[index] < selected_distance) {
          selected_distance = best_distance[index];
          selected = index;
        }
      }
      if (selected == count) {
        return false;
      }

      in_tree[selected] = true;
      if (parent[selected] >= 0) {
        mst_edges.push_back(
          {parent[selected], static_cast<int>(selected), best_distance[selected]});
      }

      const auto & selected_point = points[static_cast<std::size_t>(inliers[selected])];
      for (std::size_t other = 0; other < count; ++other) {
        if (in_tree[other]) {
          continue;
        }
        const auto & other_point = points[static_cast<std::size_t>(inliers[other])];
        const double distance =
          std::hypot(selected_point.x - other_point.x, selected_point.y - other_point.y);
        if (distance < best_distance[other]) {
          best_distance[other] = distance;
          parent[other] = static_cast<int>(selected);
        }
      }
    }

    if (mst_edges.empty()) {
      return false;
    }

    auto split_edge = std::max_element(
      mst_edges.begin(), mst_edges.end(),
      [](const MstEdge & lhs, const MstEdge & rhs) {
        return lhs.distance < rhs.distance;
      });

    std::vector<std::vector<int>> adjacency(count);
    for (const auto & edge : mst_edges) {
      if (edge.a == split_edge->a && edge.b == split_edge->b) {
        continue;
      }
      adjacency[static_cast<std::size_t>(edge.a)].push_back(edge.b);
      adjacency[static_cast<std::size_t>(edge.b)].push_back(edge.a);
    }

    std::vector<bool> visited(count, false);
    std::vector<int> stack{0};
    visited[0] = true;
    while (!stack.empty()) {
      const int current = stack.back();
      stack.pop_back();
      cluster_a.push_back(inliers[static_cast<std::size_t>(current)]);
      for (const int next : adjacency[static_cast<std::size_t>(current)]) {
        if (visited[static_cast<std::size_t>(next)]) {
          continue;
        }
        visited[static_cast<std::size_t>(next)] = true;
        stack.push_back(next);
      }
    }

    for (std::size_t index = 0; index < count; ++index) {
      if (!visited[index]) {
        cluster_b.push_back(inliers[index]);
      }
    }
    return !cluster_a.empty() && !cluster_b.empty();
  }

  bool refitLineModel(const std::vector<Point2> & points, LineModel & model) const
  {
    if (model.inliers.size() < 2) {
      return false;
    }
    double mean_x = 0.0;
    double mean_y = 0.0;
    for (const int index : model.inliers) {
      mean_x += points[static_cast<std::size_t>(index)].x;
      mean_y += points[static_cast<std::size_t>(index)].y;
    }
    mean_x /= static_cast<double>(model.inliers.size());
    mean_y /= static_cast<double>(model.inliers.size());

    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;
    for (const int index : model.inliers) {
      const auto & point = points[static_cast<std::size_t>(index)];
      const double dx = point.x - mean_x;
      const double dy = point.y - mean_y;
      sxx += dx * dx;
      sxy += dx * dy;
      syy += dy * dy;
    }
    const double angle = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
    model.point_x = mean_x;
    model.point_y = mean_y;
    model.dir_x = std::cos(angle);
    model.dir_y = std::sin(angle);
    return std::isfinite(model.dir_x) && std::isfinite(model.dir_y);
  }

  bool fitRansacLine(
    const std::vector<Point2> & points,
    const std::vector<int> & candidate_indices,
    int min_inliers,
    LineModel & best_model) const
  {
    constexpr double kRansacDistanceM = 0.08;
    if (static_cast<int>(candidate_indices.size()) < min_inliers) {
      return false;
    }

    LineModel best;
    for (std::size_t a_index = 0; a_index < candidate_indices.size(); ++a_index) {
      for (std::size_t b_index = a_index + 1; b_index < candidate_indices.size(); ++b_index) {
        const auto & a = points[static_cast<std::size_t>(candidate_indices[a_index])];
        const auto & b = points[static_cast<std::size_t>(candidate_indices[b_index])];
        double dx = b.x - a.x;
        double dy = b.y - a.y;
        const double norm = std::hypot(dx, dy);
        if (norm <= 1e-6) {
          continue;
        }
        dx /= norm;
        dy /= norm;

        LineModel model;
        model.point_x = a.x;
        model.point_y = a.y;
        model.dir_x = dx;
        model.dir_y = dy;
        for (const int candidate : candidate_indices) {
          const auto & point = points[static_cast<std::size_t>(candidate)];
          const double cross =
            (point.x - model.point_x) * model.dir_y - (point.y - model.point_y) * model.dir_x;
          if (std::abs(cross) <= kRansacDistanceM) {
            model.inliers.push_back(candidate);
          }
        }
        if (model.inliers.size() > best.inliers.size()) {
          best = std::move(model);
        }
      }
    }
    if (static_cast<int>(best.inliers.size()) < min_inliers || !refitLineModel(points, best)) {
      return false;
    }
    best_model = std::move(best);
    return true;
  }

  geometry_msgs::msg::Point pointOnLineAtT(const LineModel & line, double t) const
  {
    const double origin_t = line.point_x * line.dir_x + line.point_y * line.dir_y;
    geometry_msgs::msg::Point point;
    point.x = line.point_x + (t - origin_t) * line.dir_x;
    point.y = line.point_y + (t - origin_t) * line.dir_y;
    point.z = 0.0;
    return point;
  }

  std::vector<ConeBoundaryPoint> boundarySamplesFromLine(
    const std_msgs::msg::Header & header,
    const LineModel & line,
    double start_t,
    double end_t,
    int sample_count) const
  {
    (void)header;
    std::vector<ConeBoundaryPoint> samples;
    samples.reserve(static_cast<std::size_t>(sample_count));
    for (int index = 0; index < sample_count; ++index) {
      const double ratio = sample_count == 1
        ? 0.0
        : static_cast<double>(index) / static_cast<double>(sample_count - 1);
      const double t = start_t + ratio * (end_t - start_t);
      ConeBoundaryPoint sample;
      sample.s = t - start_t;
      sample.pose.position = pointOnLineAtT(line, t);
      sample.pose.orientation.w = 1.0;
      samples.push_back(sample);
    }
    return samples;
  }

  sensor_msgs::msg::PointCloud2 pointCloudFromConePointIndices(
    const std_msgs::msg::Header & header,
    const std::vector<Point2> & points,
    const std::vector<int> & indices) const
  {
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header = header;
    cloud.header.frame_id = map_frame_;
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(indices.size());

    sensor_msgs::PointCloud2Iterator<float> iter_x(cloud, "x");
    sensor_msgs::PointCloud2Iterator<float> iter_y(cloud, "y");
    sensor_msgs::PointCloud2Iterator<float> iter_z(cloud, "z");
    for (const int index : indices) {
      const auto & point = points[static_cast<std::size_t>(index)];
      *iter_x = static_cast<float>(point.x);
      *iter_y = static_cast<float>(point.y);
      *iter_z = 0.0F;
      ++iter_x;
      ++iter_y;
      ++iter_z;
    }
    return cloud;
  }

  bool buildConeCorridorFromMemory(
    const std_msgs::msg::Header & header,
    const geometry_msgs::msg::PoseArray & cones,
    nav_msgs::msg::Path & left_boundary,
    nav_msgs::msg::Path & right_boundary,
    nav_msgs::msg::Path & corridor,
    sensor_msgs::msg::PointCloud2 & dbscan_inliers_cloud,
    sensor_msgs::msg::PointCloud2 & mst_cluster_a,
    sensor_msgs::msg::PointCloud2 & mst_cluster_b,
    bool require_track_cone)
  {
    left_boundary.header = header;
    left_boundary.header.frame_id = map_frame_;
    right_boundary.header = left_boundary.header;
    corridor.header = left_boundary.header;

    if (cones.poses.empty()) {
      debug_rejected_reason_ = "no_cone_memory";
      return false;
    }

    if (require_track_cone && !hasConeInsideMapTrack(cones)) {
      debug_rejected_reason_ = "no_cone_inside_map_track";
      return false;
    }

    std::vector<Point2> cone_points;
    cone_points.reserve(cones.poses.size());
    for (const auto & cone : cones.poses) {
      const Point2 point{cone.position.x, cone.position.y};
      if (isConeInsideMapTrackEnough(point)) {
        continue;
      }
      cone_points.push_back(point);
    }
    if (cone_points.empty()) {
      debug_rejected_reason_ = "no_corridor_cones_outside_map_track";
      return false;
    }

    const auto dbscan_inliers = dbscanConeInliers(cone_points);
    dbscan_inliers_cloud = pointCloudFromConePointIndices(header, cone_points, dbscan_inliers);
    const int min_points = std::max(3, cone_boundary_min_points_);
    if (static_cast<int>(dbscan_inliers.size()) < 2 * min_points) {
      debug_rejected_reason_ = "insufficient_dbscan_cones";
      return false;
    }

    std::vector<int> first_cluster;
    std::vector<int> second_cluster;
    if (!splitConeInliersMst(cone_points, dbscan_inliers, first_cluster, second_cluster)) {
      debug_rejected_reason_ = "insufficient_mst_cone_clusters";
      return false;
    }
    mst_cluster_a = pointCloudFromConePointIndices(header, cone_points, first_cluster);
    mst_cluster_b = pointCloudFromConePointIndices(header, cone_points, second_cluster);

    LineModel first_line;
    LineModel second_line;
    if (!fitRansacLine(cone_points, first_cluster, min_points, first_line) ||
      !fitRansacLine(cone_points, second_cluster, min_points, second_line))
    {
      debug_rejected_reason_ = "insufficient_ransac_cone_boundaries";
      return false;
    }

    if (first_line.dir_x * second_line.dir_x + first_line.dir_y * second_line.dir_y < 0.0) {
      second_line.dir_x = -second_line.dir_x;
      second_line.dir_y = -second_line.dir_y;
    }
    second_line.dir_x = first_line.dir_x;
    second_line.dir_y = first_line.dir_y;

    debug_cone_rail_a_ = first_line.inliers.size();
    debug_cone_rail_b_ = second_line.inliers.size();

    const auto t_range = [&](const LineModel & line) {
        double min_t = std::numeric_limits<double>::infinity();
        double max_t = -std::numeric_limits<double>::infinity();
        for (const int index : line.inliers) {
          const auto & point = cone_points[static_cast<std::size_t>(index)];
          const double t = point.x * first_line.dir_x + point.y * first_line.dir_y;
          min_t = std::min(min_t, t);
          max_t = std::max(max_t, t);
        }
        return std::make_pair(min_t, max_t);
      };

    const auto first_range = t_range(first_line);
    const auto second_range = t_range(second_line);
    const double first_length = first_range.second - first_range.first;
    const double second_length = second_range.second - second_range.first;
    const auto reference_range = first_length >= second_length ? first_range : second_range;
    const double start_t = reference_range.first;
    const double end_t = reference_range.second;
    if (end_t - start_t < cone_corridor_min_length_m_) {
      debug_rejected_reason_ = "short_cone_corridor_reference";
      return false;
    }

    const double sample_spacing = std::max(min_lane_point_spacing_m_, 0.02);
    const int sample_count =
      std::max(2, std::min(perception_lane_samples_, static_cast<int>(
        std::ceil((end_t - start_t) / sample_spacing)) + 1));
    const auto first_samples = boundarySamplesFromLine(header, first_line, start_t, end_t, sample_count);
    const auto second_samples = boundarySamplesFromLine(header, second_line, start_t, end_t, sample_count);
    left_boundary = pathFromGateSamples(header, first_samples);
    right_boundary = pathFromGateSamples(header, second_samples);

    corridor.poses.reserve(static_cast<std::size_t>(sample_count));
    for (int index = 0; index < sample_count; ++index) {
      geometry_msgs::msg::PoseStamped center;
      center.header = corridor.header;
      const auto & first_point = left_boundary.poses[static_cast<std::size_t>(index)].pose.position;
      const auto & second_point = right_boundary.poses[static_cast<std::size_t>(index)].pose.position;
      center.pose.position.x = 0.5 * (first_point.x + second_point.x);
      center.pose.position.y = 0.5 * (first_point.y + second_point.y);
      center.pose.position.z = 0.0;
      center.pose.orientation.w = 1.0;
      corridor.poses.push_back(center);
    }

    if (static_cast<int>(corridor.poses.size()) < min_lane_points_ ||
      pathLength(corridor) < cone_corridor_min_length_m_)
    {
      debug_rejected_reason_ = "short_cone_corridor";
      corridor.poses.clear();
      return false;
    }

    orientCorridorFromTrackCone(corridor, cones);
    prependCorridorEntrance(corridor);
    prependLaneCenterConnection(header, corridor);
    for (std::size_t index = 0; index < corridor.poses.size(); ++index) {
      const double yaw = pathYaw(corridor, index);
      corridor.poses[index].pose.orientation.z = std::sin(0.5 * yaw);
      corridor.poses[index].pose.orientation.w = std::cos(0.5 * yaw);
    }
    debug_corridor_points_ = corridor.poses.size();
    debug_corridor_valid_ = true;
    debug_rejected_reason_ = "none";
    return true;
  }

  void orientCorridorFromTrackCone(
    nav_msgs::msg::Path & corridor,
    const geometry_msgs::msg::PoseArray & cones) const
  {
    if (corridor.poses.size() < 2) {
      return;
    }

    const auto nearest_track_cone_distance =
      [&](const geometry_msgs::msg::Point & endpoint) {
        double best_distance = std::numeric_limits<double>::infinity();
        for (const auto & cone : cones.poses) {
          if (!isConeInsideMapTrackEnough({cone.position.x, cone.position.y})) {
            continue;
          }
          const double distance = std::hypot(endpoint.x - cone.position.x, endpoint.y - cone.position.y);
          if (distance < best_distance) {
            best_distance = distance;
          }
        }
        return best_distance;
      };

    const double front_distance =
      nearest_track_cone_distance(corridor.poses.front().pose.position);
    const double back_distance =
      nearest_track_cone_distance(corridor.poses.back().pose.position);
    if (!std::isfinite(front_distance) || !std::isfinite(back_distance)) {
      return;
    }
    constexpr double kEndpointTieToleranceM = 0.02;
    if (back_distance + kEndpointTieToleranceM < front_distance) {
      std::reverse(corridor.poses.begin(), corridor.poses.end());
    }
  }

  void publishMapCones(
    const geometry_msgs::msg::PoseArray & source,
    bool remember_new_detections)
  {
    debug_raw_cones_ = source.poses.size();
    debug_cone_rail_a_ = 0;
    debug_cone_rail_b_ = 0;
    debug_corridor_points_ = 0;
    debug_corridor_valid_ = false;
    debug_rejected_reason_ = "none";

    auto map_cones = source;
    map_cones.header.frame_id = map_frame_;
    if (remember_new_detections && !map_cones.poses.empty()) {
      rememberCones(map_cones);
      last_cone_detection_time_ = now();
    }
    last_cones_.header.frame_id = map_frame_;
    last_cones_.header.stamp = source.header.stamp;
    cones_map_pub_->publish(last_cones_);

    nav_msgs::msg::Path left_boundary;
    nav_msgs::msg::Path right_boundary;
    nav_msgs::msg::Path visual_corridor;
    const std::vector<Point2> empty_points;
    const std::vector<int> empty_indices;
    sensor_msgs::msg::PointCloud2 dbscan_inliers_cloud =
      pointCloudFromConePointIndices(source.header, empty_points, empty_indices);
    sensor_msgs::msg::PointCloud2 mst_cluster_a =
      pointCloudFromConePointIndices(source.header, empty_points, empty_indices);
    sensor_msgs::msg::PointCloud2 mst_cluster_b =
      pointCloudFromConePointIndices(source.header, empty_points, empty_indices);
    const bool cone_corridor_triggered =
      cone_corridor_established_ ||
      hasConeInsideMapTrackWithinActivationDistance(last_cones_, source.header);
    const bool visual_corridor_valid = cone_corridor_triggered &&
      buildConeCorridorFromMemory(
        source.header, last_cones_, left_boundary, right_boundary, visual_corridor,
        dbscan_inliers_cloud, mst_cluster_a, mst_cluster_b, true);
    cone_corridor_left_boundary_pub_->publish(left_boundary);
    cone_corridor_right_boundary_pub_->publish(right_boundary);
    cone_corridor_visual_pub_->publish(visual_corridor);
    cone_corridor_dbscan_inliers_pub_->publish(dbscan_inliers_cloud);
    cone_corridor_mst_cluster_a_pub_->publish(mst_cluster_a);
    cone_corridor_mst_cluster_b_pub_->publish(mst_cluster_b);

    nav_msgs::msg::Path corridor;
    if (visual_corridor_valid) {
      cone_corridor_established_ = true;
      corridor = visual_corridor;
      last_valid_corridor_ = corridor;
      last_valid_corridor_time_ = now();
    } else if (!last_valid_corridor_.poses.empty() &&
      (now() - last_valid_corridor_time_).seconds() <= cone_corridor_hold_seconds_)
    {
      corridor = last_valid_corridor_;
      restampPath(corridor, source.header.stamp);
      debug_corridor_valid_ = true;
      debug_corridor_points_ = corridor.poses.size();
      if (debug_rejected_reason_ == "none") {
        debug_rejected_reason_ = "held_cone_corridor";
      }
    } else {
      corridor.header = source.header;
      corridor.header.frame_id = map_frame_;
      if (!cone_corridor_triggered) {
        debug_corridor_valid_ = false;
        debug_rejected_reason_ = hasConeInsideMapTrack(last_cones_)
          ? "cone_inside_map_track_outside_activation_distance"
          : "no_cone_inside_map_track";
      }
    }
    cone_corridor_pub_->publish(corridor);
    return;
  }

  void prependCorridorEntrance(nav_msgs::msg::Path & corridor) const
  {
    if (corridor.poses.size() < 2) {
      return;
    }
    const auto & first = corridor.poses.front().pose.position;
    const auto & second = corridor.poses[1].pose.position;
    const double dx = second.x - first.x;
    const double dy = second.y - first.y;
    const double length = std::hypot(dx, dy);
    const double extension = std::max(0.0, cone_corridor_entrance_extension_m_);
    if (length <= 1e-6 || extension <= 1e-6) {
      return;
    }

    geometry_msgs::msg::PoseStamped entrance = corridor.poses.front();
    entrance.pose.position.x = first.x - extension * dx / length;
    entrance.pose.position.y = first.y - extension * dy / length;
    entrance.pose.position.z = first.z;
    entrance.pose.orientation.w = 1.0;
    corridor.poses.insert(corridor.poses.begin(), entrance);
  }

  std::vector<Point2> mapRightLaneCenterlinePoints() const
  {
    std::vector<Point2> right_lane;
    if (!mapPriorReady() || !map_direction_initialized_) {
      return right_lane;
    }

    const auto & right_boundary = map_outer_is_right_ ? map_outer_boundary_ : map_inner_boundary_;
    right_lane.reserve(map_centerline_.size());
    for (std::size_t index = 0; index < map_centerline_.size(); ++index) {
      right_lane.push_back(
        {0.5 * (right_boundary[index].x + map_centerline_[index].x),
         0.5 * (right_boundary[index].y + map_centerline_[index].y)});
    }
    if (!map_index_forward_increasing_) {
      std::reverse(right_lane.begin(), right_lane.end());
    }
    return right_lane;
  }

  bool projectPointToPolyline(
    const std::vector<Point2> & points,
    const Point2 & point,
    Point2 & projected,
    std::size_t & segment_index,
    double & segment_ratio) const
  {
    if (points.size() < 2) {
      return false;
    }

    double best_distance = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < points.size(); ++index) {
      const auto & a = points[index];
      const auto & b = points[(index + 1) % points.size()];
      const double dx = b.x - a.x;
      const double dy = b.y - a.y;
      const double length_sq = dx * dx + dy * dy;
      if (length_sq <= 1e-12) {
        continue;
      }
      const double ratio = std::clamp(
        ((point.x - a.x) * dx + (point.y - a.y) * dy) / length_sq, 0.0, 1.0);
      const Point2 candidate{a.x + ratio * dx, a.y + ratio * dy};
      const double distance = std::hypot(point.x - candidate.x, point.y - candidate.y);
      if (distance < best_distance) {
        best_distance = distance;
        projected = candidate;
        segment_index = index;
        segment_ratio = ratio;
      }
    }
    return std::isfinite(best_distance);
  }

  void appendPose(
    nav_msgs::msg::Path & path,
    const std_msgs::msg::Header & header,
    const Point2 & point) const
  {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = header;
    pose.header.frame_id = map_frame_;
    pose.pose.position.x = point.x;
    pose.pose.position.y = point.y;
    pose.pose.position.z = 0.0;
    pose.pose.orientation.w = 1.0;
    path.poses.push_back(pose);
  }

  void prependLaneCenterConnection(
    const std_msgs::msg::Header & header,
    nav_msgs::msg::Path & corridor)
  {
    if (corridor.poses.size() < 2) {
      return;
    }

    Point2 ego;
    double ego_yaw = 0.0;
    if (!currentVehiclePose(header, ego, ego_yaw) || !initializeMapDirection(ego, ego_yaw)) {
      return;
    }

    const auto right_lane = mapRightLaneCenterlinePoints();
    Point2 lane_start;
    std::size_t lane_segment = 0;
    double lane_ratio = 0.0;
    if (!projectPointToPolyline(right_lane, ego, lane_start, lane_segment, lane_ratio)) {
      return;
    }

    const auto & entrance = corridor.poses.front().pose.position;
    const auto & next = corridor.poses[1].pose.position;
    Point2 lane_next = right_lane[(lane_segment + 1) % right_lane.size()];
    if (lane_ratio > 0.95) {
      lane_next = right_lane[(lane_segment + 2) % right_lane.size()];
    }
    double start_tangent_x = lane_next.x - lane_start.x;
    double start_tangent_y = lane_next.y - lane_start.y;
    double start_tangent_norm = std::hypot(start_tangent_x, start_tangent_y);
    if (start_tangent_norm <= 1e-6) {
      const auto & lane_previous =
        right_lane[(lane_segment + right_lane.size() - 1) % right_lane.size()];
      start_tangent_x = lane_start.x - lane_previous.x;
      start_tangent_y = lane_start.y - lane_previous.y;
      start_tangent_norm = std::hypot(start_tangent_x, start_tangent_y);
    }

    double end_tangent_x = next.x - entrance.x;
    double end_tangent_y = next.y - entrance.y;
    const double end_tangent_norm = std::hypot(end_tangent_x, end_tangent_y);
    const double connection_length = std::hypot(entrance.x - lane_start.x, entrance.y - lane_start.y);
    if (start_tangent_norm <= 1e-6 || end_tangent_norm <= 1e-6 || connection_length <= 1e-3) {
      return;
    }

    start_tangent_x /= start_tangent_norm;
    start_tangent_y /= start_tangent_norm;
    end_tangent_x /= end_tangent_norm;
    end_tangent_y /= end_tangent_norm;
    const double handle_length = std::min(0.8, std::max(0.2, 0.35 * connection_length));
    const Point2 p0 = lane_start;
    const Point2 p1{
      lane_start.x + handle_length * start_tangent_x,
      lane_start.y + handle_length * start_tangent_y};
    const Point2 p3{entrance.x, entrance.y};
    const Point2 p2{
      p3.x - handle_length * end_tangent_x,
      p3.y - handle_length * end_tangent_y};

    const double sample_spacing = std::max(min_lane_point_spacing_m_, 0.02);
    const int sample_count =
      std::max(3, std::min(perception_lane_samples_, static_cast<int>(
        std::ceil(connection_length / sample_spacing)) + 1));

    nav_msgs::msg::Path connected;
    connected.header = corridor.header;
    connected.poses.reserve(corridor.poses.size() + static_cast<std::size_t>(sample_count));
    for (int index = 0; index + 1 < sample_count; ++index) {
      const double t = static_cast<double>(index) / static_cast<double>(sample_count - 1);
      const double omt = 1.0 - t;
      const Point2 point{
        omt * omt * omt * p0.x + 3.0 * omt * omt * t * p1.x +
          3.0 * omt * t * t * p2.x + t * t * t * p3.x,
        omt * omt * omt * p0.y + 3.0 * omt * omt * t * p1.y +
          3.0 * omt * t * t * p2.y + t * t * t * p3.y};
      appendPose(connected, corridor.header, point);
    }
    connected.poses.insert(
      connected.poses.end(), corridor.poses.begin(), corridor.poses.end());
    corridor = std::move(connected);
  }

  void restampPath(nav_msgs::msg::Path & path, const builtin_interfaces::msg::Time & stamp) const
  {
    path.header.stamp = stamp;
    path.header.frame_id = map_frame_;
    for (auto & pose : path.poses) {
      pose.header = path.header;
    }
  }

  void restampPointCloud(
    sensor_msgs::msg::PointCloud2 & cloud,
    const builtin_interfaces::msg::Time & stamp) const
  {
    cloud.header.stamp = stamp;
    cloud.header.frame_id = map_frame_;
  }

  bool corridorHasReachableEntrance(const nav_msgs::msg::Path & corridor)
  {
    if (corridor.poses.empty()) {
      return false;
    }
    const auto endpoint_is_reachable = [&](const geometry_msgs::msg::PoseStamped & pose) {
        double forward_m = 0.0;
        return forwardCoordinateInVehicle(pose, forward_m) &&
               forward_m > 0.0 &&
               forward_m <= std::max(0.1, cone_corridor_max_entrance_forward_m_);
      };
    return endpoint_is_reachable(corridor.poses.front()) ||
           endpoint_is_reachable(corridor.poses.back());
  }

  bool transformPose(
    const geometry_msgs::msg::PoseStamped & source, geometry_msgs::msg::PoseStamped & target)
  {
    return transformPoseToFrame(source, map_frame_, target);
  }

  bool transformPoseToFrame(
    const geometry_msgs::msg::PoseStamped & source,
    const std::string & target_frame,
    geometry_msgs::msg::PoseStamped & target)
  {
    try {
      target = tf_buffer_->transform(source, target_frame, tf2::durationFromSec(0.05));
      return true;
    } catch (const tf2::TransformException & stamped_ex) {
      try {
        auto latest_source = source;
        latest_source.header.stamp = rclcpp::Time(0);
        target = tf_buffer_->transform(latest_source, target_frame, tf2::durationFromSec(0.05));
        target.header.stamp = source.header.stamp;
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 3000,
          "Detection timestamp has no exact TF; using latest transform: %s", stamped_ex.what());
        return true;
      } catch (const tf2::TransformException & latest_ex) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 1000, "Cannot transform pose to %s: %s",
          target_frame.c_str(), latest_ex.what());
        return false;
      }
    }
  }

  nav_msgs::msg::Path transformPath(const nav_msgs::msg::Path & source)
  {
    nav_msgs::msg::Path target;
    target.header = source.header;
    target.header.frame_id = map_frame_;
    target.poses.reserve(source.poses.size());
    for (const auto & pose : source.poses) {
      geometry_msgs::msg::PoseStamped transformed;
      if (!transformPose(pose, transformed)) {
        target.poses.clear();
        return target;
      }
      target.poses.push_back(transformed);
    }
    return target;
  }

  bool forwardCoordinateInVehicle(
    const geometry_msgs::msg::PoseStamped & source, double & forward_m)
  {
    if (source.header.frame_id == vehicle_frame_) {
      forward_m = source.pose.position.x;
      return std::isfinite(forward_m);
    }

    try {
      auto latest_source = source;
      latest_source.header.stamp = rclcpp::Time(0);
      geometry_msgs::msg::PoseStamped vehicle_pose =
        tf_buffer_->transform(latest_source, vehicle_frame_, tf2::durationFromSec(0.05));
      forward_m = vehicle_pose.pose.position.x;
      return std::isfinite(forward_m);
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 3000,
        "Cannot order lane path in %s frame: %s", vehicle_frame_.c_str(), ex.what());
      return false;
    }
  }

  nav_msgs::msg::Path removeNearDuplicatePoints(const nav_msgs::msg::Path & source)
  {
    if (source.poses.size() < 2) {
      return source;
    }

    nav_msgs::msg::Path target = source;
    target.poses.clear();
    target.poses.reserve(source.poses.size());
    target.poses.push_back(source.poses.front());

    for (std::size_t index = 1; index < source.poses.size(); ++index) {
      const auto & previous = target.poses.back().pose.position;
      const auto & current = source.poses[index].pose.position;
      const double distance = std::hypot(current.x - previous.x, current.y - previous.y);
      if (distance >= min_lane_point_spacing_m_) {
        target.poses.push_back(source.poses[index]);
      }
    }

    for (std::size_t index = 0; index < target.poses.size(); ++index) {
      const double yaw = pathYaw(target, index);
      target.poses[index].pose.orientation.x = 0.0;
      target.poses[index].pose.orientation.y = 0.0;
      target.poses[index].pose.orientation.z = std::sin(0.5 * yaw);
      target.poses[index].pose.orientation.w = std::cos(0.5 * yaw);
    }
    return target;
  }

  nav_msgs::msg::Path normalizeLanePath(const nav_msgs::msg::Path & source)
  {
    nav_msgs::msg::Path normalized = removeNearDuplicatePoints(source);
    const double length_m = pathLength(normalized);
    if (static_cast<int>(normalized.poses.size()) < min_lane_points_ ||
      length_m < min_lane_path_length_m_)
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Rejecting degenerate lane path: points=%zu length=%.3f m",
        normalized.poses.size(), length_m);
      normalized.poses.clear();
    }
    return normalized;
  }

  geometry_msgs::msg::PoseArray transformPoseArray(const geometry_msgs::msg::PoseArray & source)
  {
    geometry_msgs::msg::PoseArray target;
    target.header = source.header;
    target.header.frame_id = map_frame_;
    for (const auto & pose : source.poses) {
      geometry_msgs::msg::PoseStamped stamped;
      stamped.header = source.header;
      stamped.pose = pose;
      geometry_msgs::msg::PoseStamped transformed;
      if (transformPose(stamped, transformed)) {
        target.poses.push_back(transformed.pose);
      }
    }
    return target;
  }

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<perception_msgs::msg::PerceptionResult>::SharedPtr perception_result_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr right_lane_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr left_lane_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr right_boundary_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr left_boundary_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr divider_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr cone_corridor_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr cone_corridor_visual_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr cone_corridor_left_boundary_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr cone_corridor_right_boundary_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cone_corridor_dbscan_inliers_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cone_corridor_mst_cluster_a_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cone_corridor_mst_cluster_b_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr map_prior_outer_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr map_prior_inner_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr map_prior_divider_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr map_prior_outer_lane_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr map_prior_inner_lane_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr map_prior_right_lane_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr map_prior_left_lane_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr cones_map_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr obstacles_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr detection_debug_pub_;
  rclcpp::TimerBase::SharedPtr map_prior_debug_timer_;
  rclcpp::TimerBase::SharedPtr map_only_timer_;
  geometry_msgs::msg::PoseArray last_cones_;
  geometry_msgs::msg::PoseArray last_projected_cones_;
  geometry_msgs::msg::PoseArray last_projected_obstacles_;
  std::optional<perception_msgs::msg::PerceptionResult> pending_detection_result_;
  Point2 locked_cone_corridor_activation_cone_;
  cv::Mat latest_depth_image_;
  std_msgs::msg::Header latest_depth_header_;
  nav_msgs::msg::Path last_right_lane_;
  nav_msgs::msg::Path last_left_lane_;
  nav_msgs::msg::Path last_valid_corridor_;
  rclcpp::Time last_lane_detection_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_cone_detection_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_valid_corridor_time_{0, 0, RCL_ROS_TIME};
  bool cone_corridor_activation_cone_locked_ = false;
  bool cone_corridor_established_ = false;
  std::string perception_result_topic_;
  std::string depth_topic_;
  bool depth_aligned_to_color_ = false;
  std::string right_lane_topic_;
  std::string left_lane_topic_;
  std::string right_boundary_topic_;
  std::string left_boundary_topic_;
  std::string divider_topic_;
  std::string cone_corridor_topic_;
  std::string cone_corridor_visual_topic_;
  std::string cone_corridor_left_boundary_topic_;
  std::string cone_corridor_right_boundary_topic_;
  std::string cone_corridor_dbscan_inliers_topic_;
  std::string cone_corridor_mst_cluster_a_topic_;
  std::string cone_corridor_mst_cluster_b_topic_;
  std::string cones_map_topic_;
  std::string obstacles_topic_;
  std::string detection_debug_topic_;
  std::string map_frame_;
  std::string vehicle_frame_;
  std::string map_prior_csv_path_;
  double borrow_lane_offset_m_ = 0.40;
  double cone_pair_max_forward_delta_m_ = 0.75;
  int min_lane_points_ = 4;
  int min_cone_pairs_ = 2;
  int min_valid_lane_frames_ = 2;
  int consecutive_valid_lane_frames_ = 0;
  int perception_lane_samples_ = 30;
  int min_map_boundary_support_points_ = 5;
  double min_lane_path_length_m_ = 0.30;
  double min_lane_point_spacing_m_ = 0.02;
  double lane_hold_seconds_ = 1.0;
  double obstacle_hold_seconds_ = 0.5;
  double obstacle_track_gate_m_ = 0.45;
  double obstacle_track_smoothing_alpha_ = 0.35;
  int obstacle_track_min_hits_ = 2;
  double obstacle_track_min_confirm_time_s_ = 0.12;
  double obstacle_track_max_publish_stale_s_ = 0.35;
  bool filter_obstacles_by_right_lane_ = true;
  double obstacle_lane_inner_tolerance_m_ = 0.05;
  double obstacle_lane_outer_tolerance_m_ = 0.01;
  double obstacle_filter_lookahead_m_ = 3.0;
  double obstacle_filter_behind_m_ = 0.10;
  double obstacle_max_map_lateral_error_m_ = 0.12;
  double map_track_occupancy_resolution_m_ = 0.05;
  bool use_depth_map_obstacle_gate_ = true;
  double obstacle_depth_min_m_ = 0.30;
  double obstacle_depth_max_m_ = 5.00;
  double cone_depth_max_m_ = 3.00;
  int obstacle_depth_min_pixels_ = 20;
  double obstacle_depth_bbox_overlap_min_ratio_ = 0.05;
  double obstacle_projection_pixel_gate_ = 90.0;
  double obstacle_depth_interval_margin_m_ = 0.25;
  int obstacle_depth_projection_radius_px_ = 10;
  bool enable_depth_only_forward_obstacle_ = false;
  int depth_only_obstacle_min_pixels_ = 60;
  double depth_only_obstacle_foreground_margin_m_ = 0.15;
  int obstacle_cluster_min_pixels_ = 80;
  int obstacle_cluster_morph_kernel_ = 3;
  int obstacle_cluster_max_count_ = 4;
  double yolo_cluster_iou_or_pixel_gate_ = 25.0;
  double cone_hold_seconds_ = 0.3;
  double cone_corridor_hold_seconds_ = 0.3;
  double cone_corridor_min_length_m_ = 0.35;
  double cone_corridor_max_entrance_forward_m_ = 3.0;
  double cone_corridor_activation_distance_m_ = 2.5;
  double cone_corridor_entrance_extension_m_ = 0.0;
  int cone_boundary_min_points_ = 3;
  double map_boundary_gate_m_ = 0.08;
  double map_local_lookahead_m_ = 2.5;
  double map_local_behind_m_ = 0.2;
  double map_only_publish_rate_hz_ = 30.0;
  bool use_map_prior_ = true;
  bool map_only_mode_ = false;
  bool map_prior_loaded_ = false;
  bool map_direction_initialized_ = false;
  bool map_outer_is_right_ = false;
  bool map_index_forward_increasing_ = true;
  std::size_t debug_raw_obstacles_ = 0;
  std::size_t debug_transformed_obstacles_ = 0;
  std::size_t debug_filtered_obstacles_ = 0;
  std::size_t debug_selected_obstacles_ = 0;
  std::size_t debug_tracked_obstacles_ = 0;
  std::size_t debug_raw_cones_ = 0;
  std::size_t debug_cone_rail_a_ = 0;
  std::size_t debug_cone_rail_b_ = 0;
  std::size_t debug_corridor_points_ = 0;
  bool debug_corridor_valid_ = false;
  std::string debug_rejected_reason_ = "none";
  std::vector<ObstacleTrack> obstacle_tracks_;
  std::vector<Point2> map_outer_boundary_;
  std::vector<Point2> map_inner_boundary_;
  std::vector<Point2> map_centerline_;
  std::vector<Point2> map_track_polygon_;
  std::vector<Point2> map_right_lane_polygon_;
  OccupancyGrid2D map_track_occupancy_grid_;
  OccupancyGrid2D map_right_lane_occupancy_grid_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<BevPlanningBridgeNode>());
  rclcpp::shutdown();
  return 0;
}
