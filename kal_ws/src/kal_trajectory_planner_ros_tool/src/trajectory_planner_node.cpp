#include <rclcpp_components/register_node_macro.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>

#include "kal_trajectory_planner_ros_tool/trajectory_planner_node.hpp"

namespace kal_trajectory_planner_ros_tool {

namespace {

kal_trajectory_planner::Time plannerTimeNow()
{
    return std::chrono::steady_clock::now();
}

bool isFresh(const kal_trajectory_planner::Time& stamp,
             const kal_trajectory_planner::Duration& timeout,
             const kal_trajectory_planner::Time& now)
{
    return stamp.time_since_epoch().count() > 0.0 && now >= stamp && (now - stamp) <= timeout;
}

std::string stateName(kal_trajectory_planner::PlanningState state)
{
    using State = kal_trajectory_planner::PlanningState;
    switch (state) {
    case State::FOLLOW_LANE: return "FOLLOW_LANE";
    case State::LEFT_BORROW: return "LEFT_BORROW";
    case State::PASS_OBSTACLE: return "PASS_OBSTACLE";
    case State::RETURN_TO_LANE: return "RETURN_TO_LANE";
    case State::ENTER_CONE_CORRIDOR: return "ENTER_CONE_CORRIDOR";
    case State::STOP: return "STOP";
    }
    return "UNKNOWN";
}

std::string referenceSourceName(kal_trajectory_planner::ReferenceSource source)
{
    using Source = kal_trajectory_planner::ReferenceSource;
    switch (source) {
    case Source::NONE: return "NONE";
    case Source::RIGHT_LANE: return "RIGHT_LANE";
    case Source::LEFT_LANE: return "LEFT_LANE";
    case Source::LEFT_OFFSET_FALLBACK: return "LEFT_OFFSET_FALLBACK";
    case Source::BLEND_LEFT_TO_RIGHT: return "BLEND_LEFT_TO_RIGHT";
    case Source::BLEND_RIGHT_TO_LEFT: return "BLEND_RIGHT_TO_LEFT";
    case Source::CONE_CORRIDOR: return "CONE_CORRIDOR";
    case Source::EGO_TO_LEFT_LANE: return "EGO_TO_LEFT_LANE";
    }
    return "UNKNOWN";
}

double pathLength(const kal_trajectory_planner::Path& path)
{
    double length = 0.0;
    for (std::size_t index = 1; index < path.size(); ++index) {
        length += (path[index] - path[index - 1]).norm();
    }
    return length;
}

double trajectoryLength(const kal_trajectory_planner::PlannedTrajectory& trajectory)
{
    double length = 0.0;
    for (std::size_t index = 1; index < trajectory.size(); ++index) {
        const double dx = trajectory[index].x - trajectory[index - 1].x;
        const double dy = trajectory[index].y - trajectory[index - 1].y;
        length += std::hypot(dx, dy);
    }
    return length;
}

double nearestLateralSide(const kal_trajectory_planner::Path& lane,
                          const Eigen::Isometry2d& ego_pose)
{
    if (lane.empty()) {
        return 0.0;
    }

    const auto ego = ego_pose.translation();
    const auto heading = ego_pose.rotation() * Eigen::Vector2d::UnitX();
    double best_distance = std::numeric_limits<double>::infinity();
    double best_side = 0.0;
    for (const auto& point : lane) {
        const Eigen::Vector2d delta = point - ego;
        const double distance = delta.squaredNorm();
        if (distance < best_distance) {
            best_distance = distance;
            best_side = heading.x() * delta.y() - heading.y() * delta.x();
        }
    }
    return best_side;
}

std::string formatPlannerDiagnostics(
    const kal_trajectory_planner::LocalScene& scene,
    const kal_trajectory_planner::PlanningResult& result)
{
    std::ostringstream stream;
    stream.setf(std::ios::fixed);
    stream.precision(3);
    stream
        << " ref=" << referenceSourceName(result.reference_source)
        << " global_map=" << (
            scene.right_lane_centerline.size() > 200 ? "true" : "false")
        << " right_lane_points=" << scene.right_lane_centerline.size()
        << " right_lane_len=" << pathLength(scene.right_lane_centerline)
        << " left_lane_points=" << scene.left_lane_centerline.size()
        << " left_lane_len=" << pathLength(scene.left_lane_centerline)
        << " objects=" << scene.objects.size()
        << " traj_points=" << result.points.size()
        << " traj_len=" << trajectoryLength(result.points)
        << " valid=" << (result.valid ? "true" : "false")
        << result.debug_info;
    return stream.str();
}

} // namespace

TrajectoryPlannerNode::TrajectoryPlannerNode(const rclcpp::NodeOptions & options)
: rclcpp::Node("planning", options)
{
    // Core params
    this->declare_parameter("desired_speed", planner_config_.desired_speed);
    this->declare_parameter("avoidance_turn_speed", planner_config_.avoidance_turn_speed);
    this->declare_parameter("cone_corridor_speed", planner_config_.cone_corridor_speed);
    this->declare_parameter("trajectory_length", planner_config_.trajectory_length);
    this->declare_parameter("trajectory_num_of_points", static_cast<int>(planner_config_.trajectory_num_of_points));
    this->declare_parameter("path_convergence_length_m", planner_config_.path_convergence_length_m);
    this->declare_parameter("max_reference_lateral_error_m", planner_config_.max_reference_lateral_error_m);
    this->declare_parameter("obstacle_lookahead_distance", planner_config_.obstacle_lookahead_distance);
    this->declare_parameter("obstacle_safety_margin", planner_config_.obstacle_safety_margin);
    this->declare_parameter("current_lane_half_width", planner_config_.current_lane_half_width);
    this->declare_parameter("left_avoidance_offset", planner_config_.left_avoidance_offset);
    this->declare_parameter("lane_change_length_m", planner_config_.lane_change_length_m);
    this->declare_parameter("return_lane_change_length_m", planner_config_.return_lane_change_length_m);
    this->declare_parameter(
        "lane_change_convergence_length_m",
        planner_config_.lane_change_convergence_length_m);
    this->declare_parameter("planning_wheel_base_m", planner_config_.planning_wheel_base_m);
    this->declare_parameter(
        "planning_steering_angle_limit_rad",
        planner_config_.planning_steering_angle_limit_rad);
    this->declare_parameter(
        "lane_change_curvature_safety_factor",
        planner_config_.lane_change_curvature_safety_factor);
    this->declare_parameter("lane_reached_tolerance_m", planner_config_.lane_reached_tolerance_m);
    this->declare_parameter("pass_clearance_distance", planner_config_.pass_clearance_distance);
    this->declare_parameter("return_lane_lookahead_distance", planner_config_.return_lane_lookahead_distance);
    this->declare_parameter("stop_distance_before_target", planner_config_.stop_distance_before_target);
    this->declare_parameter(
        "cone_corridor_activation_lookahead_m",
        planner_config_.cone_corridor_activation_lookahead_m);
    this->declare_parameter("cone_corridor_lane_gate_m", planner_config_.cone_corridor_lane_gate_m);
    this->declare_parameter(
        "cone_corridor_stable_lookahead_m",
        planner_config_.cone_corridor_stable_lookahead_m);
    this->declare_parameter(
        "cone_corridor_update_blend_m",
        planner_config_.cone_corridor_update_blend_m);
    this->declare_parameter(
        "cone_corridor_min_extension_m",
        planner_config_.cone_corridor_min_extension_m);
    this->declare_parameter("obstacle_clear_frames", static_cast<int64_t>(planner_config_.obstacle_clear_frames));
    this->declare_parameter("return_lane_frames", static_cast<int64_t>(planner_config_.return_lane_frames));
    this->declare_parameter("vehicle_width", planner_config_.vehicle_width);
    this->declare_parameter("vehicle_length", planner_config_.vehicle_length);
    this->declare_parameter("obstacle_width", planner_config_.obstacle_width);
    this->declare_parameter("obstacle_length", planner_config_.obstacle_length);
    this->declare_parameter("lane_width", planner_config_.lane_width);
    this->declare_parameter("timer_rate", 10.0);
    this->declare_parameter("lane_input_timeout_s", 1.5);
    this->declare_parameter("use_global_map_reference", true);
    this->declare_parameter("path_subscriber_queue_size", 10);
    this->declare_parameter("trajectory_publisher_queue_size", 10);
    this->declare_parameter<std::string>("map_frame", kal_trajectory_planner::kMapFrame);
    this->declare_parameter<std::string>("vehicle_frame", kal_trajectory_planner::kVehicleFrame);

    // Load core params
    planner_config_.desired_speed = this->get_parameter("desired_speed").as_double();
    planner_config_.avoidance_turn_speed =
        this->get_parameter("avoidance_turn_speed").as_double();
    planner_config_.cone_corridor_speed =
        this->get_parameter("cone_corridor_speed").as_double();
    planner_config_.trajectory_length = this->get_parameter("trajectory_length").as_double();
    planner_config_.trajectory_num_of_points =
        static_cast<uint16_t>(this->get_parameter("trajectory_num_of_points").as_int());
    planner_config_.path_convergence_length_m = this->get_parameter("path_convergence_length_m").as_double();
    planner_config_.max_reference_lateral_error_m =
        this->get_parameter("max_reference_lateral_error_m").as_double();
    planner_config_.obstacle_lookahead_distance = this->get_parameter("obstacle_lookahead_distance").as_double();
    planner_config_.obstacle_safety_margin = this->get_parameter("obstacle_safety_margin").as_double();
    planner_config_.current_lane_half_width = this->get_parameter("current_lane_half_width").as_double();
    planner_config_.left_avoidance_offset = this->get_parameter("left_avoidance_offset").as_double();
    planner_config_.lane_change_length_m = this->get_parameter("lane_change_length_m").as_double();
    planner_config_.return_lane_change_length_m =
        this->get_parameter("return_lane_change_length_m").as_double();
    planner_config_.lane_change_convergence_length_m =
        this->get_parameter("lane_change_convergence_length_m").as_double();
    planner_config_.planning_wheel_base_m = this->get_parameter("planning_wheel_base_m").as_double();
    planner_config_.planning_steering_angle_limit_rad =
        this->get_parameter("planning_steering_angle_limit_rad").as_double();
    planner_config_.lane_change_curvature_safety_factor =
        this->get_parameter("lane_change_curvature_safety_factor").as_double();
    planner_config_.lane_reached_tolerance_m = this->get_parameter("lane_reached_tolerance_m").as_double();
    planner_config_.pass_clearance_distance = this->get_parameter("pass_clearance_distance").as_double();
    planner_config_.return_lane_lookahead_distance = this->get_parameter("return_lane_lookahead_distance").as_double();
    planner_config_.stop_distance_before_target = this->get_parameter("stop_distance_before_target").as_double();
    planner_config_.cone_corridor_activation_lookahead_m =
        this->get_parameter("cone_corridor_activation_lookahead_m").as_double();
    planner_config_.cone_corridor_lane_gate_m =
        this->get_parameter("cone_corridor_lane_gate_m").as_double();
    planner_config_.cone_corridor_stable_lookahead_m =
        this->get_parameter("cone_corridor_stable_lookahead_m").as_double();
    planner_config_.cone_corridor_update_blend_m =
        this->get_parameter("cone_corridor_update_blend_m").as_double();
    planner_config_.cone_corridor_min_extension_m =
        this->get_parameter("cone_corridor_min_extension_m").as_double();
    planner_config_.obstacle_clear_frames =
        static_cast<uint16_t>(this->get_parameter("obstacle_clear_frames").as_int());
    planner_config_.return_lane_frames =
        static_cast<uint16_t>(this->get_parameter("return_lane_frames").as_int());
    planner_config_.vehicle_width = this->get_parameter("vehicle_width").as_double();
    planner_config_.vehicle_length = this->get_parameter("vehicle_length").as_double();
    planner_config_.obstacle_width = this->get_parameter("obstacle_width").as_double();
    planner_config_.obstacle_length = this->get_parameter("obstacle_length").as_double();
    planner_config_.lane_width = this->get_parameter("lane_width").as_double();

    desired_speed_ = planner_config_.desired_speed;
    trajectory_length_ = planner_config_.trajectory_length;
    trajectory_num_of_points_ = static_cast<int>(planner_config_.trajectory_num_of_points);
    timer_rate_ = this->get_parameter("timer_rate").as_double();
    lane_input_timeout_s_ = this->get_parameter("lane_input_timeout_s").as_double();
    use_global_map_reference_ = this->get_parameter("use_global_map_reference").as_bool();
    map_frame_ = this->get_parameter("map_frame").as_string();
    vehicle_frame_ = this->get_parameter("vehicle_frame").as_string();
    path_subscriber_queue_size_ = this->get_parameter("path_subscriber_queue_size").as_int();
    trajectory_publisher_queue_size_ = this->get_parameter("trajectory_publisher_queue_size").as_int();

    // TF
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // Inputs / outputs
    path_sub_ = this->create_subscription<nav_msgs::msg::Path>(
        "input_path",
        rclcpp::QoS(path_subscriber_queue_size_),
        std::bind(&TrajectoryPlannerNode::pathCallback, this, std::placeholders::_1));

    left_lane_sub_ = this->create_subscription<nav_msgs::msg::Path>(
        "left_lane_centerline",
        rclcpp::QoS(path_subscriber_queue_size_),
        std::bind(&TrajectoryPlannerNode::leftLaneCallback, this, std::placeholders::_1));

    const auto map_qos = rclcpp::QoS(1).transient_local().reliable();
    global_right_lane_sub_ = this->create_subscription<nav_msgs::msg::Path>(
        "global_right_lane_centerline",
        map_qos,
        std::bind(&TrajectoryPlannerNode::globalRightLaneCallback, this, std::placeholders::_1));

    global_left_lane_sub_ = this->create_subscription<nav_msgs::msg::Path>(
        "global_left_lane_centerline",
        map_qos,
        std::bind(&TrajectoryPlannerNode::globalLeftLaneCallback, this, std::placeholders::_1));

    cone_corridor_sub_ = this->create_subscription<nav_msgs::msg::Path>(
        "cone_corridor_centerline",
        rclcpp::QoS(path_subscriber_queue_size_),
        std::bind(&TrajectoryPlannerNode::coneCorridorCallback, this, std::placeholders::_1));

    obstacles_sub_ = this->create_subscription<geometry_msgs::msg::PoseArray>(
        "obstacles",
        rclcpp::QoS(path_subscriber_queue_size_),
        std::bind(&TrajectoryPlannerNode::obstaclesCallback, this, std::placeholders::_1));

    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "odom",
        rclcpp::SensorDataQoS(),
        std::bind(&TrajectoryPlannerNode::odomCallback, this, std::placeholders::_1));

    trajectory_pub_ = this->create_publisher<nav_msgs::msg::Path>(
        "planned_trajectory",
        rclcpp::QoS(trajectory_publisher_queue_size_));
    state_pub_ = this->create_publisher<std_msgs::msg::String>("planning_state", 10);

    timer_ = this->create_wall_timer(
        std::chrono::duration<double>(1.0 / timer_rate_),
        std::bind(&TrajectoryPlannerNode::timerCallback, this));

    RCLCPP_INFO(get_logger(),
        "Planning node configured with map_frame='%s', vehicle_frame='%s', global_map_reference=%s",
        map_frame_.c_str(), vehicle_frame_.c_str(), use_global_map_reference_ ? "true" : "false");
}

void TrajectoryPlannerNode::pathCallback(const nav_msgs::msg::Path::SharedPtr msg)
{
    const auto lane = conversions::pathMsgToPath(*msg);
    if (lane.size() < 2) {
        return;
    }
    right_lane_stamp_ = plannerTimeNow();
    latest_scene_.header.stamp = right_lane_stamp_;
    latest_scene_.header.frame_id = map_frame_;
    latest_scene_.lane_centerline = lane;
    latest_scene_.right_lane_centerline = latest_scene_.lane_centerline;
    latest_scene_.scene_flags |= kal_trajectory_planner::LANE_VALID;
    right_lane_received_ = true;
}

void TrajectoryPlannerNode::leftLaneCallback(const nav_msgs::msg::Path::SharedPtr msg)
{
    const auto lane = conversions::pathMsgToPath(*msg);
    if (lane.size() < 2) {
        return;
    }
    left_lane_stamp_ = plannerTimeNow();
    latest_scene_.left_lane_centerline = lane;
    left_lane_received_ = true;
}

void TrajectoryPlannerNode::globalRightLaneCallback(const nav_msgs::msg::Path::SharedPtr msg)
{
    const auto lane = conversions::pathMsgToPath(*msg);
    if (lane.size() < 2) {
        return;
    }
    global_right_lane_centerline_ = lane;
    global_right_lane_received_ = true;
}

void TrajectoryPlannerNode::globalLeftLaneCallback(const nav_msgs::msg::Path::SharedPtr msg)
{
    const auto lane = conversions::pathMsgToPath(*msg);
    if (lane.size() < 2) {
        return;
    }
    global_left_lane_centerline_ = lane;
    global_left_lane_received_ = true;
}

void TrajectoryPlannerNode::coneCorridorCallback(const nav_msgs::msg::Path::SharedPtr msg)
{
    const auto corridor = conversions::pathMsgToPath(*msg);
    if (corridor.size() < 2) {
        latest_scene_.cone_corridor.reset();
        latest_scene_.scene_flags &= ~kal_trajectory_planner::CONE_CORRIDOR_VALID;
        return;
    }

    kal_trajectory_planner::Corridor model;
    model.valid = true;
    model.centerline = corridor;
    latest_scene_.cone_corridor = model;
    latest_scene_.scene_flags |= kal_trajectory_planner::CONE_CORRIDOR_VALID;

    cone_corridor_stamp_ = plannerTimeNow();
    cone_corridor_received_ = true;
}

void TrajectoryPlannerNode::obstaclesCallback(const geometry_msgs::msg::PoseArray::SharedPtr msg)
{
    latest_scene_.objects.clear();
    if (!msg->header.frame_id.empty() && msg->header.frame_id != map_frame_) {
        latest_scene_.scene_flags &= ~kal_trajectory_planner::SceneFlag::OBSTACLE_AHEAD;
        obstacles_received_ = false;
        RCLCPP_WARN_THROTTLE(
            get_logger(),
            *get_clock(),
            2000,
            "Ignoring obstacles in frame '%s'; expected '%s'",
            msg->header.frame_id.c_str(),
            map_frame_.c_str());
        return;
    }

    latest_scene_.objects.reserve(msg->poses.size());
    for (const auto& pose : msg->poses) {
        kal_trajectory_planner::SceneObject object;
        object.class_id = kal_trajectory_planner::ObjectClass::OBSTACLE;
        object.position = Eigen::Vector2d(pose.position.x, pose.position.y);
        object.size = Eigen::Vector2d(planner_config_.obstacle_width, planner_config_.obstacle_length);
        latest_scene_.objects.push_back(object);
    }

    if (!latest_scene_.objects.empty()) {
        latest_scene_.scene_flags |= kal_trajectory_planner::SceneFlag::OBSTACLE_AHEAD;
    } else {
        latest_scene_.scene_flags &= ~kal_trajectory_planner::SceneFlag::OBSTACLE_AHEAD;
    }

    obstacles_stamp_ = plannerTimeNow();
    obstacles_received_ = true;
}

void TrajectoryPlannerNode::odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg)
{
    const auto& linear = msg->twist.twist.linear;
    latest_longitudinal_speed_ = std::hypot(linear.x, linear.y);
    latest_speed_stamp_ = plannerTimeNow();
    speed_received_ = true;
}

bool TrajectoryPlannerNode::validateFreshInputs(const kal_trajectory_planner::Time& now)
{
    bool valid = true;
    const bool global_map_reference_ready =
        use_global_map_reference_ &&
        global_right_lane_received_ &&
        global_left_lane_received_ &&
        global_right_lane_centerline_.size() >= 2 &&
        global_left_lane_centerline_.size() >= 2;

    if (!right_lane_received_ && !global_map_reference_ready) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                             "No right lane centerline or global map reference received yet.");
        valid = false;
    } else if (!global_map_reference_ready && !isFresh(
            right_lane_stamp_,
            kal_trajectory_planner::Duration(std::max(0.1, lane_input_timeout_s_)),
            now)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                             "Right lane centerline is stale.");
        valid = false;
    }

    if (left_lane_received_ &&
        !isFresh(
            left_lane_stamp_,
            kal_trajectory_planner::Duration(std::max(0.1, lane_input_timeout_s_)),
            now)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                             "Left lane centerline is stale; keep right-lane only.");
        latest_scene_.left_lane_centerline.clear();
        left_lane_received_ = false;
    }

    if (cone_corridor_received_ &&
        !isFresh(
            cone_corridor_stamp_,
            kal_trajectory_planner::Duration(std::max(0.1, lane_input_timeout_s_)),
            now)) {
        latest_scene_.cone_corridor.reset();
        latest_scene_.scene_flags &= ~kal_trajectory_planner::CONE_CORRIDOR_VALID;
        cone_corridor_received_ = false;
    }

    if (obstacles_received_ &&
        !isFresh(
            obstacles_stamp_,
            kal_trajectory_planner::Duration(std::max(0.1, lane_input_timeout_s_)),
            now)) {
        latest_scene_.objects.clear();
        latest_scene_.scene_flags &= ~kal_trajectory_planner::OBSTACLE_AHEAD;
        obstacles_received_ = false;
    }

    if (!ego_received_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                             "No ego pose received yet.");
        valid = false;
    } else if (!isFresh(ego_stamp_, kal_trajectory_planner::kEgoStateFreshnessTimeout, now)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                             "Ego pose is stale.");
        valid = false;
    }

    return valid;
}

void TrajectoryPlannerNode::publishInvalidTrajectory(const kal_trajectory_planner::Time& now)
{
    kal_trajectory_planner::PlanningResult invalid_result;
    invalid_result.header.stamp = now;
    invalid_result.header.frame_id = map_frame_;
    invalid_result.state = kal_trajectory_planner::PlanningState::STOP;
    invalid_result.valid = false;

    trajectory_pub_->publish(conversions::planningResultToPathMsg(invalid_result, map_frame_));
    std_msgs::msg::String state_msg;
    state_msg.data = "STOP_INVALID_INPUT " + formatPlannerDiagnostics(latest_scene_, invalid_result);
    state_pub_->publish(state_msg);
}

void TrajectoryPlannerNode::timerCallback()
{
    const auto now = plannerTimeNow();

    // Vehicle pose from TF (map -> vehicle frame)
    geometry_msgs::msg::TransformStamped tf;
    try {
        tf = tf_buffer_->lookupTransform(map_frame_, vehicle_frame_, tf2::TimePointZero);
    } catch (const tf2::TransformException & ex) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "TF unavailable (%s -> %s): %s",
                             map_frame_.c_str(), vehicle_frame_.c_str(), ex.what());
        publishInvalidTrajectory(now);
        return;
    }

    const Eigen::Isometry3d pose3d = tf2::transformToEigen(tf);
    const Eigen::Isometry2d pose2d = conversions::isometry2dFromIsometry3d(pose3d);
    ego_stamp_ = now;
    ego_received_ = true;

    if (!validateFreshInputs(now)) {
        publishInvalidTrajectory(now);
        return;
    }

    kal_trajectory_planner::EgoState ego;
    ego.header.stamp = now;
    ego.header.frame_id = map_frame_;
    ego.pose = pose2d;
    ego.longitudinal_speed = speed_received_ ? latest_longitudinal_speed_ : 0.0;

    latest_scene_.header.stamp = now;
    auto planning_scene = sceneForPlanning(pose2d);
    auto planning_result = planner_.plan(planning_scene, ego, planner_config_, now);
    auto traj_msg = conversions::planningResultToPathMsg(planning_result, map_frame_);

    trajectory_pub_->publish(traj_msg);
    std_msgs::msg::String state_msg;
    state_msg.data = stateName(planning_result.state) +
        " " + formatPlannerDiagnostics(planning_scene, planning_result);
    state_pub_->publish(state_msg);
}

kal_trajectory_planner::LocalScene TrajectoryPlannerNode::sceneForPlanning(
    const Eigen::Isometry2d& ego_pose)
{
    kal_trajectory_planner::LocalScene scene = latest_scene_;
    if (use_global_map_reference_ &&
        global_right_lane_received_ &&
        global_left_lane_received_ &&
        global_right_lane_centerline_.size() >= 2 &&
        global_left_lane_centerline_.size() >= 2) {
        scene.right_lane_centerline = global_right_lane_centerline_;
        scene.left_lane_centerline = global_left_lane_centerline_;
        scene.lane_centerline = scene.right_lane_centerline;
        scene.scene_flags |= kal_trajectory_planner::LANE_VALID;
        return scene;
    }

    initializeRightLaneSelection(scene, ego_pose);
    if (swap_lane_topics_) {
        std::swap(scene.right_lane_centerline, scene.left_lane_centerline);
    }
    scene.lane_centerline = scene.right_lane_centerline;
    return scene;
}

void TrajectoryPlannerNode::initializeRightLaneSelection(
    const kal_trajectory_planner::LocalScene& scene,
    const Eigen::Isometry2d& ego_pose)
{
    if (lane_side_initialized_ ||
        scene.right_lane_centerline.size() < 2 ||
        scene.left_lane_centerline.size() < 2) {
        return;
    }

    const double right_topic_side = nearestLateralSide(scene.right_lane_centerline, ego_pose);
    const double left_topic_side = nearestLateralSide(scene.left_lane_centerline, ego_pose);
    swap_lane_topics_ = left_topic_side < right_topic_side;
    lane_side_initialized_ = true;

    RCLCPP_INFO(
        get_logger(),
        "Initialized planning lane side: %s topic is vehicle-right "
        "(right_topic_side=%.3f, left_topic_side=%.3f)",
        swap_lane_topics_ ? "left_lane_centerline" : "right_lane_centerline",
        right_topic_side,
        left_topic_side);
}

} // namespace kal_trajectory_planner_ros_tool

RCLCPP_COMPONENTS_REGISTER_NODE(kal_trajectory_planner_ros_tool::TrajectoryPlannerNode)
