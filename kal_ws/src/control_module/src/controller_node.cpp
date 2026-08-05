#include "control_module/controller_node.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

#include "control_module/math_utils.hpp"

namespace control_module {

ControllerNode::ControllerNode(const rclcpp::NodeOptions & options)
: rclcpp::Node("control_module", options),
  controller_(controller_parameters_)
{
  declareParameters();
  loadParameters();
  controller_.setParameters(controller_parameters_);
  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  trajectory_sub_ = create_subscription<nav_msgs::msg::Path>(
    trajectory_topic_,
    rclcpp::QoS(5),
    std::bind(&ControllerNode::trajectoryCallback, this, std::placeholders::_1));

  planning_state_sub_ = create_subscription<std_msgs::msg::String>(
    planning_state_topic_,
    rclcpp::QoS(5),
    std::bind(&ControllerNode::planningStateCallback, this, std::placeholders::_1));

  ego_state_sub_ = create_subscription<nav_msgs::msg::Odometry>(
    ego_state_topic_,
    rclcpp::SensorDataQoS(),
    std::bind(&ControllerNode::egoStateCallback, this, std::placeholders::_1));

  command_pub_ = create_publisher<ackermann_msgs::msg::AckermannDriveStamped>(
    command_topic_,
    rclcpp::QoS(5));
  command_marker_pub_ = create_publisher<visualization_msgs::msg::Marker>(
    "debug/control_command_viz",
    rclcpp::QoS(5));
  lookahead_point_pub_ = create_publisher<geometry_msgs::msg::PointStamped>(
    "debug/lookahead_point",
    rclcpp::QoS(5));

  const double period = control_loop_rate_ > 0.0 ? 1.0 / control_loop_rate_ : 0.05;
  timer_ = create_wall_timer(
    std::chrono::duration<double>(period),
    std::bind(&ControllerNode::controlLoopCallback, this));

  RCLCPP_INFO(
    get_logger(),
    "control_module started: trajectory='%s', ego_state='%s', command='%s'",
    trajectory_topic_.c_str(),
    ego_state_topic_.c_str(),
    command_topic_.c_str());
}

void ControllerNode::declareParameters()
{
  declare_parameter("trajectory_topic", trajectory_topic_);
  declare_parameter("ego_state_topic", ego_state_topic_);
  declare_parameter("planning_state_topic", planning_state_topic_);
  declare_parameter("command_topic", command_topic_);
  declare_parameter("map_frame", map_frame_);
  declare_parameter("vehicle_frame", vehicle_frame_);
  declare_parameter("control_loop_rate", control_loop_rate_);
  declare_parameter("trajectory_timeout", trajectory_timeout_);
  declare_parameter("ego_state_timeout", ego_state_timeout_);
  declare_parameter("fallback_reference_speed", fallback_reference_speed_);
  declare_parameter("fallback_trajectory_dt", fallback_trajectory_dt_);
  declare_parameter("lane_change_stanley_gain_scale", lane_change_stanley_gain_scale_);
  declare_parameter("lane_change_heading_gain_scale", lane_change_heading_gain_scale_);
  declare_parameter(
    "lane_change_curvature_feedforward_gain",
    lane_change_curvature_feedforward_gain_);
  declare_parameter("lane_change_stanley_gain", lane_change_stanley_gain_);
  declare_parameter("lane_change_stanley_heading_gain", lane_change_stanley_heading_gain_);
  declare_parameter("lane_change_steering_rate_limit", lane_change_steering_rate_limit_);
  declare_parameter("lane_change_steering_angle_max", lane_change_steering_angle_max_);
  declare_parameter(
    "lane_follow_control_point_offset_m",
    lane_follow_control_point_offset_m_);
  declare_parameter(
    "lane_change_control_point_offset_m",
    lane_change_control_point_offset_m_);
  declare_parameter(
    "lane_change_gain_blend_duration",
    lane_change_gain_blend_duration_);
  declare_parameter("publish_debug", publish_debug_);

  declare_parameter("lateral_controller_type", controller_parameters_.lateral_controller_type);
  declare_parameter("wheel_base", controller_parameters_.wheel_base);
  declare_parameter("lookahead_distance_min", controller_parameters_.lookahead_distance_min);
  declare_parameter("lookahead_distance_max", controller_parameters_.lookahead_distance_max);
  declare_parameter("lookahead_time_gain", controller_parameters_.lookahead_time_gain);
  declare_parameter("curvature_feedforward_gain", controller_parameters_.curvature_feedforward_gain);
  declare_parameter("curvature_lookahead_gain", controller_parameters_.curvature_lookahead_gain);
  declare_parameter("steering_rate_limit", controller_parameters_.steering_rate_limit);
  declare_parameter("stanley_gain", controller_parameters_.stanley_gain);
  declare_parameter("stanley_softening_gain", controller_parameters_.stanley_softening_gain);
  declare_parameter("stanley_heading_gain", controller_parameters_.stanley_heading_gain);
  declare_parameter("steering_angle_max", controller_parameters_.steering_angle_max);
  declare_parameter("speed_min", controller_parameters_.speed_min);
  declare_parameter("speed_max", controller_parameters_.speed_max);
  declare_parameter("stop_speed_threshold", controller_parameters_.stop_speed_threshold);
  declare_parameter("acceleration_min", controller_parameters_.acceleration_min);
  declare_parameter("acceleration_max", controller_parameters_.acceleration_max);
  declare_parameter("jerk_min", controller_parameters_.jerk_min);
  declare_parameter("jerk_max", controller_parameters_.jerk_max);
  declare_parameter("speed_kp", controller_parameters_.speed_kp);
  declare_parameter("speed_ki", controller_parameters_.speed_ki);
  declare_parameter("speed_kd", controller_parameters_.speed_kd);
  declare_parameter("integral_limit", controller_parameters_.integral_limit);
}

void ControllerNode::loadParameters()
{
  trajectory_topic_ = get_parameter("trajectory_topic").as_string();
  ego_state_topic_ = get_parameter("ego_state_topic").as_string();
  planning_state_topic_ = get_parameter("planning_state_topic").as_string();
  command_topic_ = get_parameter("command_topic").as_string();
  map_frame_ = get_parameter("map_frame").as_string();
  vehicle_frame_ = get_parameter("vehicle_frame").as_string();
  control_loop_rate_ = get_parameter("control_loop_rate").as_double();
  trajectory_timeout_ = get_parameter("trajectory_timeout").as_double();
  ego_state_timeout_ = get_parameter("ego_state_timeout").as_double();
  fallback_reference_speed_ = get_parameter("fallback_reference_speed").as_double();
  fallback_trajectory_dt_ = get_parameter("fallback_trajectory_dt").as_double();
  lane_change_stanley_gain_scale_ =
    get_parameter("lane_change_stanley_gain_scale").as_double();
  lane_change_heading_gain_scale_ =
    get_parameter("lane_change_heading_gain_scale").as_double();
  lane_change_curvature_feedforward_gain_ =
    get_parameter("lane_change_curvature_feedforward_gain").as_double();
  lane_change_stanley_gain_ =
    get_parameter("lane_change_stanley_gain").as_double();
  lane_change_stanley_heading_gain_ =
    get_parameter("lane_change_stanley_heading_gain").as_double();
  lane_change_steering_rate_limit_ =
    get_parameter("lane_change_steering_rate_limit").as_double();
  lane_change_steering_angle_max_ =
    get_parameter("lane_change_steering_angle_max").as_double();
  lane_follow_control_point_offset_m_ =
    get_parameter("lane_follow_control_point_offset_m").as_double();
  lane_change_control_point_offset_m_ =
    get_parameter("lane_change_control_point_offset_m").as_double();
  lane_change_gain_blend_duration_ =
    get_parameter("lane_change_gain_blend_duration").as_double();
  publish_debug_ = get_parameter("publish_debug").as_bool();

  controller_parameters_.lateral_controller_type =
    get_parameter("lateral_controller_type").as_string();
  controller_parameters_.wheel_base = get_parameter("wheel_base").as_double();
  controller_parameters_.lookahead_distance_min =
    get_parameter("lookahead_distance_min").as_double();
  controller_parameters_.lookahead_distance_max =
    get_parameter("lookahead_distance_max").as_double();
  controller_parameters_.lookahead_time_gain =
    get_parameter("lookahead_time_gain").as_double();
  controller_parameters_.curvature_feedforward_gain =
    get_parameter("curvature_feedforward_gain").as_double();
  controller_parameters_.curvature_lookahead_gain =
    get_parameter("curvature_lookahead_gain").as_double();
  controller_parameters_.steering_rate_limit =
    get_parameter("steering_rate_limit").as_double();
  controller_parameters_.stanley_gain = get_parameter("stanley_gain").as_double();
  controller_parameters_.stanley_softening_gain =
    get_parameter("stanley_softening_gain").as_double();
  controller_parameters_.stanley_heading_gain =
    get_parameter("stanley_heading_gain").as_double();
  controller_parameters_.steering_angle_max =
    get_parameter("steering_angle_max").as_double();
  controller_parameters_.speed_min = get_parameter("speed_min").as_double();
  controller_parameters_.speed_max = get_parameter("speed_max").as_double();
  controller_parameters_.stop_speed_threshold =
    get_parameter("stop_speed_threshold").as_double();
  controller_parameters_.acceleration_min = get_parameter("acceleration_min").as_double();
  controller_parameters_.acceleration_max = get_parameter("acceleration_max").as_double();
  controller_parameters_.jerk_min = get_parameter("jerk_min").as_double();
  controller_parameters_.jerk_max = get_parameter("jerk_max").as_double();
  controller_parameters_.speed_kp = get_parameter("speed_kp").as_double();
  controller_parameters_.speed_ki = get_parameter("speed_ki").as_double();
  controller_parameters_.speed_kd = get_parameter("speed_kd").as_double();
  controller_parameters_.integral_limit = get_parameter("integral_limit").as_double();
}

void ControllerNode::trajectoryCallback(const nav_msgs::msg::Path::SharedPtr msg)
{
  if (!msg->header.frame_id.empty() && msg->header.frame_id != map_frame_) {
    latest_trajectory_.reset();
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "Rejecting trajectory in frame '%s'; expected '%s'",
      msg->header.frame_id.c_str(), map_frame_.c_str());
    return;
  }
  latest_trajectory_ = pathMsgToTrajectory(
    *msg,
    fallback_reference_speed_,
    fallback_trajectory_dt_);
  double trajectory_length = 0.0;
  for (std::size_t index = 1; index < latest_trajectory_->size(); ++index) {
    trajectory_length += math_utils::distance2d(
      latest_trajectory_->at(index - 1).pose.x,
      latest_trajectory_->at(index - 1).pose.y,
      latest_trajectory_->at(index).pose.x,
      latest_trajectory_->at(index).pose.y);
  }
  if (latest_trajectory_->size() < 2 || trajectory_length <= 1e-3) {
    latest_trajectory_.reset();
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "Rejecting degenerate trajectory: %zu points, %.6f m total length",
      msg->poses.size(), trajectory_length);
    return;
  }
  latest_trajectory_stamp_ = now();
}

void ControllerNode::egoStateCallback(const nav_msgs::msg::Odometry::SharedPtr msg)
{
  EgoState ego_state = latest_ego_state_.value_or(EgoState{});
  ego_state.velocity = msg->twist.twist.linear.x;
  ego_state.yaw_rate = msg->twist.twist.angular.z;

  latest_ego_state_ = ego_state;
  latest_ego_state_stamp_ = now();
}

void ControllerNode::planningStateCallback(const std_msgs::msg::String::SharedPtr msg)
{
  latest_planning_state_ = msg->data;
}

bool ControllerNode::isLaneChangeState() const
{
  // PASS_OBSTACLE (driving on the left lane between borrow and return) is part of
  // the same maneuver: including it avoids two extra gain round-trips per overtake.
  return latest_planning_state_.find("LEFT_BORROW") != std::string::npos ||
    latest_planning_state_.find("PASS_OBSTACLE") != std::string::npos ||
    latest_planning_state_.find("RETURN_TO_LANE") != std::string::npos;
}

bool ControllerNode::isLeftBorrowState() const
{
  return latest_planning_state_.find("LEFT_BORROW") != std::string::npos;
}

bool ControllerNode::updateEgoPoseFromTf()
{
  try {
    const auto transform = tf_buffer_->lookupTransform(
      map_frame_, vehicle_frame_, tf2::TimePointZero);
    EgoState ego_state = latest_ego_state_.value_or(EgoState{});
    ego_state.pose.x = transform.transform.translation.x;
    ego_state.pose.y = transform.transform.translation.y;
    ego_state.pose.yaw = yawFromQuaternion(transform.transform.rotation);
    ego_state.valid = true;
    latest_ego_state_ = ego_state;
    latest_ego_state_stamp_ = now();
    return true;
  } catch (const tf2::TransformException & ex) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 1000,
      "Ego TF unavailable (%s -> %s): %s",
      map_frame_.c_str(), vehicle_frame_.c_str(), ex.what());
    return false;
  }
}

void ControllerNode::controlLoopCallback()
{
  if (!latest_trajectory_) {
    publishStopCommand("missing trajectory");
    return;
  }
  if (!updateEgoPoseFromTf()) {
    publishStopCommand("missing ego transform");
    return;
  }

  const auto stamp = now();
  const double trajectory_age = (stamp - latest_trajectory_stamp_).seconds();
  const double ego_state_age = (stamp - latest_ego_state_stamp_).seconds();
  if (trajectory_age > trajectory_timeout_) {
    publishStopCommand("stale trajectory");
    return;
  }
  if (ego_state_age > ego_state_timeout_) {
    publishStopCommand("stale ego state");
    return;
  }

  double dt = 1.0 / std::max(control_loop_rate_, 1.0);
  if (previous_control_stamp_.nanoseconds() > 0) {
    dt = std::max((stamp - previous_control_stamp_).seconds(), 1e-3);
  }
  previous_control_stamp_ = stamp;

  // Target parameter set for lane-change states.
  ControllerParameters lane_change_parameters = controller_parameters_;
  lane_change_parameters.steering_rate_limit = std::max(
    lane_change_parameters.steering_rate_limit,
    lane_change_steering_rate_limit_);
  lane_change_parameters.steering_angle_max = std::max(
    lane_change_parameters.steering_angle_max,
    lane_change_steering_angle_max_);
  if (std::isfinite(lane_change_curvature_feedforward_gain_)) {
    lane_change_parameters.curvature_feedforward_gain = lane_change_curvature_feedforward_gain_;
  }
  if (std::isfinite(lane_change_stanley_gain_)) {
    lane_change_parameters.stanley_gain = lane_change_stanley_gain_;
  } else {
    lane_change_parameters.stanley_gain *= lane_change_stanley_gain_scale_;
  }
  if (std::isfinite(lane_change_stanley_heading_gain_)) {
    lane_change_parameters.stanley_heading_gain = lane_change_stanley_heading_gain_;
  } else {
    lane_change_parameters.stanley_heading_gain *= lane_change_heading_gain_scale_;
  }

  // Ramp the blend factor linearly instead of switching parameter sets in one step.
  const double blend_target = isLaneChangeState() ? 1.0 : 0.0;
  if (lane_change_gain_blend_duration_ > 1e-6) {
    const double max_step = dt / lane_change_gain_blend_duration_;
    lane_change_blend_ += std::clamp(blend_target - lane_change_blend_, -max_step, max_step);
  } else {
    lane_change_blend_ = blend_target;
  }
  const double blend = std::clamp(lane_change_blend_, 0.0, 1.0);
  const auto lerp = [blend](const double follow_value, const double lane_change_value) {
      return follow_value + blend * (lane_change_value - follow_value);
    };

  ControllerParameters active_parameters = controller_parameters_;
  active_parameters.steering_rate_limit = lerp(
    controller_parameters_.steering_rate_limit, lane_change_parameters.steering_rate_limit);
  active_parameters.steering_angle_max = lerp(
    controller_parameters_.steering_angle_max, lane_change_parameters.steering_angle_max);
  active_parameters.curvature_feedforward_gain = lerp(
    controller_parameters_.curvature_feedforward_gain,
    lane_change_parameters.curvature_feedforward_gain);
  active_parameters.stanley_gain = lerp(
    controller_parameters_.stanley_gain, lane_change_parameters.stanley_gain);
  active_parameters.stanley_heading_gain = lerp(
    controller_parameters_.stanley_heading_gain, lane_change_parameters.stanley_heading_gain);
  controller_.setParameters(active_parameters);

  EgoState tracking_ego = *latest_ego_state_;
  // Shift the lateral tracking point forward in all states. Lane-change uses the
  // front axle (offset = wheel base) so the steering angle directly damps the
  // lateral error (canonical Stanley), which is the main fix against overshoot.
  // The offset is blended together with the gains to avoid a step in the error.
  {
    const double follow_offset =
      std::isfinite(lane_follow_control_point_offset_m_) ?
      lane_follow_control_point_offset_m_ : 0.0;
    const double lane_change_offset =
      std::isfinite(lane_change_control_point_offset_m_) ?
      lane_change_control_point_offset_m_ : controller_parameters_.wheel_base;
    const double offset = lerp(follow_offset, lane_change_offset);
    if (std::abs(offset) > 1e-9) {
      tracking_ego.pose.x += offset * std::cos(tracking_ego.pose.yaw);
      tracking_ego.pose.y += offset * std::sin(tracking_ego.pose.yaw);
    }
  }

  const auto command = controller_.update(tracking_ego, *latest_trajectory_, dt);
  publishCommand(command);
  if (publish_debug_) {
    publishDebug(command);
  }
}
// 控制端输出
void ControllerNode::publishCommand(const ControlCommand & command)
{
  ackermann_msgs::msg::AckermannDriveStamped msg;
  msg.header.stamp = now();
  msg.header.frame_id = vehicle_frame_;
  msg.drive.speed = static_cast<float>(command.speed);
  msg.drive.steering_angle = static_cast<float>(command.steering_angle);
  msg.drive.acceleration = static_cast<float>(command.acceleration);
  msg.drive.jerk = static_cast<float>(command.jerk);
  command_pub_->publish(msg);
}

void ControllerNode::publishStopCommand(const std::string & reason)
{
  controller_.reset();

  ControlCommand command;
  command.speed = 0.0;
  command.steering_angle = 0.0;
  command.acceleration = controller_parameters_.acceleration_min;
  command.jerk = 0.0;
  command.valid = false;
  command.reason = reason;
  publishCommand(command);

  RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Publishing stop command: %s", reason.c_str());
}

void ControllerNode::publishDebug(const ControlCommand & command)
{
  visualization_msgs::msg::Marker marker;
  marker.header.stamp = now();
  marker.header.frame_id = vehicle_frame_;
  marker.type = visualization_msgs::msg::Marker::ARROW;
  marker.action = visualization_msgs::msg::Marker::ADD;
  marker.scale.x = std::max(0.05, command.speed * 0.4);
  marker.scale.y = 0.04;
  marker.scale.z = 0.04;
  marker.pose.orientation.z = std::sin(command.steering_angle * 0.5);
  marker.pose.orientation.w = std::cos(command.steering_angle * 0.5);
  marker.color.r = command.valid ? 0.0F : 1.0F;
  marker.color.g = command.valid ? 1.0F : 0.0F;
  marker.color.b = 0.1F;
  marker.color.a = 1.0F;
  command_marker_pub_->publish(marker);

  if (!latest_trajectory_ || latest_trajectory_->empty()) {
    return;
  }

  const auto index = std::min(command.debug.lookahead_index, latest_trajectory_->size() - 1);
  const auto & point = latest_trajectory_->at(index);
  geometry_msgs::msg::PointStamped lookahead;
  lookahead.header.stamp = now();
  lookahead.header.frame_id = map_frame_;
  lookahead.point.x = point.pose.x;
  lookahead.point.y = point.pose.y;
  lookahead.point.z = 0.0;
  lookahead_point_pub_->publish(lookahead);
}

Trajectory ControllerNode::pathMsgToTrajectory(
  const nav_msgs::msg::Path & msg,
  const double fallback_reference_speed,
  const double fallback_dt)
{
  Trajectory trajectory;
  trajectory.reserve(msg.poses.size());

  for (std::size_t index = 0; index < msg.poses.size(); ++index) {
    const auto & pose = msg.poses[index];
    TrajectoryPoint point;
    point.pose.x = pose.pose.position.x;
    point.pose.y = pose.pose.position.y;
    point.pose.yaw = yawFromQuaternion(pose.pose.orientation);
    point.velocity = fallback_reference_speed;
    point.time_from_start = fallback_dt * static_cast<double>(index);

    if (index > 0) {
      const auto & first = msg.poses.front().header.stamp;
      const auto & current = pose.header.stamp;
      const int64_t first_ns =
        static_cast<int64_t>(first.sec) * 1000000000LL + static_cast<int64_t>(first.nanosec);
      const int64_t current_ns =
        static_cast<int64_t>(current.sec) * 1000000000LL + static_cast<int64_t>(current.nanosec);
      const double from_start = static_cast<double>(current_ns - first_ns) * 1e-9;
      if (from_start > 0.0) {
        point.time_from_start = from_start;
      }
    }

    trajectory.push_back(point);
  }

  for (std::size_t index = 0; index + 1 < trajectory.size(); ++index) {
    const double distance = math_utils::distance2d(
      trajectory[index].pose.x,
      trajectory[index].pose.y,
      trajectory[index + 1].pose.x,
      trajectory[index + 1].pose.y);
    const double dt = trajectory[index + 1].time_from_start - trajectory[index].time_from_start;
    if (dt > 1e-3) {
      trajectory[index].velocity = distance / dt;
    }
  }
  if (trajectory.size() >= 2) {
    trajectory.back().velocity = trajectory[trajectory.size() - 2].velocity;
  }

  for (std::size_t index = 1; index + 1 < trajectory.size(); ++index) {
    trajectory[index].curvature = pointCurvature(
      trajectory[index - 1],
      trajectory[index],
      trajectory[index + 1]);
  }
  if (trajectory.size() >= 3) {
    trajectory.front().curvature = trajectory[1].curvature;
    trajectory.back().curvature = trajectory[trajectory.size() - 2].curvature;
  }

  // Smooth the discrete three-point curvature with a 5-point moving average so the
  // curvature feedforward does not react to point-spacing noise.
  if (trajectory.size() >= 3) {
    std::vector<double> smoothed(trajectory.size(), 0.0);
    const std::size_t half_window = 2;
    for (std::size_t index = 0; index < trajectory.size(); ++index) {
      const std::size_t begin = index > half_window ? index - half_window : 0;
      const std::size_t end = std::min(index + half_window, trajectory.size() - 1);
      double sum = 0.0;
      for (std::size_t k = begin; k <= end; ++k) {
        sum += trajectory[k].curvature;
      }
      smoothed[index] = sum / static_cast<double>(end - begin + 1);
    }
    for (std::size_t index = 0; index < trajectory.size(); ++index) {
      trajectory[index].curvature = smoothed[index];
    }
  }

  return trajectory;
}

double ControllerNode::yawFromQuaternion(const geometry_msgs::msg::Quaternion & quaternion)
{
  const double siny_cosp = 2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y);
  const double cosy_cosp =
    1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z);
  return std::atan2(siny_cosp, cosy_cosp);
}

double ControllerNode::pointCurvature(
  const TrajectoryPoint & previous,
  const TrajectoryPoint & current,
  const TrajectoryPoint & next)
{
  const double ax = current.pose.x - previous.pose.x;
  const double ay = current.pose.y - previous.pose.y;
  const double bx = next.pose.x - current.pose.x;
  const double by = next.pose.y - current.pose.y;
  const double cross = ax * by - bx * ay;
  const double len_a = std::hypot(ax, ay);
  const double len_b = std::hypot(bx, by);
  const double len_c = std::hypot(previous.pose.x - next.pose.x, previous.pose.y - next.pose.y);
  const double denominator = len_a * len_b * len_c;
  if (denominator <= 1e-9) {
    return 0.0;
  }
  return 2.0 * cross / denominator;
}

}  // namespace control_module

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<control_module::ControllerNode>());
  rclcpp::shutdown();
  return 0;
}
