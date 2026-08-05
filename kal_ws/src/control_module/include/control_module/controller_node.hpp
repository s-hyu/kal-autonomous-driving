#pragma once

#include <optional>
#include <string>

#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker.hpp>

#include "control_module/controller.hpp"

namespace control_module {

class ControllerNode : public rclcpp::Node {
public:
  explicit ControllerNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void trajectoryCallback(const nav_msgs::msg::Path::SharedPtr msg);
  void egoStateCallback(const nav_msgs::msg::Odometry::SharedPtr msg);
  void planningStateCallback(const std_msgs::msg::String::SharedPtr msg);
  void controlLoopCallback();
  bool updateEgoPoseFromTf();
  bool isLaneChangeState() const;
  bool isLeftBorrowState() const;

  void declareParameters();
  void loadParameters();
  void publishCommand(const ControlCommand & command);
  void publishStopCommand(const std::string & reason);
  void publishDebug(const ControlCommand & command);

  static Trajectory pathMsgToTrajectory(
    const nav_msgs::msg::Path & msg,
    double fallback_reference_speed,
    double fallback_dt);
  static double yawFromQuaternion(const geometry_msgs::msg::Quaternion & quaternion);
  static double pointCurvature(
    const TrajectoryPoint & previous,
    const TrajectoryPoint & current,
    const TrajectoryPoint & next);

  ControllerParameters controller_parameters_;
  Controller controller_;

  std::string trajectory_topic_{"/planning/trajectory"};
  std::string ego_state_topic_{"/state/ego"};
  std::string planning_state_topic_{"/planning/state"};
  std::string command_topic_{"/anicar/mux/ackermann_cmd_mux/input/path_follow"};
  std::string map_frame_{"map"};
  std::string vehicle_frame_{"vehicle_rear_axle"};

  double control_loop_rate_{20.0};
  double trajectory_timeout_{0.5};
  double ego_state_timeout_{0.2};
  double fallback_reference_speed_{0.4};
  double fallback_trajectory_dt_{0.1};
  double lane_change_stanley_gain_scale_{1.8};
  double lane_change_heading_gain_scale_{1.4};
  double lane_change_curvature_feedforward_gain_{1.1};
  double lane_change_stanley_gain_{0.81};
  double lane_change_stanley_heading_gain_{1.47};
  double lane_change_steering_rate_limit_{4.0};
  double lane_change_steering_angle_max_{0.34};
  // Forward shift of Stanley/PurePursuit tracking point during lane-follow.
  double lane_follow_control_point_offset_m_{0.10};
  // Forward shift of the tracking point during lane-change states. Defaults to the
  // wheel base (front axle), which is the canonical Stanley error point and provides
  // the steering feedthrough damping that prevents lateral overshoot.
  double lane_change_control_point_offset_m_{0.29};
  // Duration of the linear blend between lane-follow and lane-change parameter sets.
  double lane_change_gain_blend_duration_{0.4};
  bool publish_debug_{true};

  // 0 = lane-follow parameters, 1 = lane-change parameters; ramped linearly.
  double lane_change_blend_{0.0};

  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr trajectory_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr ego_state_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr planning_state_sub_;
  rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr command_pub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr command_marker_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr lookahead_point_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  std::optional<Trajectory> latest_trajectory_;
  std::optional<EgoState> latest_ego_state_;
  std::string latest_planning_state_;
  rclcpp::Time latest_trajectory_stamp_{0, 0, RCL_ROS_TIME};
  rclcpp::Time latest_ego_state_stamp_{0, 0, RCL_ROS_TIME};
  rclcpp::Time previous_control_stamp_{0, 0, RCL_ROS_TIME};
};

}  // namespace control_module
