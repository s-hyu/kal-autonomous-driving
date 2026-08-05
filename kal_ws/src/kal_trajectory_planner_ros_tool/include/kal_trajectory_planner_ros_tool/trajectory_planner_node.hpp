
#pragma once

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "kal_trajectory_planner/trajectory_planner.hpp"
#include "kal_trajectory_planner/planning_types.hpp"
#include "kal_trajectory_planner_ros_tool/conversions.hpp"

namespace kal_trajectory_planner_ros_tool {

class TrajectoryPlannerNode : public rclcpp::Node
{
public:
    explicit TrajectoryPlannerNode(const rclcpp::NodeOptions & options);

private:
    void pathCallback(const nav_msgs::msg::Path::SharedPtr msg);
    void leftLaneCallback(const nav_msgs::msg::Path::SharedPtr msg);
    void globalRightLaneCallback(const nav_msgs::msg::Path::SharedPtr msg);
    void globalLeftLaneCallback(const nav_msgs::msg::Path::SharedPtr msg);
    void coneCorridorCallback(const nav_msgs::msg::Path::SharedPtr msg);
    void obstaclesCallback(const geometry_msgs::msg::PoseArray::SharedPtr msg);
    void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg);
    void timerCallback();
    bool validateFreshInputs(const kal_trajectory_planner::Time& now);
    void publishInvalidTrajectory(const kal_trajectory_planner::Time& now);
    kal_trajectory_planner::LocalScene sceneForPlanning(const Eigen::Isometry2d& ego_pose);
    void initializeRightLaneSelection(const kal_trajectory_planner::LocalScene& scene,
                                      const Eigen::Isometry2d& ego_pose);

    // ROS infrastructure
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr left_lane_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr global_right_lane_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr global_left_lane_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr cone_corridor_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr obstacles_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr trajectory_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    // TF
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    std::string map_frame_;
    std::string vehicle_frame_;

    // Parameters
    double desired_speed_;
    double trajectory_length_;
    int trajectory_num_of_points_;
    int path_subscriber_queue_size_;
    int trajectory_publisher_queue_size_;
    double timer_rate_;
    double lane_input_timeout_s_;
    bool use_global_map_reference_ = true;
    kal_trajectory_planner::PlannerConfig planner_config_;
    
    // Latest scene inputs
    kal_trajectory_planner::LocalScene latest_scene_;
    kal_trajectory_planner::Path global_right_lane_centerline_;
    kal_trajectory_planner::Path global_left_lane_centerline_;
    kal_trajectory_planner::Time right_lane_stamp_;
    kal_trajectory_planner::Time left_lane_stamp_;
    kal_trajectory_planner::Time cone_corridor_stamp_;
    kal_trajectory_planner::Time obstacles_stamp_;
    kal_trajectory_planner::Time ego_stamp_;
    bool right_lane_received_ = false;
    bool left_lane_received_ = false;
    bool global_right_lane_received_ = false;
    bool global_left_lane_received_ = false;
    bool cone_corridor_received_ = false;
    bool obstacles_received_ = false;
    bool ego_received_ = false;

    // Latest ego speed from odometry
    double latest_longitudinal_speed_ = 0.0;
    kal_trajectory_planner::Time latest_speed_stamp_;
    bool speed_received_ = false;
    bool lane_side_initialized_ = false;
    bool swap_lane_topics_ = false;

    // Core planner
    kal_trajectory_planner::TrajectoryPlanner planner_;
};

} // namespace kal_trajectory_planner_ros_tool
