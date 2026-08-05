#pragma once

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <builtin_interfaces/msg/time.hpp>
#include <Eigen/Geometry>

#include <kal_trajectory_planner/planning_types.hpp>

namespace kal_trajectory_planner_ros_tool::conversions {

using namespace kal_trajectory_planner;

/**
 * @brief Convert a std::chrono time to builtin_interfaces::msg::Time
 *
 * This is the ROS 2 equivalent of the old ros::Time conversion.
 */
template <typename TimeT>
inline builtin_interfaces::msg::Time toRosTime(const TimeT& from)
{
    builtin_interfaces::msg::Time t;
    const auto nsec = std::chrono::duration_cast<std::chrono::nanoseconds>(
        from.time_since_epoch()).count();
    if (nsec < 0) {
        throw std::runtime_error("Invalid time given: " + std::to_string(nsec));
    }

    t.sec     = static_cast<int32_t>(nsec / 1000000000LL);
    t.nanosec = static_cast<uint32_t>(nsec % 1000000000LL);
    return t;
}

/**
 * @brief Transform a nav_msgs::msg::Path into a Path type
 *
 * ROS 2 version of the old ROS 1 converter.
 */
inline Path pathMsgToPath(const nav_msgs::msg::Path & pathMsg)
{
    Path path;
    path.reserve(pathMsg.poses.size());

    for (const auto & poseStamped : pathMsg.poses) {
        path.emplace_back(
            poseStamped.pose.position.x,
            poseStamped.pose.position.y);
    }

    return path;
}

/**
 * @brief Transform the Trajectory type into a nav_msgs::msg::Path
 *
 * Same semantics as old ROS1 converter:
 *  - header.frame_id set from argument
 *  - per-point stamps taken from trajectory timestamps
 *  - fixed unit quaternion (2D trajectory)
 */
inline nav_msgs::msg::Path trajectoryToPathMsg(const Trajectory & trajectory,
                                               const std::string & frame_id)
{
    nav_msgs::msg::Path pathMsg;
    pathMsg.header.frame_id = frame_id;

    if (!trajectory.empty()) {
        pathMsg.header.stamp = toRosTime(trajectory.front().stamp);
    }

    geometry_msgs::msg::PoseStamped stampedPoseRos;
    stampedPoseRos.header.frame_id      = frame_id;
    stampedPoseRos.pose.orientation.w   = 1.0;
    stampedPoseRos.pose.orientation.x   = 0.0;
    stampedPoseRos.pose.orientation.y   = 0.0;
    stampedPoseRos.pose.orientation.z   = 0.0;

    pathMsg.poses.reserve(trajectory.size());
    for (const auto & stampedPosition : trajectory) {
        stampedPoseRos.header.stamp         = toRosTime(stampedPosition.stamp);
        stampedPoseRos.pose.position.x      = stampedPosition.position.x();
        stampedPoseRos.pose.position.y      = stampedPosition.position.y();

        pathMsg.poses.push_back(stampedPoseRos);
    }

    return pathMsg;
}

inline nav_msgs::msg::Path planningResultToPathMsg(const PlanningResult & result,
                                                   const std::string & frame_id)
{
    nav_msgs::msg::Path pathMsg;
    pathMsg.header.frame_id = frame_id;
    pathMsg.header.stamp = toRosTime(result.header.stamp);
    pathMsg.poses.reserve(result.points.size());

    for (const auto & point : result.points) {
        geometry_msgs::msg::PoseStamped pose;
        pose.header.frame_id = frame_id;
        pose.header.stamp = toRosTime(result.header.stamp + point.time_from_start);
        pose.pose.position.x = point.x;
        pose.pose.position.y = point.y;
        pose.pose.position.z = 0.0;
        pose.pose.orientation.x = 0.0;
        pose.pose.orientation.y = 0.0;
        pose.pose.orientation.z = std::sin(0.5 * point.yaw);
        pose.pose.orientation.w = std::cos(0.5 * point.yaw);
        pathMsg.poses.push_back(pose);
    }

    return pathMsg;
}

/**
 * @brief Create Eigen::Isometry2d from x and y translation and rotation around z axis of Eigen::Isometry3d
 *
 * This is kept as in the original ROS1 helper.
 */
inline Eigen::Isometry2d isometry2dFromIsometry3d(const Eigen::Isometry3d & isometry3d)
{
    Eigen::Translation2d translation(isometry3d.translation().head<2>());
    Eigen::Rotation2Dd   rotation(isometry3d.rotation().topLeftCorner<2, 2>());

    return translation * rotation;
}

} // namespace kal_trajectory_planner_ros_tool::conversions
