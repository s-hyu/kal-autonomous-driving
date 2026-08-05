#include "control_module/pure_pursuit_controller.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "control_module/math_utils.hpp"

namespace control_module {

PurePursuitController::PurePursuitController(ControllerParameters parameters)
: parameters_(parameters)
{
}

void PurePursuitController::setParameters(const ControllerParameters & parameters)
{
  parameters_ = parameters;
}

PurePursuitController::Result PurePursuitController::compute(
  const EgoState & ego_state,
  const Trajectory & trajectory) const
{
  Result result;
  if (trajectory.size() < 2) {
    return result;
  }

  // 1. Project the (rear-axle) tracking pose onto the trajectory.
  const Projection projection = projectToTrajectory(ego_state.pose, trajectory);
  if (!projection.valid) {
    return result;
  }

  // 2. Speed-adaptive lookahead distance, optionally shortened in curves.
  const double base_lookahead = math_utils::clamp(
    parameters_.lookahead_distance_min +
    parameters_.lookahead_time_gain * std::abs(ego_state.velocity),
    parameters_.lookahead_distance_min,
    parameters_.lookahead_distance_max);

  double dynamic_lookahead = base_lookahead;
  if (std::isfinite(parameters_.curvature_lookahead_gain) &&
    parameters_.curvature_lookahead_gain > 1e-6)
  {
    const double preview_curvature = maxCurvatureAhead(
      projection.segment_index, parameters_.lookahead_distance_max, trajectory);
    dynamic_lookahead =
      base_lookahead / (1.0 + parameters_.curvature_lookahead_gain * preview_curvature);
  }
  dynamic_lookahead = math_utils::clamp(
    dynamic_lookahead,
    parameters_.lookahead_distance_min,
    parameters_.lookahead_distance_max);

  // 3. Interpolated lookahead point at the requested arc length ahead of the projection.
  const LookaheadPoint lookahead = findLookaheadPoint(projection, dynamic_lookahead, trajectory);
  if (!lookahead.valid) {
    return result;
  }

  // 4. Pure pursuit steering law: delta = atan2(2 L sin(alpha), l_d), where alpha is the
  //    angle to the lookahead point in the rear-axle frame. A curvature feedforward term
  //    is added so the wheels are already turned into upcoming curves.
  const double dx = lookahead.x - ego_state.pose.x;
  const double dy = lookahead.y - ego_state.pose.y;
  const double cos_yaw = std::cos(ego_state.pose.yaw);
  const double sin_yaw = std::sin(ego_state.pose.yaw);
  const double local_x = cos_yaw * dx + sin_yaw * dy;
  const double local_y = -sin_yaw * dx + cos_yaw * dy;

  const double actual_lookahead = std::max(std::hypot(local_x, local_y), 1e-6);
  const double alpha = std::atan2(local_y, local_x);
  const double feedback_steering =
    std::atan2(2.0 * parameters_.wheel_base * std::sin(alpha), actual_lookahead);
  const double feedforward_steering =
    parameters_.curvature_feedforward_gain *
    std::atan(parameters_.wheel_base * lookahead.curvature);

  result.steering_angle = math_utils::clamp(
    feedback_steering + feedforward_steering,
    -parameters_.steering_angle_max,
    parameters_.steering_angle_max);
  result.heading_error =
    math_utils::normalizeAngle(ego_state.pose.yaw - projection.heading);
  result.lateral_error = projection.signed_lateral_error;
  result.nearest_index = projection.segment_index;
  result.lookahead_index = lookahead.segment_index;
  result.lookahead_distance = actual_lookahead;

  return result;
}

PurePursuitController::Projection PurePursuitController::projectToTrajectory(
  const Pose2D & tracking_pose,
  const Trajectory & trajectory) const
{
  Projection best;
  if (trajectory.size() < 2) {
    return best;
  }

  const double cos_yaw = std::cos(tracking_pose.yaw);
  const double sin_yaw = std::sin(tracking_pose.yaw);
  double best_cost = std::numeric_limits<double>::infinity();

  for (std::size_t index = 0; index + 1 < trajectory.size(); ++index) {
    const auto & a = trajectory[index].pose;
    const auto & b = trajectory[index + 1].pose;
    const double ab_x = b.x - a.x;
    const double ab_y = b.y - a.y;
    const double ab_len2 = ab_x * ab_x + ab_y * ab_y;
    if (ab_len2 <= 1e-9) {
      continue;
    }

    const double ae_x = tracking_pose.x - a.x;
    const double ae_y = tracking_pose.y - a.y;
    const double t = math_utils::clamp((ae_x * ab_x + ae_y * ab_y) / ab_len2, 0.0, 1.0);
    const double proj_x = a.x + t * ab_x;
    const double proj_y = a.y + t * ab_y;
    const double error_x = tracking_pose.x - proj_x;
    const double error_y = tracking_pose.y - proj_y;
    const double distance2 = error_x * error_x + error_y * error_y;

    const double segment_len = std::sqrt(ab_len2);
    // Penalise segments pointing away from the vehicle heading so the controller does
    // not latch onto a returning branch of a self-approaching path.
    const double segment_heading_dot = (ab_x * cos_yaw + ab_y * sin_yaw) / segment_len;
    const double direction_penalty = segment_heading_dot < -0.1 ? 10.0 : 0.0;
    const double cost = distance2 + direction_penalty;
    if (cost < best_cost) {
      const double unit_x = ab_x / segment_len;
      const double unit_y = ab_y / segment_len;
      best_cost = cost;
      best.segment_index = index;
      best.t = t;
      best.x = proj_x;
      best.y = proj_y;
      best.heading = std::atan2(ab_y, ab_x);
      best.curvature = (1.0 - t) * trajectory[index].curvature +
        t * trajectory[index + 1].curvature;
      // Left-positive signed cross-track error of the tracking pose w.r.t. the segment.
      best.signed_lateral_error = unit_x * error_y - unit_y * error_x;
      best.valid = true;
    }
  }

  return best;
}

PurePursuitController::LookaheadPoint PurePursuitController::findLookaheadPoint(
  const Projection & projection,
  const double lookahead_distance,
  const Trajectory & trajectory) const
{
  LookaheadPoint lookahead;
  if (trajectory.empty()) {
    return lookahead;
  }
  if (trajectory.size() == 1) {
    lookahead.x = trajectory.front().pose.x;
    lookahead.y = trajectory.front().pose.y;
    lookahead.curvature = trajectory.front().curvature;
    lookahead.segment_index = 0;
    lookahead.valid = true;
    return lookahead;
  }

  // Walk forward from the projection point, accumulating arc length until the target
  // lookahead distance is reached, then interpolate the exact point on that segment.
  double remaining = std::max(lookahead_distance, 0.0);
  double prev_x = projection.x;
  double prev_y = projection.y;
  for (std::size_t index = projection.segment_index; index + 1 < trajectory.size(); ++index) {
    const auto & b = trajectory[index + 1].pose;
    const double dx = b.x - prev_x;
    const double dy = b.y - prev_y;
    const double segment_len = std::hypot(dx, dy);
    if (segment_len < 1e-9) {
      prev_x = b.x;
      prev_y = b.y;
      continue;
    }

    if (remaining <= segment_len) {
      const double ratio = remaining / segment_len;
      lookahead.x = prev_x + ratio * dx;
      lookahead.y = prev_y + ratio * dy;
      lookahead.curvature = (1.0 - ratio) * trajectory[index].curvature +
        ratio * trajectory[index + 1].curvature;
      lookahead.segment_index = index;
      lookahead.valid = true;
      return lookahead;
    }

    remaining -= segment_len;
    prev_x = b.x;
    prev_y = b.y;
  }

  // Path is shorter than the lookahead distance: aim at the final trajectory point.
  const auto & last = trajectory.back();
  lookahead.x = last.pose.x;
  lookahead.y = last.pose.y;
  lookahead.curvature = last.curvature;
  lookahead.segment_index = trajectory.size() - 1;
  lookahead.valid = true;
  return lookahead;
}

double PurePursuitController::maxCurvatureAhead(
  const std::size_t nearest_index,
  const double preview_distance,
  const Trajectory & trajectory)
{
  if (trajectory.empty() || nearest_index >= trajectory.size()) {
    return 0.0;
  }

  double max_curvature = 0.0;
  double accumulated_distance = 0.0;
  for (std::size_t index = nearest_index; index < trajectory.size(); ++index) {
    const double curvature = std::abs(trajectory[index].curvature);
    if (std::isfinite(curvature)) {
      max_curvature = std::max(max_curvature, curvature);
    }
    if (index + 1 >= trajectory.size()) {
      break;
    }
    accumulated_distance += math_utils::distance2d(
      trajectory[index].pose.x,
      trajectory[index].pose.y,
      trajectory[index + 1].pose.x,
      trajectory[index + 1].pose.y);
    if (accumulated_distance >= preview_distance) {
      break;
    }
  }

  return max_curvature;
}

}  // namespace control_module
