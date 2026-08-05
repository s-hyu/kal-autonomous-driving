#include "control_module/stanley_controller.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "control_module/math_utils.hpp"

namespace control_module {

StanleyController::StanleyController(ControllerParameters parameters)
: parameters_(parameters)
{
}

void StanleyController::setParameters(const ControllerParameters & parameters)
{
  parameters_ = parameters;
}

StanleyController::Result StanleyController::compute(
  const EgoState & ego_state,
  const Trajectory & trajectory) const
{
  Result result;
  if (trajectory.size() < 2) {
    return result;
  }

  const Projection projection = projectToTrajectory(ego_state.pose, trajectory);
  if (!projection.valid) {
    return result;
  }

  const double heading_error = math_utils::normalizeAngle(ego_state.pose.yaw - projection.heading);
  const double lateral_error = projection.signed_lateral_error;

  const double velocity = std::abs(ego_state.velocity);
  const double softening = std::max(parameters_.stanley_softening_gain, 1e-3);
  const double cross_track_correction =
    std::atan2(parameters_.stanley_gain * lateral_error, velocity + softening);
  const double curvature_feedforward =
    parameters_.curvature_feedforward_gain *
    std::atan(parameters_.wheel_base * projection.curvature);

  result.steering_angle = math_utils::clamp(
    -parameters_.stanley_heading_gain * heading_error - cross_track_correction + curvature_feedforward,
    -parameters_.steering_angle_max,
    parameters_.steering_angle_max);
  result.heading_error = heading_error;
  result.lateral_error = lateral_error;
  result.nearest_index = projection.segment_index;
  result.lookahead_index = projection.segment_index;
  result.lookahead_distance = projection.distance;

  return result;
}

StanleyController::Projection StanleyController::projectToTrajectory(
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
    const double segment_heading_dot = (ab_x * cos_yaw + ab_y * sin_yaw) / segment_len;
    const double direction_penalty = segment_heading_dot < -0.1 ? 10.0 : 0.0;
    const double cost = distance2 + direction_penalty;
    if (cost < best_cost) {
      const double heading = std::atan2(ab_y, ab_x);
      const double unit_x = ab_x / segment_len;
      const double unit_y = ab_y / segment_len;
      const double signed_error = unit_x * error_y - unit_y * error_x;
      const double curvature = (1.0 - t) * trajectory[index].curvature +
        t * trajectory[index + 1].curvature;

      best_cost = cost;
      best.segment_index = index;
      best.t = t;
      best.x = proj_x;
      best.y = proj_y;
      best.heading = heading;
      best.curvature = curvature;
      best.signed_lateral_error = signed_error;
      best.distance = std::sqrt(distance2);
      best.valid = true;
    }
  }

  return best;
}

}  // namespace control_module
