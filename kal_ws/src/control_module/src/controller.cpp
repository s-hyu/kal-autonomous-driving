#include "control_module/controller.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace control_module {

namespace {

std::string normalizedControllerType(std::string controller_type)
{
  std::transform(controller_type.begin(), controller_type.end(), controller_type.begin(), [](unsigned char c) {
      if (c == '-') {
        return static_cast<char>('_');
      }
      return static_cast<char>(std::tolower(c));
    });
  return controller_type;
}

}  // namespace

Controller::Controller(ControllerParameters parameters)
: parameters_(parameters),
  lateral_controller_(parameters),
  stanley_controller_(parameters),
  speed_controller_(parameters)
{
}

void Controller::setParameters(const ControllerParameters & parameters)
{
  parameters_ = parameters;
  lateral_controller_.setParameters(parameters);
  stanley_controller_.setParameters(parameters);
  speed_controller_.setParameters(parameters);
}

void Controller::reset()
{
  speed_controller_.reset();
  previous_steering_angle_ = 0.0;
  has_previous_steering_angle_ = false;
}

ControlCommand Controller::update(
  const EgoState & ego_state,
  const Trajectory & trajectory,
  const double dt_seconds)
{
  if (!ego_state.valid) {
    reset();
    return {0.0, 0.0, parameters_.acceleration_min, 0.0, false, "invalid ego state", {}};
  }

  if (!trajectoryIsUsable(trajectory)) {
    reset();
    return {0.0, 0.0, parameters_.acceleration_min, 0.0, false, "trajectory too short", {}};
  }

  const auto controller_type = normalizedControllerType(parameters_.lateral_controller_type);
  const auto lateral =
    controller_type == "stanley" ? stanley_controller_.compute(ego_state, trajectory) :
    lateral_controller_.compute(ego_state, trajectory);
  const double reference_velocity = referenceVelocityForIndex(trajectory, lateral.nearest_index);
  auto command = speed_controller_.compute(ego_state, reference_velocity, dt_seconds);
  command.steering_angle = lateral.steering_angle;
  if (
    has_previous_steering_angle_ &&
    parameters_.steering_rate_limit > 1e-6 &&
    dt_seconds > 1e-6)
  {
    const double max_delta = parameters_.steering_rate_limit * dt_seconds;
    const double delta = std::clamp(
      command.steering_angle - previous_steering_angle_,
      -max_delta,
      max_delta);
    command.steering_angle = previous_steering_angle_ + delta;
  }
  previous_steering_angle_ = command.steering_angle;
  has_previous_steering_angle_ = true;
  command.valid = true;
  command.reason = "tracking";
  command.debug.nearest_index = lateral.nearest_index;
  command.debug.lookahead_index = lateral.lookahead_index;
  command.debug.lookahead_distance = lateral.lookahead_distance;
  command.debug.reference_velocity = reference_velocity;
  command.debug.lateral_error = lateral.lateral_error;
  command.debug.heading_error = lateral.heading_error;
  return command;
}

bool Controller::trajectoryIsUsable(const Trajectory & trajectory)
{
  return trajectory.size() >= 2;
}

double Controller::referenceVelocityForIndex(
  const Trajectory & trajectory,
  const std::size_t index)
{
  if (trajectory.empty()) {
    return 0.0;
  }
  return trajectory[std::min(index, trajectory.size() - 1)].velocity;
}

}  // namespace control_module
