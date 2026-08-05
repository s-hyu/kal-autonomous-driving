#include "control_module/speed_controller.hpp"

#include <algorithm>
#include <cmath>

#include "control_module/math_utils.hpp"

namespace control_module {

SpeedController::SpeedController(ControllerParameters parameters)
: parameters_(parameters)
{
}

void SpeedController::setParameters(const ControllerParameters & parameters)
{
  parameters_ = parameters;
  reset();
}

void SpeedController::reset()
{
  integral_error_ = 0.0;
  previous_error_ = 0.0;
  previous_acceleration_ = 0.0;
  has_previous_error_ = false;
}

ControlCommand SpeedController::compute(
  const EgoState & ego_state,
  const double reference_velocity,
  const double dt_seconds)
{
  ControlCommand command;
  const double safe_dt = std::max(dt_seconds, 1e-3);
  const double bounded_reference = math_utils::clamp(
    reference_velocity,
    parameters_.speed_min,
    parameters_.speed_max);

  command.speed = bounded_reference < parameters_.stop_speed_threshold ? 0.0 : bounded_reference;

  const double error = command.speed - ego_state.velocity;
  integral_error_ += error * safe_dt;
  integral_error_ = math_utils::clamp(
    integral_error_,
    -parameters_.integral_limit,
    parameters_.integral_limit);

  const double derivative = has_previous_error_ ? (error - previous_error_) / safe_dt : 0.0;
  double requested_acceleration =
    parameters_.speed_kp * error +
    parameters_.speed_ki * integral_error_ +
    parameters_.speed_kd * derivative;
  requested_acceleration = math_utils::clamp(
    requested_acceleration,
    parameters_.acceleration_min,
    parameters_.acceleration_max);

  const double requested_jerk = (requested_acceleration - previous_acceleration_) / safe_dt;
  command.jerk = math_utils::clamp(
    requested_jerk,
    parameters_.jerk_min,
    parameters_.jerk_max);
  command.acceleration = previous_acceleration_ + command.jerk * safe_dt;
  command.acceleration = math_utils::clamp(
    command.acceleration,
    parameters_.acceleration_min,
    parameters_.acceleration_max);

  previous_error_ = error;
  previous_acceleration_ = command.acceleration;
  has_previous_error_ = true;

  command.valid = true;
  return command;
}

}  // namespace control_module
