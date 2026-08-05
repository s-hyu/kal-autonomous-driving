#pragma once

#include "control_module/pure_pursuit_controller.hpp"
#include "control_module/speed_controller.hpp"
#include "control_module/stanley_controller.hpp"
#include "control_module/types.hpp"

namespace control_module {

class Controller {
public:
  explicit Controller(ControllerParameters parameters = {});

  void setParameters(const ControllerParameters & parameters);
  void reset();
  ControlCommand update(
    const EgoState & ego_state,
    const Trajectory & trajectory,
    double dt_seconds);

private:
  static bool trajectoryIsUsable(const Trajectory & trajectory);
  static double referenceVelocityForIndex(const Trajectory & trajectory, std::size_t index);

  ControllerParameters parameters_;
  PurePursuitController lateral_controller_;
  StanleyController stanley_controller_;
  SpeedController speed_controller_;
  double previous_steering_angle_{0.0};
  bool has_previous_steering_angle_{false};
};

}  // namespace control_module
