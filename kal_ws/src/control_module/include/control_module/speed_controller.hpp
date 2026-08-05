#pragma once

#include "control_module/types.hpp"

namespace control_module {

class SpeedController {
public:
  explicit SpeedController(ControllerParameters parameters = {});

  void setParameters(const ControllerParameters & parameters);
  void reset();
  ControlCommand compute(
    const EgoState & ego_state,
    double reference_velocity,
    double dt_seconds);

private:
  ControllerParameters parameters_;
  double integral_error_{0.0};
  double previous_error_{0.0};
  double previous_acceleration_{0.0};
  bool has_previous_error_{false};
};

}  // namespace control_module
