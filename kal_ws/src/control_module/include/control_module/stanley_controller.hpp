#pragma once

#include "control_module/pure_pursuit_controller.hpp"
#include "control_module/types.hpp"

namespace control_module {

class StanleyController {
public:
  using Result = PurePursuitController::Result;

  explicit StanleyController(ControllerParameters parameters = {});

  void setParameters(const ControllerParameters & parameters);
  Result compute(const EgoState & ego_state, const Trajectory & trajectory) const;

private:
  struct Projection {
    std::size_t segment_index{0};
    double t{0.0};
    double x{0.0};
    double y{0.0};
    double heading{0.0};
    double curvature{0.0};
    double signed_lateral_error{0.0};
    double distance{0.0};
    bool valid{false};
  };

  Projection projectToTrajectory(const Pose2D & tracking_pose, const Trajectory & trajectory) const;

  ControllerParameters parameters_;
};

}  // namespace control_module
