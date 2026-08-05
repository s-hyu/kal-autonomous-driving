#pragma once

#include <cstddef>

#include "control_module/types.hpp"

namespace control_module {

// Rear-axle pure pursuit lateral controller.
//
// Public interface is intentionally identical to StanleyController so the two are
// interchangeable through Controller's `lateral_controller_type` switch (drop-in
// replacement, no structural changes required):
//   * PurePursuitController(ControllerParameters)
//   * setParameters(const ControllerParameters &)
//   * compute(const EgoState &, const Trajectory &) const -> Result
class PurePursuitController {
public:
  struct Result {
    double steering_angle{0.0};
    double lateral_error{0.0};
    double heading_error{0.0};
    std::size_t nearest_index{0};
    std::size_t lookahead_index{0};
    double lookahead_distance{0.0};
  };

  explicit PurePursuitController(ControllerParameters parameters = {});

  void setParameters(const ControllerParameters & parameters);
  Result compute(const EgoState & ego_state, const Trajectory & trajectory) const;

private:
  // Foot-of-perpendicular projection of the tracking pose onto the trajectory.
  struct Projection {
    std::size_t segment_index{0};
    double t{0.0};
    double x{0.0};
    double y{0.0};
    double heading{0.0};
    double curvature{0.0};
    double signed_lateral_error{0.0};
    bool valid{false};
  };

  // Point located a fixed arc length ahead of the projection, interpolated on the
  // trajectory (not snapped to a vertex) for a smoother steering command.
  struct LookaheadPoint {
    double x{0.0};
    double y{0.0};
    double curvature{0.0};
    std::size_t segment_index{0};
    bool valid{false};
  };

  Projection projectToTrajectory(const Pose2D & tracking_pose, const Trajectory & trajectory) const;
  LookaheadPoint findLookaheadPoint(
    const Projection & projection,
    double lookahead_distance,
    const Trajectory & trajectory) const;
  static double maxCurvatureAhead(
    std::size_t nearest_index,
    double preview_distance,
    const Trajectory & trajectory);

  ControllerParameters parameters_;
};

}  // namespace control_module
