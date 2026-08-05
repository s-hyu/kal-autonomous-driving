#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_module {

struct Pose2D {
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
};

struct EgoState {
  Pose2D pose;
  double velocity{0.0};
  double yaw_rate{0.0};
  bool valid{false};
};

struct TrajectoryPoint {
  Pose2D pose;
  double velocity{0.0};
  double curvature{0.0};
  double time_from_start{0.0};
};

using Trajectory = std::vector<TrajectoryPoint>;

struct ControllerParameters {
  std::string lateral_controller_type{"stanley"};

  double wheel_base{0.29};

  double lookahead_distance_min{0.18};
  double lookahead_distance_max{0.60};
  double lookahead_time_gain{0.30};
  double curvature_feedforward_gain{0.85};
  double curvature_lookahead_gain{0.0};
  double steering_rate_limit{2.0};

  double stanley_gain{0.45};
  double stanley_softening_gain{0.45};
  double stanley_heading_gain{1.05};

  double steering_angle_max{0.30};
  double speed_min{0.0};
  double speed_max{1.0};
  double stop_speed_threshold{0.05};

  double acceleration_min{-1.0};
  double acceleration_max{1.0};
  double jerk_min{-3.0};
  double jerk_max{3.0};

  double speed_kp{1.2};
  double speed_ki{0.0};
  double speed_kd{0.05};
  double integral_limit{1.0};
};

struct ControlDebugInfo {
  std::size_t nearest_index{0};
  std::size_t lookahead_index{0};
  double lookahead_distance{0.0};
  double reference_velocity{0.0};
  double lateral_error{0.0};
  double heading_error{0.0};
};

struct ControlCommand {
  double speed{0.0};
  double steering_angle{0.0};
  double acceleration{0.0};
  double jerk{0.0};
  bool valid{false};
  std::string reason;
  ControlDebugInfo debug;
};

}  // namespace control_module
