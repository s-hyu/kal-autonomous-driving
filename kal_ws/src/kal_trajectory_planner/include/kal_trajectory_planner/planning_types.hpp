#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace kal_trajectory_planner {

using Duration = std::chrono::duration<double, std::ratio<1>>;
using Time = std::chrono::time_point<std::chrono::steady_clock, Duration>;

using Position = Eigen::Vector2d;
using Path = std::vector<Position>;
struct StampedPosition {
    Position position;
    Time stamp;
};
using Trajectory = std::vector<StampedPosition>;

using Pose = Eigen::Isometry2d;

static constexpr const char* kMapFrame = "map";
static constexpr const char* kVehicleFrame = "vehicle_rear_axle";

static constexpr double kLocalSceneRateMinHz = 10.0;
static constexpr double kLocalSceneRateMaxHz = 20.0;
static constexpr Duration kLocalSceneFreshnessTimeout{1.0};
static constexpr bool kLocalSceneQosReliable = true;
static constexpr uint16_t kLocalSceneQosDepthMin = 1;
static constexpr uint16_t kLocalSceneQosDepthMax = 5;

static constexpr double kEgoStateRateMinHz = 20.0;
static constexpr double kEgoStateRateMaxHz = 50.0;
static constexpr Duration kEgoStateFreshnessTimeout{0.3};
static constexpr bool kEgoStateQosReliable = true;
static constexpr uint16_t kEgoStateQosDepth = 5;

static constexpr double kTrajectoryRateMinHz = 5.0;
static constexpr double kTrajectoryRateMaxHz = 10.0;
static constexpr Duration kTrajectoryFreshnessTimeout{0.5};

static constexpr double kDefaultVehicleWidth = 0.27;
static constexpr double kDefaultVehicleLength = 0.41;
static constexpr double kDefaultObstacleWidth = 0.27;
static constexpr double kDefaultObstacleLength = 0.41;
static constexpr double kDefaultLaneWidth = 0.40;

struct Header {
    Time stamp{};
    std::string frame_id = kMapFrame;
};

enum class PlanningState : uint8_t {
    FOLLOW_LANE = 0,
    LEFT_BORROW = 1,
    PASS_OBSTACLE = 2,
    RETURN_TO_LANE = 3,
    ENTER_CONE_CORRIDOR = 4,
    STOP = 5
};

enum SceneFlag : uint32_t {
    LANE_VALID = 1u << 0,
    OBSTACLE_AHEAD = 1u << 1,
    CONE_CORRIDOR_VALID = 1u << 2,
    STOP_REQUIRED = 1u << 3
};

enum class ObjectClass : uint8_t {
    UNKNOWN = 0,
    CONE = 1,
    OBSTACLE = 2,
    TRAFFIC_SIGN_CANDIDATE = 3
};

enum class ReferenceSource : uint8_t {
    NONE = 0,
    RIGHT_LANE = 1,
    LEFT_LANE = 2,
    LEFT_OFFSET_FALLBACK = 3,
    BLEND_LEFT_TO_RIGHT = 4,
    BLEND_RIGHT_TO_LEFT = 5,
    CONE_CORRIDOR = 6,
    EGO_TO_LEFT_LANE = 7
};

struct EgoState {
    Header header;
    Pose pose = Pose::Identity();
    double longitudinal_speed = 0.0;
    double yaw_rate = 0.0;
};

struct SceneObject {
    ObjectClass class_id = ObjectClass::UNKNOWN;
    Position position = Position::Zero();
    Eigen::Vector2d size = Eigen::Vector2d::Zero();
    std::optional<Eigen::Vector2d> velocity;
    std::optional<uint32_t> track_id;
};

struct Corridor {
    bool valid = false;
    Path centerline;
    Path left_boundary;
    Path right_boundary;
};

struct LaneBoundaries {
    Path left_boundary;
    Path right_boundary;
};

struct LocalScene {
    Header header;
    Path lane_centerline;
    Path right_lane_centerline;
    Path left_lane_centerline;
    std::optional<LaneBoundaries> lane_boundaries;
    std::vector<SceneObject> objects;
    std::optional<Corridor> cone_corridor;
    uint32_t scene_flags = 0;
};

struct TrajectoryPoint {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
    double velocity = 0.0;
    double curvature = 0.0;
    Duration time_from_start = Duration(0.0);
};

using PlannedTrajectory = std::vector<TrajectoryPoint>;

struct PlannerConfig {
    double desired_speed = 0.7;
    double avoidance_turn_speed = 0.5;
    double cone_corridor_speed = 0.3;
    double trajectory_length = 2.0;
    uint16_t trajectory_num_of_points = 50;
    double obstacle_lookahead_distance = 2.2;
    double obstacle_safety_margin = 0.03;
    double current_lane_half_width = 0.5 * kDefaultLaneWidth;
    double left_avoidance_offset = kDefaultLaneWidth;
    double lane_change_length_m = 0.9;
    double return_lane_change_length_m = 2.0;
    double planning_wheel_base_m = 0.29;
    double planning_steering_angle_limit_rad = 0.34;
    double lane_change_curvature_safety_factor = 0.75;
    double path_convergence_length_m = 0.5;
    double lane_change_convergence_length_m = 0.0;
    double max_reference_lateral_error_m = 0.8;
    double lane_reached_tolerance_m = 0.06;
    double pass_clearance_distance = 0.4;
    double return_lane_lookahead_distance = 2.0;
    double stop_distance_before_target = 0.3;
    double cone_corridor_activation_lookahead_m = 2.5;
    double cone_corridor_lane_gate_m = 0.30;
    double cone_corridor_stable_lookahead_m = 0.40;
    double cone_corridor_update_blend_m = 0.40;
    double cone_corridor_min_extension_m = 0.05;
    uint16_t obstacle_clear_frames = 8;
    uint16_t return_lane_frames = 8;
    double vehicle_width = kDefaultVehicleWidth;
    double vehicle_length = kDefaultVehicleLength;
    double obstacle_width = kDefaultObstacleWidth;
    double obstacle_length = kDefaultObstacleLength;
    double lane_width = kDefaultLaneWidth;
};

struct PlanningResult {
    Header header;
    PlanningState state = PlanningState::STOP;
    PlannedTrajectory points;
    double planning_horizon = 0.0;
    bool valid = false;
    ReferenceSource reference_source = ReferenceSource::NONE;
    std::string debug_info;
};

} // namespace kal_trajectory_planner
