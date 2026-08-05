#include "kal_trajectory_planner/trajectory_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "kal_trajectory_planner/internal/frenet.hpp"

namespace kal_trajectory_planner {

Path compactPath(const Path& path);
bool isClosedPath(const Path& path);
Path extendClosedPathForSampling(const Path& path, double startS, double sampleLength);
double unwrapSRelativeToStart(double s, double startS, double pathLength, bool closedPath);
double curvatureLimitedTransitionLength(
    const PlannerConfig& config,
    double lateralShift,
    double requestedLength);
Position normalAtS(const Path& path, double s);
Path connectFromEgo(const Path& reference, const Pose& egoPose, double convergenceLength);

namespace {

constexpr double kMinimumPathLength = 0.20;
constexpr double kMinimumPointSpacing = 0.02;
constexpr double kMinimumConvergenceLength = 0.05;
constexpr double kClosedPathEndpointTolerance = 0.25;

bool isFresh(const Header& header, const Duration& timeout, const Time& now) {
    return header.stamp.time_since_epoch().count() > 0.0 && now >= header.stamp && (now - header.stamp) <= timeout;
}

bool hasFlag(const LocalScene& scene, SceneFlag flag) {
    return (scene.scene_flags & static_cast<uint32_t>(flag)) != 0u;
}

bool pointNearPath(const Position& point, const Path& path, double maxDistance) {
    if (path.size() < 2) {
        return false;
    }
    const frenet::Projection projection = frenet::projectPointToPath(point, path);
    return projection.valid && std::abs(projection.d) <= maxDistance;
}

bool isPointAhead(const Position& point, const Pose& egoPose, double maxForwardDistance) {
    const Position delta = point - egoPose.translation();
    const Position heading = egoPose.rotation() * Position::UnitX();
    const double forward = delta.dot(heading);
    return forward > 0.0 && forward <= maxForwardDistance;
}

Path orientConeCorridorFromEntrance(const Path& corridor,
                                    const Path& egoLane,
                                    const Pose& egoPose,
                                    const PlannerConfig& config) {
    Path compacted;
    compacted.reserve(corridor.size());
    for (const auto& point : corridor) {
        if (compacted.empty() || (point - compacted.back()).norm() >= kMinimumPointSpacing) {
            compacted.push_back(point);
        }
    }
    if (compacted.size() < 2) {
        return {};
    }

    const double lookahead = std::max(0.1, config.cone_corridor_activation_lookahead_m);
    const double laneGate = std::max(0.05, config.cone_corridor_lane_gate_m);
    const bool frontIsEntrance =
        isPointAhead(compacted.front(), egoPose, lookahead) &&
        pointNearPath(compacted.front(), egoLane, laneGate);
    const bool backIsEntrance =
        isPointAhead(compacted.back(), egoPose, lookahead) &&
        pointNearPath(compacted.back(), egoLane, laneGate);

    if (frontIsEntrance && !backIsEntrance) {
        return compacted;
    }
    if (backIsEntrance && !frontIsEntrance) {
        std::reverse(compacted.begin(), compacted.end());
        return compacted;
    }

    return compacted;
}

} // namespace

std::string TrajectoryPlanner::debugInfo() const {
    std::ostringstream stream;
    stream.setf(std::ios::fixed);
    stream.precision(3);
    stream
        << " fsm_internal=";
    switch (fsm_state_) {
    case InternalState::FOLLOW_LANE:
        stream << "FOLLOW_LANE";
        break;
    case InternalState::LANE_CHANGE_LEFT:
        stream << "LANE_CHANGE_LEFT";
        break;
    case InternalState::FOLLOW_LEFT_PASSING:
        stream << "FOLLOW_LEFT_PASSING";
        break;
    case InternalState::LANE_CHANGE_RIGHT:
        stream << "LANE_CHANGE_RIGHT";
        break;
    case InternalState::ENTER_CONE_CORRIDOR:
        stream << "ENTER_CONE_CORRIDOR";
        break;
    case InternalState::STOPPED_IN_CONE_CORRIDOR:
        stream << "STOPPED_IN_CONE_CORRIDOR";
        break;
    }
    stream
        << " obstacle_forward=";
    if (last_obstacle_forward_distance_.has_value()) {
        stream << *last_obstacle_forward_distance_;
    } else {
        stream << "nan";
    }
    stream
        << " pass_required=" << pass_required_distance_
        << " pass_traveled=" << pass_distance_traveled_
        << " lane_change_traveled=" << lane_change_distance_traveled_
        << " return_count=" << return_lane_count_
        << " lane_change_latched=" << (lane_change_maneuver_.has_value() ? "true" : "false");
    if (lane_change_maneuver_.has_value()) {
        stream
            << " lane_change_start_s=" << lane_change_maneuver_->start_s
            << " lane_change_end_s=" << lane_change_maneuver_->end_s
            << " lane_change_start_d=" << lane_change_maneuver_->start_d
            << " lane_change_end_d=" << lane_change_maneuver_->end_d;
    }
    return stream.str();
}

const Path& TrajectoryPlanner::laneReference(const LocalScene& scene, const bool chooseLeft) {
    if (chooseLeft && !scene.left_lane_centerline.empty()) {
        return scene.left_lane_centerline;
    }
    return scene.right_lane_centerline.empty() ? scene.lane_centerline : scene.right_lane_centerline;
}

std::optional<double> TrajectoryPlanner::obstacleForwardDistance(
                                      const LocalScene& scene,
                                      const Pose& egoPose,
                                      const double maxAheadDistance,
                                      const double halfWidth,
                                      const Path& referencePath) const {
    const auto obstacle = nearestObstacleAhead(
        scene, egoPose, maxAheadDistance, halfWidth, referencePath);
    if (!obstacle.has_value()) {
        return std::nullopt;
    }
    const Eigen::Vector2d heading = egoPose.rotation() * Position::UnitX();
    return (obstacle->position - egoPose.translation()).dot(heading);
}

std::optional<SceneObject> TrajectoryPlanner::nearestObstacleAhead(
                                      const LocalScene& scene,
                                      const Pose& egoPose,
                                      double maxAheadDistance,
                                      double halfWidth,
                                      const Path& referencePath) const {
    if (scene.objects.empty() || maxAheadDistance <= 0.0) {
        return std::nullopt;
    }

    const Eigen::Vector2d heading = egoPose.rotation() * Position::UnitX();
    const Eigen::Vector2d left = Eigen::Vector2d(-heading.y(), heading.x());

    std::optional<SceneObject> nearestObstacle;
    double nearestForward = std::numeric_limits<double>::infinity();
    const frenet::Projection egoProjection =
        frenet::projectPointToPath(egoPose.translation(), referencePath);
    for (const auto& object : scene.objects) {
        if (object.class_id != ObjectClass::OBSTACLE && object.class_id != ObjectClass::UNKNOWN) {
            continue;
        }
        const Eigen::Vector2d delta = object.position - egoPose.translation();
        const double forward = delta.dot(heading);
        if (forward <= 0.0 || forward > maxAheadDistance) {
            continue;
        }

        double lateral = delta.dot(left);
        if (egoProjection.valid) {
            const frenet::Projection objectProjection =
                frenet::projectPointToPath(object.position, referencePath);
            if (!objectProjection.valid ||
                objectProjection.s < egoProjection.s ||
                objectProjection.s - egoProjection.s > maxAheadDistance) {
                continue;
            }
            lateral = objectProjection.d;
        }
        const double halfLane = std::max(0.01, halfWidth + object.size.x() * 0.5);
        if (std::abs(lateral) <= halfLane) {
            if (forward < nearestForward) {
                nearestForward = forward;
                nearestObstacle = object;
            }
        }
    }

    return nearestObstacle;
}

bool TrajectoryPlanner::hasPassedLatchedObstacle(const Pose& egoPose,
                                                 const PlannerConfig& config,
                                                 const Path& referencePath) const {
    if (!latched_obstacle_position_.has_value()) {
        return pass_required_distance_ > 0.0 && pass_distance_traveled_ >= pass_required_distance_;
    }

    const double clearance = std::max(0.0, config.pass_clearance_distance);
    const frenet::Projection egoProjection =
        frenet::projectPointToPath(egoPose.translation(), referencePath);
    const frenet::Projection obstacleProjection =
        frenet::projectPointToPath(*latched_obstacle_position_, referencePath);
    if (egoProjection.valid && obstacleProjection.valid) {
        const double obstacleToEgoS = egoProjection.s - obstacleProjection.s;
        if (obstacleToEgoS >= clearance) {
            return true;
        }
    }

    if (egoProjection.valid) {
        const Eigen::Vector2d heading(std::cos(egoProjection.heading), std::sin(egoProjection.heading));
        const double alongTrack =
            (egoPose.translation() - *latched_obstacle_position_).dot(heading);
        if (alongTrack >= clearance) {
            return true;
        }
    }

    return pass_required_distance_ > 0.0 && pass_distance_traveled_ >= pass_required_distance_;
}

bool TrajectoryPlanner::hasReachedTargetLaneCenter(const Pose& egoPose,
                                                   const PlannerConfig& config,
                                                   const Path& targetReferencePath) const {
    const Path targetReference = compactPath(targetReferencePath);
    if (targetReference.size() < 2) {
        return false;
    }
    const frenet::Projection projection =
        frenet::projectPointToPath(egoPose.translation(), targetReference);
    if (!projection.valid) {
        return false;
    }

    // Primary: the ego has settled onto the target lane centre. Using the target lane
    // (instead of "just past the divider") keeps the shaped transition curve active
    // until the lateral motion is essentially done, which prevents overshoot.
    const double tolerance = std::max(0.02, config.lane_reached_tolerance_m);
    if (std::abs(projection.d) <= tolerance) {
        return true;
    }

    // Backstop: if the latched transition has been fully traversed, complete anyway so
    // the FSM never gets stuck when a small steady-state lateral error persists.
    if (lane_change_maneuver_.has_value()) {
        const double length = frenet::pathLength(targetReference);
        const double s = unwrapSRelativeToStart(
            projection.s, lane_change_maneuver_->start_s, length, isClosedPath(targetReference));
        if (s >= lane_change_maneuver_->end_s) {
            return true;
        }
    }
    return false;
}

bool TrajectoryPlanner::hasCrossedRightLaneDivider(const Pose& egoPose,
                                                   const PlannerConfig& config,
                                                   const Path& rightReferencePath,
                                                   const Path& leftReferencePath) const {
    (void)leftReferencePath;
    // Returning to the right lane completes once the ego has converged onto the right
    // lane centre (the return manoeuvre's target reference).
    return hasReachedTargetLaneCenter(egoPose, config, rightReferencePath);
}

bool TrajectoryPlanner::hasCrossedLeftLaneDivider(const Pose& egoPose,
                                                  const PlannerConfig& config,
                                                  const Path& rightReferencePath,
                                                  const Path& leftReferencePath) const {
    const Path leftReference = compactPath(leftReferencePath);
    if (leftReference.size() >= 2 && frenet::pathLength(leftReference) >= kMinimumPathLength) {
        // Borrowing left completes once the ego has converged onto the left lane centre
        // (the borrow manoeuvre's target reference).
        return hasReachedTargetLaneCenter(egoPose, config, leftReferencePath);
    }

    // Fallback when no usable left reference is available: fall back to a divider
    // crossing relative to the right lane centre.
    const Path rightReference = compactPath(rightReferencePath);
    if (rightReference.size() < 2) {
        return false;
    }
    const frenet::Projection projection =
        frenet::projectPointToPath(egoPose.translation(), rightReference);
    if (!projection.valid) {
        return false;
    }
    const double dividerD = 0.5 * std::max(0.05, config.lane_width);
    return projection.d >= dividerD + std::max(0.02, config.lane_reached_tolerance_m);
}

bool TrajectoryPlanner::initializeLaneChangeManeuver(const Pose& egoPose,
                                                     const PlannerConfig& config,
                                                     const Path& targetReferencePath,
                                                     bool changeToLeft) {
    const Path compacted = compactPath(targetReferencePath);
    if (compacted.size() < 2 || frenet::pathLength(compacted) < kMinimumPathLength) {
        lane_change_maneuver_.reset();
        return false;
    }

    const frenet::Projection projection =
        frenet::projectPointToPath(egoPose.translation(), compacted);
    if (!projection.valid ||
        std::abs(projection.d) > std::max(0.05, config.max_reference_lateral_error_m)) {
        lane_change_maneuver_.reset();
        return false;
    }

    LaneChangeManeuver maneuver;
    maneuver.change_to_left = changeToLeft;
    maneuver.transition_length = changeToLeft
        ? std::max(0.05, config.lane_change_length_m)
        : std::max(0.05, config.return_lane_change_length_m);
    maneuver.start_s = projection.s;
    maneuver.end_s = projection.s + maneuver.transition_length;
    maneuver.start_d = projection.d;
    maneuver.end_d = 0.0;
    lane_change_maneuver_ = maneuver;
    return true;
}

Path TrajectoryPlanner::sampleLatchedLaneChange(const Pose& egoPose,
                                                const PlannerConfig& config,
                                                const Path& targetReferencePath) const {
    if (!lane_change_maneuver_.has_value()) {
        return {};
    }

    const Path compacted = compactPath(targetReferencePath);
    const double baseLength = frenet::pathLength(compacted);
    if (compacted.size() < 2 || baseLength < kMinimumPathLength ||
        config.trajectory_num_of_points < 2) {
        return {};
    }

    const frenet::Projection projection =
        frenet::projectPointToPath(egoPose.translation(), compacted);
    if (!projection.valid ||
        std::abs(projection.d) > std::max(0.05, config.max_reference_lateral_error_m)) {
        return {};
    }

    const auto& maneuver = *lane_change_maneuver_;
    const bool closedPath = isClosedPath(compacted);
    double currentS = unwrapSRelativeToStart(
        projection.s, maneuver.start_s, baseLength, closedPath);
    currentS = std::max(currentS, maneuver.start_s);

    const double sampleLength = std::max(kMinimumPathLength, config.trajectory_length);
    const Path samplingReference =
        extendClosedPathForSampling(compacted, currentS, sampleLength);
    if (frenet::pathLength(samplingReference) < currentS + kMinimumPathLength) {
        return {};
    }

    Path path;
    path.reserve(config.trajectory_num_of_points);
    const double step = sampleLength / static_cast<double>(config.trajectory_num_of_points - 1);
    const double transitionLength = curvatureLimitedTransitionLength(
        config,
        maneuver.end_d - maneuver.start_d,
        maneuver.transition_length);
    const double transitionEndS = maneuver.start_s + transitionLength;
    const auto plannedDAt = [&](double s) {
        // Quintic (smootherstep) lateral profile: the offset leaves the current
        // lane and reaches the target lane centre with zero lateral slope and zero
        // curvature at both ends, giving a C2-continuous lane-change curve.
        const double progress = std::clamp((s - maneuver.start_s) / transitionLength, 0.0, 1.0);
        const double weight = frenet::smootherStep(progress);
        return (1.0 - weight) * maneuver.start_d + weight * maneuver.end_d;
    };
    const double currentPlannedD = plannedDAt(currentS);
    const double currentDCorrection = projection.d - currentPlannedD;
    const double correctionLength = std::max(
        kMinimumConvergenceLength,
        std::min(0.5 * transitionLength,
                 std::max(0.05, transitionEndS - currentS)));

    for (uint16_t index = 0; index < config.trajectory_num_of_points; ++index) {
        const double s = currentS + step * static_cast<double>(index);
        const Position referencePoint = frenet::samplePathAtS(samplingReference, s);
        const Position normal = normalAtS(samplingReference, s);
        const double correctionRatio = (s - currentS) / correctionLength;
        const double correctionWeight = 1.0 - frenet::smoothStep(correctionRatio);
        const double d = plannedDAt(s) + correctionWeight * currentDCorrection;
        path.push_back(referencePoint + d * normal);
    }

    const double laneChangeConvergenceLength = std::min(
        std::max(0.0, config.lane_change_convergence_length_m),
        std::max(kMinimumConvergenceLength, 0.25 * transitionLength));
    return connectFromEgo(path, egoPose, laneChangeConvergenceLength);
}

void TrajectoryPlanner::updateFSM(const LocalScene& scene,
                                 const Pose& egoPose,
                                 const PlannerConfig& config,
                                 const Path& referencePath,
                                 const Path& leftReferencePath) {
    const bool leftLaneAvailable = leftReferencePath.size() >= 2;
    const auto obstacleForward = obstacleForwardDistance(scene,
                                                        egoPose,
                                                        config.obstacle_lookahead_distance,
                                                        config.current_lane_half_width,
                                                        referencePath);
    const auto obstacleAhead = nearestObstacleAhead(scene,
                                                   egoPose,
                                                   config.obstacle_lookahead_distance,
                                                   config.current_lane_half_width,
                                                   referencePath);
    last_obstacle_forward_distance_ = obstacleForward;
    const Position egoPosition = egoPose.translation();
    if (last_ego_position_.has_value() && fsm_state_ != InternalState::FOLLOW_LANE) {
        const double delta = (egoPosition - *last_ego_position_).norm();
        if (std::isfinite(delta) && delta < 1.0) {
            if (fsm_state_ == InternalState::LANE_CHANGE_LEFT ||
                fsm_state_ == InternalState::FOLLOW_LEFT_PASSING) {
                pass_distance_traveled_ += delta;
            }
            if (fsm_state_ == InternalState::LANE_CHANGE_LEFT ||
                fsm_state_ == InternalState::LANE_CHANGE_RIGHT) {
                lane_change_distance_traveled_ += delta;
            }
        }
    }
    last_ego_position_ = egoPosition;

    switch (fsm_state_) {
    case InternalState::FOLLOW_LANE:
        obstacle_clear_count_ = 0;
        return_lane_count_ = 0;
        pass_distance_traveled_ = 0.0;
        pass_required_distance_ = 0.0;
        lane_change_distance_traveled_ = 0.0;
        latched_obstacle_position_.reset();
        lane_change_maneuver_.reset();
        if (obstacleForward.has_value() && obstacleAhead.has_value() && leftLaneAvailable) {
            pass_required_distance_ =
                *obstacleForward +
                std::max(0.0, config.pass_clearance_distance);
            latched_obstacle_position_ = obstacleAhead->position;
            if (initializeLaneChangeManeuver(egoPose, config, leftReferencePath, true)) {
                fsm_state_ = InternalState::LANE_CHANGE_LEFT;
            }
        }
        break;
    case InternalState::LANE_CHANGE_LEFT:
        obstacle_clear_count_ = 0;
        return_lane_count_ = 0;
        if (hasCrossedLeftLaneDivider(egoPose, config, referencePath, leftReferencePath)) {
            fsm_state_ = InternalState::FOLLOW_LEFT_PASSING;
            lane_change_distance_traveled_ = 0.0;
            lane_change_maneuver_.reset();
        } else if (hasPassedLatchedObstacle(egoPose, config, referencePath)) {
            if (initializeLaneChangeManeuver(egoPose, config, referencePath, false)) {
                fsm_state_ = InternalState::LANE_CHANGE_RIGHT;
                lane_change_distance_traveled_ = 0.0;
            }
        }
        break;
    case InternalState::FOLLOW_LEFT_PASSING:
        obstacle_clear_count_ = 0;
        return_lane_count_ = 0;
        lane_change_maneuver_.reset();
        if (hasPassedLatchedObstacle(egoPose, config, referencePath)) {
            if (initializeLaneChangeManeuver(egoPose, config, referencePath, false)) {
                fsm_state_ = InternalState::LANE_CHANGE_RIGHT;
                lane_change_distance_traveled_ = 0.0;
            }
        }
        break;
    case InternalState::LANE_CHANGE_RIGHT:
        obstacle_clear_count_ = 0;
        if (hasCrossedRightLaneDivider(egoPose, config, referencePath, leftReferencePath)) {
            fsm_state_ = InternalState::FOLLOW_LANE;
            return_lane_count_ = 0;
            pass_distance_traveled_ = 0.0;
            pass_required_distance_ = 0.0;
            lane_change_distance_traveled_ = 0.0;
            latched_obstacle_position_.reset();
            lane_change_maneuver_.reset();
        }
        break;
    default:
        fsm_state_ = InternalState::FOLLOW_LANE;
        pass_distance_traveled_ = 0.0;
        pass_required_distance_ = 0.0;
        lane_change_distance_traveled_ = 0.0;
        latched_obstacle_position_.reset();
        lane_change_maneuver_.reset();
        break;
    }

    if (!leftLaneAvailable && fsm_state_ != InternalState::FOLLOW_LANE) {
        fsm_state_ = InternalState::FOLLOW_LANE;
        obstacle_clear_count_ = 0;
        return_lane_count_ = 0;
        pass_distance_traveled_ = 0.0;
        pass_required_distance_ = 0.0;
        lane_change_distance_traveled_ = 0.0;
        latched_obstacle_position_.reset();
        lane_change_maneuver_.reset();
    }
}

const Path& rightLaneReference(const LocalScene& scene) {
    return scene.right_lane_centerline.empty() ? scene.lane_centerline : scene.right_lane_centerline;
}

Path compactPath(const Path& path) {
    if (path.size() < 2) {
        return path;
    }

    Path compacted;
    compacted.reserve(path.size());
    compacted.push_back(path.front());
    for (std::size_t index = 1; index < path.size(); ++index) {
        if ((path[index] - compacted.back()).norm() >= kMinimumPointSpacing) {
            compacted.push_back(path[index]);
        }
    }
    return compacted;
}

bool isClosedPath(const Path& path) {
    return path.size() >= 3 &&
           (path.front() - path.back()).norm() <= kClosedPathEndpointTolerance;
}

Path extendClosedPathForSampling(const Path& path, double startS, double sampleLength) {
    const double baseLength = frenet::pathLength(path);
    if (path.size() < 2 ||
        baseLength <= 1e-9 ||
        startS + sampleLength <= baseLength ||
        !isClosedPath(path)) {
        return path;
    }

    Path extended = path;
    double extendedLength = baseLength;
    std::size_t index = 0;
    while (extendedLength < startS + sampleLength && index < path.size() * 3) {
        const Position nextPoint = path[index % path.size()];
        if ((nextPoint - extended.back()).norm() > 1e-9) {
            extendedLength += (nextPoint - extended.back()).norm();
            extended.push_back(nextPoint);
        }
        ++index;
    }
    return extended;
}

double unwrapSRelativeToStart(double s, double startS, double pathLength, bool closedPath) {
    if (!closedPath || pathLength <= 1e-9) {
        return s;
    }
    while (s + 0.5 * pathLength < startS) {
        s += pathLength;
    }
    while (s - 0.5 * pathLength > startS) {
        s -= pathLength;
    }
    return s;
}

double curvatureLimitedTransitionLength(
    const PlannerConfig& config,
    double lateralShift,
    double requestedLength) {
    const double wheelBase = std::max(0.05, config.planning_wheel_base_m);
    const double steeringLimit = std::max(0.05, std::abs(config.planning_steering_angle_limit_rad));
    const double safety = std::clamp(config.lane_change_curvature_safety_factor, 0.1, 1.0);
    const double maxCurvature = safety * std::tan(steeringLimit) / wheelBase;
    if (maxCurvature <= 1e-6 || std::abs(lateralShift) <= 1e-6) {
        return std::max(kMinimumConvergenceLength, requestedLength);
    }

    // Keep the requested transition long enough for the configured steering envelope.
    // For the quintic (smootherstep) lateral profile d(s) = d0 + dd * w((s - s0) / L)
    // the peak curvature is |dd| / L^2 * max|w''| with max|w''| = 10 / sqrt(3),
    // so the shortest curvature-feasible transition is sqrt(max|w''| * |dd| / kappa_max).
    constexpr double kQuinticMaxSecondDerivative = 10.0 / 1.7320508075688772;  // 10 / sqrt(3)
    const double curvatureLimitedLength =
        std::sqrt(kQuinticMaxSecondDerivative * std::abs(lateralShift) / maxCurvature);
    return std::max(
        std::max(kMinimumConvergenceLength, requestedLength),
        curvatureLimitedLength);
}

Position normalAtS(const Path& path, double s) {
    if (path.size() < 2) {
        return Position(0.0, 1.0);
    }

    const double length = frenet::pathLength(path);
    const double eps = std::clamp(0.02, 1e-4, std::max(1e-4, 0.25 * length));
    const Position before = frenet::samplePathAtS(path, std::max(0.0, s - eps));
    const Position after = frenet::samplePathAtS(path, std::min(length, s + eps));
    Position tangent = after - before;
    if (tangent.norm() <= 1e-9) {
        return Position(0.0, 1.0);
    }
    tangent.normalize();
    return Position(-tangent.y(), tangent.x());
}

double yawBetween(const Position& from, const Position& to) {
    const Position delta = to - from;
    return std::atan2(delta.y(), delta.x());
}

double curvatureAt(const Path& path, std::size_t index) {
    if (path.size() < 3 || index == 0 || index + 1 >= path.size()) {
        return 0.0;
    }

    const Position previous = path[index - 1];
    const Position current = path[index];
    const Position next = path[index + 1];
    const double a = (current - previous).norm();
    const double b = (next - current).norm();
    const double c = (next - previous).norm();
    if (a <= 1e-9 || b <= 1e-9 || c <= 1e-9) {
        return 0.0;
    }
    return 2.0 * frenet::cross2d(current - previous, next - previous) / (a * b * c);
}

Path connectFromEgo(const Path& reference, const Pose& egoPose, double convergenceLength) {
    if (reference.empty()) {
        return {};
    }

    const Position egoPosition = egoPose.translation();
    const Position egoForward = egoPose.rotation() * Position::UnitX();
    if (convergenceLength <= 1e-9) {
        Path connected = reference;
        connected.front() = egoPosition;
        return connected;
    }
    const double blendLength = std::max(kMinimumConvergenceLength, convergenceLength);

    Path connected;
    connected.reserve(reference.size());
    double accumulated = 0.0;
    for (std::size_t index = 0; index < reference.size(); ++index) {
        if (index > 0) {
            accumulated += (reference[index] - reference[index - 1]).norm();
        }

        const Position egoContinuation = egoPosition + accumulated * egoForward;
        const double weight = frenet::smoothStep(accumulated / blendLength);
        connected.push_back((1.0 - weight) * egoContinuation + weight * reference[index]);
    }
    connected.front() = egoPosition;
    return connected;
}

Path sampleReferenceFromEgo(const Path& reference,
                            const Pose& egoPose,
                            double length,
                            uint16_t numPoints,
                            double convergenceLength,
                            double maxReferenceLateralError,
                            bool connectToEgo) {
    const Path compacted = compactPath(reference);
    if (compacted.size() < 2 || frenet::pathLength(compacted) < kMinimumPathLength || numPoints < 2) {
        return {};
    }

    const frenet::Projection projection = frenet::projectPointToPath(egoPose.translation(), compacted);
    if (!projection.valid || std::abs(projection.d) > std::max(0.05, maxReferenceLateralError)) {
        return {};
    }

    const Position segment = compacted[projection.segmentIndex + 1] - compacted[projection.segmentIndex];
    if (segment.norm() <= 1e-9) {
        return {};
    }

    const Position egoForward = egoPose.rotation() * Position::UnitX();
    if (segment.normalized().dot(egoForward) < 0.0) {
        return {};
    }

    const double availableLength = frenet::pathLength(compacted) - projection.s;
    const double sampleLength = isClosedPath(compacted) ? length : std::min(length, availableLength);
    if (sampleLength < kMinimumPathLength) {
        return {};
    }

    const Path samplingReference = extendClosedPathForSampling(compacted, projection.s, sampleLength);
    const Path sampled =
        frenet::samplePathByArcLength(samplingReference, projection.s, sampleLength, numPoints);
    return connectToEgo ? connectFromEgo(sampled, egoPose, convergenceLength) : sampled;
}

Path sampleLatchedConeCorridor(const Path& corridor,
                               const Pose& egoPose,
                               const PlannerConfig& config) {
    if (corridor.size() < 2 || frenet::pathLength(corridor) < kMinimumPathLength) {
        return {};
    }

    const frenet::Projection projection =
        frenet::projectPointToPath(egoPose.translation(), corridor);
    const double corridorLength = frenet::pathLength(corridor);
    const double startS = projection.valid
        ? std::clamp(projection.s, 0.0, std::max(0.0, corridorLength - kMinimumPathLength))
        : 0.0;
    Path samplingReference = corridor;
    double referenceLength = frenet::pathLength(samplingReference);
    const double sampleLength = config.trajectory_length;
    if (referenceLength < startS + sampleLength) {
        const Position tangent = (samplingReference.back() - samplingReference[samplingReference.size() - 2]).normalized();
        const double extensionLength = startS + sampleLength - referenceLength;
        const int extensionPoints =
            std::max(1, static_cast<int>(std::ceil(extensionLength / kMinimumPointSpacing)));
        const double spacing = extensionLength / static_cast<double>(extensionPoints);
        for (int index = 1; index <= extensionPoints; ++index) {
            samplingReference.push_back(
                corridor.back() + tangent * spacing * static_cast<double>(index));
        }
        referenceLength = frenet::pathLength(samplingReference);
    }
    if (sampleLength < kMinimumPathLength) {
        return {};
    }

    const Path sampled =
        frenet::samplePathByArcLength(
            samplingReference,
            std::min(startS, referenceLength - kMinimumPathLength),
            sampleLength,
            config.trajectory_num_of_points);
    return sampled;
}

Path mergeConeCorridorExtension(const Path& latchedCorridor,
                                const Path& updatedCorridor,
                                const Pose& egoPose,
                                const PlannerConfig& config) {
    const Path latched = compactPath(latchedCorridor);
    Path updated = compactPath(updatedCorridor);
    if (latched.size() < 2 || updated.size() < 2) {
        return latchedCorridor;
    }

    const double sameDirectionCost =
        (latched.front() - updated.front()).norm() + (latched.back() - updated.back()).norm();
    const double reverseDirectionCost =
        (latched.front() - updated.back()).norm() + (latched.back() - updated.front()).norm();
    if (reverseDirectionCost < sameDirectionCost) {
        std::reverse(updated.begin(), updated.end());
    }

    const double latchedLength = frenet::pathLength(latched);
    const double updatedLength = frenet::pathLength(updated);
    const frenet::Projection egoProjection =
        frenet::projectPointToPath(egoPose.translation(), latched);
    if (!egoProjection.valid || latchedLength < kMinimumPathLength ||
        updatedLength < kMinimumPathLength) {
        return latchedCorridor;
    }

    const double stableS = std::clamp(
        egoProjection.s + std::max(0.0, config.cone_corridor_stable_lookahead_m),
        0.0,
        latchedLength);
    const Position seamPoint = frenet::samplePathAtS(latched, stableS);
    const frenet::Projection updatedProjection =
        frenet::projectPointToPath(seamPoint, updated);
    if (!updatedProjection.valid ||
        std::abs(updatedProjection.d) > std::max(0.05, config.max_reference_lateral_error_m)) {
        return latchedCorridor;
    }

    const double oldRemaining = latchedLength - stableS;
    const double updatedRemaining = updatedLength - updatedProjection.s;
    if (updatedRemaining <
        oldRemaining + std::max(0.0, config.cone_corridor_min_extension_m)) {
        return latchedCorridor;
    }

    Path merged;
    merged.reserve(latched.size() + updated.size());
    double accumulated = 0.0;
    merged.push_back(latched.front());
    for (std::size_t index = 1; index < latched.size(); ++index) {
        accumulated += (latched[index] - latched[index - 1]).norm();
        if (accumulated >= stableS) {
            break;
        }
        merged.push_back(latched[index]);
    }
    if ((seamPoint - merged.back()).norm() >= kMinimumPointSpacing) {
        merged.push_back(seamPoint);
    } else {
        merged.back() = seamPoint;
    }

    const Position updatedSeam =
        frenet::samplePathAtS(updated, updatedProjection.s);
    const Position seamOffset = seamPoint - updatedSeam;
    const double blendLength =
        std::max(kMinimumPointSpacing, config.cone_corridor_update_blend_m);
    const double extensionLength = updatedLength - updatedProjection.s;
    for (double distance = kMinimumPointSpacing;
         distance < extensionLength;
         distance += kMinimumPointSpacing) {
        const Position candidate =
            frenet::samplePathAtS(updated, updatedProjection.s + distance);
        const double weight = 1.0 - frenet::smoothStep(distance / blendLength);
        merged.push_back(candidate + weight * seamOffset);
    }
    const Position updatedEnd =
        updated.back() +
        (1.0 - frenet::smoothStep(extensionLength / blendLength)) * seamOffset;
    if ((updatedEnd - merged.back()).norm() >= kMinimumPointSpacing) {
        merged.push_back(updatedEnd);
    }
    return compactPath(merged);
}

PlannedTrajectory buildPlannedTrajectory(const Path& path,
                                         double speed,
                                         bool stopAtEnd) {
    PlannedTrajectory trajectory;
    trajectory.reserve(path.size());
    Duration timeFromStart(0.0);
    const double denominator = static_cast<double>(std::max<std::size_t>(1, path.size() - 1));

    for (std::size_t index = 0; index < path.size(); ++index) {
        const double ratio = static_cast<double>(index) / denominator;
        const double velocity = stopAtEnd ? speed * (1.0 - frenet::smoothStep(ratio)) : speed;
        if (index > 0) {
            const double distance = (path[index] - path[index - 1]).norm();
            const double previousRatio = static_cast<double>(index - 1) / denominator;
            const double previousVelocity =
                stopAtEnd ? speed * (1.0 - frenet::smoothStep(previousRatio)) : speed;
            const double averageVelocity =
                std::max(0.05, 0.5 * (previousVelocity + velocity));
            timeFromStart += Duration(distance / averageVelocity);
        }

        double yaw = 0.0;
        if (path.size() == 1) {
            yaw = 0.0;
        } else if (index + 1 < path.size()) {
            yaw = yawBetween(path[index], path[index + 1]);
        } else {
            yaw = yawBetween(path[index - 1], path[index]);
        }

        trajectory.push_back({
            path[index].x(),
            path[index].y(),
            yaw,
            velocity,
            curvatureAt(path, index),
            timeFromStart
        });
    }

    return trajectory;
}

Trajectory buildStampedTrajectory(const Path& path, double speed, Time stamp) {
    Trajectory trajectory;
    trajectory.reserve(path.size());
    for (std::size_t index = 0; index < path.size(); ++index) {
        if (index > 0) {
            const double distance = (path[index] - path[index - 1]).norm();
            stamp += Duration(speed > 0.0 ? distance / speed : 1.0);
        }
        trajectory.push_back({path[index], stamp});
    }
    return trajectory;
}

PlanningResult TrajectoryPlanner::plan(const LocalScene& scene,
                                       const EgoState& ego,
                                       const PlannerConfig& config,
                                       const Time& now) {
    PlanningResult result;
    result.header.stamp = now;
    result.header.frame_id = kMapFrame;
    result.state = PlanningState::FOLLOW_LANE;
    result.reference_source = ReferenceSource::RIGHT_LANE;

    const Path laneReferencePath = rightLaneReference(scene);
    const Path leftReferencePath = scene.left_lane_centerline;
    const bool coneCorridorDetected = hasFlag(scene, CONE_CORRIDOR_VALID) &&
        scene.cone_corridor.has_value() &&
        scene.cone_corridor->valid &&
        scene.cone_corridor->centerline.size() >= 2;
    const bool hasConeCorridor = coneCorridorDetected;
    const bool coneCorridorLatched =
        fsm_state_ == InternalState::ENTER_CONE_CORRIDOR ||
        fsm_state_ == InternalState::STOPPED_IN_CONE_CORRIDOR;
    const bool inputsValid =
        isFresh(scene.header, kLocalSceneFreshnessTimeout, now) &&
        isFresh(ego.header, kEgoStateFreshnessTimeout, now) &&
        (hasFlag(scene, LANE_VALID) || coneCorridorDetected || coneCorridorLatched) &&
        (laneReferencePath.size() >= 2 || hasConeCorridor || coneCorridorLatched);
    if (!inputsValid) {
        result.state = PlanningState::STOP;
        result.reference_source = ReferenceSource::NONE;
        result.valid = false;
        result.debug_info = debugInfo();
        return result;
    }

    const bool stopAtEnd = hasFlag(scene, STOP_REQUIRED);
    if (fsm_state_ == InternalState::STOPPED_IN_CONE_CORRIDOR) {
        result.state = PlanningState::STOP;
        result.reference_source = ReferenceSource::CONE_CORRIDOR;
        result.points = buildPlannedTrajectory({ego.pose.translation(), ego.pose.translation()},
                                               0.0,
                                               true);
        result.valid = !result.points.empty();
        result.debug_info = debugInfo();
        return result;
    }

    if (hasConeCorridor && fsm_state_ != InternalState::ENTER_CONE_CORRIDOR) {
        latched_cone_corridor_ = orientConeCorridorFromEntrance(
            scene.cone_corridor->centerline,
            laneReferencePath,
            ego.pose,
            config);
        fsm_state_ = InternalState::ENTER_CONE_CORRIDOR;
    }

    if (fsm_state_ == InternalState::ENTER_CONE_CORRIDOR) {
        if (hasConeCorridor) {
            latched_cone_corridor_ = mergeConeCorridorExtension(
                latched_cone_corridor_,
                scene.cone_corridor->centerline,
                ego.pose,
                config);
        }
        const Path path = sampleLatchedConeCorridor(latched_cone_corridor_, ego.pose, config);
        if (path.empty() || frenet::pathLength(path) < kMinimumPathLength) {
            result.state = PlanningState::STOP;
            result.reference_source = ReferenceSource::CONE_CORRIDOR;
            result.points = buildPlannedTrajectory({ego.pose.translation(), ego.pose.translation()},
                                                   0.0,
                                                   true);
            result.valid = !result.points.empty();
            fsm_state_ = InternalState::STOPPED_IN_CONE_CORRIDOR;
            result.debug_info = debugInfo();
            return result;
        }

        const bool shouldStop = stopAtEnd;
        result.state = shouldStop ? PlanningState::STOP : PlanningState::ENTER_CONE_CORRIDOR;
        result.reference_source = ReferenceSource::CONE_CORRIDOR;
        const double speed = shouldStop
            ? std::max(0.0, ego.longitudinal_speed)
            : config.cone_corridor_speed;
        result.points = buildPlannedTrajectory(path,
                                              speed,
                                              shouldStop);
        result.valid = !result.points.empty();
        if (!result.points.empty()) {
            result.planning_horizon = result.points.back().time_from_start.count();
        }
        if (shouldStop) {
            fsm_state_ = InternalState::STOPPED_IN_CONE_CORRIDOR;
        }
        result.debug_info = debugInfo();
        return result;
    }

    updateFSM(scene,
              ego.pose,
              config,
              laneReferencePath,
              leftReferencePath);

    Path path;
    switch (fsm_state_) {
    case InternalState::LANE_CHANGE_LEFT:
        path = sampleLatchedLaneChange(ego.pose, config, leftReferencePath);
        break;
    case InternalState::FOLLOW_LEFT_PASSING:
        path = sampleReferenceFromEgo(
            leftReferencePath,
            ego.pose,
            config.trajectory_length,
            config.trajectory_num_of_points,
            config.path_convergence_length_m,
            config.max_reference_lateral_error_m,
            false);
        break;
    case InternalState::LANE_CHANGE_RIGHT:
        path = sampleLatchedLaneChange(ego.pose, config, laneReferencePath);
        break;
    case InternalState::FOLLOW_LANE:
    default:
        path = sampleReferenceFromEgo(
            laneReferencePath,
            ego.pose,
            config.trajectory_length,
            config.trajectory_num_of_points,
            config.path_convergence_length_m,
            config.max_reference_lateral_error_m,
            false);
        break;
    }
    if (path.empty() || frenet::pathLength(path) < kMinimumPathLength) {
        result.state = PlanningState::STOP;
        result.reference_source = ReferenceSource::NONE;
        result.valid = false;
        result.debug_info = debugInfo();
        return result;
    }

    if (stopAtEnd) {
        result.state = PlanningState::STOP;
        result.reference_source = ReferenceSource::RIGHT_LANE;
    } else {
        switch (fsm_state_) {
        case InternalState::LANE_CHANGE_LEFT:
            result.state = PlanningState::LEFT_BORROW;
            result.reference_source = ReferenceSource::BLEND_RIGHT_TO_LEFT;
            break;
        case InternalState::FOLLOW_LEFT_PASSING:
            result.state = PlanningState::PASS_OBSTACLE;
            result.reference_source = ReferenceSource::LEFT_LANE;
            break;
        case InternalState::LANE_CHANGE_RIGHT:
            result.state = PlanningState::RETURN_TO_LANE;
            result.reference_source = ReferenceSource::BLEND_LEFT_TO_RIGHT;
            break;
        default:
            result.state = PlanningState::FOLLOW_LANE;
            result.reference_source = ReferenceSource::RIGHT_LANE;
            break;
        }
    }

    const double speed = result.state == PlanningState::STOP
        ? std::max(0.0, ego.longitudinal_speed)
        : (result.state == PlanningState::LEFT_BORROW ||
           result.state == PlanningState::RETURN_TO_LANE)
            ? config.avoidance_turn_speed
            : config.desired_speed;
    result.points = buildPlannedTrajectory(path, speed, stopAtEnd || result.state == PlanningState::STOP);
    result.valid = !result.points.empty();
    if (!result.points.empty()) {
        result.planning_horizon = result.points.back().time_from_start.count();
    }
    result.debug_info = debugInfo();
    return result;
}

} // namespace kal_trajectory_planner
