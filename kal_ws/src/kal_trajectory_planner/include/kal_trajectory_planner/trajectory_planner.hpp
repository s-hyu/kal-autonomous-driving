#pragma once

#include <optional>

#include "kal_trajectory_planner/planning_types.hpp"

namespace kal_trajectory_planner {

class TrajectoryPlanner {
public:
    /**
     * @brief Plan a trajectory from the team interface inputs.
     *
     * Stable MVP planning entry point. It preserves the current interface while the planner is rebuilt around
     * ego-anchored map-frame reference tracking.
     *
     * @param scene The BEV / LocalScene input in map frame
     * @param ego The current ego state in map frame
     * @param config Planner parameters
     * @param now Current planner time for freshness checks
     * @return PlanningResult
     */
    PlanningResult plan(const LocalScene& scene,
                        const EgoState& ego,
                        const PlannerConfig& config,
                        const Time& now);

private:
    enum class InternalState {
        FOLLOW_LANE,
        LANE_CHANGE_LEFT,
        FOLLOW_LEFT_PASSING,
        LANE_CHANGE_RIGHT,
        ENTER_CONE_CORRIDOR,
        STOPPED_IN_CONE_CORRIDOR
    };

    struct LaneChangeManeuver {
        bool change_to_left = true;
        double start_s = 0.0;
        double end_s = 0.0;
        double start_d = 0.0;
        double end_d = 0.0;
        double transition_length = 0.0;
    };

    void updateFSM(const LocalScene& scene,
                  const Pose& egoPose,
                  const PlannerConfig& config,
                  const Path& referencePath,
                  const Path& leftReferencePath);

    std::optional<double> obstacleForwardDistance(const LocalScene& scene,
                                                  const Pose& egoPose,
                                                  const double maxAheadDistance,
                                                  const double halfWidth,
                                                  const Path& referencePath) const;

    std::optional<SceneObject> nearestObstacleAhead(const LocalScene& scene,
                                                    const Pose& egoPose,
                                                    double maxAheadDistance,
                                                    double halfWidth,
                                                    const Path& referencePath) const;

    bool hasPassedLatchedObstacle(const Pose& egoPose,
                                  const PlannerConfig& config,
                                  const Path& referencePath) const;

    bool hasCrossedRightLaneDivider(const Pose& egoPose,
                                    const PlannerConfig& config,
                                    const Path& rightReferencePath,
                                    const Path& leftReferencePath) const;

    bool hasCrossedLeftLaneDivider(const Pose& egoPose,
                                   const PlannerConfig& config,
                                   const Path& rightReferencePath,
                                   const Path& leftReferencePath) const;

    // Lane-change completion criterion: the ego has converged onto the target lane
    // centre (|lateral offset| <= lane_reached_tolerance_m) or has fully traversed the
    // latched transition manoeuvre. This keeps the shaped transition curve active until
    // the lateral motion has settled, avoiding overshoot past the target centre line.
    bool hasReachedTargetLaneCenter(const Pose& egoPose,
                                    const PlannerConfig& config,
                                    const Path& targetReferencePath) const;

    bool initializeLaneChangeManeuver(const Pose& egoPose,
                                      const PlannerConfig& config,
                                      const Path& targetReferencePath,
                                      bool changeToLeft);

    Path sampleLatchedLaneChange(const Pose& egoPose,
                                 const PlannerConfig& config,
                                 const Path& targetReferencePath) const;

    static const Path& laneReference(const LocalScene& scene, const bool chooseLeft);

    InternalState fsm_state_ = InternalState::FOLLOW_LANE;
    uint16_t obstacle_clear_count_ = 0;
    uint16_t return_lane_count_ = 0;
    std::optional<Position> last_ego_position_;
    double pass_distance_traveled_ = 0.0;
    double pass_required_distance_ = 0.0;
    double lane_change_distance_traveled_ = 0.0;
    Path latched_cone_corridor_;
    std::optional<Position> latched_obstacle_position_;
    std::optional<double> last_obstacle_forward_distance_;
    std::optional<LaneChangeManeuver> lane_change_maneuver_;

    std::string debugInfo() const;

};

} // namespace kal_trajectory_planner
