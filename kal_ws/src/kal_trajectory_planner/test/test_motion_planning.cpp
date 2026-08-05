#include "kal_trajectory_planner/trajectory_planner.hpp"

#include <algorithm>

#include <glog/logging.h>
#include "gtest/gtest.h"

namespace kal_trajectory_planner {
namespace {

Path makeStraightLane(double y) {
    Path lane;
    for (int i = 0; i <= 20; ++i) {
        lane.emplace_back(static_cast<double>(i) * 0.25, y);
    }
    return lane;
}

Path makeClosedSquareLane(double offset = 0.0) {
    return {
        Position(0.0, offset),
        Position(1.0, offset),
        Position(1.0, 1.0 + offset),
        Position(0.0, 1.0 + offset),
        Position(0.0, offset)
    };
}

Corridor makeConeCorridor(double y) {
    Corridor corridor;
    corridor.valid = true;
    corridor.centerline = makeStraightLane(y);
    return corridor;
}

Corridor makeVerticalConeCorridor(bool reverse = false) {
    Corridor corridor;
    corridor.valid = true;
    corridor.centerline = {
        Position(1.0, 0.0),
        Position(1.0, 0.4),
        Position(0.8, 0.8),
        Position(0.5, 1.2)
    };
    if (reverse) {
        std::reverse(corridor.centerline.begin(), corridor.centerline.end());
    }
    return corridor;
}

EgoState makeEgo(const Time& stamp, double x = 0.0, double y = 0.0, double yaw = 0.0) {
    EgoState ego;
    ego.header.stamp = stamp;
    ego.header.frame_id = kMapFrame;
    ego.pose = Eigen::Translation2d(x, y) * Eigen::Rotation2Dd(yaw);
    ego.longitudinal_speed = 0.5;
    return ego;
}

LocalScene makeScene(const Time& stamp) {
    LocalScene scene;
    scene.header.stamp = stamp;
    scene.header.frame_id = kMapFrame;
    scene.scene_flags = LANE_VALID;
    scene.right_lane_centerline = makeStraightLane(0.0);
    scene.left_lane_centerline = makeStraightLane(0.4);
    scene.lane_centerline = scene.right_lane_centerline;
    return scene;
}

PlannerConfig makeConfig() {
    PlannerConfig config;
    config.desired_speed = 0.5;
    config.trajectory_length = 2.0;
    config.trajectory_num_of_points = 50;
    config.path_convergence_length_m = 0.5;
    config.max_reference_lateral_error_m = 0.8;
    return config;
}

} // namespace

class MotionPlanningTest : public testing::Test {
protected:
    Time now_{Duration(10.0)};
    PlannerConfig config_{makeConfig()};
};

TEST_F(MotionPlanningTest, followsRightLaneFromProjectedReference) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    EgoState ego = makeEgo(now_, 0.0, 0.3);

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::FOLLOW_LANE);
    EXPECT_EQ(result.reference_source, ReferenceSource::RIGHT_LANE);
    ASSERT_EQ(result.points.size(), config_.trajectory_num_of_points);
    EXPECT_NEAR(result.points.front().x, ego.pose.translation().x(), 1e-9);
    EXPECT_NEAR(result.points.front().y, 0.0, 1e-9);
    ASSERT_GE(result.points.size(), 2u);
    EXPECT_NEAR(result.points[1].y, 0.0, 1e-9);
    EXPECT_NEAR(result.points.back().y, 0.0, 1e-9);
}

TEST_F(MotionPlanningTest, rejectsReversedReferencePath) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    std::reverse(scene.right_lane_centerline.begin(), scene.right_lane_centerline.end());
    EgoState ego = makeEgo(now_);

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.state, PlanningState::STOP);
    EXPECT_EQ(result.reference_source, ReferenceSource::NONE);
    EXPECT_TRUE(result.points.empty());
}

TEST_F(MotionPlanningTest, rejectsReferencePathFarFromEgo) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    EgoState ego = makeEgo(now_, 0.0, 2.0);

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.state, PlanningState::STOP);
    EXPECT_EQ(result.reference_source, ReferenceSource::NONE);
    EXPECT_TRUE(result.points.empty());
}

TEST_F(MotionPlanningTest, closedMapReferenceWrapsAtLapEnd) {
    TrajectoryPlanner planner;
    LocalScene scene;
    scene.header.stamp = now_;
    scene.header.frame_id = kMapFrame;
    scene.scene_flags = LANE_VALID;
    scene.right_lane_centerline = makeClosedSquareLane(0.0);
    scene.left_lane_centerline = makeClosedSquareLane(0.4);
    scene.lane_centerline = scene.right_lane_centerline;

    PlannerConfig config = config_;
    config.trajectory_length = 1.2;
    config.max_reference_lateral_error_m = 0.5;
    const EgoState ego = makeEgo(now_, 0.0, 0.95, -1.57079632679);

    const PlanningResult result = planner.plan(scene, ego, config, now_);

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::FOLLOW_LANE);
    ASSERT_EQ(result.points.size(), config.trajectory_num_of_points);
    EXPECT_LT(result.points.front().y, 1.0);
    EXPECT_GT(result.points.back().x, 0.1);
}

TEST_F(MotionPlanningTest, stopRequiredProducesStoppingTrajectory) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= STOP_REQUIRED;
    EgoState ego = makeEgo(now_);

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::STOP);
    EXPECT_EQ(result.reference_source, ReferenceSource::RIGHT_LANE);
    ASSERT_EQ(result.points.size(), config_.trajectory_num_of_points);
    EXPECT_DOUBLE_EQ(result.points.front().velocity, ego.longitudinal_speed);
    EXPECT_DOUBLE_EQ(result.points.back().velocity, 0.0);
    for (std::size_t index = 1; index < result.points.size(); ++index) {
        EXPECT_LE(result.points[index].velocity, result.points[index - 1].velocity);
    }
}

TEST_F(MotionPlanningTest, obstaclePassUsesTriggerDistanceBeforeReturning) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    PlannerConfig config = config_;
    config.obstacle_lookahead_distance = 2.0;
    config.pass_clearance_distance = 0.4;
    config.return_lane_frames = 2;

    SceneObject obstacle;
    obstacle.class_id = ObjectClass::OBSTACLE;
    obstacle.position = Position(1.0, 0.0);
    obstacle.size = Position(0.27, 0.40);
    scene.objects.push_back(obstacle);

    PlanningResult result = planner.plan(scene, makeEgo(now_, 0.0, 0.0), config, now_);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::LEFT_BORROW);
    EXPECT_EQ(result.reference_source, ReferenceSource::BLEND_RIGHT_TO_LEFT);
    ASSERT_GE(result.points.size(), 2u);
    EXPECT_GT(result.points[1].y, result.points.front().y);

    scene.objects.clear();
    // The borrow only completes once the ego has converged onto the left lane centre
    // (|offset| <= lane_reached_tolerance_m, default 0.06 m). y = 0.38 is 0.02 m from
    // the 0.4 m left centre, so the FSM reports PASS_OBSTACLE.
    result = planner.plan(scene, makeEgo(now_, 0.2, 0.38), config, now_ + Duration(0.1));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::PASS_OBSTACLE);
    EXPECT_EQ(result.reference_source, ReferenceSource::LEFT_LANE);

    result = planner.plan(scene, makeEgo(now_, 1.0, 0.4), config, now_ + Duration(0.2));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::PASS_OBSTACLE);
    EXPECT_EQ(result.reference_source, ReferenceSource::LEFT_LANE);

    result = planner.plan(scene, makeEgo(now_, 1.5, 0.4), config, now_ + Duration(0.25));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::RETURN_TO_LANE);
    EXPECT_EQ(result.reference_source, ReferenceSource::BLEND_LEFT_TO_RIGHT);
    EXPECT_NEAR(result.points.front().y, 0.4, 1e-9);
    EXPECT_NEAR(result.points.back().y, 0.0, 1e-9);

    // The return only completes once the ego has converged onto the right lane centre
    // (|offset| <= lane_reached_tolerance_m, default 0.06 m). y = 0.04 is within
    // tolerance of the 0.0 m right centre, so the FSM reports FOLLOW_LANE.
    result = planner.plan(
        scene,
        makeEgo(now_ + Duration(0.3), 1.6, 0.04),
        config,
        now_ + Duration(0.3));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::FOLLOW_LANE);
    EXPECT_EQ(result.reference_source, ReferenceSource::RIGHT_LANE);
    EXPECT_NEAR(result.points.front().y, 0.0, 1e-9);
}

TEST_F(MotionPlanningTest, laneChangeStartsFromCurrentEgoLateralOffset) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    PlannerConfig config = config_;
    config.obstacle_lookahead_distance = 2.0;
    config.lane_change_length_m = 0.9;

    SceneObject obstacle;
    obstacle.class_id = ObjectClass::OBSTACLE;
    obstacle.position = Position(1.0, 0.0);
    obstacle.size = Position(0.27, 0.40);
    scene.objects.push_back(obstacle);

    PlanningResult result = planner.plan(scene, makeEgo(now_, 0.0, 0.0), config, now_);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::LEFT_BORROW);

    scene.objects.clear();
    // y = 0.38 is within lane_reached_tolerance_m (0.06 m) of the 0.4 m left centre,
    // so the borrow completes and the trajectory follows the left lane.
    const EgoState partiallyShiftedEgo = makeEgo(now_ + Duration(0.1), 0.2, 0.38);
    result = planner.plan(scene, partiallyShiftedEgo, config, now_ + Duration(0.1));

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::PASS_OBSTACLE);
    ASSERT_GE(result.points.size(), 2u);
    EXPECT_NEAR(result.points.front().y, 0.4, 1e-9);
}

TEST_F(MotionPlanningTest, borrowStaysActiveUntilReachingLeftLaneCenter) {
    // Regression guard for lane-change overshoot: while the ego is past the mid-divider
    // but not yet within lane_reached_tolerance_m of the left lane centre, the FSM must
    // stay in LEFT_BORROW (shaped transition curve active) instead of prematurely
    // handing off to a plain left-lane follow.
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    PlannerConfig config = config_;
    config.obstacle_lookahead_distance = 2.0;
    config.lane_reached_tolerance_m = 0.06;

    SceneObject obstacle;
    obstacle.class_id = ObjectClass::OBSTACLE;
    obstacle.position = Position(1.0, 0.0);
    obstacle.size = Position(0.27, 0.40);
    scene.objects.push_back(obstacle);

    PlanningResult result = planner.plan(scene, makeEgo(now_, 0.0, 0.0), config, now_);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::LEFT_BORROW);

    scene.objects.clear();
    // y = 0.3 is 0.1 m past the 0.2 m divider but still 0.1 m short of the 0.4 m left
    // centre (> 0.06 m tolerance), so the borrow must not be reported complete yet.
    result = planner.plan(scene, makeEgo(now_, 0.2, 0.3), config, now_ + Duration(0.1));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::LEFT_BORROW);

    // Once the ego reaches the left centre it completes.
    result = planner.plan(scene, makeEgo(now_, 0.4, 0.4), config, now_ + Duration(0.2));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::PASS_OBSTACLE);
}

TEST_F(MotionPlanningTest, returnStaysActiveUntilReachingRightLaneCenter) {
    // Regression guard for the return maneuver: while the ego is back past the divider
    // but not yet within tolerance of the right lane centre, the FSM must stay in
    // RETURN_TO_LANE instead of prematurely reporting FOLLOW_LANE.
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    PlannerConfig config = config_;
    config.obstacle_lookahead_distance = 2.0;
    config.pass_clearance_distance = 0.4;
    config.lane_reached_tolerance_m = 0.06;

    SceneObject obstacle;
    obstacle.class_id = ObjectClass::OBSTACLE;
    obstacle.position = Position(1.0, 0.0);
    obstacle.size = Position(0.27, 0.40);
    scene.objects.push_back(obstacle);

    ASSERT_EQ(planner.plan(scene, makeEgo(now_, 0.0, 0.0), config, now_).state,
              PlanningState::LEFT_BORROW);
    scene.objects.clear();
    ASSERT_EQ(planner.plan(scene, makeEgo(now_ + Duration(0.1), 0.2, 0.38), config,
                           now_ + Duration(0.1)).state,
              PlanningState::PASS_OBSTACLE);
    ASSERT_EQ(planner.plan(scene, makeEgo(now_ + Duration(0.2), 1.5, 0.4), config,
                           now_ + Duration(0.2)).state,
              PlanningState::RETURN_TO_LANE);

    // Past the divider (y = 0.15 < 0.2) but still 0.15 m from the right centre: keep returning.
    PlanningResult result = planner.plan(
        scene, makeEgo(now_ + Duration(0.3), 1.7, 0.15), config, now_ + Duration(0.3));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::RETURN_TO_LANE);

    // Within tolerance of the right centre: complete.
    result = planner.plan(
        scene, makeEgo(now_ + Duration(0.4), 1.9, 0.04), config, now_ + Duration(0.4));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::FOLLOW_LANE);
}

TEST_F(MotionPlanningTest, entersValidConeCorridorWithoutLaneEntranceGate) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    scene.cone_corridor = makeConeCorridor(1.2);
    EgoState ego = makeEgo(now_, 0.0, 0.0);

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);
    EXPECT_EQ(result.reference_source, ReferenceSource::CONE_CORRIDOR);
}

TEST_F(MotionPlanningTest, entersConeCorridorWhenCorridorReachesLane) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    scene.cone_corridor = makeVerticalConeCorridor();
    EgoState ego = makeEgo(now_, 0.0, 0.0);

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);
    EXPECT_EQ(result.reference_source, ReferenceSource::CONE_CORRIDOR);
}

TEST_F(MotionPlanningTest, coneCorridorStartsFromEntranceInsteadOfNearestMiddlePoint) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    scene.cone_corridor = makeVerticalConeCorridor();
    EgoState ego = makeEgo(now_, 0.6, 0.0);

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);
    ASSERT_GE(result.points.size(), 3u);
    EXPECT_NEAR(result.points.front().x, 1.0, 1e-9);
    EXPECT_NEAR(result.points.front().y, 0.0, 1e-9);
    EXPECT_GT(result.points[1].y, 0.0);
    EXPECT_GT(result.points.back().y, 0.9);
}

TEST_F(MotionPlanningTest, coneCorridorTrajectoryDoesNotReconnectFromMovingEgo) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    scene.cone_corridor = makeVerticalConeCorridor();

    PlanningResult result = planner.plan(scene, makeEgo(now_, 0.6, 0.0), config_, now_);
    ASSERT_TRUE(result.valid);
    ASSERT_FALSE(result.points.empty());
    const double first_entry_x = result.points.front().x;
    const double first_entry_y = result.points.front().y;

    scene.scene_flags &= ~CONE_CORRIDOR_VALID;
    scene.cone_corridor.reset();
    result = planner.plan(scene, makeEgo(now_, 0.2, -0.2), config_, now_ + Duration(0.1));

    ASSERT_TRUE(result.valid);
    ASSERT_FALSE(result.points.empty());
    EXPECT_NEAR(result.points.front().x, first_entry_x, 1e-9);
    EXPECT_NEAR(result.points.front().y, first_entry_y, 1e-9);

    result = planner.plan(scene, makeEgo(now_, 0.9, 0.7), config_, now_ + Duration(0.2));

    ASSERT_TRUE(result.valid);
    ASSERT_FALSE(result.points.empty());
    EXPECT_LT(result.points.front().x, first_entry_x);
    EXPECT_GT(result.points.front().y, first_entry_y + 0.5);
}

TEST_F(MotionPlanningTest, coneCorridorIsReversedToStartAtLaneEntrance) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    scene.cone_corridor = makeVerticalConeCorridor(true);
    EgoState ego = makeEgo(now_, 0.6, 0.0);

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);
    ASSERT_FALSE(result.points.empty());
    EXPECT_GT(result.points.back().y, 0.9);
}

TEST_F(MotionPlanningTest, coneCorridorLatchesAfterActivation) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    scene.cone_corridor = makeVerticalConeCorridor();

    PlanningResult result = planner.plan(scene, makeEgo(now_, 0.6, 0.0), config_, now_);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);

    scene.scene_flags &= ~CONE_CORRIDOR_VALID;
    scene.cone_corridor.reset();
    result = planner.plan(scene, makeEgo(now_, 1.0, 0.5), config_, now_ + Duration(0.1));

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);
    EXPECT_EQ(result.reference_source, ReferenceSource::CONE_CORRIDOR);
}

TEST_F(MotionPlanningTest, coneCorridorSmoothlyExtendsWhileKeepingNearPrefixStable) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    Corridor initial;
    initial.valid = true;
    initial.centerline = {
        Position(1.0, 0.0),
        Position(1.0, 0.4),
        Position(1.0, 0.8)
    };
    scene.cone_corridor = initial;

    PlanningResult result = planner.plan(scene, makeEgo(now_, 1.0, 0.0), config_, now_);
    ASSERT_TRUE(result.valid);

    Corridor extended;
    extended.valid = true;
    extended.centerline = {
        Position(1.0, 0.0),
        Position(1.0, 0.4),
        Position(1.0, 0.8),
        Position(1.2, 1.2),
        Position(1.6, 1.6),
        Position(2.0, 2.0)
    };
    scene.cone_corridor = extended;
    result = planner.plan(scene, makeEgo(now_ + Duration(0.1), 1.0, 0.0),
                          config_, now_ + Duration(0.1));

    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.points.size(), config_.trajectory_num_of_points);
    EXPECT_NEAR(result.points.front().x, 1.0, 1e-9);
    EXPECT_NEAR(result.points[5].x, 1.0, 1e-3);
    EXPECT_GT(result.points.back().x, 1.5);
}

TEST_F(MotionPlanningTest, coneCorridorIgnoresShorterRefit) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    Corridor initial;
    initial.valid = true;
    initial.centerline = {
        Position(1.0, 0.0),
        Position(1.0, 0.5),
        Position(1.0, 1.0),
        Position(1.0, 1.5)
    };
    scene.cone_corridor = initial;

    PlanningResult result = planner.plan(scene, makeEgo(now_, 1.0, 0.0), config_, now_);
    ASSERT_TRUE(result.valid);

    Corridor shorter;
    shorter.valid = true;
    shorter.centerline = {
        Position(1.0, 0.0),
        Position(1.0, 0.4),
        Position(1.3, 0.8)
    };
    scene.cone_corridor = shorter;
    result = planner.plan(scene, makeEgo(now_ + Duration(0.1), 1.0, 0.0),
                          config_, now_ + Duration(0.1));

    ASSERT_TRUE(result.valid);
    ASSERT_FALSE(result.points.empty());
    EXPECT_NEAR(result.points.back().x, 1.0, 1e-9);
}

TEST_F(MotionPlanningTest, coneCorridorDoesNotStopAtEnd) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(now_);
    scene.scene_flags |= CONE_CORRIDOR_VALID;
    scene.cone_corridor = makeVerticalConeCorridor();

    PlanningResult result = planner.plan(scene, makeEgo(now_, 0.6, 0.0), config_, now_);
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);

    scene.scene_flags &= ~CONE_CORRIDOR_VALID;
    scene.cone_corridor.reset();
    result = planner.plan(scene, makeEgo(now_, 0.5, 1.15), config_, now_ + Duration(0.1));

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);
    EXPECT_EQ(result.reference_source, ReferenceSource::CONE_CORRIDOR);

    result = planner.plan(scene, makeEgo(now_, 0.5, 1.15), config_, now_ + Duration(0.2));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.state, PlanningState::ENTER_CONE_CORRIDOR);
    EXPECT_EQ(result.reference_source, ReferenceSource::CONE_CORRIDOR);
}

TEST_F(MotionPlanningTest, staleInputsAreInvalid) {
    TrajectoryPlanner planner;
    LocalScene scene = makeScene(Time(Duration(9.0)));
    EgoState ego = makeEgo(Time(Duration(9.0)));

    const PlanningResult result = planner.plan(scene, ego, config_, now_);

    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.state, PlanningState::STOP);
    EXPECT_EQ(result.reference_source, ReferenceSource::NONE);
    EXPECT_TRUE(result.points.empty());
}

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_stderrthreshold = google::INFO;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

} // namespace kal_trajectory_planner
