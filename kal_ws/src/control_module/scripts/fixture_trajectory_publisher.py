#!/usr/bin/env python3
"""Publish the root JSON control fixture as live ROS2 topics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import rclpy
from geometry_msgs.msg import Quaternion
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.duration import Duration
from rclpy.node import Node


def quaternion_from_yaw(yaw: float) -> Quaternion:
    quaternion = Quaternion()
    quaternion.z = math.sin(yaw * 0.5)
    quaternion.w = math.cos(yaw * 0.5)
    return quaternion


class FixtureTrajectoryPublisher(Node):
    def __init__(self) -> None:
        super().__init__("fixture_trajectory_publisher")

        self.declare_parameter("fixture_file", "control_map_localization_test_input.json")
        self.declare_parameter("trajectory_topic", "/planning/trajectory")
        self.declare_parameter("ego_state_topic", "/state/ego")
        self.declare_parameter("publish_rate", 10.0)
        self.declare_parameter("case_duration", 3.0)
        self.declare_parameter("loop", True)

        self.fixture_file = Path(self.get_parameter("fixture_file").value)
        self.trajectory_topic = str(self.get_parameter("trajectory_topic").value)
        self.ego_state_topic = str(self.get_parameter("ego_state_topic").value)
        self.publish_rate = float(self.get_parameter("publish_rate").value)
        self.case_duration = float(self.get_parameter("case_duration").value)
        self.loop = bool(self.get_parameter("loop").value)

        self.cases = self._load_cases(self.fixture_file)
        self.case_index = 0
        self.case_started_at = self.get_clock().now()

        self.trajectory_pub = self.create_publisher(PathMsg, self.trajectory_topic, 10)
        self.ego_state_pub = self.create_publisher(Odometry, self.ego_state_topic, 10)

        period = 1.0 / max(self.publish_rate, 1.0)
        self.timer = self.create_timer(period, self._timer_callback)

        self.get_logger().info(
            f"Publishing {len(self.cases)} fixture cases from {self.fixture_file} "
            f"to {self.trajectory_topic} and {self.ego_state_topic}"
        )

    def _load_cases(self, fixture_file: Path) -> list[dict]:
        if not fixture_file.exists():
            raise FileNotFoundError(f"Fixture file does not exist: {fixture_file}")
        fixture = json.loads(fixture_file.read_text(encoding="utf-8"))
        return list(fixture["cases"])

    def _timer_callback(self) -> None:
        now = self.get_clock().now()
        elapsed = (now - self.case_started_at).nanoseconds * 1e-9
        if elapsed >= self.case_duration:
            self._advance_case(now)

        case = self.cases[self.case_index]
        self.trajectory_pub.publish(self._trajectory_msg(case))
        self.ego_state_pub.publish(self._ego_state_msg(case))

    def _advance_case(self, now) -> None:
        next_index = self.case_index + 1
        if next_index >= len(self.cases):
            if not self.loop:
                self.get_logger().info("Finished fixture cases; keeping last case active.")
                next_index = len(self.cases) - 1
            else:
                next_index = 0

        if next_index != self.case_index:
            self.case_index = next_index
            self.get_logger().info(f"Publishing case: {self.cases[self.case_index]['name']}")
        self.case_started_at = now

    def _trajectory_msg(self, case: dict) -> PathMsg:
        msg = PathMsg()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = case["trajectory"]["header"].get("frame_id", "map")

        start_time = self.get_clock().now()
        for point in case["trajectory"]["points"]:
            pose_stamped = PoseStamped()
            point_time = start_time + Duration(seconds=float(point["time_from_start"]))
            pose_stamped.header.stamp = point_time.to_msg()
            pose_stamped.header.frame_id = msg.header.frame_id
            pose_stamped.pose.position.x = float(point["x"])
            pose_stamped.pose.position.y = float(point["y"])
            pose_stamped.pose.position.z = 0.0
            pose_stamped.pose.orientation = quaternion_from_yaw(float(point["yaw"]))
            msg.poses.append(pose_stamped)

        return msg

    def _ego_state_msg(self, case: dict) -> Odometry:
        ego_state = case["ego_state"]
        pose = ego_state["pose"]
        twist = ego_state["twist"]

        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = ego_state["header"].get("frame_id", "map")
        msg.child_frame_id = "rig"
        msg.pose.pose.position.x = float(pose["x"])
        msg.pose.pose.position.y = float(pose["y"])
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation = quaternion_from_yaw(float(pose["yaw"]))
        msg.twist.twist.linear.x = float(twist["vx"])
        msg.twist.twist.angular.z = float(twist["yaw_rate"])
        return msg


def main() -> None:
    rclpy.init()
    node = FixtureTrajectoryPublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
