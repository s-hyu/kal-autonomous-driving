import csv
import os
from pathlib import Path
from typing import Iterable, List

import rclpy
from nav_msgs.msg import Path as RosPath
from rclpy.node import Node


def _expand_user(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _string_list_param(value: Iterable[str]) -> List[str]:
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item) for item in value if str(item)]


class PathCsvRecorder(Node):
    def __init__(self) -> None:
        super().__init__("path_csv_recorder")

        self.declare_parameter("output_csv", "~/lane_map_path.csv")
        self.declare_parameter(
            "topics",
            "/scene/left_boundary,/scene/right_boundary",
        )

        self.output_csv = _expand_user(
            self.get_parameter("output_csv").get_parameter_value().string_value
        )
        topic_param = self.get_parameter("topics").value
        self.topics = _string_list_param(topic_param)

        Path(self.output_csv).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.output_csv, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if os.path.getsize(self.output_csv) == 0:
            self.writer.writerow(
                [
                    "stamp_sec",
                    "stamp_nanosec",
                    "topic",
                    "frame_id",
                    "point_index",
                    "x",
                    "y",
                    "z",
                    "qx",
                    "qy",
                    "qz",
                    "qw",
                ]
            )
            self.file.flush()

        self.subscriptions_ = [
            self.create_subscription(
                RosPath,
                topic,
                lambda msg, topic_name=topic: self.path_callback(msg, topic_name),
                10,
            )
            for topic in self.topics
        ]

        self.get_logger().info(
            f"recording {len(self.topics)} Path topic(s) to {self.output_csv}: "
            + ", ".join(self.topics)
        )

    def path_callback(self, msg: RosPath, topic: str) -> None:
        stamp = msg.header.stamp
        frame_id = msg.header.frame_id
        for index, pose_stamped in enumerate(msg.poses):
            pose = pose_stamped.pose
            self.writer.writerow(
                [
                    stamp.sec,
                    stamp.nanosec,
                    topic,
                    frame_id,
                    index,
                    pose.position.x,
                    pose.position.y,
                    pose.position.z,
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,
                ]
            )
        self.file.flush()

    def destroy_node(self) -> bool:
        self.file.flush()
        self.file.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PathCsvRecorder()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
