import csv
import os
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


def _expand_user(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


class OdomCsvRecorder(Node):
    def __init__(self) -> None:
        super().__init__("odom_csv_recorder")

        self.declare_parameter("input_topic", "/anicar/odom")
        self.declare_parameter("output_csv", "~/vehicle_trajectory.csv")

        self.input_topic = self.get_parameter("input_topic").value
        self.output_csv = _expand_user(self.get_parameter("output_csv").value)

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
                    "child_frame_id",
                    "x",
                    "y",
                    "z",
                    "qx",
                    "qy",
                    "qz",
                    "qw",
                    "linear_x",
                    "linear_y",
                    "linear_z",
                    "angular_x",
                    "angular_y",
                    "angular_z",
                ]
            )
            self.file.flush()

        self.subscription = self.create_subscription(
            Odometry, self.input_topic, self.odom_callback, 20
        )
        self.get_logger().info(f"recording odometry from {self.input_topic} to {self.output_csv}")

    def odom_callback(self, msg: Odometry) -> None:
        stamp = msg.header.stamp
        pose = msg.pose.pose
        twist = msg.twist.twist
        self.writer.writerow(
            [
                stamp.sec,
                stamp.nanosec,
                self.input_topic,
                msg.header.frame_id,
                msg.child_frame_id,
                pose.position.x,
                pose.position.y,
                pose.position.z,
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
                twist.linear.x,
                twist.linear.y,
                twist.linear.z,
                twist.angular.x,
                twist.angular.y,
                twist.angular.z,
            ]
        )
        self.file.flush()

    def destroy_node(self) -> bool:
        self.file.flush()
        self.file.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OdomCsvRecorder()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
