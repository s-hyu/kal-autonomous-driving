import csv
import os
from pathlib import Path
from typing import Iterable, Optional

import rclpy
from perception_msgs.msg import CubicModel, PerceptionResult
from rclpy.node import Node


CURVE_FIELDS = (
    "left_boundary",
    "right_boundary",
    "divider",
    "left_lane_center",
    "right_lane_center",
)


def _expand_user(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _eval_cubic(model: CubicModel, x: float) -> Optional[float]:
    knots = list(model.knots)
    coeffs = list(model.coeffs)
    if not model.valid or len(knots) < 2 or len(coeffs) < 4 * (len(knots) - 1):
        return None

    if x <= knots[0]:
        seg = 0
    elif x >= knots[-1]:
        seg = len(knots) - 2
    else:
        seg = 0
        for i in range(len(knots) - 1):
            if knots[i] <= x < knots[i + 1]:
                seg = i
                break

    a, b, c, d = coeffs[4 * seg : 4 * seg + 4]
    t = x - knots[seg]
    return ((a * t + b) * t + c) * t + d


def _sample_x_values(x_min: float, x_max: float, step: float, max_samples: int) -> Iterable[float]:
    if x_max < x_min:
        x_min, x_max = x_max, x_min
    if step <= 0.0:
        step = 0.05
    count = int((x_max - x_min) / step) + 1
    count = max(1, min(count, max_samples))
    if count == 1:
        yield x_min
        return
    dx = (x_max - x_min) / float(count - 1)
    for i in range(count):
        yield x_min + dx * i


class PerceptionCsvRecorder(Node):
    def __init__(self) -> None:
        super().__init__("perception_csv_recorder")

        self.declare_parameter("input_topic", "/perception/perception_msg")
        self.declare_parameter("output_csv", "~/lane_map_perception.csv")
        self.declare_parameter("frame_id", "vehicle_rear_axle")
        self.declare_parameter("sample_step_m", 0.05)
        self.declare_parameter("max_samples_per_curve", 200)

        self.input_topic = self.get_parameter("input_topic").value
        self.output_csv = _expand_user(self.get_parameter("output_csv").value)
        self.default_frame_id = self.get_parameter("frame_id").value
        self.sample_step_m = float(self.get_parameter("sample_step_m").value)
        self.max_samples_per_curve = int(self.get_parameter("max_samples_per_curve").value)

        Path(self.output_csv).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.output_csv, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if os.path.getsize(self.output_csv) == 0:
            self.writer.writerow(
                [
                    "stamp_sec",
                    "stamp_nanosec",
                    "source_topic",
                    "frame_id",
                    "curve",
                    "point_index",
                    "x",
                    "y",
                    "z",
                    "current_lane",
                    "lane_skipped",
                ]
            )
            self.file.flush()

        self.subscription = self.create_subscription(
            PerceptionResult, self.input_topic, self.perception_callback, 10
        )

        self.get_logger().info(
            f"recording PerceptionResult curves from {self.input_topic} to {self.output_csv} "
            f"(frame_id fallback: {self.default_frame_id})"
        )

    def perception_callback(self, msg: PerceptionResult) -> None:
        stamp = msg.header.stamp
        frame_id = msg.header.frame_id or self.default_frame_id

        for curve_name in CURVE_FIELDS:
            model = getattr(msg, curve_name)
            if not model.valid:
                continue
            index = 0
            for x in _sample_x_values(
                model.x_min,
                model.x_max,
                self.sample_step_m,
                self.max_samples_per_curve,
            ):
                y = _eval_cubic(model, x)
                if y is None:
                    continue
                self.writer.writerow(
                    [
                        stamp.sec,
                        stamp.nanosec,
                        self.input_topic,
                        frame_id,
                        curve_name,
                        index,
                        x,
                        y,
                        0.0,
                        msg.current_lane,
                        msg.lane_skipped,
                    ]
                )
                index += 1
        self.file.flush()

    def destroy_node(self) -> bool:
        self.file.flush()
        self.file.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionCsvRecorder()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
