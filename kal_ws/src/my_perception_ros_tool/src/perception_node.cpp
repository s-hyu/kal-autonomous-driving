#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <string>

#include <ament_index_cpp/get_package_share_directory.hpp>

#include <rmw/qos_profiles.h>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <perception_msgs/msg/cubic_model.hpp>
#include <perception_msgs/msg/detection.hpp>
#include <perception_msgs/msg/perception_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "kal_perception/lane_detector.hpp"
#include "kal_perception/obj_detector.hpp"

namespace {

// ── msg helpers ───────────────────────────────────────────────────────────────

perception_msgs::msg::CubicModel cubicModelToMsg(const kal_perception::CubicModel & m)
{
  perception_msgs::msg::CubicModel msg;
  msg.valid = m.valid;
  msg.x_min = m.x_min;
  msg.x_max = m.x_max;
  msg.knots = m.knots;
  msg.coeffs.reserve(m.coeffs.size() * 4);
  for (const auto & c : m.coeffs) {
    msg.coeffs.push_back(c[0]);
    msg.coeffs.push_back(c[1]);
    msg.coeffs.push_back(c[2]);
    msg.coeffs.push_back(c[3]);
  }
  return msg;
}

cv::Matx33d quaternionToRotMat(double x, double y, double z, double w)
{
  const double n = std::sqrt(x*x + y*y + z*z + w*w);
  if (n < 1e-12) return cv::Matx33d::eye();
  const double qx=x/n, qy=y/n, qz=z/n, qw=w/n;
  return cv::Matx33d(
    1.0-2.0*(qy*qy+qz*qz), 2.0*(qx*qy-qz*qw),     2.0*(qx*qz+qy*qw),
    2.0*(qx*qy+qz*qw),     1.0-2.0*(qx*qx+qz*qz), 2.0*(qy*qz-qx*qw),
    2.0*(qx*qz-qy*qw),     2.0*(qy*qz+qx*qw),     1.0-2.0*(qx*qx+qy*qy));
}

// ── viz draw helpers ──────────────────────────────────────────────────────────

// Mode "img": sample CubicModel in vehicle ground coords, project to image via H_GROUND_TO_IMG
// H_GROUND_TO_IMG maps (x_ground, y_ground) → (col, row) in homogeneous form
void drawCubicOnImage(cv::Mat & img, const kal_perception::CubicModel & model,
                      cv::Scalar color, int n = 200)
{
  if (!model.valid) return;
  std::optional<cv::Point> prev;
  for (int i = 0; i < n; ++i) {
    const double x = model.x_min + (model.x_max - model.x_min) * i / (n - 1.0);
    const double y = model(x);
    cv::Vec3d q = kal_perception::H_GROUND_TO_IMG * cv::Vec3d(x, y, 1.0);
    if (std::abs(q[2]) < 1e-9) { prev.reset(); continue; }
    const cv::Point pt(int(std::round(q[0] / q[2])), int(std::round(q[1] / q[2])));
    if (pt.x >= 0 && pt.x < img.cols && pt.y >= 0 && pt.y < img.rows) {
      if (prev) cv::line(img, *prev, pt, color, 2);
      prev = pt;
    } else {
      prev.reset();
    }
  }
}

// Mode "rear": sample CubicModel, convert to BEV canvas pixel coords
// Canvas: col = (y_max - y) / mpp,  row = (x_max - x) / mpp
void drawCubicOnCanvas(cv::Mat & canvas, const kal_perception::CubicModel & model,
                       cv::Scalar color, const kal_perception::LaneCanvasParams & p,
                       int n = 200)
{
  if (!model.valid) return;
  const double scale = 1.0 / p.meters_per_pixel;
  std::optional<cv::Point> prev;
  for (int i = 0; i < n; ++i) {
    const double x = model.x_min + (model.x_max - model.x_min) * i / (n - 1.0);
    const double y = model(x);
    const cv::Point pt(int(std::round((p.y_max_m - y) * scale)),
                       int(std::round((p.x_max_m - x) * scale)));
    if (pt.x >= 0 && pt.x < canvas.cols && pt.y >= 0 && pt.y < canvas.rows) {
      if (prev) cv::line(canvas, *prev, pt, color, 2);
      prev = pt;
    } else {
      prev.reset();
    }
  }
}

// Mode "map": sample CubicModel in rear coords, transform to map, draw on map canvas
void drawCubicOnMapCanvas(cv::Mat & canvas, const kal_perception::CubicModel & model,
                          cv::Scalar color, const kal_perception::LaneCanvasParams & map_p,
                          const cv::Matx33d & R, const cv::Vec3d & t, double z_rear,
                          int n = 200)
{
  if (!model.valid) return;
  const double scale = 1.0 / map_p.meters_per_pixel;
  std::optional<cv::Point> prev;
  for (int i = 0; i < n; ++i) {
    const double xr = model.x_min + (model.x_max - model.x_min) * i / (n - 1.0);
    const double yr = model(xr);
    const double xm = R(0,0)*xr + R(0,1)*yr + R(0,2)*z_rear + t[0];
    const double ym = R(1,0)*xr + R(1,1)*yr + R(1,2)*z_rear + t[1];
    const cv::Point pt(int(std::round((map_p.y_max_m - ym) * scale)),
                       int(std::round((map_p.x_max_m - xm) * scale)));
    if (pt.x >= 0 && pt.x < canvas.cols && pt.y >= 0 && pt.y < canvas.rows) {
      if (prev) cv::line(canvas, *prev, pt, color, 2);
      prev = pt;
    } else {
      prev.reset();
    }
  }
}

// Draw obstacle dots + depth text on BEV canvas (rear or map coords)
// color_img_col, color_img_row come from (y_max-y)/mpp, (x_max-x)/mpp
void drawObstaclesOnCanvas(cv::Mat & canvas, const cv::Mat & boxes,
                           const kal_perception::LaneCanvasParams & p)
{
  const double scale = 1.0 / p.meters_per_pixel;
  for (int i = 0; i < boxes.rows; ++i) {
    const float xf = boxes.at<float>(i, 0);
    const float yf = boxes.at<float>(i, 1);
    const float z  = boxes.at<float>(i, 9);
    const cv::Scalar color = (boxes.at<float>(i, 8) == 0.f)
                             ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
    const cv::Point pt(int(std::round((p.y_max_m - yf) * scale)),
                       int(std::round((p.x_max_m - xf) * scale)));
    if (pt.x < 0 || pt.x >= canvas.cols || pt.y < 0 || pt.y >= canvas.rows) continue;
    cv::circle(canvas, pt, 5, color, -1);
    char buf[32];
    if (std::isnan(z)) std::snprintf(buf, sizeof(buf), "N/A");
    else                std::snprintf(buf, sizeof(buf), "z=%.2fm", z);
    cv::putText(canvas, buf, cv::Point(pt.x + 7, pt.y + 4),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
  }
}

// Draw obstacle dots + depth text on map canvas (rear coords → map coords via TF)
void drawObstaclesOnMapCanvas(cv::Mat & canvas, const cv::Mat & boxes,
                              const kal_perception::LaneCanvasParams & map_p,
                              const cv::Matx33d & R, const cv::Vec3d & t, double z_rear)
{
  const double scale = 1.0 / map_p.meters_per_pixel;
  for (int i = 0; i < boxes.rows; ++i) {
    const double xr = boxes.at<float>(i, 0);
    const double yr = boxes.at<float>(i, 1);
    const float  z  = boxes.at<float>(i, 9);
    const cv::Scalar color = (boxes.at<float>(i, 8) == 0.f)
                             ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
    const double xm = R(0,0)*xr + R(0,1)*yr + R(0,2)*z_rear + t[0];
    const double ym = R(1,0)*xr + R(1,1)*yr + R(1,2)*z_rear + t[1];
    const cv::Point pt(int(std::round((map_p.y_max_m - ym) * scale)),
                       int(std::round((map_p.x_max_m - xm) * scale)));
    if (pt.x < 0 || pt.x >= canvas.cols || pt.y < 0 || pt.y >= canvas.rows) continue;
    cv::circle(canvas, pt, 5, color, -1);
    char buf[32];
    if (std::isnan(z)) std::snprintf(buf, sizeof(buf), "N/A");
    else                std::snprintf(buf, sizeof(buf), "z=%.2fm", z);
    cv::putText(canvas, buf, cv::Point(pt.x + 7, pt.y + 4),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
  }
}

}  // namespace

// ── PerceptionNode ────────────────────────────────────────────────────────────

class PerceptionNode : public rclcpp::Node
{
public:
  PerceptionNode()
  : Node("perception_node"),
    obj_detector_(
      this->declare_parameter<std::string>(
        "obj_model_path",
        ament_index_cpp::get_package_share_directory("kal_perception") +
          "/kal_cones_yolov8n.onnx"))
  {
    color_topic_  = this->declare_parameter<std::string>(
      "color_topic", "/camera_front/color/image_raw/compressed");
    depth_topic_  = this->declare_parameter<std::string>(
      "depth_topic", "/camera_front/depth/image_rect_raw");
    output_topic_ = this->declare_parameter<std::string>(
      "output_topic", "/perception/perception_msg");
    viz_topic_    = this->declare_parameter<std::string>(
      "viz_topic", "/perception/perception_img");
    viz_mode_          = this->declare_parameter<std::string>("viz_mode", "img");
    enable_obj_detect_ = this->declare_parameter<bool>("enable_obj_detection", true);
    lane_algo_.enable_yolop_seed =
      this->declare_parameter<bool>("enable_lane_yolop_seed", false);
    lane_algo_.force_yolop_seed =
      this->declare_parameter<bool>("force_lane_yolop_seed", false);
    detect_interval_ = std::max(
      1, static_cast<int>(this->declare_parameter<int>(
        "obj_detect_interval", kal_perception::kObjDetectInterval)));

    // TF params (needed for viz_mode == "map")
    map_frame_  = this->declare_parameter<std::string>("map_frame",  "map");
    rear_frame_ = this->declare_parameter<std::string>("rear_frame", "vehicle_rear_axle");
    tf_timeout_ = this->declare_parameter<double>("tf_timeout_s", 0.05);

    // Map canvas params (used in viz_mode == "map")
    map_canvas_.x_min_m = this->declare_parameter<double>("map_canvas_x_min_m", -5.0);
    map_canvas_.x_max_m = this->declare_parameter<double>("map_canvas_x_max_m",  5.0);
    map_canvas_.y_min_m = this->declare_parameter<double>("map_canvas_y_min_m", -5.0);
    map_canvas_.y_max_m = this->declare_parameter<double>("map_canvas_y_max_m",  5.0);
    map_canvas_.meters_per_pixel =
      this->declare_parameter<double>("map_canvas_resolution_m", 0.05);

    pub_ = this->create_publisher<perception_msgs::msg::PerceptionResult>(
      output_topic_, 10);
    viz_pub_ = this->create_publisher<sensor_msgs::msg::CompressedImage>(
      viz_topic_ + "/compressed", rclcpp::SensorDataQoS());

    tf_buffer_   = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    color_sub_.subscribe(this, color_topic_, rmw_qos_profile_sensor_data);
    depth_sub_.subscribe(this, depth_topic_, rmw_qos_profile_sensor_data);
    sync_ = std::make_shared<Sync>(SyncPolicy(10), color_sub_, depth_sub_);
    sync_->registerCallback(
      std::bind(&PerceptionNode::callback, this,
                std::placeholders::_1, std::placeholders::_2));

    RCLCPP_INFO(this->get_logger(),
      "perception_node: color=%s depth=%s -> %s | viz=%s/compressed (mode=%s)",
      color_topic_.c_str(), depth_topic_.c_str(), output_topic_.c_str(),
      viz_topic_.c_str(), viz_mode_.c_str());
  }

private:
  static constexpr int kVizSamples = 200;

  // Lane curve colors: left=green, right=red, divider=yellow, left_center=cyan, right_center=magenta
  void drawAllLanesOnImage(cv::Mat & img,
                           const kal_perception::ProcessFrameResult & lane)
  {
    drawCubicOnImage(img, lane.left_boundary,     {0, 255, 0},   kVizSamples);
    drawCubicOnImage(img, lane.right_boundary,    {0, 0, 255},   kVizSamples);
    drawCubicOnImage(img, lane.divider,           {0, 255, 255}, kVizSamples);
    drawCubicOnImage(img, lane.left_lane_center,  {255, 255, 0}, kVizSamples);
    drawCubicOnImage(img, lane.right_lane_center, {255, 0, 255}, kVizSamples);
  }

  void drawAllLanesOnCanvas(cv::Mat & canvas,
                            const kal_perception::ProcessFrameResult & lane,
                            const kal_perception::LaneCanvasParams & p)
  {
    drawCubicOnCanvas(canvas, lane.left_boundary,     {0, 255, 0},   p, kVizSamples);
    drawCubicOnCanvas(canvas, lane.right_boundary,    {0, 0, 255},   p, kVizSamples);
    drawCubicOnCanvas(canvas, lane.divider,           {0, 255, 255}, p, kVizSamples);
    drawCubicOnCanvas(canvas, lane.left_lane_center,  {255, 255, 0}, p, kVizSamples);
    drawCubicOnCanvas(canvas, lane.right_lane_center, {255, 0, 255}, p, kVizSamples);
  }

  void drawAllLanesOnMapCanvas(cv::Mat & canvas,
                               const kal_perception::ProcessFrameResult & lane,
                               const cv::Matx33d & R, const cv::Vec3d & t, double z_rear)
  {
    drawCubicOnMapCanvas(canvas, lane.left_boundary,     {0, 255, 0},   map_canvas_, R, t, z_rear, kVizSamples);
    drawCubicOnMapCanvas(canvas, lane.right_boundary,    {0, 0, 255},   map_canvas_, R, t, z_rear, kVizSamples);
    drawCubicOnMapCanvas(canvas, lane.divider,           {0, 255, 255}, map_canvas_, R, t, z_rear, kVizSamples);
    drawCubicOnMapCanvas(canvas, lane.left_lane_center,  {255, 255, 0}, map_canvas_, R, t, z_rear, kVizSamples);
    drawCubicOnMapCanvas(canvas, lane.right_lane_center, {255, 0, 255}, map_canvas_, R, t, z_rear, kVizSamples);
  }

  // Returns true and fills R/t on success; logs a throttled warning on failure.
  bool lookupTf(const builtin_interfaces::msg::Time & stamp,
                cv::Matx33d & R, cv::Vec3d & t)
  {
    auto fillFromTf = [&](const geometry_msgs::msg::TransformStamped & tf) {
      R = quaternionToRotMat(
        tf.transform.rotation.x, tf.transform.rotation.y,
        tf.transform.rotation.z, tf.transform.rotation.w);
      t = cv::Vec3d(
        tf.transform.translation.x,
        tf.transform.translation.y,
        tf.transform.translation.z);
    };

    try {
      fillFromTf(tf_buffer_->lookupTransform(
        map_frame_, rear_frame_,
        rclcpp::Time(stamp),
        rclcpp::Duration::from_seconds(tf_timeout_)));
      return true;
    } catch (const tf2::TransformException & ex) {
      try {
        fillFromTf(tf_buffer_->lookupTransform(
          map_frame_, rear_frame_,
          rclcpp::Time(0, 0, RCL_ROS_TIME),
          rclcpp::Duration::from_seconds(tf_timeout_)));
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
          "TF at stamp failed (%s<-%s), using latest: %s",
          map_frame_.c_str(), rear_frame_.c_str(), ex.what());
        return true;
      } catch (const tf2::TransformException & ex2) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
          "TF lookup failed (%s<-%s): %s",
          map_frame_.c_str(), rear_frame_.c_str(), ex2.what());
        return false;
      }
    }
  }

  void callback(
    const sensor_msgs::msg::CompressedImage::ConstSharedPtr & color_msg,
    const sensor_msgs::msg::Image::ConstSharedPtr & depth_msg)
  {
    // ── decode color ──
    cv_bridge::CvImagePtr color_ptr;
    try {
      color_ptr = cv_bridge::toCvCopy(color_msg, sensor_msgs::image_encodings::BGR8);
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_WARN(this->get_logger(), "color cv_bridge failed: %s", e.what());
      return;
    }
    if (color_ptr->image.empty()) return;

    // ── decode depth ──
    cv_bridge::CvImagePtr depth_ptr;
    try {
      depth_ptr = cv_bridge::toCvCopy(depth_msg);
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_WARN(this->get_logger(), "depth cv_bridge failed: %s", e.what());
      return;
    }

    // ── perception ──
    auto lane = kal_perception::processFrame(
      color_ptr->image, left_seed_, right_seed_,
      kal_perception::LaneDetectorParams{}, lane_algo_);
    if (!lane.skipped) {
      left_seed_  = lane.left_seed;
      right_seed_ = lane.right_seed;
    }
    const bool object_detection_ran =
      enable_obj_detect_ && frame_counter_++ % detect_interval_ == 0;
    const cv::Mat boxes = object_detection_ran
      ? obj_detector_.detect(color_ptr->image, depth_ptr->image)
      : cv::Mat();

    // ── publish perception_msg ──
    perception_msgs::msg::PerceptionResult result;
    result.header            = color_msg->header;
    result.left_boundary     = cubicModelToMsg(lane.left_boundary);
    result.right_boundary    = cubicModelToMsg(lane.right_boundary);
    result.divider           = cubicModelToMsg(lane.divider);
    result.left_lane_center  = cubicModelToMsg(lane.left_lane_center);
    result.right_lane_center = cubicModelToMsg(lane.right_lane_center);
    result.current_lane      = static_cast<int8_t>(lane.current_lane);
    result.lane_skipped      = lane.skipped;
    result.object_detection_ran = object_detection_ran;
    result.detections.reserve(static_cast<size_t>(boxes.rows));
    for (int i = 0; i < boxes.rows; ++i) {
      perception_msgs::msg::Detection det;
      det.x        = boxes.at<float>(i, 0);
      det.y        = boxes.at<float>(i, 1);
      det.width    = boxes.at<float>(i, 2);
      det.height   = boxes.at<float>(i, 3);
      det.center_u_px = boxes.at<float>(i, 4);
      det.center_v_px = boxes.at<float>(i, 5);
      det.base_u_px   = boxes.at<float>(i, 6);
      det.base_v_px   = boxes.at<float>(i, 7);
      det.class_id = static_cast<int8_t>(boxes.at<float>(i, 8));
      det.depth_m  = boxes.at<float>(i, 9);
      result.detections.push_back(det);
    }
    pub_->publish(result);

    // ── publish viz image ──
    cv::Mat viz;

    if (viz_mode_ == "img") {
      // Mode 1: draw on original image
      viz = color_ptr->image.clone();
      drawAllLanesOnImage(viz, lane);
      kal_perception::drawBoxes(viz, boxes);  // boxes + depth text, using H_GROUND_TO_IMG

    } else if (viz_mode_ == "rear") {
      // Mode 2: IPM-warp to vehicle rear coords, draw lanes + obstacle positions
      kal_perception::LaneCanvasParams rear_canvas;
      rear_canvas.x_min_m = 0.0;
      rear_canvas.x_max_m = kal_perception::BEV_X_MAX_M;
      rear_canvas.y_min_m = kal_perception::BEV_Y_MIN_M;
      rear_canvas.y_max_m = kal_perception::BEV_Y_MAX_M;
      rear_canvas.meters_per_pixel = kal_perception::BEV_METERS_PER_PIXEL;

      viz = kal_perception::projectImagePointsToRear(color_ptr->image, rear_canvas);
      drawAllLanesOnCanvas(viz, lane, rear_canvas);
      drawObstaclesOnCanvas(viz, boxes, rear_canvas);

    } else if (viz_mode_ == "map") {
      // Mode 3: IPM-warp to rear, then TF-warp to map; draw lanes + obstacles in map coords
      cv::Matx33d R = cv::Matx33d::eye();
      cv::Vec3d   t(0.0, 0.0, 0.0);
      if (!lookupTf(color_msg->header.stamp, R, t)) return;

      kal_perception::LaneCanvasParams rear_canvas;
      rear_canvas.x_min_m = 0.0;
      rear_canvas.x_max_m = kal_perception::BEV_X_MAX_M;
      rear_canvas.y_min_m = kal_perception::BEV_Y_MIN_M;
      rear_canvas.y_max_m = kal_perception::BEV_Y_MAX_M;
      rear_canvas.meters_per_pixel = kal_perception::BEV_METERS_PER_PIXEL;

      cv::Mat rear_img =
        kal_perception::projectImagePointsToRear(color_ptr->image, rear_canvas);
      viz = kal_perception::transformRearPointsToMap(
        rear_img, R, t, kal_perception::kRearGroundZ, rear_canvas, map_canvas_);
      drawAllLanesOnMapCanvas(viz, lane, R, t, kal_perception::kRearGroundZ);
      drawObstaclesOnMapCanvas(viz, boxes, map_canvas_, R, t, kal_perception::kRearGroundZ);

    } else {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
        "Unknown viz_mode='%s', valid: img / rear / map", viz_mode_.c_str());
      return;
    }

    if (viz.empty()) return;
    cv_bridge::CvImage out;
    out.header   = color_msg->header;
    out.encoding = sensor_msgs::image_encodings::BGR8;
    out.image    = viz;
    viz_pub_->publish(*out.toCompressedImageMsg());
  }

  using SyncPolicy = message_filters::sync_policies::ApproximateTime<
    sensor_msgs::msg::CompressedImage, sensor_msgs::msg::Image>;
  using Sync = message_filters::Synchronizer<SyncPolicy>;

  message_filters::Subscriber<sensor_msgs::msg::CompressedImage> color_sub_;
  message_filters::Subscriber<sensor_msgs::msg::Image>           depth_sub_;
  std::shared_ptr<Sync>                                          sync_;

  rclcpp::Publisher<perception_msgs::msg::PerceptionResult>::SharedPtr pub_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr      viz_pub_;

  std::unique_ptr<tf2_ros::Buffer>            tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  kal_perception::ObjDetector obj_detector_;
  kal_perception::LaneAlgoParams lane_algo_;
  kal_perception::Seed        left_seed_;
  kal_perception::Seed        right_seed_;
  bool                        enable_obj_detect_{true};
  int                         detect_interval_{3};
  int                         frame_counter_{0};

  std::string color_topic_;
  std::string depth_topic_;
  std::string output_topic_;
  std::string viz_topic_;
  std::string viz_mode_;
  std::string map_frame_;
  std::string rear_frame_;
  double      tf_timeout_;
  kal_perception::LaneCanvasParams map_canvas_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PerceptionNode>());
  rclcpp::shutdown();
  return 0;
}
