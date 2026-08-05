#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>

namespace kal_perception
{

// Run YOLO every N camera frames (e.g. 3 -> ~10 Hz at 30 FPS). Change this to tune.
inline constexpr int kObjDetectInterval = 3;

class ObjDetector
{
public:
  explicit ObjDetector(const std::string & model_path,
                       float conf_threshold = 0.25f,
                       float nms_threshold  = 0.45f,
                       int   input_size     = 640);

  // Returns N×10 CV_32F matrix.
  // [x, y, l, h, center_u, center_v, base_u, base_v, class, z]
  // x = forward (m), y = left (m) from undistorted bbox bottom-center ground projection.
  // center/base pixel fields remain in raw image coordinates for visualization/depth ROI.
  // l = width (px), h = height (px)
  // class: 0 = cone, 1 = obstacle
  // z = camera depth in meters (NaN if insufficient valid depth pixels)
  cv::Mat detect(const cv::Mat & frame, const cv::Mat & depth_frame);

private:
  float conf_threshold_;
  float nms_threshold_;
  int   input_size_;

  Ort::Env                      ort_env_{ORT_LOGGING_LEVEL_WARNING, "obj_detector"};
  Ort::SessionOptions           ort_opts_;
  std::unique_ptr<Ort::Session> session_;
  std::string                   input_name_;
  std::string                   output_name_;
};

// Returns bbox-region p10-p90 trimmed median depth in meters (NaN if unstable).
// u_px, v_px: bbox 底边中心像素坐标（彩色图 1280×720）；l_px, h_px: bbox 宽高（像素）
double estimate_depth(const cv::Mat & depth_frame,
                      float u_px, float v_px, float l_px, float h_px,
                      float roi_fraction = 0.4f);

// Draws bounding boxes on img in-place.
// boxes: N×5 matrix from detect(). Color: cone(0)=green, obstacle(1)=red
void drawBoxes(cv::Mat & img, const cv::Mat & boxes);

}  // namespace kal_perception
