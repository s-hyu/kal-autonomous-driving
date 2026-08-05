#include <algorithm>
#include <array>
#include <iostream>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <kal_perception/obj_detector.hpp>
#include <kal_perception/lane_detector.hpp>

namespace kal_perception
{

namespace
{

std::pair<double, double> undistortPixel(double u, double v)
{
  const LaneDetectorParams cam;
  const std::vector<cv::Point2f> raw{cv::Point2f(float(u), float(v))};
  std::vector<cv::Point2f> undistorted;
  cv::undistortPoints(
    raw, undistorted, cv::Mat(cam.camera_matrix), cv::Mat(cam.dist_coeffs),
    cv::noArray(), cv::Mat(cam.camera_matrix));
  if (undistorted.empty()) {
    return {u, v};
  }
  return {double(undistorted.front().x), double(undistorted.front().y)};
}

double estimate_depth_region(
  const cv::Mat & depth_frame,
  const cv::Mat * hsv_frame,
  float ix1,
  float iy1,
  float ix2,
  float iy2,
  double max_p10_p90_spread_m,
  bool filter_orange_red_yellow)
{
  // 将彩色图的bounding box缩放到深度图坐标（彩色图 1280×720，深度图 848×480）
  const float sx = float(depth_frame.cols) / 1280.f;
  const float sy = float(depth_frame.rows) / 720.f;
  const int dx1 = std::clamp(int(ix1 * sx), 0, depth_frame.cols - 1);
  const int dy1 = std::clamp(int(iy1 * sy), 0, depth_frame.rows - 1);
  const int dx2 = std::clamp(int(ix2 * sx), 0, depth_frame.cols);
  const int dy2 = std::clamp(int(iy2 * sy), 0, depth_frame.rows);
  if (dx2 <= dx1 || dy2 <= dy1) return std::numeric_limits<double>::quiet_NaN();

  // 收集有效深度值（D455 量程限幅 600~6000 mm）
  std::vector<uint16_t> vals;
  for (int y = dy1; y < dy2; ++y)
    for (int x = dx1; x < dx2; ++x) {
      if (filter_orange_red_yellow) {
        if (hsv_frame == nullptr || hsv_frame->empty()) {
          continue;
        }
        const int color_x = std::clamp(
          static_cast<int>((static_cast<float>(x) + 0.5f) / sx), 0, hsv_frame->cols - 1);
        const int color_y = std::clamp(
          static_cast<int>((static_cast<float>(y) + 0.5f) / sy), 0, hsv_frame->rows - 1);
        const cv::Vec3b hsv = hsv_frame->at<cv::Vec3b>(color_y, color_x);
        const int hue = hsv[0];
        const int saturation = hsv[1];
        const int value = hsv[2];
        const bool hue_ok = (hue <= 35) || (hue >= 170);
        if (!hue_ok || saturation < 60 || value < 50) {
          continue;
        }
      }
      const uint16_t d = depth_frame.at<uint16_t>(y, x);
      if (d >= 600 && d <= 6000) vals.push_back(d);
    }

  if (int(vals.size()) <= 10) return std::numeric_limits<double>::quiet_NaN();

  std::sort(vals.begin(), vals.end());
  const std::size_t lower = vals.size() / 10;
  const std::size_t upper = vals.size() - 1 - vals.size() / 10;
  if (lower >= upper) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  const double spread_m = static_cast<double>(vals[upper] - vals[lower]) / 1000.0;
  if (std::isfinite(max_p10_p90_spread_m) &&
    max_p10_p90_spread_m > 0.0 &&
    spread_m > max_p10_p90_spread_m)
  {
    return std::numeric_limits<double>::quiet_NaN();
  }

  const std::size_t trimmed_count = upper - lower + 1;
  const std::size_t median_index = lower + trimmed_count / 2;
  if (trimmed_count % 2 == 1) {
    return static_cast<double>(vals[median_index]) / 1000.0;
  }
  return 0.5 * static_cast<double>(vals[median_index - 1] + vals[median_index]) / 1000.0;
}

}  // namespace

// ObjDetector 构造函数：初始化目标检测器。参数：
// model_path：ONNX 模型文件路径
// conf_threshold：置信度阈值，用于过滤低置信度检测结果
// nms_threshold：NMS 阈值，用于去除重复检测框
// input_size：模型输入图像尺寸
ObjDetector::ObjDetector(const std::string & model_path,
                         float conf_threshold, float nms_threshold, int input_size)
: conf_threshold_(conf_threshold), nms_threshold_(nms_threshold), input_size_(input_size)
{
  // 设置 ONNX Runtime 推理时使用的线程数
  ort_opts_.SetIntraOpNumThreads(2);
  // 设置图优化等级，提高模型推理效率
  ort_opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

  // 根据模型路径创建 ONNX Runtime 推理会话
  session_ = std::make_unique<Ort::Session>(ort_env_, model_path.c_str(), ort_opts_);

  // 创建默认内存分配器，用于读取模型输入/输出节点名称
  Ort::AllocatorWithDefaultOptions alloc;
  // 获取模型第一个输入节点的名称
  input_name_  = session_->GetInputNameAllocated(0, alloc).get();
  // 获取模型第一个输出节点的名称
  output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
}

// 从深度图中估计单个检测框的深度
// u_px, v_px: bbox 底边中心像素坐标（彩色图 1280×720）
// l_px, h_px: bbox 宽高（像素）
// roi_fraction: 采样框相对 bbox 的比例。车辆障碍物用 10%。
// depth_frame: 原始深度图（uint16，单位 mm，D455 有效范围 600~6000 mm）
// 返回：bbox 区域去掉 p10/p90 后的中位深度（米）；有效像素 ≤ 10 或离散过大时返回 NaN
double estimate_depth(const cv::Mat & depth_frame,
                      float u_px, float v_px, float l_px, float h_px,
                      float roi_fraction)
{
  const float u = u_px;
  const float v = v_px;
  const float l = l_px;
  const float h = h_px;
  const float half_fraction = std::clamp(roi_fraction, 0.05f, 1.0f) * 0.5f;

  // 取 bbox 中心区域，避开边缘、地面和背景深度。
  const float center_y = v - 0.5f * h;
  const float ix1 = u - l * half_fraction;
  const float iy1 = center_y - h * half_fraction;
  const float ix2 = u + l * half_fraction;
  const float iy2 = center_y + h * half_fraction;

  return estimate_depth_region(depth_frame, nullptr, ix1, iy1, ix2, iy2, 1.0, false);
}

double estimate_cone_depth(const cv::Mat & hsv_frame,
                           const cv::Mat & depth_frame,
                           float u_px, float v_px, float l_px, float h_px)
{
  const float u = u_px;
  const float v = v_px;
  const float l = l_px;
  const float h = h_px;

  // Cone depth uses the vertical center strip: 10% to 20% above bbox bottom,
  // and 7.5% bbox width on each side of the vertical centerline.
  const float ix1 = u - 0.075f * l;
  const float ix2 = u + 0.075f * l;
  const float iy1 = v - 0.20f * h;
  const float iy2 = v - 0.10f * h;
  return estimate_depth_region(depth_frame, &hsv_frame, ix1, iy1, ix2, iy2, 0.35, true);
}

// YOLO目标检测函数
// 输入：frame - 彩色图（BGR），depth_frame - 原始深度图（uint16，mm）
// 输出：N×10 矩阵，每行 [x, y, l, h, center_u, center_v, base_u, base_v, class, z]
// x/y = undistorted bbox 底边中心投影得到的车辆坐标。
// center/base 像素仍保留 raw image 坐标，供原图可视化和深度 ROI 使用。
// class: 0=cone / 1=obstacle，z = 深度（米，不可用时为 NaN）
cv::Mat ObjDetector::detect(const cv::Mat & frame, const cv::Mat & depth_frame)
{
  // Letterbox: scale-and-pad frame to input_size_ × input_size_
  const float scale = std::min(input_size_ / float(frame.cols), input_size_ / float(frame.rows));
  const int   pw    = (input_size_ - int(std::round(frame.cols * scale))) / 2;
  const int   ph    = (input_size_ - int(std::round(frame.rows * scale))) / 2;
  cv::Mat resized, padded(input_size_, input_size_, frame.type(), cv::Scalar(114, 114, 114));
  cv::resize(frame, resized, {int(std::round(frame.cols * scale)), int(std::round(frame.rows * scale))});
  resized.copyTo(padded(cv::Rect(pw, ph, resized.cols, resized.rows)));

  // Preprocess → run inference
  const cv::Mat blob = cv::dnn::blobFromImage(
    padded, 1.0 / 255.0, cv::Size(input_size_, input_size_), cv::Scalar(), true, false);
  std::array<int64_t, 4> shape = {1, 3, input_size_, input_size_};
  auto mem   = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<float>(
    mem, reinterpret_cast<float *>(blob.data), blob.total(), shape.data(), 4);
  const char * in[]  = {input_name_.c_str()};
  const char * out[] = {output_name_.c_str()};
  auto outputs = session_->Run(Ort::RunOptions{nullptr}, in, &input, 1, out, 1);

  // Parse output: [1×9×N] or [1×N×9], layout (cx,cy,bw,bh, score_cls0..4)
  // raw class: 0=cone, 1=obstacle, 2=parking_sign, 3=stop_sign, 4=yellow_direction_sign
  const float * data = outputs[0].GetTensorData<float>();
  const auto    shp  = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
  const bool    cf   = (shp[1] == 9);
  const int     N    = cf ? int(shp[2]) : int(shp[1]);
  const auto    val  = [&](int c, int n) { return cf ? data[c * N + n] : data[n * 9 + c]; };

  std::vector<cv::Rect> boxes;
  std::vector<float>    scores;
  std::vector<int>      classes;
  for (int i = 0; i < N; ++i) {
    float best = 0.f; int best_cls = -1;
    for (int c = 4; c < 9; ++c) {
      if (val(c, i) > best) { best = val(c, i); best_cls = c - 4; }
    }
    // 只保留 cone(0) 和 obstacle(1)，过滤 traffic sign(2,3,4)
    if (best < conf_threshold_ || best_cls > 1) continue;

    const float x1 = std::clamp((val(0,i) - val(2,i)*0.5f - pw) / scale, 0.f, float(frame.cols-1));
    const float y1 = std::clamp((val(1,i) - val(3,i)*0.5f - ph) / scale, 0.f, float(frame.rows-1));
    const float x2 = std::clamp((val(0,i) + val(2,i)*0.5f - pw) / scale, 0.f, float(frame.cols-1));
    const float y2 = std::clamp((val(1,i) + val(3,i)*0.5f - ph) / scale, 0.f, float(frame.rows-1));
    boxes.emplace_back(int(x1), int(y1), std::max(1, int(x2-x1)), std::max(1, int(y2-y1)));
    scores.push_back(best);
    classes.push_back(best_cls);
  }

  std::vector<int> keep;
  cv::dnn::NMSBoxes(boxes, scores, conf_threshold_, nms_threshold_, keep);
  cv::Mat hsv_frame;
  cv::cvtColor(frame, hsv_frame, cv::COLOR_BGR2HSV);

  // Output: N×10 [x, y, l, h, center_u, center_v, base_u, base_v, class, z]
  // x, y = fallback 车辆坐标系地面位置；z = 相机深度（米）
  cv::Mat result(int(keep.size()), 10, CV_32F);
  for (int i = 0; i < int(keep.size()); ++i) {
    const auto & b = boxes[keep[i]];
    const float center_u_px = b.x + b.width * 0.5f;
    const float center_v_px = b.y + b.height * 0.5f;
    const float base_u_px = center_u_px;
    const float base_v_px = float(b.y + b.height);


    // YOLO runs on raw camera pixels. The IPM homography is calibrated for the
    // undistorted image, same as lane detection, so undistort the ground contact
    // pixel before projecting it to the rear-axle ground frame.
    const auto [base_u_undist, base_v_undist] =
      undistortPixel(double(base_u_px), double(base_v_px));
    const auto [xd, yd] = imageToGround(base_u_undist, base_v_undist, H_IMG_TO_GROUND);
    const int class_id = classes[keep[i]];
    const double depth_m = class_id == 0 ?
      estimate_cone_depth(hsv_frame, depth_frame, base_u_px, base_v_px, float(b.width), float(b.height)) :
      estimate_depth(depth_frame, base_u_px, base_v_px, float(b.width), float(b.height), 0.10f);
    result.at<float>(i, 0) = float(xd);
    result.at<float>(i, 1) = float(yd);
    result.at<float>(i, 2) = float(b.width);
    result.at<float>(i, 3) = float(b.height);
    result.at<float>(i, 4) = center_u_px;
    result.at<float>(i, 5) = center_v_px;
    result.at<float>(i, 6) = base_u_px;
    result.at<float>(i, 7) = base_v_px;
    result.at<float>(i, 8) = float(class_id);
    result.at<float>(i, 9) = float(depth_m);
  }
  return result;
}

// 在图像上绘制检测框、底边中点和深度值
// img: 输入/输出图像（BGR）
// boxes: N×10 矩阵 [x, y, l, h, center_u, center_v, base_u, base_v, class, z]
void drawBoxes(cv::Mat & img, const cv::Mat & boxes)
{
  for (int i = 0; i < boxes.rows; ++i) {
    const int   l  = int(boxes.at<float>(i, 2));
    const int   h  = int(boxes.at<float>(i, 3));
    const int   u  = int(std::round(boxes.at<float>(i, 6)));
    const int   v  = int(std::round(boxes.at<float>(i, 7)));
    const float z  = boxes.at<float>(i, 9);
    const cv::Scalar color = (boxes.at<float>(i, 8) == 0.f) ? cv::Scalar(0, 255, 0)
                                                             : cv::Scalar(0, 0, 255);

    cv::rectangle(img, cv::Rect(u - l/2, v - h, l, h), color, 2);
    cv::circle(img, cv::Point(u, v), 4, color, -1);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2fm", z);
    cv::putText(img, buf, cv::Point(u - l/2, v - h - 6),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);
  }
}

}  // namespace kal_perception

#ifdef OBJ_DETECTOR_DEMO
int main()
{
  const std::string model =
    ament_index_cpp::get_package_share_directory("kal_perception") +
    "/kal_cones_yolov8n.onnx";
  const std::string image =
    "exports/mybag0519_topics/camera_front__color__image_raw__compressed/images/frame_000130.jpg";
  const std::string depth =
    "exports/mybag0519_topics/camera_front__depth__image_rect_raw/images/frame_000130.png";
  const std::string output = "output/demo_output.jpg";

  cv::Mat frame = cv::imread(image);
  if (frame.empty()) { std::cerr << "Failed to load image\n"; return 1; }
  cv::Mat depth_frame = cv::imread(depth, cv::IMREAD_UNCHANGED);
  if (depth_frame.empty()) { std::cerr << "Failed to load depth\n"; return 1; }

  kal_perception::ObjDetector detector(model);
  cv::Mat boxes = detector.detect(frame, depth_frame);

  std::cout << "Detected " << boxes.rows << " objects\n";
  for (int i = 0; i < boxes.rows; ++i) {
    std::cout << "  [" << i << "] class=" << (boxes.at<float>(i,8)==0?"cone":"obstacle")
              << " x=" << boxes.at<float>(i,0) << " y=" << boxes.at<float>(i,1)
              << " l=" << boxes.at<float>(i,2) << " h=" << boxes.at<float>(i,3)
              << " z=" << boxes.at<float>(i,9) << "m\n";
  }
  kal_perception::drawBoxes(frame, boxes);
  cv::imwrite(output, frame);
  std::cout << "Saved to " << output << "\n";
}
#endif
