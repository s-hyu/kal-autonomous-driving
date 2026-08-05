#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <opencv2/core.hpp>

namespace kal_perception {

// BEV canvas layout: x forward (m), y left (m)
struct LaneCanvasParams {
    double x_min_m         = 0.0;
    double x_max_m         = 8.0;
    double y_min_m         = -3.0;
    double y_max_m         = 3.0;
    double meters_per_pixel = 0.02;
};

// Height of rear-axle ground plane above camera origin (m)
inline constexpr double kRearGroundZ = -0.04;

struct LaneDetectorParams {
    cv::Matx33d camera_matrix = cv::Matx33d(
        642.2431030273438, 0.0,               648.546630859375,
        0.0,               641.6702270507812, 359.7590637207031,
        0.0,               0.0,               1.0);
    cv::Vec<double, 5> dist_coeffs = cv::Vec<double, 5>(
        -0.055714257061481476,  0.06405200064182281,
        -2.1757679860456847e-05, -1.4761384591110982e-05,
        -0.020222660154104233);
};

// 追踪状态（对应 Python dict: u,v,alive,up_alive,down_alive）
struct Seed {
    int  u = -1, v = -1;
    bool alive = false, up_alive = false, down_alive = false;
};

// Reinsch 平滑样条：分段三次曲线，C2 连续
// coeffs[i] = {a,b,c,d}：f(t)=((a·t+b)·t+c)·t+d，t = x − knots[i]，在 [knots[i], knots[i+1]] 上有效
struct CubicModel {
    std::vector<double>               knots;
    std::vector<std::array<double,4>> coeffs;
    double x_min = 0, x_max = 0;
    bool   valid = false;

    double operator()(double x) const {           // f(x)
        if (!valid || knots.empty()) return 0.0;
        const int i = findSeg(x);
        const double t = x - knots[i];
        const auto& c = coeffs[i];
        return ((c[0]*t + c[1])*t + c[2])*t + c[3];
    }
    double deriv1(double x) const {               // f'(x)，用于朝向角参考
        if (!valid || knots.empty()) return 0.0;
        const int i = findSeg(x);
        const double t = x - knots[i];
        const auto& c = coeffs[i];
        return (3.0*c[0]*t + 2.0*c[1])*t + c[2];
    }
    double deriv2(double x) const {               // f''(x)，用于曲率参考
        if (!valid || knots.empty()) return 0.0;
        const int i = findSeg(x);
        const double t = x - knots[i];
        const auto& c = coeffs[i];
        return 6.0*c[0]*t + 2.0*c[1];
    }
    int findSeg(double x) const {
        if (x >= knots.back())  return static_cast<int>(knots.size()) - 2;
        if (x <= knots.front()) return 0;
        return static_cast<int>(
            std::distance(knots.begin(),
                          std::upper_bound(knots.begin(), knots.end(), x))) - 1;
    }
};

// scan_seed_search 的输出：点集 + 供下一帧使用的 seed
struct ScanSeedResult {
    std::vector<std::pair<int,int>> left_pts;    // (v=col, u=row) 裁剪图坐标
    std::vector<std::pair<int,int>> right_pts;
    Seed out_left_seed;
    Seed out_right_seed;
};

// processFrame 的输出
struct ProcessFrameResult {
    CubicModel left_boundary;      // 左道路边界，车辆坐标系 y = f(x)
    CubicModel right_boundary;     // 右道路边界
    CubicModel divider;            // 双车道分隔线（1/2·left + 1/2·right）
    CubicModel left_lane_center;   // 左车道中心线（3/4·left + 1/4·right）
    CubicModel right_lane_center;  // 右车道中心线（1/4·left + 3/4·right）
    int  current_lane = -1;        // 0=左车道, 1=右车道, -1=未知
    Seed left_seed;                // 供下一帧 prior 搜索
    Seed right_seed;
    cv::Mat fitted_vis;            // 拟合曲线可视化图
    cv::Mat edges_vis;             // 边缘检测图
    bool skipped = false;
};

// ── 几何 / BEV 全局常量 ──────────────────────────────────────────────────────
inline const cv::Matx33d H_GROUND_TO_IMG(
     640.43,       -640.879,      -133.371,
     244.946,         0.325923,   100.862,
       0.985321,      0.00210109,   -0.205221);
inline const cv::Matx33d H_IMG_TO_GROUND = H_GROUND_TO_IMG.inv();

constexpr double BEV_Y_MIN_M          = -3.0;
constexpr double BEV_Y_MAX_M          =  3.0;
constexpr double BEV_X_MAX_M          =  8.0;
constexpr double BEV_METERS_PER_PIXEL =  0.02;
constexpr int    BEV_W = static_cast<int>((BEV_Y_MAX_M - BEV_Y_MIN_M) / BEV_METERS_PER_PIXEL);  // 300
constexpr int    BEV_H = static_cast<int>( BEV_X_MAX_M                 / BEV_METERS_PER_PIXEL);  // 400

inline const cv::Matx33d H_GROUND_TO_BEV(
     0.0, -1.0 / BEV_METERS_PER_PIXEL,  BEV_Y_MAX_M / BEV_METERS_PER_PIXEL,
    -1.0 / BEV_METERS_PER_PIXEL, 0.0,   BEV_X_MAX_M / BEV_METERS_PER_PIXEL,
     0.0,  0.0,                          1.0);
inline const cv::Matx33d H_IMG_TO_BEV = H_GROUND_TO_BEV * H_IMG_TO_GROUND;

inline const std::string YOLOP_ONNX_PATH =
    ament_index_cpp::get_package_share_directory("kal_perception") +
    "/yolop-320-320.onnx";

// ── 算法可调参数 ──────────────────────────────────────────────────────────────
struct LaneAlgoParams {
    // ── 图像预处理 ──
    double crop_ratio     = 0.4;    // 裁掉图像顶部的比例（0~1）
    double canny_low      = 50.0;   // Canny 低阈值
    double canny_high     = 150.0;  // Canny 高阈值
    int    gaussian_ksize = 5;      // 高斯核大小（必须为奇数）
    double gaussian_sigma = 2.0;    // 高斯平滑 sigma
    int    sobel_ksize    = 3;      // Canny 内部 Sobel 核大小（1/3/5/7）
    int    close_ksize    = 10;     // 形态学 close 核大小，用于连接断开的边缘

    // ── Seed 搜索 ──
    double prior_dx   = 0.08;  // prior 地面搜索框纵向半径（米）
    double prior_dy   = 0.03;  // prior 地面搜索框横向半径（米）
    int    scan_win   = 21;    // 滑窗追踪窗口宽度（像素），建议为奇数
    int    scan_band  = 25;    // 中心带半宽（像素），用于判断何时停止追踪
    int    subseed_gap = 7;    // 追踪时允许连续跳过的最大行数

    // ── 地面投影过滤 ──
    double ground_x_min = 0.0;   // 有效地面距离下限（米，x 轴向前）
    double ground_x_max = 20.0;  // 有效地面距离上限（米）

    // ── 曲线拟合 ──
    int    min_fit_pts   = 4;    // 拟合所需最少点数
    double spline_lambda = 0.1;  // Reinsch 平滑参数 λ（越大越平滑，0 = 精确插值）

    // ── 车道几何校验 ──
    double expected_lane_width_m = 0.40;  // 单车道宽度；右边界 fallback 用它补全车道
    double min_lane_width_m      = 0.55;  // 双车道外边界距离小于该值时认为左侧边界退化
    double max_lane_width_m      = 1.10;  // 双车道外边界距离大于该值时认为配对到了错误边界
    bool   enable_yolop_seed     = false; // 是否允许 YOLOP 作为 lane seed fallback
    bool   force_yolop_seed      = false; // 是否每帧优先使用 YOLOP lane seed

    // ── 可视化 ──
    int    curve_sample_n   = 200;  // 曲线绘制时沿 x 轴的采样点数
    double curve_fb_x_min   = 3.0;  // 无地面点时曲线绘制范围下限（米）
    double curve_fb_x_max   = 8.0;  // 无地面点时曲线绘制范围上限（米）
};

// ── 坐标变换 ──────────────────────────────────────────────────────────────────
// 图像像素 (v=col, u=row) → 地面坐标 (x 向前, y 向左)
inline std::pair<double,double> imageToGround(double v, double u,
                                               const cv::Matx33d& H)
{
    cv::Vec3d q = H * cv::Vec3d(v, u, 1.0);
    q /= q[2];
    return {q[0], q[1]};
}

// ── 图像预处理 ─────────────────────────────────────────────────────────────────
cv::Mat undistortImage(const cv::Mat& img, const LaneDetectorParams& params);
cv::Mat cropROI(const cv::Mat& img, double crop_ratio = 0.4);
cv::Mat toGray(const cv::Mat& img);
cv::Mat applyCanny(const cv::Mat& gray,
                   double low_threshold     = 50.0,
                   double high_threshold    = 150.0,
                   int    gaussian_ksize    = 5,
                   double gaussian_sigma    = 2.0,
                   int    sobel_ksize       = 3);
cv::Mat closeEdges(const cv::Mat& edges, int ksize = 10);

// ── YOLOP seed 提取 ───────────────────────────────────────────────────────────
// 输入：BGR 裁剪图；输出：(left_seed, right_seed)，alive=false 表示未检测到
std::pair<Seed,Seed> getSeedsFromYolop(const cv::Mat& img_bgr);

// ── 基于上一帧 prior 的 seed 搜索 ─────────────────────────────────────────────
// (prev_v, prev_u) 为上一帧 seed 在裁剪图中的坐标
// dx/dy 为地面坐标系搜索框半径（米）
std::optional<Seed> findSeedFromPrior(const cv::Mat& edges,
                                      int prev_v, int prev_u,
                                      const cv::Matx33d& H_img_to_ground,
                                      int crop_y,
                                      bool left = true,
                                      double dx = 0.08,
                                      double dy = 0.03);

// ── 滑窗生长追踪 ──────────────────────────────────────────────────────────────
ScanSeedResult scanSeedSearch(const cv::Mat& img,
                              int win,
                              const cv::Matx33d& H_img_to_ground,
                              int crop_y,
                              Seed left_seed,
                              Seed right_seed,
                              int band = 25,
                              int gap  = 7);

// ── 投影与拟合 ────────────────────────────────────────────────────────────────
// 将裁剪图像素点投影到地面坐标（过滤 x 不在 (x_min, x_max) 范围内的点）
std::vector<std::pair<double,double>> projectPointsToGround(
    const std::vector<std::pair<int,int>>& pts,
    const cv::Matx33d& H,
    int    crop_y = 0,
    double x_min  = 0.0,
    double x_max  = 20.0);

// Reinsch 平滑样条拟合（分段三次，C2 连续）
// lam：平滑参数（越大越平滑，0 为精确插值）
CubicModel fitLaneSpline(const std::vector<std::pair<double,double>>& veh_pts,
                         int min_pts = 4, double lam = 0.1);

// ── 可视化 ────────────────────────────────────────────────────────────────────
cv::Mat drawFittedCurves(const cv::Mat& img,
                         const std::vector<std::pair<int,int>>& left_pts,
                         const std::vector<std::pair<int,int>>& right_pts,
                         const CubicModel& left_model,
                         const CubicModel& right_model,
                         const std::vector<std::pair<double,double>>& left_veh_pts,
                         const std::vector<std::pair<double,double>>& right_veh_pts,
                         int    crop_y,
                         int    sample_n  = 200,
                         double fb_x_min  = 3.0,
                         double fb_x_max  = 8.0);

cv::Mat drawPointsColor(const cv::Mat& gray,
                        const std::vector<std::pair<int,int>>& left_pts,
                        const std::vector<std::pair<int,int>>& right_pts,
                        const std::vector<std::pair<int,int>>& dash_pts);

// ── 完整单帧处理流水线 ────────────────────────────────────────────────────────
// 输入 BGR 图像，输出车道模型 + 可视化 + 下一帧 seed
ProcessFrameResult processFrame(const cv::Mat& img_bgr,
                                const Seed& prev_left_seed  = Seed{},
                                const Seed& prev_right_seed = Seed{},
                                const LaneDetectorParams& cam  = LaneDetectorParams{},
                                const LaneAlgoParams& algo = LaneAlgoParams{});

// ── IPM 投影 ──────────────────────────────────────────────────────────────────
// 把彩色图 warp 到 BEV 后视图（使用 H_IMG_TO_GROUND）
cv::Mat projectImagePointsToRear(const cv::Mat& image,
                                 const LaneCanvasParams& canvas_params);

// 把后视图 warp 到地图坐标系
cv::Mat transformRearPointsToMap(const cv::Mat& rear_image,
                                 const cv::Matx33d& r_map_rear,
                                 const cv::Vec3d& t_map_rear,
                                 double rear_ground_z_m,
                                 const LaneCanvasParams& rear_canvas,
                                 const LaneCanvasParams& map_canvas);

}  // namespace kal_perception
