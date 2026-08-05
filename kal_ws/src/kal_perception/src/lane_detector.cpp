#include "kal_perception/lane_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

namespace kal_perception {
namespace {

// ── 内部辅助 ──────────────────────────────────────────────────────────────────


// 在第 u 行，以 v0 为中心的 [v0-r, v0+r] 窗口内找最近白点，返回 -1 表示未找到
int findWhiteInWindow(const cv::Mat& img, int u, int v0, int r)
{
    const int lo  = std::max(0, v0 - r);
    const int hi  = std::min(img.cols - 1, v0 + r);
    int       ans = -1;
    for (int v = lo; v <= hi; ++v) {
        if (img.at<uchar>(u, v) == 255) {
            if (ans < 0 || std::abs(v - v0) < std::abs(ans - v0))
                ans = v;
        }
    }
    return ans;
}

struct SubSeed {
    std::vector<std::pair<int,int>> up;    // (v, u)
    std::vector<std::pair<int,int>> down;
};

// 每次调用从 seed 出发向上/向下各延伸一步（含 gap 跳行容忍）
void findSubSeed(Seed& seed, SubSeed& sub, const cv::Mat& img, int r, int gap)
{
    // ── 向上 ──
    if (seed.up_alive) {
        int base_v, base_u, dv;
        if (sub.up.size() >= 2) {
            base_v = sub.up.back().first;
            base_u = sub.up.back().second;
            dv     = base_v - sub.up[sub.up.size() - 2].first;
        } else if (sub.up.size() == 1) {
            base_v = sub.up.back().first;
            base_u = sub.up.back().second;
            dv     = base_v - seed.v;
        } else {
            base_v = seed.v;
            base_u = seed.u;
            dv     = 0;
        }

        const int su = base_u - 1;
        const int sv = base_v + dv;

        if (su < 0) {
            seed.up_alive = false;
        } else {
            int v = findWhiteInWindow(img, su, sv, r);
            if (v >= 0) {
                sub.up.emplace_back(v, su);
            } else {
                bool found = false;
                for (int skip = 1; skip <= gap; ++skip) {
                    int ut = su - skip;
                    if (ut < 0) break;
                    v = findWhiteInWindow(img, ut, sv, r);
                    if (v >= 0) { sub.up.emplace_back(v, ut); found = true; break; }
                }
                if (!found) seed.up_alive = false;
            }
        }
    }

    // ── 向下 ──
    if (seed.down_alive) {
        int base_v, base_u, dv;
        if (sub.down.size() >= 2) {
            base_v = sub.down.back().first;
            base_u = sub.down.back().second;
            dv     = base_v - sub.down[sub.down.size() - 2].first;
        } else if (sub.down.size() == 1) {
            base_v = sub.down.back().first;
            base_u = sub.down.back().second;
            dv     = base_v - seed.v;
        } else {
            base_v = seed.v;
            base_u = seed.u;
            dv     = 0;
        }

        const int su = base_u + 1;
        const int sv = base_v + dv;

        if (su >= img.rows) {
            seed.down_alive = false;
        } else {
            int v = findWhiteInWindow(img, su, sv, r);
            if (v >= 0) {
                sub.down.emplace_back(v, su);
            } else {
                bool found = false;
                for (int skip = 1; skip <= gap; ++skip) {
                    int ut = su + skip;
                    if (ut >= img.rows) break;
                    v = findWhiteInWindow(img, ut, sv, r);
                    if (v >= 0) { sub.down.emplace_back(v, ut); found = true; break; }
                }
                if (!found) seed.down_alive = false;
            }
        }
    }

    seed.alive = seed.up_alive || seed.down_alive;
}

// 验证 seed 有效性：left_seed 不能越过中线到右半，right_seed 反之
void checkSeedValid(Seed& left_seed, Seed& right_seed, int w, int edge_th = -1)
{
    if (edge_th < 0) edge_th = w / 2;

    if (left_seed.alive && left_seed.v >= edge_th)
        left_seed.alive = left_seed.up_alive = left_seed.down_alive = false;

    if (right_seed.alive && right_seed.v <= w - edge_th)
        right_seed.alive = right_seed.up_alive = right_seed.down_alive = false;
}

// 从 start_u 行开始逐行向上扫，找下一个合法 seed
// left=true 时从中心向左（rightmost first），left=false 时向右（leftmost first）
Seed findSeed(const cv::Mat& img, int start_u, int mid, bool left, Seed* other_seed)
{
    Seed dead = Seed{};
    const int w = img.cols;

    for (int u = start_u; u >= 0; --u) {
        if (left) {
            for (int v = mid; v >= 0; --v) {
                if (img.at<uchar>(u, v) != 255) continue;
                Seed s = {u, v, true, true, true};
                Seed& os = other_seed ? *other_seed : dead;
                checkSeedValid(s, os, w);
                if (s.alive) return s;
            }
        } else {
            for (int v = mid; v < w; ++v) {
                if (img.at<uchar>(u, v) != 255) continue;
                Seed s = {u, v, true, true, true};
                Seed& os = other_seed ? *other_seed : dead;
                checkSeedValid(os, s, w);
                if (s.alive) return s;
            }
        }
    }
    return dead;
}

}  // anonymous namespace

// ── 图像预处理 ─────────────────────────────────────────────────────────────────

cv::Mat undistortImage(const cv::Mat& img, const LaneDetectorParams& params)
{
    cv::Mat out;
    cv::undistort(img, out, cv::Mat(params.camera_matrix), cv::Mat(params.dist_coeffs));
    return out;
}

cv::Mat cropROI(const cv::Mat& img, double crop_ratio)
{
    const int crop_y = static_cast<int>(img.rows * crop_ratio);
    return img(cv::Rect(0, crop_y, img.cols, img.rows - crop_y)).clone();
}

cv::Mat toGray(const cv::Mat& img)
{
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    return gray;
}

cv::Mat applyCanny(const cv::Mat& gray, double low_threshold, double high_threshold,
                   int gaussian_ksize, double gaussian_sigma, int sobel_ksize)
{
    cv::Mat blurred, edges;
    cv::GaussianBlur(gray, blurred,cv::Size(gaussian_ksize, gaussian_ksize), gaussian_sigma);
    cv::Canny(blurred, edges, low_threshold, high_threshold, sobel_ksize);
    return edges;
}

cv::Mat closeEdges(const cv::Mat& edges, int ksize)
{
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(ksize, ksize));
    cv::Mat out;
    cv::morphologyEx(edges, out, cv::MORPH_CLOSE, kernel);
    return out;
}

// ── YOLOP ────────────────────────────────────────────────────────────────────

std::pair<Seed,Seed> getSeedsFromYolop(const cv::Mat& img_bgr)
{
    static Ort::Env            env(ORT_LOGGING_LEVEL_WARNING, "yolop");
    static Ort::SessionOptions opts;
    static Ort::Session        session(env, YOLOP_ONNX_PATH.c_str(), opts);

    const Seed dead = Seed{};
    constexpr int M = 320;
    const int h = img_bgr.rows, w = img_bgr.cols;

    // ── Letterbox ──
    const double scale = std::min(M * 1.0 / h, M * 1.0 / w);
    const int nw = static_cast<int>(std::round(w * scale));
    const int nh = static_cast<int>(std::round(h * scale));
    const int dw = (M - nw) / 2;
    const int dh = (M - nh) / 2;

    cv::Mat canvas(M, M, CV_8UC3, cv::Scalar(114, 114, 114));
    cv::Mat resized;
    cv::resize(img_bgr, resized, cv::Size(nw, nh));
    cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
    resized.copyTo(canvas(cv::Rect(dw, dh, nw, nh)));

    // ── Normalize → CHW float32 ──
    constexpr double mean[]   = {0.485, 0.456, 0.406};
    constexpr double stddev[] = {0.229, 0.224, 0.225};
    std::vector<float> inp(3 * M * M);
    for (int y = 0; y < M; ++y)
        for (int x = 0; x < M; ++x) {
            const cv::Vec3b px = canvas.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c)
                inp[c * M * M + y * M + x] =
                    static_cast<float>((px[c] / 255.0 - mean[c]) / stddev[c]);
        }

    // ── Inference ──
    const std::array<int64_t, 4> shape = {1, 3, M, M};
    auto mem    = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(
        mem, inp.data(), inp.size(), shape.data(), shape.size());

    const char* in_names[]  = {"images"};
    const char* out_names[] = {"lane_line_seg"};
    auto outputs = session.Run(Ort::RunOptions{nullptr},
                               in_names, &tensor, 1, out_names, 1);

    // ── 二值 mask：argmax over channels 0 and 1 ──
    const float* seg = outputs[0].GetTensorData<float>();
    const int    cs  = M * M;
    cv::Mat ll_mask(M, M, CV_8UC1);
    for (int i = 0; i < cs; ++i)
        ll_mask.data[i] = (seg[cs + i] > seg[i]) ? 255 : 0;

    // ── Unpad → resize to original ──
    ll_mask = ll_mask(cv::Rect(dw, dh, nw, nh)).clone();
    cv::resize(ll_mask, ll_mask, cv::Size(w, h), 0, 0, cv::INTER_NEAREST);

    // ── Seed 提取 ──
    if (cv::countNonZero(ll_mask) == 0) return {dead, dead};

    std::vector<cv::Point> pts;
    cv::findNonZero(ll_mask, pts);

    int left_col  = pts[0].x, right_col = pts[0].x;
    for (const auto& p : pts) {
        left_col  = std::min(left_col,  p.x);
        right_col = std::max(right_col, p.x);
    }

    auto makeSeed = [&](int col) -> Seed {
        int best_row = -1;
        for (const auto& p : pts)
            if (p.x == col) best_row = std::max(best_row, p.y);
        return {best_row, col, true, true, true};
    };

    return {makeSeed(left_col), makeSeed(right_col)};
}

// ── Prior-based seed 搜索 ─────────────────────────────────────────────────────

std::optional<Seed> findSeedFromPrior(const cv::Mat& edges,
                                      int prev_v, int prev_u,
                                      const cv::Matx33d& H_img_to_ground,
                                      int crop_y, bool left, double dx, double dy)
{
    const cv::Matx33d H_ground_to_img = H_img_to_ground.inv();
    const int h = edges.rows, w = edges.cols;

    auto [gx, gy] = imageToGround(prev_v, prev_u + crop_y, H_img_to_ground);

    // 地面搜索框 4 个角点 → 反投影到裁剪图
    const double corners[4][3] = {
        {gx - dx, gy - dy, 1.0}, {gx - dx, gy + dy, 1.0},
        {gx + dx, gy - dy, 1.0}, {gx + dx, gy + dy, 1.0},};

    double v_lo =  1e9, v_hi = -1e9, u_lo =  1e9, u_hi = -1e9;
    for (const auto& c : corners) {
        cv::Vec3d q = H_ground_to_img * cv::Vec3d(c[0], c[1], c[2]);
        q /= q[2];
        v_lo = std::min(v_lo, q[0]); v_hi = std::max(v_hi, q[0]);
        u_lo = std::min(u_lo, q[1] - crop_y);
        u_hi = std::max(u_hi, q[1] - crop_y);
    }

    const int ilo = std::max(0,     static_cast<int>(std::floor(v_lo)));
    const int ihi = std::min(w - 1, static_cast<int>(std::ceil (v_hi)));
    const int jlo = std::max(0,     static_cast<int>(std::floor(u_lo)));
    const int jhi = std::min(h - 1, static_cast<int>(std::ceil (u_hi)));

    if (ilo >= ihi || jlo >= jhi) return std::nullopt;

    cv::Mat roi = edges(cv::Rect(ilo, jlo, ihi - ilo + 1, jhi - jlo + 1));
    if (cv::countNonZero(roi) == 0) return std::nullopt;

    std::vector<cv::Point> whites;
    cv::findNonZero(roi, whites);

    // 最底行（最大 u），再取最右/最左列
    int max_u = -1;
    for (const auto& p : whites) max_u = std::max(max_u, p.y + jlo);

    int best_v = left ? -1 : INT_MAX;
    for (const auto& p : whites) {
        if (p.y + jlo == max_u) {
            const int vv = p.x + ilo;
            if (left)  best_v = std::max(best_v, vv);
            else        best_v = std::min(best_v, vv);
        }
    }

    return Seed{max_u, best_v, true, true, true};
}

// ── 滑窗生长追踪 ──────────────────────────────────────────────────────────────

ScanSeedResult scanSeedSearch(const cv::Mat& img, int win,
                              const cv::Matx33d& H_img_to_ground,
                              int crop_y, Seed left_seed, Seed right_seed,
                              int band, int gap)
{
    const int h   = img.rows - 1;
    const int w   = img.cols;
    const int mid = w / 2;
    const int r   = win / 2;

    // stop_u：上 1/4 图中心带内最低白色行
    const int col_lo = std::max(0, mid - band);
    const int col_hi = std::min(w - 1, mid + band);
    int stop_u = h / 4;
    for (int u = 0; u <= h / 4; ++u)
        for (int v = col_lo; v <= col_hi; ++v)
            if (img.at<uchar>(u, v) == 255) { stop_u = u; break; }

    struct Segment { int idx; std::vector<std::pair<int,int>> pts; double length_m; };

    SubSeed left_sub, right_sub;
    std::vector<Segment> left_segs, right_segs;
    int  left_idx = 0, right_idx = 0;
    bool left_done = false, right_done = false;

    auto saveSegment = [&](std::vector<Segment>& segs, const SubSeed& sub, int idx)
    {
        std::vector<std::pair<int,int>> pts;
        pts.insert(pts.end(), sub.up.begin(),   sub.up.end());
        pts.insert(pts.end(), sub.down.begin(), sub.down.end());

        double length_m = 0.0;
        if (pts.size() >= 2) {
            auto top = *std::min_element(pts.begin(), pts.end(),
                [](auto& a, auto& b){ return a.second < b.second; });
            auto bot = *std::max_element(pts.begin(), pts.end(),
                [](auto& a, auto& b){ return a.second < b.second; });
            auto [tx, ty] = imageToGround(top.first, top.second + crop_y, H_img_to_ground);
            auto [bx, by] = imageToGround(bot.first, bot.second + crop_y, H_img_to_ground);
            if (std::isfinite(tx) && std::isfinite(ty) &&
                std::isfinite(bx) && std::isfinite(by))
                length_m = std::hypot(bx - tx, by - ty);
        }
        segs.push_back({idx, std::move(pts), length_m});
    };

    for (int iter = 0; iter < h; ++iter) {

        // ── left ──
        if (left_seed.alive && !left_done) {
            findSubSeed(left_seed, left_sub, img, r, gap);

            if (!left_sub.up.empty() && left_sub.up.back().second <= stop_u) {
                left_done = true;
                saveSegment(left_segs, left_sub, left_idx);
            }
            if (!left_seed.alive && !left_done) {
                saveSegment(left_segs, left_sub, left_idx);
                ++left_idx;
                const int next_u = (!left_sub.up.empty()
                                    ? left_sub.up.back().second
                                    : left_seed.u) - 1;
                left_sub  = {};
                left_seed = findSeed(img, next_u, mid, true, &right_seed);
            }
        }

        // ── right ──
        if (right_seed.alive && !right_done) {
            findSubSeed(right_seed, right_sub, img, r, gap);

            if (!right_sub.up.empty() && right_sub.up.back().second <= stop_u) {
                right_done = true;
                saveSegment(right_segs, right_sub, right_idx);
            }
            if (!right_seed.alive && !right_done) {
                saveSegment(right_segs, right_sub, right_idx);
                ++right_idx;
                const int next_u = (!right_sub.up.empty()
                                    ? right_sub.up.back().second
                                    : right_seed.u) - 1;
                right_sub  = {};
                right_seed = findSeed(img, next_u, mid, false, &left_seed);
            }
        }

        if ((left_done || !left_seed.alive) && (right_done || !right_seed.alive)) break;
    }

    if (left_seed.alive  && !left_done)  saveSegment(left_segs,  left_sub,  left_idx);
    if (right_seed.alive && !right_done) saveSegment(right_segs, right_sub, right_idx);

    Segment empty{-1, {}, 0.0};
    auto bestOf = [&](std::vector<Segment>& segs) -> Segment& {
        if (segs.empty()) return empty;
        return *std::max_element(segs.begin(), segs.end(),
            [](auto& a, auto& b){ return a.length_m < b.length_m; });
    };
    Segment& best_left  = bestOf(left_segs);
    Segment& best_right = bestOf(right_segs);

    auto bottomSeed = [](const std::vector<std::pair<int,int>>& pts,
                         const Seed& fallback) -> Seed {
        if (pts.empty()) return fallback;
        auto it = std::max_element(pts.begin(), pts.end(),
            [](auto& a, auto& b){ return a.second < b.second; });
        return {it->second, it->first, true, true, true};
    };

    return {best_left.pts, best_right.pts,
            bottomSeed(best_left.pts,  left_seed),
            bottomSeed(best_right.pts, right_seed)};
}

// ── 投影与拟合 ────────────────────────────────────────────────────────────────

std::vector<std::pair<double,double>> projectPointsToGround(
    const std::vector<std::pair<int,int>>& pts,
    const cv::Matx33d& H, int crop_y, double x_min, double x_max)
{
    std::vector<std::pair<double,double>> result;
    result.reserve(pts.size());
    for (auto [v, u] : pts) {
        cv::Vec3d q = H * cv::Vec3d(v, u + crop_y, 1.0);
        q /= q[2];
        if (std::isfinite(q[0]) && std::isfinite(q[1]) && q[0] > x_min && q[0] < x_max)
            result.emplace_back(q[0], q[1]);
    }
    return result;
}

CubicModel fitLaneSpline(const std::vector<std::pair<double,double>>& veh_pts,
                         int min_pts, double lam)
{
    if (static_cast<int>(veh_pts.size()) < min_pts) return {};

    // Sort by x, deduplicate (average y for identical x)
    auto pts = veh_pts;
    std::sort(pts.begin(), pts.end());
    {
        std::vector<std::pair<double,double>> deduped;
        for (int i = 0; i < static_cast<int>(pts.size()); ) {
            int j = i; double sy = 0;
            while (j < static_cast<int>(pts.size()) && pts[j].first - pts[i].first < 1e-10)
                sy += pts[j++].second;
            deduped.emplace_back(pts[i].first, sy / (j - i));
            i = j;
        }
        pts = std::move(deduped);
    }
    const int n = static_cast<int>(pts.size());
    if (n < min_pts) return {};

    std::vector<double> x(n), y(n);
    for (int i = 0; i < n; ++i) { x[i] = pts[i].first; y[i] = pts[i].second; }

    std::vector<double> h(n - 1);
    for (int i = 0; i < n - 1; ++i) {
        h[i] = x[i + 1] - x[i];
        if (h[i] <= 0.0) return {};
    }

    // Degenerate: only 2 points → linear segment
    if (n == 2) {
        CubicModel r;
        r.knots = x;
        r.coeffs.resize(1);
        r.coeffs[0] = {0.0, 0.0, (y[1] - y[0]) / h[0], y[0]};
        r.x_min = x[0]; r.x_max = x[1]; r.valid = true;
        return r;
    }

    // ── Reinsch smoothing spline ──────────────────────────────────────────────
    // Minimize Σ(y_i - s_i)² + λ ∫f''² dx
    //
    // With Q ∈ ℝ^{(n-2)×n} (second-difference matrix) and
    //      R ∈ ℝ^{(n-2)×(n-2)} (tridiagonal, relates second derivs to divided diffs),
    // the interior second derivatives u satisfy:
    //   (R + λ Q Qᵀ) u = Q y          [pentadiagonal, symmetric, positive definite]
    // and the smoothed values are:
    //   s = y - λ Qᵀ u

    const int m = n - 2;  // number of interior knots

    cv::Mat Amat(m, m, CV_64F, cv::Scalar(0));
    cv::Mat bvec(m, 1, CV_64F);

    for (int i = 0; i < m; ++i) {
        const double hi  = h[i];
        const double hi1 = h[i + 1];
        const double ai  = 1.0 / hi;
        const double bi  = 1.0 / hi1;

        // Diagonal: R[i,i] + λ (QQᵀ)[i,i]
        Amat.at<double>(i, i) = (hi + hi1) / 3.0
                               + lam * (ai*ai + (ai + bi)*(ai + bi) + bi*bi);

        // RHS: (Qy)[i] = second difference of y
        bvec.at<double>(i, 0) = (y[i+2] - y[i+1]) / hi1 - (y[i+1] - y[i]) / hi;

        if (i < m - 1) {
            const double hi2 = h[i + 2];
            // Off-diagonal ±1: R[i,i+1] + λ (QQᵀ)[i,i+1]
            const double v = hi1 / 6.0
                            + lam * (-ai/hi1 - 2.0/(hi1*hi1) - 1.0/(hi1*hi2));
            Amat.at<double>(i,     i + 1) = v;
            Amat.at<double>(i + 1, i)     = v;
        }

        if (i < m - 2) {
            // Off-diagonal ±2: λ (QQᵀ)[i,i+2]
            const double hi2 = h[i + 2];
            const double v   = lam / (hi1 * hi2);
            Amat.at<double>(i,     i + 2) = v;
            Amat.at<double>(i + 2, i)     = v;
        }
    }

    cv::Mat uvec;
    if (!cv::solve(Amat, bvec, uvec, cv::DECOMP_CHOLESKY))
        if (!cv::solve(Amat, bvec, uvec, cv::DECOMP_SVD)) return {};

    // Second derivatives at all knots: natural BC → M[0]=M[n-1]=0
    std::vector<double> M(n, 0.0);
    for (int i = 0; i < m; ++i) M[i + 1] = uvec.at<double>(i, 0);

    // Recover smoothed values s = y - λ Qᵀu
    // (Qᵀu)[j] = contributions from rows i where Q[i,j]≠0: i∈{j, j-1, j-2}∩[0,m)
    std::vector<double> s(n);
    for (int j = 0; j < n; ++j) {
        double qt = 0.0;
        if (j < m)           qt +=  M[j + 1] / h[j];                       // i=j
        if (j >= 1 && j <= m) qt += M[j]     * (-1.0/h[j-1] - 1.0/h[j]);  // i=j-1
        if (j >= 2)           qt +=  M[j - 1] / h[j - 1];                  // i=j-2
        s[j] = y[j] - lam * qt;
    }

    // Build per-segment cubic coefficients
    // On [x[i], x[i+1]], f(t) = a·t³ + b·t² + c·t + d, t = x - x[i]
    CubicModel result;
    result.knots = x;
    result.coeffs.resize(n - 1);
    for (int i = 0; i < n - 1; ++i) {
        const double hi = h[i];
        result.coeffs[i][0] = (M[i+1] - M[i]) / (6.0 * hi);
        result.coeffs[i][1] = M[i] / 2.0;
        result.coeffs[i][2] = (s[i+1] - s[i]) / hi - hi * (2.0*M[i] + M[i+1]) / 6.0;
        result.coeffs[i][3] = s[i];
    }
    result.x_min = x[0];
    result.x_max = x[n - 1];
    result.valid  = true;
    return result;
}

// ── 车道中心线辅助 ───────────────────────────────────────────────────────────
namespace {
// 将一条 CubicModel 曲线叠画到已有图像上（地面坐标 → 裁剪图坐标）
void drawOneModel(cv::Mat& vis, const CubicModel& model,
                  cv::Scalar color, int crop_y, int sample_n = 200)
{
    if (!model.valid) return;
    const int h = vis.rows, w = vis.cols;
    std::optional<cv::Point> prev;
    for (int i = 0; i < sample_n; ++i) {
        const double x = model.x_min + (model.x_max - model.x_min) * i / (sample_n - 1.0);
        const double y = model(x);
        cv::Vec3d q = H_GROUND_TO_IMG * cv::Vec3d(x, y, 1.0);
        if (std::abs(q[2]) < 1e-9) { prev.reset(); continue; }
        const int vi = static_cast<int>(std::round(q[0] / q[2]));
        const int ui = static_cast<int>(std::round(q[1] / q[2])) - crop_y;
        if (vi >= 0 && vi < w && ui >= 0 && ui < h) {
            const cv::Point pt(vi, ui);
            if (prev) cv::line(vis, *prev, pt, color, 2);
            prev = pt;
        } else {
            prev.reset();
        }
    }
}
}  // anonymous namespace

// ── 可视化 ────────────────────────────────────────────────────────────────────

cv::Mat drawFittedCurves(const cv::Mat& img,
                         const std::vector<std::pair<int,int>>& left_pts,
                         const std::vector<std::pair<int,int>>& right_pts,
                         const CubicModel& left_model,
                         const CubicModel& right_model,
                         const std::vector<std::pair<double,double>>& left_veh_pts,
                         const std::vector<std::pair<double,double>>& right_veh_pts,
                         int crop_y, int sample_n, double fb_x_min, double fb_x_max)
{
    cv::Mat vis;
    if (img.channels() == 1)
        cv::cvtColor(img, vis, cv::COLOR_GRAY2BGR);
    else
        vis = img.clone();

    const int h = vis.rows, w = vis.cols;

    for (auto [v, u] : left_pts)
        if (u >= 0 && u < h && v >= 0 && v < w) vis.at<cv::Vec3b>(u, v) = {0, 255, 0};
    for (auto [v, u] : right_pts)
        if (u >= 0 && u < h && v >= 0 && v < w) vis.at<cv::Vec3b>(u, v) = {0, 0, 255};

    auto projectToCropped = [&](double x, double y) -> std::optional<cv::Point> {
        cv::Vec3d q = H_GROUND_TO_IMG * cv::Vec3d(x, y, 1.0);
        if (std::abs(q[2]) < 1e-9) return std::nullopt;
        const int vi = static_cast<int>(std::round(q[0] / q[2]));
        const int ui = static_cast<int>(std::round(q[1] / q[2])) - crop_y;
        return cv::Point(vi, ui);
    };

    auto drawPoly = [&](const CubicModel& model,
                        const std::vector<std::pair<double,double>>& veh,
                        cv::Scalar color)
    {
        if (!model.valid) return;
        double x_min, x_max;
        if (!veh.empty()) {
            x_min = x_max = veh[0].first;
            for (auto& [x, _] : veh) { x_min = std::min(x_min, x); x_max = std::max(x_max, x); }
        } else {
            x_min = fb_x_min; x_max = fb_x_max;
        }
        std::optional<cv::Point> prev;
        for (int i = 0; i < sample_n; ++i) {
            const double x  = x_min + (x_max - x_min) * i / (sample_n - 1.0);
            const double y  = model(x);
            auto         pt = projectToCropped(x, y);
            if (!pt) { prev.reset(); continue; }
            if (pt->x >= 0 && pt->x < w && pt->y >= 0 && pt->y < h) {
                if (prev) cv::line(vis, *prev, *pt, color, 2);
                prev = pt;
            } else {
                prev.reset();
            }
        }
    };

    drawPoly(left_model,  left_veh_pts,  cv::Scalar(0, 255, 0));
    drawPoly(right_model, right_veh_pts, cv::Scalar(0, 0, 255));
    return vis;
}

cv::Mat drawPointsColor(const cv::Mat& gray,
                        const std::vector<std::pair<int,int>>& left_pts,
                        const std::vector<std::pair<int,int>>& right_pts,
                        const std::vector<std::pair<int,int>>& dash_pts)
{
    cv::Mat vis;
    cv::cvtColor(gray, vis, cv::COLOR_GRAY2BGR);
    for (auto [v, u] : left_pts)  vis.at<cv::Vec3b>(u, v) = {0, 255, 0};
    for (auto [v, u] : right_pts) vis.at<cv::Vec3b>(u, v) = {0, 0, 255};
    for (auto [v, u] : dash_pts)  vis.at<cv::Vec3b>(u, v) = {255, 0, 0};
    return vis;
}

// ── 完整单帧流水线 ────────────────────────────────────────────────────────────

ProcessFrameResult processFrame(const cv::Mat& img_bgr,
                                const Seed& prev_left_seed,
                                const Seed& prev_right_seed,
                                const LaneDetectorParams& cam,
                                const LaneAlgoParams& algo)
{
    ProcessFrameResult result;
    if (img_bgr.empty()) {
        result.left_seed  = prev_left_seed;
        result.right_seed = prev_right_seed;
        result.skipped    = true;
        return result;
    }

    cv::Mat img_ud   = undistortImage(img_bgr, cam);
    cv::Mat img_c    = cropROI(img_ud, algo.crop_ratio);
    const int crop_y = img_ud.rows - img_c.rows;
    cv::Mat gray     = toGray(img_c);
    cv::Mat edges    = applyCanny(gray, algo.canny_low, algo.canny_high,
                                  algo.gaussian_ksize, algo.gaussian_sigma,
                                  algo.sobel_ksize);
    edges            = closeEdges(edges, algo.close_ksize);

    // ── Seed 决策：forced YOLOP → prior → optional YOLOP → 跳帧 ──
    std::optional<Seed> left_seed, right_seed;

    if (algo.force_yolop_seed) {
        auto [yl, yr] = getSeedsFromYolop(img_c);
        left_seed  = yl.alive ? std::optional<Seed>(yl) : std::nullopt;
        right_seed = yr.alive ? std::optional<Seed>(yr) : std::nullopt;
    }

    if (!left_seed && prev_left_seed.alive)
        left_seed = findSeedFromPrior(edges,
                                      prev_left_seed.v, prev_left_seed.u,
                                      H_IMG_TO_GROUND, crop_y, true,
                                      algo.prior_dx, algo.prior_dy);
    if (!right_seed && prev_right_seed.alive)
        right_seed = findSeedFromPrior(edges,
                                       prev_right_seed.v, prev_right_seed.u,
                                       H_IMG_TO_GROUND, crop_y, false,
                                       algo.prior_dx, algo.prior_dy);

    if (algo.enable_yolop_seed && !algo.force_yolop_seed && (!left_seed || !right_seed)) {
        auto [yl, yr] = getSeedsFromYolop(img_c);
        if (!left_seed)  left_seed  = yl.alive ? std::optional<Seed>(yl) : std::nullopt;
        if (!right_seed) right_seed = yr.alive ? std::optional<Seed>(yr) : std::nullopt;
    }

    if (!left_seed && !right_seed) {
        result.left_seed  = prev_left_seed;
        result.right_seed = prev_right_seed;
        result.skipped    = true;
        return result;
    }

    const Seed ls = left_seed.value_or(Seed{});
    const Seed rs = right_seed.value_or(Seed{});

    // ── 滑窗生长 ──
    auto res = scanSeedSearch(edges, algo.scan_win, H_IMG_TO_GROUND, crop_y,
                              ls, rs, algo.scan_band, algo.subseed_gap);

    // ── 投影原始点到地面坐标（按 x 排序供后续插值） ──
    auto left_veh  = projectPointsToGround(res.left_pts,  H_IMG_TO_GROUND,
                                           crop_y, algo.ground_x_min, algo.ground_x_max);
    auto right_veh = projectPointsToGround(res.right_pts, H_IMG_TO_GROUND,
                                           crop_y, algo.ground_x_min, algo.ground_x_max);
    std::sort(left_veh.begin(),  left_veh.end());
    std::sort(right_veh.begin(), right_veh.end());

    // ── 拟合道路边界 ──
    result.left_boundary  = fitLaneSpline(left_veh,  algo.min_fit_pts, algo.spline_lambda);
    result.right_boundary = fitLaneSpline(right_veh, algo.min_fit_pts, algo.spline_lambda);

    // ── 派生分隔线和车道中心线（直接用原始投影点，线性插值对齐 x） ──
    if (!left_veh.empty() && !right_veh.empty()) {
        // 在某一排序点集中按 x 线性插值
        auto lerpAt = [](const std::vector<std::pair<double,double>>& pts, double x) {
            if (x <= pts.front().first) return pts.front().second;
            if (x >= pts.back().first)  return pts.back().second;
            const auto it = std::lower_bound(pts.begin(), pts.end(), x,
                [](const auto& p, double v){ return p.first < v; });
            const auto pr = std::prev(it);
            const double t = (x - pr->first) / (it->first - pr->first);
            return pr->second + t * (it->second - pr->second);
        };

        // 合并两侧所有 x 值作为公共轴（取并集）
        std::vector<double> xs;
        xs.reserve(left_veh.size() + right_veh.size());
        for (auto& p : left_veh)  xs.push_back(p.first);
        for (auto& p : right_veh) xs.push_back(p.first);
        std::sort(xs.begin(), xs.end());
        xs.erase(std::unique(xs.begin(), xs.end()), xs.end());

        std::vector<std::pair<double,double>> valid_x_widths;
        valid_x_widths.reserve(xs.size());
        for (double x : xs) {
            const double yl = lerpAt(left_veh,  x);
            const double yr = lerpAt(right_veh, x);
            const double width = std::abs(yl - yr);
            if (width >= algo.min_lane_width_m && width <= algo.max_lane_width_m) {
                valid_x_widths.emplace_back(x, width);
            }
        }

        const bool lane_pair_valid =
            static_cast<int>(valid_x_widths.size()) >= algo.min_fit_pts &&
            static_cast<double>(valid_x_widths.size()) >= 0.60 * static_cast<double>(xs.size());

        std::vector<std::pair<double,double>> div_pts, lc_pts, rc_pts;
        if (lane_pair_valid) {
            div_pts.reserve(valid_x_widths.size());
            lc_pts.reserve(valid_x_widths.size());
            rc_pts.reserve(valid_x_widths.size());
            for (const auto& [x, width] : valid_x_widths) {
                (void)width;
                const double yl = lerpAt(left_veh,  x);
                const double yr = lerpAt(right_veh, x);
                div_pts.emplace_back(x, 0.50*yl + 0.50*yr);
                lc_pts.emplace_back( x, 0.75*yl + 0.25*yr);
                rc_pts.emplace_back( x, 0.25*yl + 0.75*yr);
            }
        } else if (static_cast<int>(right_veh.size()) >= algo.min_fit_pts) {
            // In tight turns the left boundary can disappear and both detections collapse
            // toward the right-side marking. Keep driving by reconstructing the lane
            // geometry from the observed right boundary instead of publishing no path.
            div_pts.reserve(right_veh.size());
            lc_pts.reserve(right_veh.size());
            rc_pts.reserve(right_veh.size());
            const double lane_width = algo.expected_lane_width_m;
            for (const auto& [x, yr] : right_veh) {
                div_pts.emplace_back(x, yr + lane_width);
                lc_pts.emplace_back( x, yr + 1.5 * lane_width);
                rc_pts.emplace_back( x, yr + 0.5 * lane_width);
            }
        }

        result.divider           = fitLaneSpline(div_pts, algo.min_fit_pts, algo.spline_lambda);
        result.left_lane_center  = fitLaneSpline(lc_pts,  algo.min_fit_pts, algo.spline_lambda);
        result.right_lane_center = fitLaneSpline(rc_pts,  algo.min_fit_pts, algo.spline_lambda);
    }

    // ── 当前车道判断（y>0 为左方向） ──
    if (result.left_boundary.valid && result.right_boundary.valid) {
        const double x_eval   = std::max(result.left_boundary.x_min,
                                         result.right_boundary.x_min) + 0.5;
        const double divider_y = (result.left_boundary(x_eval) +
                                  result.right_boundary(x_eval)) / 2.0;
        result.current_lane = (divider_y > 0.0) ? 1 : 0;  // 1=右车道, 0=左车道
    }

    result.edges_vis   = edges;
    result.left_seed   = res.out_left_seed;
    result.right_seed  = res.out_right_seed;
    return result;
}

// ── IPM 投影 ──────────────────────────────────────────────────────────────────

namespace {

cv::Matx33d metricToCanvas(const LaneCanvasParams& p)
{
    const double s = 1.0 / p.meters_per_pixel;
    return cv::Matx33d(
        0.0, -s, p.y_max_m * s,
        -s,  0.0, p.x_max_m * s,
        0.0,  0.0, 1.0);
}

cv::Size canvasSize(const LaneCanvasParams& p)
{
    return cv::Size(
        static_cast<int>((p.y_max_m - p.y_min_m) / p.meters_per_pixel),
        static_cast<int>((p.x_max_m - p.x_min_m) / p.meters_per_pixel));
}

}  // namespace

cv::Mat projectImagePointsToRear(const cv::Mat& image,
                                 const LaneCanvasParams& canvas_params)
{
    const cv::Matx33d H = metricToCanvas(canvas_params) * H_IMG_TO_GROUND;
    cv::Mat out;
    cv::warpPerspective(image, out, H, canvasSize(canvas_params));
    return out;
}

cv::Mat transformRearPointsToMap(const cv::Mat& rear_image,
                                 const cv::Matx33d& r_map_rear,
                                 const cv::Vec3d& t_map_rear,
                                 double rear_ground_z_m,
                                 const LaneCanvasParams& rear_canvas,
                                 const LaneCanvasParams& map_canvas)
{
    const cv::Matx33d rear_to_map(
        r_map_rear(0,0), r_map_rear(0,1), r_map_rear(0,2)*rear_ground_z_m + t_map_rear[0],
        r_map_rear(1,0), r_map_rear(1,1), r_map_rear(1,2)*rear_ground_z_m + t_map_rear[1],
        0.0, 0.0, 1.0);
    const cv::Matx33d H =
        metricToCanvas(map_canvas) * rear_to_map * metricToCanvas(rear_canvas).inv();
    cv::Mat out;
    cv::warpPerspective(rear_image, out, H, canvasSize(map_canvas));
    return out;
}

}  // namespace kal_perception

#ifdef LANE_DETECTOR_DEMO
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>

int main()
{
    const std::string images_dir =
        "exports/mybag0519_topics/"
        "camera_front__color__image_raw__compressed/images";
    const std::string output_dir =
        "output/batch_cpp";

    std::filesystem::create_directories(output_dir);

    kal_perception::Seed left_seed, right_seed;

    for (int i = 0; i < 150; ++i) {
        std::ostringstream oss;
        oss << images_dir << "/frame_" << std::setw(6) << std::setfill('0') << i << ".jpg";

        cv::Mat img = cv::imread(oss.str());

        auto result = kal_perception::processFrame(img, left_seed, right_seed);

        if (!result.skipped) {
            left_seed  = result.left_seed;
            right_seed = result.right_seed;

            std::ostringstream base;
            base << output_dir << "/frame_" << std::setw(6) << std::setfill('0') << i;
            cv::imwrite(base.str() + "_edges.png", result.edges_vis);
        }

        std::printf("[%3d/150] frame_%06d.jpg%s\r",
                    i + 1, i, result.skipped ? " [skip]" : "      ");
        std::fflush(stdout);
    }

    std::printf("\ndone. saved to: %s\n", output_dir.c_str());
    return 0;
}
#endif  // LANE_DETECTOR_DEMO
