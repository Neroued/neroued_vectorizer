#include "detail/thread_pool.h"
#include "detail/types.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

std::vector<double> BuildBilateralLut(double color_sigma) {
    constexpr size_t kMaxDist2 = 3u * 255u * 255u;
    std::vector<double> lut(kMaxDist2 + 1);
    const double inv_s2 = 1.0 / (color_sigma * color_sigma);
    for (size_t d2 = 0; d2 <= kMaxDist2; ++d2) {
        const double denom = 1.0 + static_cast<double>(d2) * inv_s2;
        lut[d2]            = 1.0 / (denom * denom);
    }
    return lut;
}

cv::Mat BilateralPass(const cv::Mat& src, bool along_rows, const std::vector<double>& lut) {
    const int w = src.cols, h = src.rows;
    cv::Mat dst(h, w, CV_8UC4);

    ParallelChunks(
        static_cast<size_t>(h), std::max<size_t>(1, 65536 / std::max(w, 1)),
        [&](size_t y_begin, size_t y_end) {
            for (int y = static_cast<int>(y_begin); y < static_cast<int>(y_end); ++y) {
                const auto* cur = src.ptr<cv::Vec4b>(y);
                const auto* up  = y > 0 ? src.ptr<cv::Vec4b>(y - 1) : nullptr;
                const auto* dn  = y + 1 < h ? src.ptr<cv::Vec4b>(y + 1) : nullptr;
                auto* out       = dst.ptr<cv::Vec4b>(y);

                for (int x = 0; x < w; ++x) {
                    const auto& p = cur[x];
                    if (p[3] < 128) {
                        out[x] = p;
                        continue;
                    }
                    double s0 = p[0], s1 = p[1], s2 = p[2], wt_sum = 1.0;
                    auto accum = [&](const cv::Vec4b* q) {
                        if (!q || (*q)[3] < 128) return;
                        const int d0    = static_cast<int>((*q)[0]) - static_cast<int>(p[0]);
                        const int d1    = static_cast<int>((*q)[1]) - static_cast<int>(p[1]);
                        const int d2    = static_cast<int>((*q)[2]) - static_cast<int>(p[2]);
                        const double wt = lut[static_cast<size_t>(d0 * d0 + d1 * d1 + d2 * d2)];
                        s0 += wt * (*q)[0];
                        s1 += wt * (*q)[1];
                        s2 += wt * (*q)[2];
                        wt_sum += wt;
                    };
                    if (along_rows) {
                        if (x > 0) accum(&cur[x - 1]);
                        if (x + 1 < w) accum(&cur[x + 1]);
                    } else {
                        if (up) accum(&up[x]);
                        if (dn) accum(&dn[x]);
                    }
                    const double inv = 1.0 / wt_sum;
                    out[x]           = {static_cast<uint8_t>(
                                  std::clamp<int>(static_cast<int>(s0 * inv + 0.5), 0, 255)),
                                        static_cast<uint8_t>(
                                  std::clamp<int>(static_cast<int>(s1 * inv + 0.5), 0, 255)),
                                        static_cast<uint8_t>(
                                  std::clamp<int>(static_cast<int>(s2 * inv + 0.5), 0, 255)),
                                        p[3]};
                }
            }
        });
    return dst;
}

} // namespace

cv::Mat BilateralSmooth(const cv::Mat& src_rgba8, int passes, double color_sigma) {
    if (src_rgba8.empty() || passes <= 0) return src_rgba8.clone();
    const auto lut = BuildBilateralLut(color_sigma);
    cv::Mat cur    = src_rgba8.clone();
    for (int i = 0; i < passes; ++i) {
        cur = BilateralPass(cur, true, lut);
        cur = BilateralPass(cur, false, lut);
    }
    return cur;
}

std::vector<uint8_t> ComputeOwnColorMask(const cv::Mat& rgba8, const std::vector<uint8_t>* mask) {
    const int w = rgba8.cols, h = rgba8.rows;
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<uint8_t> own(n, 0);
    if (w == 0 || h == 0) return own;

    auto active = [&](int x, int y) -> bool {
        if (x < 0 || y < 0 || x >= w || y >= h) return false;
        const size_t idx = static_cast<size_t>(y) * w + x;
        if (mask && (*mask)[idx] == 0) return false;
        return rgba8.at<cv::Vec4b>(y, x)[3] >= 128;
    };

    constexpr std::array<std::pair<int, int>, 4> kDirs{{{1, 0}, {0, 1}, {1, 1}, {1, -1}}};

    ParallelChunks(static_cast<size_t>(h), std::max<size_t>(1, 65536 / std::max(w, 1)),
                   [&](size_t y_begin, size_t y_end) {
                       for (int y = static_cast<int>(y_begin); y < static_cast<int>(y_end); ++y) {
                           for (int x = 0; x < w; ++x) {
                               const size_t idx = static_cast<size_t>(y) * w + x;
                               if (!active(x, y)) continue;
                               const auto& p   = rgba8.at<cv::Vec4b>(y, x);
                               const double pr = p[0], pg = p[1], pb = p[2];
                               bool is_blend = false;
                               for (const auto& [dx, dy] : kDirs) {
                                   if (!active(x - dx, y - dy) || !active(x + dx, y + dy)) continue;
                                   const auto& a     = rgba8.at<cv::Vec4b>(y - dy, x - dx);
                                   const auto& b     = rgba8.at<cv::Vec4b>(y + dy, x + dx);
                                   const double dr   = static_cast<double>(b[0]) - a[0];
                                   const double dg   = static_cast<double>(b[1]) - a[1];
                                   const double db   = static_cast<double>(b[2]) - a[2];
                                   const double len2 = dr * dr + dg * dg + db * db;
                                   if (len2 <= 400.0) continue; // neighbors differ by <= 20 levels
                                   const double t =
                                       ((pr - a[0]) * dr + (pg - a[1]) * dg + (pb - a[2]) * db) /
                                       len2;
                                   if (t <= 0.06 || t >= 0.94) continue;
                                   const double or0  = pr - a[0] - t * dr;
                                   const double og0  = pg - a[1] - t * dg;
                                   const double ob0  = pb - a[2] - t * db;
                                   const double off2 = or0 * or0 + og0 * og0 + ob0 * ob0;
                                   if (off2 < len2 / 16.0) {
                                       is_blend = true;
                                       break;
                                   }
                               }
                               own[idx] = is_blend ? 0 : 1;
                           }
                       }
                   });
    return own;
}

cv::Mat NormalizePaperIllumination(const cv::Mat& src_rgba8) {
    const int w = src_rgba8.cols, h = src_rgba8.rows;
    if (w < 32 || h < 32) return src_rgba8.clone();

    cv::Mat gray(h, w, CV_8U);
    for (int y = 0; y < h; ++y) {
        const auto* row = src_rgba8.ptr<cv::Vec4b>(y);
        auto* g         = gray.ptr<uint8_t>(y);
        for (int x = 0; x < w; ++x)
            g[x] = row[x][3] >= 128 ? LumaU8(row[x][0], row[x][1], row[x][2]) : 255;
    }

    // Estimate smooth paper background via downsampled morphological closing + Gaussian blur.
    const int ds = std::max(1, std::min(w, h) / 64);
    const int sw = std::max(8, w / ds);
    const int sh = std::max(8, h / ds);
    cv::Mat small_gray, closed, bg_small, bg;
    cv::resize(gray, small_gray, {sw, sh}, 0, 0, cv::INTER_AREA);
    const int ksz = std::max(5, (std::min(sw, sh) / 6) | 1);
    const auto k  = cv::getStructuringElement(cv::MORPH_ELLIPSE, {ksz, ksz});
    cv::morphologyEx(small_gray, closed, cv::MORPH_CLOSE, k);
    cv::GaussianBlur(closed, bg_small, {0, 0}, std::max(2.0, ksz * 0.4), 0.0, cv::BORDER_REPLICATE);
    cv::resize(bg_small, bg, {w, h}, 0, 0, cv::INTER_LINEAR);

    // Only apply illumination normalization when the paper actually has uneven lighting
    // (paper range > 18 levels across the page and minimum paper brightness > 110).
    double min_bg = 255.0, max_bg = 0.0;
    cv::minMaxLoc(bg, &min_bg, &max_bg);
    if (max_bg - min_bg < 18.0 || min_bg < 110.0) return src_rgba8.clone();

    cv::Mat dst = src_rgba8.clone();
    for (int y = 0; y < h; ++y) {
        const auto* srow = src_rgba8.ptr<cv::Vec4b>(y);
        const auto* brow = bg.ptr<uint8_t>(y);
        auto* drow       = dst.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            if (srow[x][3] < 128) continue;
            const double scale = 255.0 / std::max(static_cast<double>(brow[x]), 64.0);
            for (int c = 0; c < 3; ++c) {
                const int v = static_cast<int>(std::lround(srow[x][c] * scale));
                drow[x][c]  = static_cast<uint8_t>(std::clamp(v, 0, 255));
            }
        }
    }
    return dst;
}

} // namespace neroued::vectorizer::detail
