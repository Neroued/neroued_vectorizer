#include "detail/thread_pool.h"
#include "detail/types.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

constexpr int kMaxNeighborStep  = 8;
constexpr size_t kMinGradPixels = 256;
constexpr double kMinGradLen    = 14.0;
constexpr double kMinColorSpan  = 20.0; // out of 255
constexpr int kMaxStops         = 8;
constexpr double kMinStopGap    = 0.07;
constexpr double kStopTol       = 2.0;  // out of 255
constexpr double kGrowTol       = 10.0; // out of 255

inline std::array<double, 3> SampleRgb255(const ImageData& img, int idx, bool grayscale) {
    const auto p = img.WorkPixel(idx);
    if (grayscale) {
        const double g = LumaD({p[0], p[1], p[2]}) * 255.0;
        return {g, g, g};
    }
    return {p[0] * 255.0, p[1] * 255.0, p[2] * 255.0};
}

inline bool IsOpaqueEnough(const ImageData& img, int idx) {
    const uint8_t a = img.rgba8.at<cv::Vec4b>(idx / img.width, idx % img.width)[3];
    return img.alpha_kind == AlphaKind::Translucent ? (a >= 1) : (a >= 128);
}

bool FitStops1D(const std::vector<std::pair<double, std::array<double, 3>>>& samples, Paint& paint,
                std::vector<double> offsets) {
    const int n = static_cast<int>(offsets.size());
    if (n < 2) return false;
    std::sort(offsets.begin(), offsets.end());
    offsets.front() = 0.0;
    offsets.back()  = 1.0;

    cv::Mat mat = cv::Mat::zeros(n, n, CV_64F);
    cv::Mat rhs = cv::Mat::zeros(n, 3, CV_64F);
    for (const auto& [t_raw, c] : samples) {
        const double t = std::clamp(t_raw, 0.0, 1.0);
        int i          = 0;
        while (i + 2 < n && offsets[i + 1] < t) ++i;
        const double span = std::max(1e-9, offsets[i + 1] - offsets[i]);
        const double u    = std::clamp((t - offsets[i]) / span, 0.0, 1.0);
        const double a = 1.0 - u, b = u;
        mat.at<double>(i, i) += a * a;
        mat.at<double>(i, i + 1) += a * b;
        mat.at<double>(i + 1, i) += a * b;
        mat.at<double>(i + 1, i + 1) += b * b;
        for (int ch = 0; ch < 3; ++ch) {
            rhs.at<double>(i, ch) += a * c[ch];
            rhs.at<double>(i + 1, ch) += b * c[ch];
        }
    }
    for (int i = 0; i < n; ++i) mat.at<double>(i, i) += 1e-8;
    cv::Mat sol;
    if (!cv::solve(mat, rhs, sol, cv::DECOMP_CHOLESKY)) return false;

    paint.stops.clear();
    paint.stops.reserve(n);
    for (int i = 0; i < n; ++i) {
        Color3 col;
        for (int ch = 0; ch < 3; ++ch)
            col[ch] = std::clamp(sol.at<double>(i, ch) / 255.0, 0.0, 1.0);
        paint.stops.push_back({offsets[i], col, 1.0});
    }
    return true;
}

/// Verify that a candidate gradient explains substantial bulk color variation (not a flat region
/// with a tiny rim halo or JPEG ringing artifact).
bool PassesGradientVarianceCheck(const ImageData& img, const std::vector<int>& part,
                                 const Paint& paint, bool grayscale) {
    if (part.size() < kMinGradPixels) return false;
    const int w = img.width;
    std::array<double, 3> mean{};
    for (int idx : part) {
        const auto c = SampleRgb255(img, idx, grayscale);
        for (int ch = 0; ch < 3; ++ch) mean[ch] += c[ch];
    }
    const double inv_n = 1.0 / static_cast<double>(part.size());
    for (double& m : mean) m *= inv_n;

    double sse_flat = 0.0, sse_grad = 0.0;
    std::array<std::vector<float>, 3> pred_vals;
    const size_t stride = std::max<size_t>(1, part.size() / 2048);
    for (int ch = 0; ch < 3; ++ch) pred_vals[ch].reserve(part.size() / stride + 1);

    for (size_t i = 0; i < part.size(); ++i) {
        const int idx = part[i];
        const auto c  = SampleRgb255(img, idx, grayscale);
        const auto g  = paint.At({(idx % w) + 0.5, (idx / w) + 0.5});
        for (int ch = 0; ch < 3; ++ch) {
            const double df = c[ch] - mean[ch];
            const double dg = c[ch] - g[ch] * 255.0;
            sse_flat += df * df;
            sse_grad += dg * dg;
            if (i % stride == 0) pred_vals[ch].push_back(static_cast<float>(g[ch] * 255.0));
        }
    }
    const double rms_flat = std::sqrt(sse_flat / (3.0 * static_cast<double>(part.size())));
    const double rms_grad = std::sqrt(sse_grad / (3.0 * static_cast<double>(part.size())));
    if (rms_flat < 6.0 || rms_grad > 0.38 * rms_flat) return false;

    double bulk_span = 0.0;
    for (int ch = 0; ch < 3; ++ch) {
        auto& v = pred_vals[ch];
        if (v.size() < 10) continue;
        const size_t i10 = v.size() / 10;
        const size_t i90 = (v.size() * 9) / 10;
        std::nth_element(v.begin(), v.begin() + i10, v.end());
        const double p10 = v[i10];
        std::nth_element(v.begin(), v.begin() + i90, v.end());
        const double p90 = v[i90];
        bulk_span        = std::max(bulk_span, p90 - p10);
    }
    return bulk_span >= 14.0;
}

bool TryFitLinearGradient(const ImageData& img, const std::vector<int>& core,
                          const std::vector<int>& all, int rim, bool grayscale, Paint& out_paint,
                          std::vector<int>& out_members) {
    const int w    = img.width;
    const double n = static_cast<double>(core.size());
    if (n < 64.0) return false;

    Point middle(0.0, 0.0);
    std::array<double, 3> mean{};
    for (int idx : core) {
        middle.x += (idx % w) + 0.5;
        middle.y += (idx / w) + 0.5;
        const auto c = SampleRgb255(img, idx, grayscale);
        for (int k = 0; k < 3; ++k) mean[k] += c[k];
    }
    middle.x /= n;
    middle.y /= n;
    for (double& m : mean) m /= n;

    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    std::array<double, 3> scx{}, scy{};
    for (int idx : core) {
        const double dx = (idx % w) + 0.5 - middle.x;
        const double dy = (idx / w) + 0.5 - middle.y;
        const auto c    = SampleRgb255(img, idx, grayscale);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        for (int k = 0; k < 3; ++k) {
            scx[k] += dx * (c[k] - mean[k]);
            scy[k] += dy * (c[k] - mean[k]);
        }
    }
    const double det = sxx * syy - sxy * sxy;
    if (!std::isfinite(det) || det <= 1e-6 * sxx * syy) return false;

    double mxx = 0.0, mxy = 0.0, myy = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double gx = (scx[k] * syy - scy[k] * sxy) / det;
        const double gy = (scy[k] * sxx - scx[k] * sxy) / det;
        mxx += gx * gx;
        mxy += gx * gy;
        myy += gy * gy;
    }
    const double spread = std::hypot(0.5 * (mxx - myy), mxy);
    const double major  = 0.5 * (mxx + myy) + spread;
    const double minor  = 0.5 * (mxx + myy) - spread;
    if (major <= 1e-8 || minor > 0.03 * major) return false;

    const double angle = 0.5 * std::atan2(2.0 * mxy, mxx - myy);
    const Vec2 dir(std::cos(angle), std::sin(angle));

    auto along = [&](int idx) {
        return ((idx % w) + 0.5 - middle.x) * dir.x + ((idx / w) + 0.5 - middle.y) * dir.y;
    };

    double t0 = std::numeric_limits<double>::infinity();
    double t1 = -t0;
    for (int idx : core) {
        const double t = along(idx);
        t0             = std::min(t0, t - 0.5);
        t1             = std::max(t1, t + 0.5);
    }
    const double length = t1 - t0;
    if (length < kMinGradLen || length > 1e6) return false;

    const int num_bins = std::max(2, static_cast<int>(std::ceil(length)));

    struct BinAcc {
        std::array<double, 3> c{};
        double w = 0.0, t = 0.0;
    };

    std::vector<BinAcc> bins(num_bins);
    for (int idx : core) {
        const double t = along(idx) - t0;
        const int b    = std::clamp(static_cast<int>(t), 0, num_bins - 1);
        const auto c   = SampleRgb255(img, idx, grayscale);
        for (int k = 0; k < 3; ++k) bins[b].c[k] += c[k];
        bins[b].w += 1.0;
        bins[b].t += t;
    }

    std::vector<std::pair<double, std::array<double, 3>>> curve;
    curve.reserve(num_bins);
    for (const auto& b : bins) {
        if (b.w <= 0.0) continue;
        curve.push_back({b.t / b.w / length, {b.c[0] / b.w, b.c[1] / b.w, b.c[2] / b.w}});
    }
    if (curve.size() < 2) return false;

    // Greedy worst-error stop selection
    std::vector<size_t> keep{0, curve.size() - 1};
    for (;;) {
        double worst_err = kStopTol;
        size_t worst_j   = 0;
        for (size_t s = 0; s + 1 < keep.size(); ++s) {
            const size_t ia = keep[s], ib = keep[s + 1];
            const auto& [ta, ca] = curve[ia];
            const auto& [tb, cb] = curve[ib];
            const double span    = std::max(1e-9, tb - ta);
            for (size_t j = ia + 1; j < ib; ++j) {
                const double u = (curve[j].first - ta) / span;
                double off     = 0.0;
                for (int ch = 0; ch < 3; ++ch)
                    off = std::max(
                        off, std::abs(curve[j].second[ch] - (ca[ch] + (cb[ch] - ca[ch]) * u)));
                if (off > worst_err) {
                    worst_err = off;
                    worst_j   = j;
                }
            }
        }
        if (worst_j == 0) break;
        if (keep.size() >= static_cast<size_t>(4 * kMaxStops)) return false;
        keep.push_back(worst_j);
        std::sort(keep.begin(), keep.end());
    }

    // Merge close stops; reject sharp edge masquerading as ramp
    std::vector<std::pair<double, std::array<double, 3>>> stops;
    for (size_t j : keep) {
        const auto& pt = curve[j];
        if (!stops.empty() && pt.first - stops.back().first < kMinStopGap) {
            for (int ch = 0; ch < 3; ++ch)
                if (std::abs(pt.second[ch] - stops.back().second[ch]) >= kMinColorSpan)
                    return false;
            stops.back().first = 0.5 * (stops.back().first + pt.first);
            for (int ch = 0; ch < 3; ++ch)
                stops.back().second[ch] = 0.5 * (stops.back().second[ch] + pt.second[ch]);
        } else {
            stops.push_back(pt);
        }
    }
    if (stops.size() < 2 || stops.size() > static_cast<size_t>(kMaxStops)) return false;

    const double first_t = stops.front().first, last_t = stops.back().first;
    if (last_t - first_t < kMinStopGap) return false;

    double max_change = 0.0;
    for (size_t i = 0; i < stops.size(); ++i)
        for (size_t j = i + 1; j < stops.size(); ++j)
            for (int ch = 0; ch < 3; ++ch)
                max_change =
                    std::max(max_change, std::abs(stops[i].second[ch] - stops[j].second[ch]));
    if (max_change < kMinColorSpan) return false;

    double flat_span = 0.0;
    for (size_t i = 0; i + 1 < stops.size(); ++i) {
        bool flat = true;
        for (int ch = 0; ch < 3; ++ch)
            if (std::abs(stops[i + 1].second[ch] - stops[i].second[ch]) >= 4.0) flat = false;
        if (flat) flat_span += stops[i + 1].first - stops[i].first;
    }
    if (flat_span > 0.35 * (last_t - first_t)) return false;

    // Build Paint and extrapolate gently across eroded rim
    const Point start = middle + dir * (t0 + first_t * length);
    const Point end   = middle + dir * (t0 + last_t * length);
    const Vec2 d      = end - start;
    const double d2   = NormSq(d);
    if (d2 < 1e-6) return false;

    double u0 = 0.0, u1 = 1.0;
    const double reach = static_cast<double>(rim) * 1.5 / std::sqrt(d2);
    for (int idx : all) {
        const Point p((idx % w) + 0.5, (idx / w) + 0.5);
        const double u = (p - start).dot(d) / d2;
        u0             = std::min(u0, u);
        u1             = std::max(u1, u);
    }
    u0 = std::max(u0, -reach);
    u1 = std::min(u1, 1.0 + reach);

    std::vector<std::pair<double, std::array<double, 3>>> norm_stops;
    norm_stops.reserve(stops.size());
    for (const auto& [t, c] : stops) norm_stops.push_back({(t - first_t) / (last_t - first_t), c});

    auto extrap = [](const std::pair<double, std::array<double, 3>>& a,
                     const std::pair<double, std::array<double, 3>>& b, double u) {
        const double k = (u - a.first) / std::max(1e-9, b.first - a.first);
        std::array<double, 3> out{};
        for (int ch = 0; ch < 3; ++ch)
            out[ch] = std::clamp(a.second[ch] + (b.second[ch] - a.second[ch]) * k, 0.0, 255.0);
        return out;
    };
    if (norm_stops.size() >= 2) {
        const auto s0      = extrap(norm_stops[0], norm_stops[1], u0);
        const auto s1      = extrap(norm_stops[norm_stops.size() - 2], norm_stops.back(), u1);
        norm_stops.front() = {u0, s0};
        norm_stops.back()  = {u1, s1};
    }

    Paint paint;
    paint.kind   = PaintKind::LinearGradient;
    paint.origin = start + d * u0;
    paint.axis   = d * (u1 - u0);
    paint.stops.clear();
    for (const auto& [u, c] : norm_stops) {
        paint.stops.push_back({std::clamp((u - u0) / std::max(1e-9, u1 - u0), 0.0, 1.0),
                               Color3(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0), 1.0});
    }

    // Verify reconstruction accuracy over core & all pixels
    auto pixel_off = [&](int idx) -> double {
        const auto c = SampleRgb255(img, idx, grayscale);
        const auto g = paint.At({(idx % w) + 0.5, (idx / w) + 0.5});
        return std::max({std::abs(c[0] - g[0] * 255.0), std::abs(c[1] - g[1] * 255.0),
                         std::abs(c[2] - g[2] * 255.0)});
    };

    std::vector<int> part;
    part.reserve(all.size());
    double err_sum = 0.0;
    for (int idx : all) {
        const double off = pixel_off(idx);
        if (off <= 6.5) {
            part.push_back(idx);
            err_sum += off;
        }
    }
    size_t core_ok = 0;
    for (int idx : core)
        if (pixel_off(idx) <= 6.5) ++core_ok;

    const double mean_err = part.empty() ? 999.0 : err_sum / static_cast<double>(part.size());
    if (part.size() < kMinGradPixels || core_ok * 4 < core.size() * 3 || mean_err > 3.5 ||
        !PassesGradientVarianceCheck(img, part, paint, grayscale))
        return false;

    out_paint   = std::move(paint);
    out_members = std::move(part);
    return true;
}

bool TryFitRadialGradient(const ImageData& img, const std::vector<int>& core,
                          const std::vector<int>& all, bool grayscale, Paint& out_paint,
                          std::vector<int>& out_members) {
    const int w = img.width;
    if (core.size() < 128) return false;

    // Subsample core evenly for fast 5D optimization (cx, cy, log_rx, log_ry, angle)
    const size_t kSub = std::min<size_t>(core.size(), 512);

    struct PtSample {
        Point p;
        std::array<double, 3> c;
    };

    std::vector<PtSample> subs;
    subs.reserve(kSub);
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    int dark_idx = 0, bright_idx = 0;
    double min_luma = 1e9, max_luma = -1e9;
    for (size_t i = 0; i < kSub; ++i) {
        const int idx = core[i * core.size() / kSub];
        const Point p((idx % w) + 0.5, (idx / w) + 0.5);
        const auto c   = SampleRgb255(img, idx, grayscale);
        x0             = std::min(x0, p.x);
        y0             = std::min(y0, p.y);
        x1             = std::max(x1, p.x);
        y1             = std::max(y1, p.y);
        const double l = c[0] + c[1] + c[2];
        if (l < min_luma) {
            min_luma = l;
            dark_idx = static_cast<int>(i);
        }
        if (l > max_luma) {
            max_luma   = l;
            bright_idx = static_cast<int>(i);
        }
        subs.push_back({p, c});
    }
    const double size = std::max(x1 - x0, y1 - y0);
    if (size < kMinGradLen) return false;

    const Point box_center(0.5 * (x0 + x1), 0.5 * (y0 + y1));
    std::vector<std::pair<double, std::array<double, 3>>> radial_samples(subs.size());

    auto eval_params = [&](const std::array<double, 5>& params, Paint& paint_out) -> double {
        paint_out.kind   = PaintKind::RadialGradient;
        paint_out.origin = {params[0], params[1]};
        paint_out.radii  = {size * std::exp(params[2]), size * std::exp(params[3])};
        paint_out.angle  = params[4];

        double max_r = 0.0;
        for (const auto& s : subs) max_r = std::max(max_r, paint_out.Coordinate(s.p));
        paint_out.radii *= std::max(max_r + 1.0 / size, 0.05);

        for (size_t i = 0; i < subs.size(); ++i)
            radial_samples[i] = {paint_out.Coordinate(subs[i].p), subs[i].c};

        if (!FitStops1D(radial_samples, paint_out, {0.0, 0.5, 1.0})) return 1e18;

        double sse = 0.0;
        for (const auto& s : subs) {
            const auto g = paint_out.At(s.p);
            for (int ch = 0; ch < 3; ++ch) {
                const double d = s.c[ch] - g[ch] * 255.0;
                sse += d * d;
            }
        }
        return sse / static_cast<double>(subs.size());
    };

    Paint best_paint;
    double best_mse = 1e18;
    std::array<double, 5> best_params{};

    for (Point seed : {box_center, subs[dark_idx].p, subs[bright_idx].p}) {
        std::array<double, 5> p{seed.x, seed.y, 0.0, 0.0, 0.0};
        Paint cur;
        double cur_mse = eval_params(p, cur);
        for (double scale : {0.25, 0.125, 0.0625, 0.03125, 0.015625}) {
            for (int coord = 0; coord < 5; ++coord) {
                for (int sign : {-1, 1}) {
                    auto trial = p;
                    trial[coord] += sign * scale * (coord < 2 ? size : 1.5);
                    if (std::abs(trial[2]) > 2.0 || std::abs(trial[3]) > 2.0) continue;
                    Paint cand;
                    const double mse = eval_params(trial, cand);
                    if (mse < cur_mse) {
                        cur_mse = mse;
                        p       = trial;
                        cur     = std::move(cand);
                    }
                }
            }
        }
        if (cur_mse < best_mse) {
            best_mse    = cur_mse;
            best_paint  = std::move(cur);
            best_params = p;
        }
    }

    if (best_mse > 36.0) return false; // RMS > ~3.5 levels per channel already too high

    // Re-fit stops with adaptive stop count (2..6) using full bounding extent over `all`
    double max_r = 0.0;
    for (int idx : all) {
        const Point p((idx % w) + 0.5, (idx / w) + 0.5);
        max_r = std::max(max_r, best_paint.Coordinate(p));
    }
    best_paint.radii *= std::max(max_r, 1.0);
    for (size_t i = 0; i < subs.size(); ++i)
        radial_samples[i] = {best_paint.Coordinate(subs[i].p), subs[i].c};

    std::vector<double> offsets{0.0, 1.0};
    FitStops1D(radial_samples, best_paint, offsets);
    for (int pass = 0; pass < 4; ++pass) {
        double worst_err = kStopTol;
        double worst_t   = -1.0;
        for (const auto& [t, c] : radial_samples) {
            const auto& stops = best_paint.stops;
            Color4 at_t;
            if (t <= stops.front().offset) {
                const auto& s = stops.front();
                at_t          = Color4(s.color[0], s.color[1], s.color[2], s.opacity);
            } else {
                const auto& last = stops.back();
                at_t = Color4(last.color[0], last.color[1], last.color[2], last.opacity);
                for (size_t k = 1; k < stops.size(); ++k) {
                    if (t <= stops[k].offset) {
                        const double u = (t - stops[k - 1].offset) /
                                         std::max(1e-9, stops[k].offset - stops[k - 1].offset);
                        const Color3 col = stops[k - 1].color * (1.0 - u) + stops[k].color * u;
                        at_t             = Color4(col[0], col[1], col[2], 1.0);
                        break;
                    }
                }
            }
            double off = 0.0;
            for (int ch = 0; ch < 3; ++ch) off = std::max(off, std::abs(c[ch] - at_t[ch] * 255.0));
            bool far_enough = true;
            for (double o : offsets)
                if (std::abs(o - t) < 0.08) far_enough = false;
            if (far_enough && off > worst_err) {
                worst_err = off;
                worst_t   = t;
            }
        }
        if (worst_t < 0.0) break;
        offsets.push_back(worst_t);
        FitStops1D(radial_samples, best_paint, offsets);
    }

    // Must span real color change
    double max_change = 0.0;
    for (size_t i = 0; i < best_paint.stops.size(); ++i)
        for (size_t j = i + 1; j < best_paint.stops.size(); ++j)
            for (int ch = 0; ch < 3; ++ch)
                max_change = std::max(max_change, std::abs(best_paint.stops[i].color[ch] -
                                                           best_paint.stops[j].color[ch]) *
                                                      255.0);
    if (max_change < kMinColorSpan) return false;

    auto pixel_off = [&](int idx) -> double {
        const auto c = SampleRgb255(img, idx, grayscale);
        const auto g = best_paint.At({(idx % w) + 0.5, (idx / w) + 0.5});
        return std::max({std::abs(c[0] - g[0] * 255.0), std::abs(c[1] - g[1] * 255.0),
                         std::abs(c[2] - g[2] * 255.0)});
    };

    std::vector<int> part;
    part.reserve(all.size());
    double err_sum = 0.0;
    for (int idx : all) {
        const double off = pixel_off(idx);
        if (off <= 6.5) {
            part.push_back(idx);
            err_sum += off;
        }
    }
    size_t core_ok = 0;
    for (int idx : core)
        if (pixel_off(idx) <= 6.5) ++core_ok;

    const double mean_err = part.empty() ? 999.0 : err_sum / static_cast<double>(part.size());
    if (part.size() < kMinGradPixels || core_ok * 4 < core.size() * 3 || mean_err > 3.5 ||
        !PassesGradientVarianceCheck(img, part, best_paint, grayscale))
        return false;

    out_paint   = std::move(best_paint);
    out_members = std::move(part);
    return true;
}

} // namespace

GradientExtraction ExtractGradients(const ImageData& img, const VectorizerConfig& config,
                                    bool grayscale) {
    GradientExtraction out;
    const int w = img.width, h = img.height;
    const size_t n = static_cast<size_t>(w) * h;
    out.pixel_gradient.assign(n, -1);

    if (!config.detect_gradients || w < 16 || h < 16) return out;

    // 1. Mark smooth pixels (4-neighbors differ <= kMaxNeighborStep per channel)
    std::vector<uint8_t> smooth(n, 0);
    ParallelChunks(static_cast<size_t>(h), std::max<size_t>(1, 32768 / std::max(w, 1)),
                   [&](size_t y0, size_t y1) {
                       for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
                           for (int x = 0; x < w; ++x) {
                               const int idx = y * w + x;
                               if (!IsOpaqueEnough(img, idx)) continue;
                               const auto c = SampleRgb255(img, idx, grayscale);
                               bool ok      = true;
                               for (const auto& [dx, dy] :
                                    {std::pair{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
                                   const int xx = x + dx, yy = y + dy;
                                   if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                                   const int j = yy * w + xx;
                                   if (!IsOpaqueEnough(img, j)) {
                                       ok = false;
                                       break;
                                   }
                                   const auto nb = SampleRgb255(img, j, grayscale);
                                   if (std::abs(c[0] - nb[0]) > kMaxNeighborStep ||
                                       std::abs(c[1] - nb[1]) > kMaxNeighborStep ||
                                       std::abs(c[2] - nb[2]) > kMaxNeighborStep) {
                                       ok = false;
                                       break;
                                   }
                               }
                               smooth[idx] = ok ? 1 : 0;
                           }
                       }
                   });

    // 2. Keep only sloping pixels (some pixel `far` away differs by >= 2 levels)
    const int far = std::clamp(std::min(w, h) / 32, 4, 64);
    const std::array<std::pair<int, int>, 8> offsets{{{far, 0},
                                                      {-far, 0},
                                                      {0, far},
                                                      {0, -far},
                                                      {far * 3 / 4, far * 3 / 4},
                                                      {far * 3 / 4, -far * 3 / 4},
                                                      {-far * 3 / 4, far * 3 / 4},
                                                      {-far * 3 / 4, -far * 3 / 4}}};
    std::vector<uint8_t> sloping(n, 0);
    ParallelChunks(static_cast<size_t>(h), std::max<size_t>(1, 32768 / std::max(w, 1)),
                   [&](size_t y0, size_t y1) {
                       for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
                           for (int x = 0; x < w; ++x) {
                               const int idx = y * w + x;
                               if (!smooth[idx]) continue;
                               const auto c = SampleRgb255(img, idx, grayscale);
                               for (const auto& [dx, dy] : offsets) {
                                   const int xx = x + dx, yy = y + dy;
                                   if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                                   const int j = yy * w + xx;
                                   if (!IsOpaqueEnough(img, j)) continue;
                                   const auto nb = SampleRgb255(img, j, grayscale);
                                   if (std::abs(c[0] - nb[0]) >= 2.0 ||
                                       std::abs(c[1] - nb[1]) >= 2.0 ||
                                       std::abs(c[2] - nb[2]) >= 2.0) {
                                       sloping[idx] = 1;
                                       break;
                                   }
                               }
                           }
                       }
                   });

    // 3. Connected sloping components, largest first
    std::vector<uint8_t> seen(n, 0);
    std::vector<int> stack, members;
    auto flood = [&](int seed) {
        members.clear();
        stack.clear();
        seen[seed] = 1;
        stack.push_back(seed);
        while (!stack.empty()) {
            const int i = stack.back();
            stack.pop_back();
            members.push_back(i);
            const int x = i % w, y = i / w;
            auto try_push = [&](int j) {
                if (sloping[j] && !seen[j]) {
                    seen[j] = 1;
                    stack.push_back(j);
                }
            };
            if (x > 0) try_push(i - 1);
            if (x + 1 < w) try_push(i + 1);
            if (y > 0) try_push(i - w);
            if (y + 1 < h) try_push(i + w);
        }
    };

    std::vector<std::pair<size_t, int>> comps;
    for (int i = 0; i < static_cast<int>(n); ++i) {
        if (sloping[i] && !seen[i]) {
            flood(i);
            if (members.size() >= kMinGradPixels) comps.emplace_back(members.size(), i);
        }
    }
    std::sort(comps.begin(), comps.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    std::fill(seen.begin(), seen.end(), 0);
    std::vector<uint16_t> depth(n, 0);
    const int rim = std::min(far + 2, 16);

    for (const auto& comp : comps) {
        const int seed = comp.second;
        if (seen[seed] || out.gradients.size() >= 256) continue;
        flood(seed);
        if (members.size() < kMinGradPixels) continue;

        // Distance from rim of component (to avoid edge AA contaminating gradient fit)
        constexpr uint16_t kUnknown = 65535;
        for (int i : members) depth[i] = kUnknown;
        std::vector<int> front;
        for (int i : members) {
            const int x = i % w, y = i / w;
            bool on_rim = (x == 0 || y == 0 || x + 1 == w || y + 1 == h);
            if (!on_rim) {
                if (depth[i - 1] == 0 || depth[i + 1] == 0 || depth[i - w] == 0 ||
                    depth[i + w] == 0)
                    on_rim = true;
            }
            if (on_rim) {
                depth[i] = 1;
                front.push_back(i);
            }
        }
        for (uint16_t d = 2; d <= static_cast<uint16_t>(rim) && !front.empty(); ++d) {
            std::vector<int> next;
            for (int i : front) {
                const int x = i % w, y = i / w;
                auto push = [&](int j) {
                    if (depth[j] == kUnknown) {
                        depth[j] = d;
                        next.push_back(j);
                    }
                };
                if (x > 0) push(i - 1);
                if (x + 1 < w) push(i + 1);
                if (y > 0) push(i - w);
                if (y + 1 < h) push(i + w);
            }
            front = std::move(next);
        }

        std::vector<int> core;
        core.reserve(members.size());
        for (int i : members)
            if (depth[i] == kUnknown) core.push_back(i);
        for (int i : members) depth[i] = 0;

        const auto& fit_src = core.size() >= kMinGradPixels ? core : members;

        // Fast variance pre-filter: skip flat solid interiors in O(N) before any 5D radial search
        {
            std::array<double, 3> mean{};
            const size_t stride = std::max<size_t>(1, fit_src.size() / 512);
            size_t cnt          = 0;
            for (size_t k = 0; k < fit_src.size(); k += stride) {
                const auto c = SampleRgb255(img, fit_src[k], grayscale);
                for (int ch = 0; ch < 3; ++ch) mean[ch] += c[ch];
                ++cnt;
            }
            if (cnt == 0) continue;
            for (double& m : mean) m /= static_cast<double>(cnt);
            double sse = 0.0;
            for (size_t k = 0; k < fit_src.size(); k += stride) {
                const auto c = SampleRgb255(img, fit_src[k], grayscale);
                for (int ch = 0; ch < 3; ++ch) {
                    const double d = c[ch] - mean[ch];
                    sse += d * d;
                }
            }
            const double rms_flat = std::sqrt(sse / (3.0 * static_cast<double>(cnt)));
            if (rms_flat < 5.0) continue;
        }

        Paint fitted;
        std::vector<int> accepted;
        bool ok = TryFitLinearGradient(img, fit_src, members, rim, grayscale, fitted, accepted);
        if (!ok) { ok = TryFitRadialGradient(img, fit_src, members, grayscale, fitted, accepted); }
        if (!ok) continue;

        const int gid = static_cast<int>(out.gradients.size());
        std::vector<int> grow_stack;
        grow_stack.reserve(accepted.size());
        for (int i : accepted) {
            if (out.pixel_gradient[i] < 0) {
                out.pixel_gradient[i] = gid;
                seen[i]               = 1;
                grow_stack.push_back(i);
            }
        }
        // Grow over noise specks and soft rim matching the gradient
        while (!grow_stack.empty()) {
            const int i = grow_stack.back();
            grow_stack.pop_back();
            const int x = i % w, y = i / w;
            auto try_grow = [&](int j) {
                if (out.pixel_gradient[j] >= 0 || !IsOpaqueEnough(img, j)) return;
                const auto c = SampleRgb255(img, j, grayscale);
                const auto g = fitted.At({(j % w) + 0.5, (j / w) + 0.5});
                if (std::abs(c[0] - g[0] * 255.0) <= kGrowTol &&
                    std::abs(c[1] - g[1] * 255.0) <= kGrowTol &&
                    std::abs(c[2] - g[2] * 255.0) <= kGrowTol) {
                    out.pixel_gradient[j] = gid;
                    seen[j]               = 1;
                    grow_stack.push_back(j);
                }
            };
            if (x > 0) try_grow(i - 1);
            if (x + 1 < w) try_grow(i + 1);
            if (y > 0) try_grow(i - w);
            if (y + 1 < h) try_grow(i + w);
        }

        out.gradients.push_back(std::move(fitted));
    }

    return out;
}

void SettleGradientEdges(const ImageData& img, GradientExtraction& grad, LabelField& field,
                         bool grayscale) {
    if (grad.gradients.empty()) return;
    const int w = img.width, h = img.height;
    const size_t n = static_cast<size_t>(w) * h;

    // 2 passes to absorb 2px AA rim around gradients
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<std::pair<int, int>> joins;
        std::vector<std::pair<int, int>> takes;
        for (int i = 0; i < static_cast<int>(n); ++i) {
            if (grad.pixel_gradient[i] >= 0 || !IsOpaqueEnough(img, i)) continue;
            const int x = i % w, y = i / w;
            int found_g = -1, fdx = 0, fdy = 0;
            for (const auto& [dx, dy] : {std::pair{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
                const int xx = x + dx, yy = y + dy;
                if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                const int g = grad.pixel_gradient[yy * w + xx];
                if (g >= 0) {
                    found_g = g;
                    fdx     = dx;
                    fdy     = dy;
                    break;
                }
            }
            if (found_g < 0) continue;

            const auto c    = SampleRgb255(img, i, grayscale);
            const auto own4 = grad.gradients[found_g].At({x + 0.5, y + 0.5});
            const std::array<double, 3> own{own4[0] * 255.0, own4[1] * 255.0, own4[2] * 255.0};
            const double off = std::max(
                {std::abs(c[0] - own[0]), std::abs(c[1] - own[1]), std::abs(c[2] - own[2])});

            const int bx = x - 2 * fdx, by = y - 2 * fdy;
            if (bx >= 0 && by >= 0 && bx < w && by < h && grad.pixel_gradient[by * w + bx] < 0 &&
                IsOpaqueEnough(img, by * w + bx)) {
                const int bidx    = by * w + bx;
                const auto o      = SampleRgb255(img, bidx, grayscale);
                const double diff = std::max(
                    {std::abs(o[0] - own[0]), std::abs(o[1] - own[1]), std::abs(o[2] - own[2])});
                if (diff > 16.0) {
                    const std::array<double, 3> d{o[0] - own[0], o[1] - own[1], o[2] - own[2]};
                    const double d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    const double share =
                        ((c[0] - own[0]) * d[0] + (c[1] - own[1]) * d[1] + (c[2] - own[2]) * d[2]) /
                        std::max(d2, 1e-9);
                    if (share < 0.5)
                        joins.emplace_back(i, found_g);
                    else if (field.labels[bidx] != kTransparentLabel)
                        takes.emplace_back(i, field.labels[bidx]);
                    continue;
                }
            }
            if (off <= 16.0) joins.emplace_back(i, found_g);
        }
        for (const auto& [i, g] : joins) grad.pixel_gradient[i] = g;
        for (const auto& [i, l] : takes) field.labels[i] = l;
    }

    // Append gradients as first-class labels into LabelField
    const int base_label = static_cast<int>(field.paints.size());
    for (size_t g = 0; g < grad.gradients.size(); ++g) {
        field.paints.push_back(grad.gradients[g]);
        field.is_rare_label.push_back(0);
        field.is_gradient_label.push_back(1);
    }
    for (size_t i = 0; i < n; ++i) {
        if (grad.pixel_gradient[i] >= 0) field.labels[i] = base_label + grad.pixel_gradient[i];
    }
}

} // namespace neroued::vectorizer::detail
