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

struct PixelSample {
    double x = 0.0;
    double y = 0.0;
    std::array<double, 3> rgb{}; // [0, 255]
    double luma  = 0.0;
    double alpha = 1.0;
};

bool FitStopsLeastSquares(const std::vector<std::pair<double, std::array<double, 3>>>& samples,
                          const std::vector<double>& offsets, double opacity, Paint& paint) {
    const int n = static_cast<int>(offsets.size());
    if (n < 2 || samples.size() < static_cast<size_t>(n + 4)) return false;

    cv::Mat mat = cv::Mat::zeros(n, n, CV_64F);
    cv::Mat rhs = cv::Mat::zeros(n, 3, CV_64F);
    for (const auto& [t_raw, c] : samples) {
        const double t = std::clamp(t_raw, 0.0, 1.0);
        int i          = 0;
        while (i + 2 < n && offsets[static_cast<size_t>(i + 1)] < t) ++i;
        const double span =
            std::max(1e-9, offsets[static_cast<size_t>(i + 1)] - offsets[static_cast<size_t>(i)]);
        const double u = std::clamp((t - offsets[static_cast<size_t>(i)]) / span, 0.0, 1.0);
        const double a = 1.0 - u;
        const double b = u;
        mat.at<double>(i, i) += a * a;
        mat.at<double>(i, i + 1) += a * b;
        mat.at<double>(i + 1, i) += a * b;
        mat.at<double>(i + 1, i + 1) += b * b;
        for (int ch = 0; ch < 3; ++ch) {
            rhs.at<double>(i, ch) += a * c[ch];
            rhs.at<double>(i + 1, ch) += b * c[ch];
        }
    }
    for (int i = 0; i < n; ++i) mat.at<double>(i, i) += 1e-6;
    cv::Mat sol;
    if (!cv::solve(mat, rhs, sol, cv::DECOMP_CHOLESKY)) return false;

    paint.stops.clear();
    paint.stops.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        Color3 col;
        for (int ch = 0; ch < 3; ++ch)
            col[ch] = std::clamp(sol.at<double>(i, ch) / 255.0, 0.0, 1.0);
        paint.stops.push_back({offsets[static_cast<size_t>(i)], col, opacity});
    }
    return true;
}

double EvalPaintRms255(const std::vector<PixelSample>& pts, const Paint& paint) {
    if (pts.empty()) return 1e9;
    double sse = 0.0;
    for (const auto& s : pts) {
        const Color4 c = paint.At({s.x, s.y});
        for (int ch = 0; ch < 3; ++ch) {
            const double d = s.rgb[ch] - c[ch] * 255.0;
            sse += d * d;
        }
    }
    return std::sqrt(sse / (3.0 * static_cast<double>(pts.size())));
}

double GradientStopSpan255(const Paint& paint) {
    if (paint.stops.size() < 2) return 0.0;
    double best = 0.0;
    for (size_t i = 0; i < paint.stops.size(); ++i) {
        for (size_t j = i + 1; j < paint.stops.size(); ++j) {
            const auto& a = paint.stops[i].color;
            const auto& b = paint.stops[j].color;
            const double d =
                std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                          (a[2] - b[2]) * (a[2] - b[2])) *
                255.0;
            best = std::max(best, d);
        }
    }
    return best;
}

bool FitFaceLinearGradient(const std::vector<PixelSample>& pts, double opacity, Paint& out_paint,
                           double& out_rms) {
    const size_t m = pts.size();
    if (m < 32) return false;

    double mx = 0.0, my = 0.0;
    for (const auto& s : pts) {
        mx += s.x;
        my += s.y;
    }
    mx /= static_cast<double>(m);
    my /= static_cast<double>(m);

    // Closed-form OLS affine color plane: c(x, y) = c0 + gx*(x-mx) + gy*(y-my).
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    std::array<double, 3> mc{}, sxc{}, syc{};
    for (const auto& s : pts) {
        const double dx = s.x - mx;
        const double dy = s.y - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        for (int ch = 0; ch < 3; ++ch) {
            mc[ch] += s.rgb[ch];
            sxc[ch] += dx * s.rgb[ch];
            syc[ch] += dy * s.rgb[ch];
        }
    }
    const double det = sxx * syy - sxy * sxy;
    if (det <= 1e-6) return false;
    const double inv_det = 1.0 / det;

    // 2x2 structure tensor J^T J of the RGB Jacobian to find dominant linear gradient axis.
    double jxx = 0.0, jxy = 0.0, jyy = 0.0;
    for (int ch = 0; ch < 3; ++ch) {
        const double gx = (syy * sxc[ch] - sxy * syc[ch]) * inv_det;
        const double gy = (-sxy * sxc[ch] + sxx * syc[ch]) * inv_det;
        jxx += gx * gx;
        jxy += gx * gy;
        jyy += gy * gy;
    }
    const double tr = jxx + jyy;
    if (tr <= 1e-10) return false;

    const double disc = std::sqrt(std::max(0.0, (jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy));
    const double l1   = 0.5 * (tr + disc);
    Vec2 dir(1.0, 0.0);
    if (std::abs(jxy) > 1e-12) {
        dir = UnitVec({l1 - jyy, jxy});
    } else if (jyy > jxx) {
        dir = {0.0, 1.0};
    }

    std::vector<double> proj(m);
    for (size_t i = 0; i < m; ++i) proj[i] = (pts[i].x - mx) * dir.x + (pts[i].y - my) * dir.y;
    std::vector<double> sorted_p = proj;
    const size_t i_lo            = std::min(m - 1, m / 50);
    const size_t i_hi            = std::min(m - 1, (m * 49) / 50);
    std::nth_element(sorted_p.begin(), sorted_p.begin() + static_cast<ptrdiff_t>(i_lo),
                     sorted_p.end());
    const double p_lo = sorted_p[i_lo];
    std::nth_element(sorted_p.begin(), sorted_p.begin() + static_cast<ptrdiff_t>(i_hi),
                     sorted_p.end());
    const double p_hi = sorted_p[i_hi];
    const double span = p_hi - p_lo;
    if (span < 8.0) return false;

    Paint p2;
    p2.kind   = PaintKind::LinearGradient;
    p2.origin = {mx + dir.x * p_lo, my + dir.y * p_lo};
    p2.axis   = {dir.x * span, dir.y * span};

    std::vector<std::pair<double, std::array<double, 3>>> ts;
    ts.reserve(m);
    for (size_t i = 0; i < m; ++i) ts.emplace_back((proj[i] - p_lo) / span, pts[i].rgb);

    if (!FitStopsLeastSquares(ts, {0.0, 1.0}, opacity, p2)) return false;
    double rms2 = EvalPaintRms255(pts, p2);

    Paint p3 = p2;
    if (FitStopsLeastSquares(ts, {0.0, 0.5, 1.0}, opacity, p3)) {
        const double rms3 = EvalPaintRms255(pts, p3);
        if (rms3 < 0.85 * rms2 && rms2 - rms3 >= 0.8) {
            out_paint = std::move(p3);
            out_rms   = rms3;
            return true;
        }
    }
    out_paint = std::move(p2);
    out_rms   = rms2;
    return true;
}

bool FitFaceRadialGradient(const std::vector<PixelSample>& pts, const cv::Rect& bounds,
                           double opacity, Paint& out_paint, double& out_rms) {
    const size_t m = pts.size();
    if (m < 48) return false;

    double mx = 0.0, my = 0.0;
    std::array<double, 3> mean_rgb{};
    for (const auto& s : pts) {
        mx += s.x;
        my += s.y;
        for (int ch = 0; ch < 3; ++ch) mean_rgb[ch] += s.rgb[ch];
    }
    mx /= static_cast<double>(m);
    my /= static_cast<double>(m);
    for (double& c : mean_rgb) c /= static_cast<double>(m);

    // Estimate outer rim color from pixels near the outer 25% distance from centroid.
    std::vector<std::pair<double, size_t>> by_r(m);
    for (size_t i = 0; i < m; ++i)
        by_r[i] = {(pts[i].x - mx) * (pts[i].x - mx) + (pts[i].y - my) * (pts[i].y - my), i};
    const size_t rim_start = (m * 3) / 4;
    std::nth_element(by_r.begin(), by_r.begin() + static_cast<ptrdiff_t>(rim_start), by_r.end());
    std::array<double, 3> rim_rgb{};
    for (size_t i = rim_start; i < m; ++i) {
        const auto& c = pts[by_r[i].second].rgb;
        for (int ch = 0; ch < 3; ++ch) rim_rgb[ch] += c[ch];
    }
    const double inv_rim = 1.0 / static_cast<double>(std::max<size_t>(1, m - rim_start));
    for (double& c : rim_rgb) c *= inv_rim;

    // Locate the peak color deviation pole (e.g. cheek blush center or specular highlight pole).
    std::vector<std::pair<double, size_t>> by_dev(m);
    for (size_t i = 0; i < m; ++i) {
        double d2 = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            const double d = pts[i].rgb[ch] - rim_rgb[ch];
            d2 += d * d;
        }
        by_dev[i] = {d2, i};
    }
    const size_t top_k = std::max<size_t>(8, m / 10);
    std::nth_element(by_dev.begin(), by_dev.begin() + static_cast<ptrdiff_t>(m - top_k),
                     by_dev.end());
    double fx = 0.0, fy = 0.0, w_sum = 0.0;
    for (size_t i = m - top_k; i < m; ++i) {
        const double w = std::sqrt(by_dev[i].first) + 1e-3;
        fx += w * pts[by_dev[i].second].x;
        fy += w * pts[by_dev[i].second].y;
        w_sum += w;
    }
    if (w_sum > 0.0) {
        fx /= w_sum;
        fy /= w_sum;
    } else {
        fx = mx;
        fy = my;
    }

    const double rx = std::max(8.0, 0.55 * bounds.width);
    const double ry = std::max(8.0, 0.55 * bounds.height);

    auto try_candidate = [&](const Paint& base, Paint& best_p, double& best_rms) {
        std::vector<std::pair<double, std::array<double, 3>>> ts;
        ts.reserve(m);
        for (const auto& s : pts) ts.emplace_back(base.Coordinate({s.x, s.y}), s.rgb);

        Paint p2 = base;
        if (FitStopsLeastSquares(ts, {0.0, 1.0}, opacity, p2)) {
            const double r2 = EvalPaintRms255(pts, p2);
            if (r2 < best_rms) {
                best_rms = r2;
                best_p   = p2;
            }
            Paint p3 = base;
            if (FitStopsLeastSquares(ts, {0.0, 0.5, 1.0}, opacity, p3)) {
                const double r3 = EvalPaintRms255(pts, p3);
                if (r3 < 0.85 * r2 && r2 - r3 >= 0.8 && r3 < best_rms) {
                    best_rms = r3;
                    best_p   = p3;
                }
            }
        }
    };

    Paint best_p;
    double best_rms = std::numeric_limits<double>::infinity();

    // Candidate A: Centered circular/elliptical radial gradient around face centroid.
    {
        Paint c1;
        c1.kind   = PaintKind::RadialGradient;
        c1.origin = {mx, my};
        c1.radii  = {rx, ry};
        c1.angle  = 0.0;
        c1.focal  = {0.0, 0.0};
        try_candidate(c1, best_p, best_rms);
    }

    // Candidate B: Off-center focal radial gradient (focal point pulled toward peak pole).
    {
        double flx       = (fx - mx) / rx;
        double fly       = (fy - my) / ry;
        const double fln = std::hypot(flx, fly);
        if (fln > 0.08) {
            if (fln > 0.72) {
                flx *= 0.72 / fln;
                fly *= 0.72 / fln;
            }
            Paint c2;
            c2.kind   = PaintKind::RadialGradient;
            c2.origin = {mx, my};
            c2.radii  = {rx * 1.1, ry * 1.1};
            c2.angle  = 0.0;
            c2.focal  = {flx, fly};
            try_candidate(c2, best_p, best_rms);
        }
    }

    // Candidate C: Centered directly at the peak pole (ideal for cheek blush / glowing spot).
    {
        double max_r = 0.0;
        for (const auto& s : pts) max_r = std::max(max_r, std::hypot(s.x - fx, s.y - fy));
        if (max_r >= 8.0) {
            Paint c3;
            c3.kind   = PaintKind::RadialGradient;
            c3.origin = {fx, fy};
            c3.radii  = {max_r, max_r};
            c3.angle  = 0.0;
            c3.focal  = {0.0, 0.0};
            try_candidate(c3, best_p, best_rms);
        }
    }

    if (!std::isfinite(best_rms)) return false;
    out_paint = std::move(best_p);
    out_rms   = best_rms;
    return true;
}

} // namespace

void RefineFacePaints(const ImageData& img, PlanarMap& map, const VectorizerConfig& config,
                      TraceMode resolved_mode) {
    if (map.faces.empty() || map.face_map.size() != static_cast<size_t>(img.width) * img.height)
        return;

    // Preserve exact discrete palettes for flat logos, B&W, line art, and limited-palette modes.
    if (resolved_mode == TraceMode::BlackAndWhite || resolved_mode == TraceMode::LineArt ||
        resolved_mode == TraceMode::FlatGraphic || config.palette == PaletteMode::Limited) {
        return;
    }
    if (resolved_mode == TraceMode::Grayscale && !img.is_continuous_tone) return;

    const int w            = img.width;
    const int h            = img.height;
    const int n_faces      = static_cast<int>(map.faces.size());
    const bool is_gray     = (resolved_mode == TraceMode::Grayscale);
    const bool translucent = (img.alpha_kind == AlphaKind::Translucent);

    // Collect interior (core) pixels and fallback all-pixels per face in a single O(W*H) pass.
    std::vector<std::vector<int>> core_px(static_cast<size_t>(n_faces));
    std::vector<std::vector<int>> all_px(static_cast<size_t>(n_faces));

    for (int f = 0; f < n_faces; ++f) {
        const auto& face = map.faces[static_cast<size_t>(f)];
        if (face.is_transparent || face.is_ignored || !face.paint.IsSolid()) continue;
        core_px[static_cast<size_t>(f)].reserve(
            static_cast<size_t>(std::max(0, std::min(face.pixel_count, 65536))));
    }

    for (int y = 0; y < h; ++y) {
        const auto* row8 = img.rgba8.ptr<cv::Vec4b>(y);
        const int ro     = y * w;
        for (int x = 0; x < w; ++x) {
            const int idx = ro + x;
            const int fid = map.face_map[static_cast<size_t>(idx)];
            if (fid < 0 || fid >= n_faces) continue;
            const auto& face = map.faces[static_cast<size_t>(fid)];
            if (face.is_transparent || face.is_ignored || !face.paint.IsSolid()) continue;

            const uint8_t a = row8[x][3];
            if (translucent ? (a < 1) : (a < 128)) continue;

            const bool is_core = (translucent ? (a >= 16) : (a >= 240)) && x > 0 && x + 1 < w &&
                                 y > 0 && y + 1 < h &&
                                 map.face_map[static_cast<size_t>(idx - 1)] == fid &&
                                 map.face_map[static_cast<size_t>(idx + 1)] == fid &&
                                 map.face_map[static_cast<size_t>(idx - w)] == fid &&
                                 map.face_map[static_cast<size_t>(idx + w)] == fid;

            if (is_core) {
                core_px[static_cast<size_t>(fid)].push_back(idx);
            } else if (all_px[static_cast<size_t>(fid)].size() < 256) {
                all_px[static_cast<size_t>(fid)].push_back(idx);
            }
        }
    }

    const int min_grad_px = std::max(280, static_cast<int>(0.0012 * static_cast<double>(w) * h));

    ParallelFor(static_cast<size_t>(n_faces), [&](size_t fi) {
        auto& face = map.faces[fi];
        if (face.is_transparent || face.is_ignored || !face.paint.IsSolid()) return;

        const auto& src_list = (core_px[fi].size() >= 6) ? core_px[fi] : all_px[fi];
        if (src_list.empty()) return;

        // Sample original un-smoothed img.rgba (strided for large faces).
        const size_t stride = std::max<size_t>(1, src_list.size() / 4096);
        std::vector<PixelSample> samples;
        samples.reserve(src_list.size() / stride + 1);

        for (size_t i = 0; i < src_list.size(); i += stride) {
            const int idx = src_list[i];
            const int x   = idx % w;
            const int y   = idx / w;
            const auto p  = img.rgba.at<cv::Vec4f>(y, x);
            double r = p[0] * 255.0, g = p[1] * 255.0, b = p[2] * 255.0;
            const double luma = 0.299 * r + 0.587 * g + 0.114 * b;
            if (is_gray) { r = g = b = luma; }
            samples.push_back({x + 0.5, y + 0.5, {r, g, b}, luma, static_cast<double>(p[3])});
        }
        if (samples.empty()) return;

        // 1. Robust trimmed-mean local color polish (eliminates global palette
        // cross-contamination).
        std::vector<size_t> order(samples.size());
        std::iota(order.begin(), order.end(), 0);
        size_t lo_i = 0, hi_i = samples.size();
        if (samples.size() >= 10) {
            std::sort(order.begin(), order.end(),
                      [&](size_t a, size_t b) { return samples[a].luma < samples[b].luma; });
            const size_t trim = samples.size() / 8; // drop darkest 12.5% & brightest 12.5%
            lo_i              = trim;
            hi_i              = samples.size() - trim;
        }

        double sr = 0.0, sg = 0.0, sb = 0.0, sa = 0.0;
        const size_t keep_n = std::max<size_t>(1, hi_i - lo_i);
        for (size_t k = lo_i; k < hi_i; ++k) {
            const auto& s = samples[order[k]];
            sr += s.rgb[0];
            sg += s.rgb[1];
            sb += s.rgb[2];
            sa += s.alpha;
        }
        const Color3 new_srgb{std::clamp(sr / (keep_n * 255.0), 0.0, 1.0),
                              std::clamp(sg / (keep_n * 255.0), 0.0, 1.0),
                              std::clamp(sb / (keep_n * 255.0), 0.0, 1.0)};
        const double new_op =
            translucent ? std::clamp(sa / keep_n, 0.0, 1.0) : face.paint.stops.front().opacity;

        const Color3 old_lab = SrgbToOkLab(face.paint.stops.front().color);
        const Color3 new_lab = SrgbToOkLab(new_srgb);
        const size_t core_n  = core_px[fi].size();
        const double min_de  = (core_n >= 64) ? 1.4 : ((core_n >= 16) ? 2.5 : 5.0);
        if (OkLabDist(old_lab, new_lab) >= min_de) {
            face.paint = Paint::MakeSolid(new_srgb, new_op);
        } else if (translucent) {
            face.paint.stops.front().opacity = new_op;
        }

        // 2. Face-level smooth Linear / Off-Center Radial Gradient upgrade.
        if (!config.detect_gradients) return;
        if (static_cast<int>(core_px[fi].size()) < min_grad_px) return;
        if (face.bounds.width < 14 || face.bounds.height < 14) return;

        const double rms_flat = EvalPaintRms255(samples, face.paint);
        if (rms_flat < 4.5) return;

        // Smoothness gate: reject high-frequency noisy textures (foliage, cloth grain, fine hair).
        double local_sse   = 0.0;
        int local_pairs    = 0;
        const size_t gstep = std::max<size_t>(1, core_px[fi].size() / 2048);
        for (size_t i = 0; i < core_px[fi].size(); i += gstep) {
            const int idx = core_px[fi][i];
            const int x   = idx % w;
            const int y   = idx / w;
            const auto p0 = img.rgba.at<cv::Vec4f>(y, x);
            if (x + 1 < w && map.face_map[static_cast<size_t>(idx + 1)] == static_cast<int>(fi)) {
                const auto p1 = img.rgba.at<cv::Vec4f>(y, x + 1);
                for (int ch = 0; ch < 3; ++ch) {
                    const double d = (p0[ch] - p1[ch]) * 255.0;
                    local_sse += d * d;
                }
                ++local_pairs;
            }
            if (y + 1 < h && map.face_map[static_cast<size_t>(idx + w)] == static_cast<int>(fi)) {
                const auto p1 = img.rgba.at<cv::Vec4f>(y + 1, x);
                for (int ch = 0; ch < 3; ++ch) {
                    const double d = (p0[ch] - p1[ch]) * 255.0;
                    local_sse += d * d;
                }
                ++local_pairs;
            }
        }
        if (local_pairs < 16) return;
        const double local_rms = std::sqrt(local_sse / (3.0 * static_cast<double>(local_pairs)));
        if (local_rms > 0.45 * rms_flat) return;

        Paint lin_paint, rad_paint;
        double lin_rms = std::numeric_limits<double>::infinity();
        double rad_rms = std::numeric_limits<double>::infinity();

        const bool has_lin = FitFaceLinearGradient(samples, new_op, lin_paint, lin_rms);
        const bool has_rad =
            FitFaceRadialGradient(samples, face.bounds, new_op, rad_paint, rad_rms);

        Paint chosen;
        double best_rms = std::numeric_limits<double>::infinity();
        if (has_lin) {
            chosen   = lin_paint;
            best_rms = lin_rms;
        }
        if (has_rad && rad_rms < 0.88 * best_rms) {
            chosen   = rad_paint;
            best_rms = rad_rms;
        }

        if (std::isfinite(best_rms) && best_rms <= 0.52 * rms_flat && rms_flat - best_rms >= 2.5 &&
            GradientStopSpan255(chosen) >= 10.0) {
            face.paint = std::move(chosen);
        }
    });
}

} // namespace neroued::vectorizer::detail
