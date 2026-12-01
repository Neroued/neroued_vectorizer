#include "detail/thread_pool.h"
#include "detail/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <unordered_map>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

// ── Adaptive Cubic Flattening ────────────────────────────────────────────────

void FlattenCubicRec(Point p0, Point p1, Point p2, Point p3, double tol_sq, int depth,
                     std::vector<Point>& out) {
    // Wang/de Casteljau flatness test: max distance of control points to chord p0->p3
    const Vec2 d   = p3 - p0;
    const double l = NormSq(d);
    double err_sq  = 0.0;
    if (l > 1e-18) {
        const double c1 = Cross(p1 - p0, d);
        const double c2 = Cross(p2 - p0, d);
        err_sq          = std::max(c1 * c1, c2 * c2) / l;
        // Also ensure control points don't overshoot wildly past endpoints
        const double proj1 = (p1 - p0).dot(d) / l;
        const double proj2 = (p2 - p0).dot(d) / l;
        if (proj1 < -0.25 || proj1 > 1.25 || proj2 < -0.25 || proj2 > 1.25)
            err_sq = std::max(err_sq, tol_sq * 4.0);
    } else {
        err_sq = std::max(NormSq(p1 - p0), NormSq(p2 - p0));
    }

    if (depth >= 11 || err_sq <= tol_sq) {
        out.push_back(p3);
        return;
    }

    const Point p01   = (p0 + p1) * 0.5;
    const Point p12   = (p1 + p2) * 0.5;
    const Point p23   = (p2 + p3) * 0.5;
    const Point p012  = (p01 + p12) * 0.5;
    const Point p123  = (p12 + p23) * 0.5;
    const Point p0123 = (p012 + p123) * 0.5;
    FlattenCubicRec(p0, p01, p012, p0123, tol_sq, depth + 1, out);
    FlattenCubicRec(p0123, p123, p23, p3, tol_sq, depth + 1, out);
}

// ── Polyline Resampling & Smoothing ──────────────────────────────────────────

std::vector<Point> CleanPolyline(const std::vector<Point>& raw, bool closed) {
    std::vector<Point> out;
    out.reserve(raw.size());
    for (const auto& p : raw) {
        if (out.empty() || Dist(out.back(), p) > 1e-5) out.push_back(p);
    }
    if (closed && out.size() > 1 && Dist(out.front(), out.back()) < 1e-5) out.pop_back();
    return out;
}

std::vector<Point> ResampleOpen(const std::vector<Point>& pts, double step) {
    if (pts.size() <= 2) return pts;
    double total = 0.0;
    for (size_t i = 1; i < pts.size(); ++i) total += Dist(pts[i - 1], pts[i]);
    if (total < 1e-6) return {pts.front(), pts.back()};
    const int n_segs = std::max(1, static_cast<int>(std::round(total / step)));
    const double ds  = total / n_segs;

    std::vector<Point> out;
    out.reserve(static_cast<size_t>(n_segs + 1));
    out.push_back(pts.front());

    size_t idx       = 0;
    double seg_start = 0.0;
    double seg_len   = Dist(pts[0], pts[1]);
    for (int k = 1; k < n_segs; ++k) {
        const double target = k * ds;
        while (idx + 2 < pts.size() && seg_start + seg_len < target) {
            seg_start += seg_len;
            ++idx;
            seg_len = Dist(pts[idx], pts[idx + 1]);
        }
        const double t =
            seg_len > 1e-12 ? std::clamp((target - seg_start) / seg_len, 0.0, 1.0) : 0.0;
        out.push_back(pts[idx] + (pts[idx + 1] - pts[idx]) * t);
    }
    out.push_back(pts.back());
    return out;
}

std::vector<Point> ResampleClosed(const std::vector<Point>& pts, double step) {
    if (pts.size() < 3) return pts;
    const size_t n = pts.size();
    double total   = 0.0;
    for (size_t i = 0; i < n; ++i) total += Dist(pts[i], pts[(i + 1) % n]);
    if (total < 1e-6) return pts;
    const int count = std::max(4, static_cast<int>(std::round(total / step)));
    const double ds = total / count;

    std::vector<Point> out;
    out.reserve(static_cast<size_t>(count));
    size_t idx       = 0;
    double seg_start = 0.0;
    double seg_len   = Dist(pts[0], pts[1 % n]);
    for (int k = 0; k < count; ++k) {
        const double target = k * ds;
        while (idx + 1 < n && seg_start + seg_len < target) {
            seg_start += seg_len;
            ++idx;
            seg_len = Dist(pts[idx], pts[(idx + 1) % n]);
        }
        const double t =
            seg_len > 1e-12 ? std::clamp((target - seg_start) / seg_len, 0.0, 1.0) : 0.0;
        out.push_back(pts[idx] + (pts[(idx + 1) % n] - pts[idx]) * t);
    }
    return out;
}

std::vector<Point> SmoothPinnedOpen(const std::vector<Point>& pts, double sigma, double ds) {
    if (pts.size() <= 3 || sigma <= 1e-3) return pts;
    const double sig_idx = sigma / std::max(ds, 0.25);
    const int rad        = std::clamp(static_cast<int>(std::ceil(2.5 * sig_idx)), 1, 36);
    std::vector<double> kern(static_cast<size_t>(rad + 1));
    for (int k = 0; k <= rad; ++k) kern[k] = std::exp(-0.5 * (k * k) / (sig_idx * sig_idx));

    std::vector<Point> out = pts;
    const int n            = static_cast<int>(pts.size());
    for (int i = 1; i + 1 < n; ++i) {
        // Taper kernel radius near endpoints so pinned corners/junctions transition cleanly
        const int r = std::min({rad, i, n - 1 - i});
        if (r <= 0) continue;
        Point acc(0.0, 0.0);
        double wsum = 0.0;
        for (int d = -r; d <= r; ++d) {
            const double w = kern[std::abs(d)];
            acc += pts[static_cast<size_t>(i + d)] * w;
            wsum += w;
        }
        out[static_cast<size_t>(i)] = acc * (1.0 / wsum);
    }
    return out;
}

std::vector<Point> SmoothClosed(const std::vector<Point>& pts, double sigma, double ds) {
    const int n = static_cast<int>(pts.size());
    if (n < 5 || sigma <= 1e-3) return pts;
    const double sig_idx = sigma / std::max(ds, 0.25);
    const int rad = std::clamp(static_cast<int>(std::ceil(2.5 * sig_idx)), 1, std::min(36, n / 3));
    std::vector<double> kern(static_cast<size_t>(rad + 1));
    for (int k = 0; k <= rad; ++k) kern[k] = std::exp(-0.5 * (k * k) / (sig_idx * sig_idx));

    std::vector<Point> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        Point acc(0.0, 0.0);
        double wsum = 0.0;
        for (int d = -rad; d <= rad; ++d) {
            const int j    = ((i + d) % n + n) % n;
            const double w = kern[std::abs(d)];
            acc += pts[static_cast<size_t>(j)] * w;
            wsum += w;
        }
        out[static_cast<size_t>(i)] = acc * (1.0 / wsum);
    }
    return out;
}

// ── Border Chain Simplification ──────────────────────────────────────────────

std::vector<Cubic> SimplifyCollinearLines(const std::vector<Point>& pts, bool closed,
                                          double eps = 0.02) {
    std::vector<Point> kept;
    const size_t n = pts.size();
    if (n < 2) return {};
    kept.push_back(pts[0]);
    for (size_t i = 1; i + (closed ? 0 : 1) < n; ++i) {
        const Point& prev = kept.back();
        const Point& cur  = pts[i];
        const Point& next = pts[(i + 1) % n];
        if (PointToSegmentDist(cur, prev, next) > eps || (cur - prev).dot(next - cur) < 0.0) {
            kept.push_back(cur);
        }
    }
    if (!closed) kept.push_back(pts.back());

    // For closed loops, also check if kept[0] is collinear between kept.back() and kept[1]
    if (closed && kept.size() > 3 && PointToSegmentDist(kept[0], kept.back(), kept[1]) <= eps &&
        (kept[0] - kept.back()).dot(kept[1] - kept[0]) >= 0.0) {
        kept.erase(kept.begin());
    }

    std::vector<Cubic> out;
    const size_t m = kept.size();
    const size_t e = closed ? m : (m - 1);
    out.reserve(e);
    for (size_t i = 0; i < e; ++i) {
        const Point& a = kept[i];
        const Point& b = kept[(i + 1) % m];
        if (Dist(a, b) > 1e-6) out.push_back(Cubic::MakeLine(a, b));
    }
    return out;
}

// ── Corner Detection & Blur-Corner Restoration ───────────────────────────────

struct FittedLine {
    Point origin{};
    Vec2 dir{1.0, 0.0};
    double rms = 1e9;
    bool valid = false;
};

FittedLine FitLineOLS(const std::vector<Point>& pts) {
    FittedLine l;
    if (pts.size() < 2) return l;
    Point mean(0.0, 0.0);
    for (const auto& p : pts) mean += p;
    mean *= (1.0 / pts.size());

    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (const auto& p : pts) {
        const double dx = p.x - mean.x, dy = p.y - mean.y;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    const double ang = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
    Vec2 dir(std::cos(ang), std::sin(ang));
    if ((pts.back() - pts.front()).dot(dir) < 0.0) dir = -dir;

    double err_sq = 0.0;
    for (const auto& p : pts) {
        const double perp = Cross(p - mean, dir);
        err_sq += perp * perp;
    }
    l.origin = mean;
    l.dir    = dir;
    l.rms    = std::sqrt(err_sq / pts.size());
    l.valid  = true;
    return l;
}

/// Multi-scale corner detection on resampled polyline (spacing ~ds).
std::vector<int> DetectCorners(const std::vector<Point>& pts, bool closed, double ds,
                               double corner_deg) {
    std::vector<int> corners;
    const int n = static_cast<int>(pts.size());
    if (corner_deg >= 179.0 || n < (closed ? 6 : 5)) return corners;

    const double thresh_rad = corner_deg * std::numbers::pi / 180.0;
    const int s_fine        = std::clamp(static_cast<int>(std::round(2.0 / ds)), 2, 4);
    const int s_med         = std::clamp(static_cast<int>(std::round(3.6 / ds)), s_fine + 1, 7);
    const int nms_rad       = std::clamp(static_cast<int>(std::round(2.6 / ds)), 2, 6);

    auto get_pt = [&](int idx) -> Point {
        if (closed) return pts[((idx % n) + n) % n];
        return pts[static_cast<size_t>(std::clamp(idx, 0, n - 1))];
    };

    auto turn_angle = [&](int idx, int step) -> double {
        const Point p_prev = get_pt(idx - step);
        const Point p_cur  = get_pt(idx);
        const Point p_next = get_pt(idx + step);
        const Vec2 v_in    = p_cur - p_prev;
        const Vec2 v_out   = p_next - p_cur;
        const double l1    = Norm(v_in);
        const double l2    = Norm(v_out);
        if (l1 < 1e-6 || l2 < 1e-6) return 0.0;
        const double dp = std::clamp(v_in.dot(v_out) / (l1 * l2), -1.0, 1.0);
        return std::acos(dp); // 0 = straight, pi = 180-deg reversal
    };

    std::vector<double> score(static_cast<size_t>(n), 0.0);
    const int i_begin = closed ? 0 : 2;
    const int i_end   = closed ? n : (n - 2);
    for (int i = i_begin; i < i_end; ++i) {
        const int sf = closed ? s_fine : std::min({s_fine, i, n - 1 - i});
        const int sm = closed ? s_med : std::min({s_med, i, n - 1 - i});
        if (sf < 1) continue;
        const double a_fine = turn_angle(i, sf);
        const double a_med  = (sm > sf) ? turn_angle(i, sm) : a_fine;
        // Require consistency: either fine is clearly sharp (and medium supports a real bend),
        // or medium catches a blur-rounded sharp corner (> thresh) with straight flanks.
        double s = 0.0;
        if (a_fine >= thresh_rad && a_med >= 0.65 * thresh_rad) {
            s = std::max(a_fine, a_med);
        } else if (a_med >= std::max(thresh_rad, 62.0 * std::numbers::pi / 180.0) &&
                   a_fine >= 0.45 * thresh_rad) {
            // Possibly a Gaussian-blurred corner whose immediate apex is rounded over 1-2 px
            s = a_med;
        }
        score[static_cast<size_t>(i)] = s;
    }

    // Non-maximum suppression
    for (int i = i_begin; i < i_end; ++i) {
        const double si = score[static_cast<size_t>(i)];
        if (si < thresh_rad) continue;
        bool is_max = true;
        for (int d = -nms_rad; d <= nms_rad; ++d) {
            if (d == 0) continue;
            int j = i + d;
            if (closed) {
                j = ((j % n) + n) % n;
            } else if (j < 0 || j >= n) {
                continue;
            }
            const double sj = score[static_cast<size_t>(j)];
            if (sj > si || (sj == si && j < i)) {
                is_max = false;
                break;
            }
        }
        if (is_max) corners.push_back(i);
    }
    return corners;
}

/// Restore blurred/rounded sharp corners by intersecting flank lines fitted outside the blur zone.
void RestoreBlurredCorners(std::vector<Point>& pts, const std::vector<int>& corners, bool closed,
                           double ds, int width, int height, std::vector<uint8_t>& trimmed_mask) {
    const int n = static_cast<int>(pts.size());
    trimmed_mask.assign(static_cast<size_t>(n), 0);
    if (corners.empty() || n < 8) return;

    const int skip_k = std::max(1, static_cast<int>(std::round(1.25 / ds)));
    const int far_k  = std::max(skip_k + 3, static_cast<int>(std::round(3.8 / ds)));

    auto wrap = [&](int idx) { return ((idx % n) + n) % n; };

    for (size_t ci = 0; ci < corners.size(); ++ci) {
        const int c = corners[ci];
        // Compute available samples on each side without crossing adjacent corners/endpoints
        int avail_l = closed ? (n / 2 - 1) : c;
        int avail_r = closed ? (n / 2 - 1) : (n - 1 - c);
        if (corners.size() > 1) {
            const int prev_c = corners[(ci + corners.size() - 1) % corners.size()];
            const int next_c = corners[(ci + 1) % corners.size()];
            if (closed) {
                avail_l = std::min(avail_l, ((c - prev_c + n) % n) / 2);
                avail_r = std::min(avail_r, ((next_c - c + n) % n) / 2);
            } else {
                if (ci > 0) avail_l = std::min(avail_l, (c - prev_c) / 2);
                if (ci + 1 < corners.size()) avail_r = std::min(avail_r, (next_c - c) / 2);
            }
        }
        const int end_l = std::min(far_k, avail_l);
        const int end_r = std::min(far_k, avail_r);
        if (end_l - skip_k < 2 || end_r - skip_k < 2) continue;

        std::vector<Point> left_pts, right_pts;
        for (int k = end_l; k >= skip_k; --k)
            left_pts.push_back(pts[static_cast<size_t>(closed ? wrap(c - k) : (c - k))]);
        for (int k = skip_k; k <= end_r; ++k)
            right_pts.push_back(pts[static_cast<size_t>(closed ? wrap(c + k) : (c + k))]);

        const FittedLine l1 = FitLineOLS(left_pts);
        const FittedLine l2 = FitLineOLS(right_pts);
        if (!l1.valid || !l2.valid || l1.rms > 0.16 || l2.rms > 0.16) continue;

        const double denom = Cross(l1.dir, l2.dir);
        if (std::abs(denom) < 0.28) continue; // nearly parallel, not a clean corner

        const double t1   = Cross(l2.origin - l1.origin, l2.dir) / denom;
        const Point isect = l1.origin + l1.dir * t1;

        // Verify intersection lies forward of incoming flank and backward of outgoing flank
        const double d_fwd  = (isect - left_pts.back()).dot(l1.dir);
        const double d_back = (right_pts.front() - isect).dot(l2.dir);
        if (d_fwd < -0.25 || d_back < -0.25) continue;

        const double shift = Dist(isect, pts[static_cast<size_t>(c)]);
        if (shift > 1.35 || shift < 0.05) continue;
        if (isect.x < 0.0 || isect.x > width || isect.y < 0.0 || isect.y > height) continue;

        // Verify the intersection actually moves outward (away from midpoint of flanks), restoring
        // sharpness
        const Point mid = (left_pts.back() + right_pts.front()) * 0.5;
        if (Dist(isect, mid) <= Dist(pts[static_cast<size_t>(c)], mid) + 0.02) continue;

        pts[static_cast<size_t>(c)] = isect;
        // Mark the blurred samples inside the rounded zone to be trimmed
        for (int k = 1; k < skip_k; ++k) {
            trimmed_mask[static_cast<size_t>(closed ? wrap(c - k) : (c - k))] = 1;
            trimmed_mask[static_cast<size_t>(closed ? wrap(c + k) : (c + k))] = 1;
        }
    }
}

// ── Circular Arc Fitting ─────────────────────────────────────────────────────

struct ArcFitResult {
    bool valid = false;
    std::vector<Cubic> cubics;
    double max_err = 1e9;
};

ArcFitResult TryFitCircularArc(const std::vector<Point>& span, double tol) {
    ArcFitResult res;
    const size_t n = span.size();
    if (n < 6) return res;

    // Algebraic Kåsa circle fit shifted to centroid
    Point mean(0.0, 0.0);
    for (const auto& p : span) mean += p;
    mean *= (1.0 / n);

    double suu = 0, suv = 0, svv = 0, suuu = 0, svvv = 0, suvv = 0, svuu = 0;
    for (const auto& p : span) {
        const double u  = p.x - mean.x;
        const double v  = p.y - mean.y;
        const double u2 = u * u, v2 = v * v;
        suu += u2;
        suv += u * v;
        svv += v2;
        suuu += u2 * u;
        svvv += v2 * v;
        suvv += u * v2;
        svuu += v * u2;
    }
    const double det = suu * svv - suv * suv;
    if (std::abs(det) < 1e-9) return res;
    const double b1 = 0.5 * (suuu + suvv);
    const double b2 = 0.5 * (svvv + svuu);
    const double uc = (b1 * svv - b2 * suv) / det;
    const double vc = (suu * b2 - suv * b1) / det;

    double cx = mean.x + uc;
    double cy = mean.y + vc;
    double r  = std::sqrt(uc * uc + vc * vc + (suu + svv) / n);
    if (!std::isfinite(r) || r < 2.0 || r > 5000.0) return res;

    // 3 Gauss-Newton steps for exact geometric circle fit
    for (int iter = 0; iter < 3; ++iter) {
        double h00 = 0, h01 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0;
        double g0 = 0, g1 = 0, g2 = 0;
        for (const auto& p : span) {
            const double dx = p.x - cx, dy = p.y - cy;
            const double d = std::hypot(dx, dy);
            if (d < 1e-6) continue;
            const double e  = d - r;
            const double j0 = -dx / d, j1 = -dy / d, j2 = -1.0;
            h00 += j0 * j0;
            h01 += j0 * j1;
            h02 += j0 * j2;
            h11 += j1 * j1;
            h12 += j1 * j2;
            h22 += j2 * j2;
            g0 += j0 * e;
            g1 += j1 * e;
            g2 += j2 * e;
        }
        const cv::Matx33d H(h00 + 1e-6, h01, h02, h01, h11 + 1e-6, h12, h02, h12, h22 + 1e-6);
        cv::Vec3d delta;
        if (!cv::solve(H, cv::Vec3d(-g0, -g1, -g2), delta, cv::DECOMP_CHOLESKY)) break;
        cx += delta[0];
        cy += delta[1];
        r = std::max(1.5, r + delta[2]);
    }

    // Check radial error and monotone angular sweep
    double max_err = 0.0;
    double sweep   = 0.0;
    double prev_a  = std::atan2(span[0].y - cy, span[0].x - cx);
    int sign       = 0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::abs(std::hypot(span[i].x - cx, span[i].y - cy) - r);
        max_err        = std::max(max_err, e);
        if (max_err > tol) return res;
        if (i > 0) {
            const double a = std::atan2(span[i].y - cy, span[i].x - cx);
            double da      = a - prev_a;
            while (da > std::numbers::pi) da -= 2.0 * std::numbers::pi;
            while (da < -std::numbers::pi) da += 2.0 * std::numbers::pi;
            if (std::abs(da) > 0.01) {
                const int s = da > 0 ? 1 : -1;
                if (sign == 0)
                    sign = s;
                else if (sign != s)
                    return res;
            }
            sweep += da;
            prev_a = a;
        }
    }
    if (std::abs(sweep) < 0.25 || std::abs(sweep) > 2.0 * std::numbers::pi - 0.05) return res;
    // Also verify endpoints aren't far off the fitted circle
    const double r0 = std::hypot(span.front().x - cx, span.front().y - cy);
    const double r1 = std::hypot(span.back().x - cx, span.back().y - cy);
    if (std::abs(r0 - r) > tol || std::abs(r1 - r) > tol) return res;

    // Emit exact circular arc cubics (<= 90 deg per segment), pinned to span.front()/back()
    const double a0 = std::atan2(span.front().y - cy, span.front().x - cx);
    const int nseg =
        std::max(1, static_cast<int>(std::ceil(std::abs(sweep) / (0.5 * std::numbers::pi))));
    const double da = sweep / nseg;
    const double k  = (4.0 / 3.0) * std::tan(0.25 * da);

    res.cubics.reserve(static_cast<size_t>(nseg));
    for (int s = 0; s < nseg; ++s) {
        const double t0 = a0 + s * da;
        const double t1 = a0 + (s + 1) * da;
        const Point p0 =
            (s == 0) ? span.front() : Point(cx + r * std::cos(t0), cy + r * std::sin(t0));
        const Point p3 =
            (s + 1 == nseg) ? span.back() : Point(cx + r * std::cos(t1), cy + r * std::sin(t1));
        const Vec2 tan0(-std::sin(t0), std::cos(t0));
        const Vec2 tan1(-std::sin(t1), std::cos(t1));
        const Point p1 = p0 + tan0 * (k * r);
        const Point p2 = p3 - tan1 * (k * r);
        res.cubics.push_back({p0, p1, p2, p3, false});
    }
    res.max_err = max_err;
    res.valid   = true;
    return res;
}

// ── Schneider Single-Cubic Least Squares + Newton Reparameterization ─────────

Vec2 EstimateUnitTangent(const std::vector<Point>& pts, int idx, int dir, bool closed) {
    const int n = static_cast<int>(pts.size());
    auto at     = [&](int k) -> Point {
        if (closed) return pts[((k % n) + n) % n];
        return pts[static_cast<size_t>(std::clamp(k, 0, n - 1))];
    };
    const Point p0 = at(idx);
    // Weighted lookahead up to 3 samples (~2.2 px) for clean, noise-immune tangent
    Vec2 acc(0.0, 0.0);
    constexpr std::array<double, 3> kW{0.55, 0.30, 0.15};
    for (int step = 1; step <= 3; ++step) {
        const int j = idx + dir * step;
        if (!closed && (j < 0 || j >= n)) break;
        const Vec2 d   = at(j) - p0;
        const double l = Norm(d);
        if (l > 1e-7) acc += d * (kW[static_cast<size_t>(step - 1)] / l);
    }
    if (NormSq(acc) < 1e-12) return UnitVec(at(idx + dir) - p0);
    return UnitVec(acc);
}

Vec2 CenteredTangent(const std::vector<Point>& pts, int idx, bool closed) {
    const int n = static_cast<int>(pts.size());
    if (!closed && idx == 0) return EstimateUnitTangent(pts, 0, +1, false);
    if (!closed && idx == n - 1) return -EstimateUnitTangent(pts, n - 1, -1, false);
    const Vec2 fwd = EstimateUnitTangent(pts, idx, +1, closed);
    const Vec2 bwd = EstimateUnitTangent(pts, idx, -1, closed);
    const Vec2 c   = fwd - bwd;
    if (NormSq(c) < 1e-12) return fwd;
    return UnitVec(c);
}

Cubic GenerateSchneiderCubic(const std::vector<Point>& pts, int first, int last,
                             const std::vector<double>& u, Vec2 t_hat1, Vec2 t_hat2) {
    const Point p0 = pts[static_cast<size_t>(first)];
    const Point p3 = pts[static_cast<size_t>(last)];
    const int m    = last - first + 1;

    double c00 = 0.0, c01 = 0.0, c11 = 0.0;
    double x0 = 0.0, x1 = 0.0;
    for (int k = 0; k < m; ++k) {
        const double t  = u[static_cast<size_t>(k)];
        const double mt = 1.0 - t;
        const double b0 = mt * mt * mt;
        const double b1 = 3.0 * mt * mt * t;
        const double b2 = 3.0 * mt * t * t;
        const double b3 = t * t * t;
        const Vec2 a1   = t_hat1 * b1;
        const Vec2 a2   = t_hat2 * b2;

        c00 += a1.dot(a1);
        c01 += a1.dot(a2);
        c11 += a2.dot(a2);

        const Vec2 tmp = pts[static_cast<size_t>(first + k)] - (p0 * (b0 + b1) + p3 * (b2 + b3));
        x0 += a1.dot(tmp);
        x1 += a2.dot(tmp);
    }

    const double det   = c00 * c11 - c01 * c01;
    const double chord = Dist(p0, p3);
    const double eps   = 1e-6 * std::max(chord, 1.0);
    double alpha1      = chord / 3.0;
    double alpha2      = chord / 3.0;
    if (std::abs(det) > 1e-12) {
        alpha1 = (c11 * x0 - c01 * x1) / det;
        alpha2 = (c00 * x1 - c01 * x0) / det;
    }

    // Clamp pathological or negative handles smoothly (Wu-Barsky fallback)
    const double max_alpha = std::max(1.25 * chord, 1.0);
    if (alpha1 < eps || alpha2 < eps || alpha1 > max_alpha || alpha2 > max_alpha ||
        !std::isfinite(alpha1) || !std::isfinite(alpha2)) {
        alpha1 = chord / 3.0;
        alpha2 = chord / 3.0;
    }
    return {p0, p0 + t_hat1 * alpha1, p3 + t_hat2 * alpha2, p3, false};
}

double NewtonStep(const Cubic& c, Point p, double t) {
    const Vec2 q     = c.At(t) - p;
    const Vec2 d1    = c.Deriv(t);
    const Vec2 d2    = c.SecondDeriv(t);
    const double num = q.dot(d1);
    const double den = d1.dot(d1) + q.dot(d2);
    if (std::abs(den) < 1e-12) return t;
    return std::clamp(t - num / den, 0.0, 1.0);
}

struct CubicEval {
    Cubic cubic;
    double max_err  = 1e9;
    double rms_err  = 1e9;
    double fairness = 0.0;
    int split_idx   = -1;
};

/// Fit a single cubic (or straight line) to pts[first..last] with prescribed unit end tangents.
/// Note: t_left points FORWARD out of pts[first]; t_right_in points BACKWARD into pts[last]
/// (Schneider convention).
CubicEval FitSingleSpan(const std::vector<Point>& pts, int first, int last, Vec2 t_left,
                        Vec2 t_right_in, double tol, double line_tol, bool allow_line,
                        bool quick_check_only = false) {
    CubicEval ev;
    const int m    = last - first + 1;
    const Point p0 = pts[static_cast<size_t>(first)];
    const Point p3 = pts[static_cast<size_t>(last)];

    // 1. Check straight line first (if allowed)
    if (allow_line) {
        const Vec2 chord = p3 - p0;
        const double l2  = NormSq(chord);
        double max_d = 0.0, sum_sq = 0.0;
        double prev_proj = -0.1;
        bool monotone    = true;
        for (int i = first; i <= last; ++i) {
            const Point& p = pts[static_cast<size_t>(i)];
            const double d = PointToSegmentDist(p, p0, p3);
            max_d          = std::max(max_d, d);
            sum_sq += d * d;
            if (l2 > 1e-12) {
                const double proj = (p - p0).dot(chord) / l2;
                if (proj < prev_proj - 0.15) monotone = false;
                prev_proj = std::max(prev_proj, proj);
            }
        }
        if (monotone && max_d <= std::min(tol, line_tol)) {
            ev.cubic    = Cubic::MakeLine(p0, p3);
            ev.max_err  = max_d;
            ev.rms_err  = std::sqrt(sum_sq / m);
            ev.fairness = 0.0;
            return ev;
        }
    }

    if (m <= 2) {
        ev.cubic   = Cubic::MakeLine(p0, p3);
        ev.max_err = 0.0;
        ev.rms_err = 0.0;
        return ev;
    }

    // Chord-length parameterization (thread-local buffer avoids heap churn in O(N^2) DP)
    thread_local std::vector<double> u;
    u.resize(static_cast<size_t>(m));
    u[0] = 0.0;
    for (int k = 1; k < m; ++k)
        u[static_cast<size_t>(k)] =
            u[static_cast<size_t>(k - 1)] +
            Dist(pts[static_cast<size_t>(first + k - 1)], pts[static_cast<size_t>(first + k)]);
    const double total = u.back();
    if (total < 1e-9) {
        ev.cubic   = Cubic::MakeLine(p0, p3);
        ev.max_err = 0.0;
        ev.rms_err = 0.0;
        return ev;
    }
    const double inv_total = 1.0 / total;
    for (double& val : u) val *= inv_total;

    Cubic c = GenerateSchneiderCubic(pts, first, last, u, t_left, t_right_in);

    // Quick coarse rejection for DP inner loop
    if (quick_check_only) {
        const int stride = std::max(1, m / 12);
        double max_d     = 0.0;
        for (int k = 1; k + 1 < m; k += stride) {
            const double d =
                Dist(c.At(u[static_cast<size_t>(k)]), pts[static_cast<size_t>(first + k)]);
            max_d = std::max(max_d, d);
            if (max_d > 3.2 * tol) {
                ev.cubic   = c;
                ev.max_err = max_d;
                return ev;
            }
        }
    }

    // Up to 2 Newton reparameterization rounds
    double best_max = 1e18, best_rms = 1e18;
    int best_split = first + m / 2;
    Cubic best_c   = c;

    for (int iter = 0; iter < 3; ++iter) {
        double max_d = 0.0, sum_sq = 0.0;
        int worst_k = m / 2;
        for (int k = 1; k + 1 < m; ++k) {
            const double d =
                Dist(c.At(u[static_cast<size_t>(k)]), pts[static_cast<size_t>(first + k)]);
            if (d > max_d) {
                max_d   = d;
                worst_k = k;
            }
            sum_sq += d * d;
        }
        const double rms = std::sqrt(sum_sq / m);
        if (max_d < best_max) {
            best_max   = max_d;
            best_rms   = rms;
            best_split = first + worst_k;
            best_c     = c;
        }
        if (max_d <= 0.65 * tol || iter == 2 || max_d > 3.0 * tol) break;
        for (int k = 1; k + 1 < m; ++k)
            u[static_cast<size_t>(k)] =
                NewtonStep(c, pts[static_cast<size_t>(first + k)], u[static_cast<size_t>(k)]);
        c = GenerateSchneiderCubic(pts, first, last, u, t_left, t_right_in);
    }

    // Bidirectional tube check: ensure midpoint samples on cubic don't bulge far from polyline
    if (best_max <= tol) {
        double rev_max = 0.0;
        for (double t : {0.2, 0.4, 0.6, 0.8}) {
            const Point q = best_c.At(t);
            double md     = 1e18;
            for (int i = first; i < last; ++i)
                md = std::min(md, PointToSegmentDist(q, pts[static_cast<size_t>(i)],
                                                     pts[static_cast<size_t>(i + 1)]));
            rev_max = std::max(rev_max, md);
        }
        best_max = std::max(best_max, rev_max);
    }

    // Fairness energy: measure smoothness of curvature/acceleration along the cubic
    double fair = 0.0;
    if (best_max <= tol) {
        const double chord = std::max(Dist(p0, p3), 1.0);
        const Vec2 a0      = best_c.SecondDeriv(0.0);
        const Vec2 a1      = best_c.SecondDeriv(1.0);
        // Normalized jerk (change of second derivative): smaller = fairer, more circle-like cubic
        fair = NormSq(a1 - a0) / (36.0 * chord * chord + 1.0);
    }

    ev.cubic     = best_c;
    ev.max_err   = best_max;
    ev.rms_err   = best_rms;
    ev.fairness  = std::min(fair, 4.0);
    ev.split_idx = best_split;
    return ev;
}

/// Recursive Schneider fallback (always terminates with valid <= tol cubics).
void FitSpanSchneiderRec(const std::vector<Point>& pts, int first, int last, Vec2 t_left,
                         Vec2 t_right_in, double tol, double line_tol, bool allow_line, int depth,
                         std::vector<Cubic>& out) {
    if (last <= first) return;
    if (last - first == 1) {
        out.push_back(
            Cubic::MakeLine(pts[static_cast<size_t>(first)], pts[static_cast<size_t>(last)]));
        return;
    }
    const CubicEval ev =
        FitSingleSpan(pts, first, last, t_left, t_right_in, tol, line_tol, allow_line, false);
    if (ev.max_err <= tol || depth >= 10 || last - first <= 2) {
        out.push_back(ev.cubic);
        return;
    }
    int split        = std::clamp(ev.split_idx, first + 1, last - 1);
    const Vec2 t_mid = CenteredTangent(pts, split, false);
    FitSpanSchneiderRec(pts, first, split, t_left, -t_mid, tol, line_tol, allow_line, depth + 1,
                        out);
    FitSpanSchneiderRec(pts, split, last, t_mid, t_right_in, tol, line_tol, allow_line, depth + 1,
                        out);
}

/// Global DP Optimal Cubic Bézier Fitting on an open span pts[0..m-1].
/// Minimizes: sum(lambda_seg + (rms/tol)^2 + mu_fair * fairness), guaranteeing G1 continuity at
/// every interior knot and optimal minimal anchor count!
std::vector<Cubic> FitSmoothSpanDP(const std::vector<Point>& pts, Vec2 start_tan, Vec2 end_tan_in,
                                   double tol, const FitStyle& style, bool closed_seam = false) {
    const int m = static_cast<int>(pts.size());
    if (m < 2) return {};
    if (m == 2) return {Cubic::MakeLine(pts[0], pts[1])};

    // Fast path 1: entire span is a single clean line
    if (style.snap_lines && !closed_seam) {
        const CubicEval line_ev =
            FitSingleSpan(pts, 0, m - 1, start_tan, end_tan_in, tol, style.line_tol, true, false);
        if (line_ev.cubic.is_line && line_ev.max_err <= std::min(tol, style.line_tol))
            return {line_ev.cubic};
    }

    // Fast path 2: entire span is a clean circular arc
    if (style.snap_arcs && !closed_seam && m >= 6) {
        const ArcFitResult arc = TryFitCircularArc(pts, std::min(tol, style.circle_tol));
        if (arc.valid) return arc.cubics;
    }

    // For very long spans (> 220 samples), split into balanced sub-spans at midpoint G1 knot
    if (m > 220) {
        const int mid    = m / 2;
        const Vec2 t_mid = CenteredTangent(pts, mid, false);
        std::vector<Point> left(pts.begin(), pts.begin() + mid + 1);
        std::vector<Point> right(pts.begin() + mid, pts.end());
        auto c1 = FitSmoothSpanDP(left, start_tan, -t_mid, tol, style, false);
        auto c2 = FitSmoothSpanDP(right, t_mid, end_tan_in, tol, style, false);
        c1.insert(c1.end(), c2.begin(), c2.end());
        return c1;
    }

    // Build candidate knot indices (up to ~64 knots, preserving curvature extrema)
    std::vector<int> knots;
    if (m <= 64) {
        knots.resize(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) knots[static_cast<size_t>(i)] = i;
    } else {
        const double step = static_cast<double>(m - 1) / 60.0;
        knots.push_back(0);
        for (int k = 1; k < 60; ++k) {
            const int idx = static_cast<int>(std::round(k * step));
            if (idx > knots.back() && idx < m - 1) knots.push_back(idx);
        }
        knots.push_back(m - 1);
    }

    const int K = static_cast<int>(knots.size());
    std::vector<Vec2> tangents(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        if (k == 0)
            tangents[0] = start_tan;
        else if (k == K - 1)
            tangents[k] = -end_tan_in;
        else
            tangents[k] = CenteredTangent(pts, knots[static_cast<size_t>(k)], false);
    }

    constexpr double kInf       = 1e18;
    constexpr double kLambdaSeg = 1.0;
    constexpr double kMuFair    = 0.14;

    std::vector<double> dp(static_cast<size_t>(K), kInf);
    std::vector<int> prev_knot(static_cast<size_t>(K), -1);
    std::vector<Cubic> chosen_cubic(static_cast<size_t>(K));
    dp[0] = 0.0;

    for (int a = 0; a < K - 1; ++a) {
        if (dp[static_cast<size_t>(a)] >= kInf * 0.5) continue;
        int fail_streak = 0;
        for (int b = a + 1; b < K; ++b) {
            const int i0   = knots[static_cast<size_t>(a)];
            const int i1   = knots[static_cast<size_t>(b)];
            const Vec2 t_l = tangents[static_cast<size_t>(a)];
            const Vec2 t_r = -tangents[static_cast<size_t>(b)];

            const CubicEval ev = FitSingleSpan(pts, i0, i1, t_l, t_r, tol, style.line_tol,
                                               style.snap_lines, (b - a > 4));
            if (ev.max_err <= tol) {
                fail_streak          = 0;
                const double seg_pen = ev.cubic.is_line ? 0.88 * kLambdaSeg : kLambdaSeg;
                const double fit_pen = (ev.rms_err / std::max(tol, 1e-4));
                const double cost    = dp[static_cast<size_t>(a)] + seg_pen + fit_pen * fit_pen +
                                    kMuFair * ev.fairness;
                if (cost < dp[static_cast<size_t>(b)]) {
                    dp[static_cast<size_t>(b)]           = cost;
                    prev_knot[static_cast<size_t>(b)]    = a;
                    chosen_cubic[static_cast<size_t>(b)] = ev.cubic;
                }
            } else {
                ++fail_streak;
                if (ev.max_err > 3.5 * tol && fail_streak >= 4) break;
            }
        }
    }

    if (prev_knot[static_cast<size_t>(K - 1)] >= 0) {
        std::vector<Cubic> out;
        for (int cur = K - 1; cur > 0; cur = prev_knot[static_cast<size_t>(cur)])
            out.push_back(chosen_cubic[static_cast<size_t>(cur)]);
        std::reverse(out.begin(), out.end());
        return out;
    }

    // Fallback: recursive Schneider (handles ultra-tight corners/kinks between consecutive knots)
    std::vector<Cubic> fallback;
    FitSpanSchneiderRec(pts, 0, m - 1, start_tan, end_tan_in, tol, style.line_tol, style.snap_lines,
                        0, fallback);
    return fallback;
}

// ── Upright H/V Snapping ─────────────────────────────────────────────────────

void SnapUprightLines(std::vector<Cubic>& curves, bool closed, bool pin_endpoints) {
    if (curves.empty()) return;
    constexpr double kMaxSin   = 0.043619387; // sin(2.5 deg)
    constexpr double kMaxShift = 1.2;

    const size_t n = curves.size();
    for (size_t i = 0; i < n; ++i) {
        if (!curves[i].is_line) continue;
        const bool fixed_start = !closed && pin_endpoints && (i == 0);
        const bool fixed_end   = !closed && pin_endpoints && (i + 1 == n);
        if (fixed_start && fixed_end) continue;

        const Point a  = curves[i].p0;
        const Point b  = curves[i].p3;
        const Vec2 d   = b - a;
        const double l = Norm(d);
        if (l < 3.0) continue;

        Point na = a, nb = b;
        if (std::abs(d.y) <= l * kMaxSin) {
            // Nearly horizontal
            const double y = fixed_start ? a.y : (fixed_end ? b.y : 0.5 * (a.y + b.y));
            if (std::abs(y - a.y) > kMaxShift || std::abs(y - b.y) > kMaxShift) continue;
            na.y = nb.y = y;
        } else if (std::abs(d.x) <= l * kMaxSin) {
            // Nearly vertical
            const double x = fixed_start ? a.x : (fixed_end ? b.x : 0.5 * (a.x + b.x));
            if (std::abs(x - a.x) > kMaxShift || std::abs(x - b.x) > kMaxShift) continue;
            na.x = nb.x = x;
        } else {
            continue;
        }

        curves[i] = Cubic::MakeLine(na, nb);
        // Keep adjacent cubics watertight at moved anchors
        const Vec2 da = na - a;
        const Vec2 db = nb - b;
        if (NormSq(da) > 0.0 && (closed || i > 0)) {
            auto& prev = curves[(i + n - 1) % n];
            prev.p3    = na;
            if (prev.is_line)
                prev = Cubic::MakeLine(prev.p0, prev.p3);
            else
                prev.p2 += da;
        }
        if (NormSq(db) > 0.0 && (closed || i + 1 < n)) {
            auto& next = curves[(i + 1) % n];
            next.p0    = nb;
            if (next.is_line)
                next = Cubic::MakeLine(next.p0, next.p3);
            else
                next.p1 += db;
        }
    }
}

// ── Core Single-Polyline Fitter ──────────────────────────────────────────────

std::vector<Cubic> FitPolylineInternal(const std::vector<Point>& raw, bool closed,
                                       const FitStyle& style, bool pin_endpoints,
                                       EdgeClass edge_class, int width, int height,
                                       std::vector<uint8_t>* out_is_corner) {
    std::vector<Point> clean = CleanPolyline(raw, closed);
    if (clean.size() < (closed ? 3u : 2u)) {
        if (out_is_corner) out_is_corner->clear();
        return {};
    }

    // Effective tolerance & smoothing by edge class
    double eff_tol   = style.tol;
    double eff_sigma = style.sigma;
    double eff_cdeg  = style.corner_deg;
    bool restore     = style.restore_corners;
    if (edge_class == EdgeClass::SmoothContour) {
        const double dim_scale =
            (width > 0 && height > 0)
                ? std::clamp(std::sqrt(static_cast<double>(width) * height) / 512.0, 0.35, 2.2)
                : 1.0;
        eff_tol   = std::max(style.tol, 0.75 * dim_scale);
        eff_sigma = std::max(style.sigma, 3.8 * dim_scale);
        eff_cdeg  = 180.0; // no sharp corners on quantized tone contours
        restore   = false;
    } else if (edge_class == EdgeClass::Hard) {
        eff_tol   = std::max(style.tol, 0.48);
        eff_sigma = std::max(style.sigma, 0.55);
        restore   = false;
    }

    // Perimeter / length computation for small-feature adaptive tightening
    double total_len = 0.0;
    const size_t cn  = clean.size();
    const size_t ce  = closed ? cn : (cn - 1);
    for (size_t i = 0; i < ce; ++i) total_len += Dist(clean[i], clean[(i + 1) % cn]);
    if (total_len < 1e-4) return {};
    if (total_len < 24.0 && edge_class == EdgeClass::CrispAA) {
        eff_tol = std::min(eff_tol, std::max(0.14, total_len * 0.012));
    }
    if (edge_class == EdgeClass::SmoothContour) {
        eff_sigma = std::min(eff_sigma, std::max(0.6, total_len * 0.06));
    }

    // Pure pixel-grid Hard chains (1px holes, 1px lines, checkerboards, axis-aligned pixel art):
    // preserve exact integer pixel-grid corners with ZERO Gaussian shrinkage!
    if (edge_class == EdgeClass::Hard) {
        bool all_integer = true;
        bool all_hv      = true;
        for (size_t i = 0; i < cn; ++i) {
            if (std::abs(clean[i].x - std::round(clean[i].x)) > 1e-3 ||
                std::abs(clean[i].y - std::round(clean[i].y)) > 1e-3) {
                all_integer = false;
                break;
            }
            if (i < ce) {
                const Vec2 d = clean[(i + 1) % cn] - clean[i];
                if (std::abs(d.x) > 1e-3 && std::abs(d.y) > 1e-3) all_hv = false;
            }
        }
        if (all_integer && all_hv) {
            auto segs = SimplifyCollinearLines(clean, closed, 0.01);
            if (out_is_corner) out_is_corner->assign(segs.size() + (closed ? 0 : 1), 1);
            return segs;
        }
    }

    const double raw_area  = closed ? PolylineSignedArea(clean) : 0.0;
    const double ds        = std::clamp(total_len < 16.0 ? 0.45 : 0.72, 0.35, 0.85);
    std::vector<Point> pts = closed ? ResampleClosed(clean, ds) : ResampleOpen(clean, ds);

    // 1. Detect corners on lightly pre-smoothed or raw resampled polyline
    std::vector<int> corners = DetectCorners(pts, closed, ds, eff_cdeg);

    // 2. Blur-corner restoration on CrispAA chains
    std::vector<uint8_t> trimmed;
    if (restore && !corners.empty() && width > 0 && height > 0) {
        RestoreBlurredCorners(pts, corners, closed, ds, width, height, trimmed);
    }

    // 3. Split into corner-to-corner smooth spans, smooth each span with pinned ends, and run DP
    std::vector<Cubic> result;
    std::vector<uint8_t> corner_flags;

    auto extract_and_fit_span = [&](const std::vector<Point>& raw_span, bool is_closed_seam) {
        if (raw_span.size() < 2) return;
        const std::vector<Point> smoothed =
            is_closed_seam ? raw_span : SmoothPinnedOpen(raw_span, eff_sigma, ds);
        const Vec2 t_start = EstimateUnitTangent(smoothed, 0, +1, false);
        const Vec2 t_end_in =
            EstimateUnitTangent(smoothed, static_cast<int>(smoothed.size()) - 1, -1, false);
        std::vector<Cubic> segs =
            FitSmoothSpanDP(smoothed, t_start, t_end_in, eff_tol, style, is_closed_seam);
        for (size_t k = 0; k < segs.size(); ++k) {
            result.push_back(segs[k]);
            corner_flags.push_back((k == 0 && !is_closed_seam) ? 1 : 0);
        }
    };

    if (closed) {
        if (corners.empty()) {
            // Smooth closed loop: cyclic smooth, pick highest-curvature vertex as G1 seam
            std::vector<Point> sm = SmoothClosed(pts, eff_sigma, ds);
            const int n           = static_cast<int>(sm.size());
            int seam              = 0;
            double best_k         = -1.0;
            for (int i = 0; i < n; ++i) {
                const Vec2 d1 =
                    sm[static_cast<size_t>(i)] - sm[static_cast<size_t>((i + n - 1) % n)];
                const Vec2 d2  = sm[static_cast<size_t>((i + 1) % n)] - sm[static_cast<size_t>(i)];
                const double k = std::abs(Cross(d1, d2)) / (Norm(d1) * Norm(d2) + 1e-9);
                if (k > best_k) {
                    best_k = k;
                    seam   = i;
                }
            }
            std::vector<Point> loop_span;
            loop_span.reserve(static_cast<size_t>(n + 1));
            for (int i = 0; i <= n; ++i)
                loop_span.push_back(sm[static_cast<size_t>((seam + i) % n)]);
            const Vec2 t_seam = CenteredTangent(sm, seam, true);
            std::vector<Cubic> segs =
                FitSmoothSpanDP(loop_span, t_seam, -t_seam, eff_tol, style, true);
            for (const auto& c : segs) {
                result.push_back(c);
                corner_flags.push_back(0);
            }
        } else {
            const int n     = static_cast<int>(pts.size());
            const size_t nc = corners.size();
            for (size_t ci = 0; ci < nc; ++ci) {
                const int a   = corners[ci];
                const int b   = corners[(ci + 1) % nc];
                const int len = (b > a) ? (b - a) : (n - a + b);
                std::vector<Point> span;
                span.reserve(static_cast<size_t>(len + 1));
                span.push_back(pts[static_cast<size_t>(a)]);
                for (int step = 1; step < len; ++step) {
                    const int idx = (a + step) % n;
                    if (!trimmed.empty() && trimmed[static_cast<size_t>(idx)]) continue;
                    span.push_back(pts[static_cast<size_t>(idx)]);
                }
                span.push_back(pts[static_cast<size_t>(b)]);
                extract_and_fit_span(span, false);
            }
        }
    } else {
        // Open chain: junctions at 0 and n-1 are always corner-pinned endpoints
        std::vector<int> splits;
        splits.push_back(0);
        for (int c : corners)
            if (c > 0 && c + 1 < static_cast<int>(pts.size())) splits.push_back(c);
        splits.push_back(static_cast<int>(pts.size()) - 1);

        for (size_t si = 0; si + 1 < splits.size(); ++si) {
            const int a = splits[si];
            const int b = splits[si + 1];
            std::vector<Point> span;
            span.reserve(static_cast<size_t>(b - a + 1));
            span.push_back(pts[static_cast<size_t>(a)]);
            for (int idx = a + 1; idx < b; ++idx) {
                if (!trimmed.empty() && trimmed[static_cast<size_t>(idx)]) continue;
                span.push_back(pts[static_cast<size_t>(idx)]);
            }
            span.push_back(pts[static_cast<size_t>(b)]);
            extract_and_fit_span(span, false);
        }
        corner_flags.push_back(1); // end junction is pinned
    }

    // 4. Optional upright snapping
    if (style.snap_upright && edge_class != EdgeClass::SmoothContour) {
        SnapUprightLines(result, closed, pin_endpoints);
    }

    // 5. Closed-loop area collapse guard
    if (closed && std::abs(raw_area) > 0.5) {
        const double fitted_area = SignedLoopArea(result);
        if (fitted_area * raw_area <= 0.0 || std::abs(fitted_area) < 0.45 * std::abs(raw_area)) {
            result = SimplifyCollinearLines(clean, true, 0.05);
            corner_flags.assign(result.size(), 1);
        }
    }

    // 6. Local self-intersection recovery (tighten ONLY this chain, never global fallback!)
    if (!result.empty()) {
        std::vector<Point> flat = FlattenChain(result, 0.05);
        if (closed && flat.size() > 1 && Dist(flat.front(), flat.back()) < 1e-4) flat.pop_back();
        if (PolylineSelfIntersects(flat, closed)) {
            if (eff_tol > 0.12) {
                FitStyle tighter        = style;
                tighter.tol             = eff_tol * 0.45;
                tighter.sigma           = eff_sigma * 0.4;
                tighter.restore_corners = false;
                tighter.snap_upright    = false;
                return FitPolylineInternal(clean, closed, tighter, pin_endpoints,
                                           EdgeClass::CrispAA, width, height, out_is_corner);
            }
            result = SimplifyCollinearLines(clean, closed, 0.05);
            corner_flags.assign(result.size() + (closed ? 0 : 1), 1);
        }
    }

    if (out_is_corner) *out_is_corner = std::move(corner_flags);
    return result;
}

} // namespace

std::vector<Point> FlattenCubic(const Cubic& c, double tolerance) {
    std::vector<Point> out;
    out.push_back(c.p0);
    if (c.is_line) {
        out.push_back(c.p3);
        return out;
    }
    const double tol_sq = std::max(tolerance * tolerance, 1e-10);
    FlattenCubicRec(c.p0, c.p1, c.p2, c.p3, tol_sq, 0, out);
    return out;
}

std::vector<Point> FlattenChain(const std::vector<Cubic>& segs, double tolerance) {
    std::vector<Point> out;
    if (segs.empty()) return out;
    out.push_back(segs.front().p0);
    const double tol_sq = std::max(tolerance * tolerance, 1e-10);
    for (const auto& c : segs) {
        if (c.is_line) {
            out.push_back(c.p3);
        } else {
            FlattenCubicRec(c.p0, c.p1, c.p2, c.p3, tol_sq, 0, out);
        }
    }
    return out;
}

std::vector<Cubic> FitPolylineToCubics(const std::vector<Point>& pts, bool closed,
                                       const FitStyle& style, bool pin_endpoints,
                                       EdgeClass edge_class, std::vector<uint8_t>* out_is_corner) {
    return FitPolylineInternal(pts, closed, style, pin_endpoints, edge_class, 0, 0, out_is_corner);
}

void FitPlanarCurves(const ImageData& img, PlanarMap& map, const FitStyle& style) {
    const int n_chains = static_cast<int>(map.chains.size());
    if (n_chains == 0) return;

    // 1. Fit every canonical BoundaryChain in parallel (bit-exact watertightness across faces!)
    ParallelFor(map.chains.size(), [&](size_t cid) {
        auto& chain = map.chains[cid];
        if (chain.samples.size() < 2) return;

        // Border chains are straight frame edges -> exact collinear simplification
        if (chain.on_border) {
            chain.curves = SimplifyCollinearLines(chain.samples, chain.closed, 0.01);
            chain.is_corner.assign(chain.curves.size() + (chain.closed ? 0 : 1), 1);
            return;
        }

        // Fit DP Bézier curves
        chain.curves =
            FitPolylineInternal(chain.samples, chain.closed, style, !chain.closed, chain.edge_class,
                                img.width, img.height, &chain.is_corner);

        // Enforce exact endpoint pinning to junction coordinates for open chains
        if (!chain.closed && !chain.curves.empty()) {
            const Point p_start = chain.start_junction >= 0
                                      ? map.junctions[chain.start_junction].pos
                                      : chain.samples.front();
            const Point p_end   = chain.end_junction >= 0 ? map.junctions[chain.end_junction].pos
                                                          : chain.samples.back();
            chain.curves.front().p0 = p_start;
            chain.curves.back().p3  = p_end;
            if (chain.curves.front().is_line)
                chain.curves.front() =
                    Cubic::MakeLine(chain.curves.front().p0, chain.curves.front().p3);
            if (chain.curves.back().is_line)
                chain.curves.back() =
                    Cubic::MakeLine(chain.curves.back().p0, chain.curves.back().p3);
        }

        // Exact primitive recognition on closed unsplit interior loops
        if (style.detect_shapes && chain.closed && !chain.on_border &&
            chain.edge_class != EdgeClass::SmoothContour && !chain.curves.empty()) {
            const PrimitiveShape prim =
                RecognizePrimitive(chain.curves, chain.edge_class == EdgeClass::Hard);
            if (prim.Valid()) {
                const bool cw   = SignedLoopArea(chain.curves) >= 0.0;
                chain.primitive = prim;
                chain.curves    = prim.ToCubics(cw);
                chain.is_corner.assign(chain.curves.size(),
                                       (prim.kind == PrimitiveKind::Rectangle ||
                                        prim.kind == PrimitiveKind::RegularPolygon)
                                           ? 1
                                           : 0);
            }
        }
    });

    // 2. Local cross-chain planar non-crossing verification via spatial grid (4x4 px cells)
    // Only catches rare cases where two nearby thin-strip chains bulge across each other,
    // and tightens ONLY the offending pair!
    struct SegRef {
        int chain_id;
        Point a, b;
    };

    const int cell_sz = 4;
    const int gx      = (map.width + cell_sz - 1) / cell_sz + 1;
    std::unordered_map<int64_t, std::vector<SegRef>> grid;

    auto key_of = [&](int cx, int cy) -> int64_t {
        return (static_cast<int64_t>(cy) << 32) | static_cast<uint32_t>(cx);
    };

    std::vector<uint8_t> offending(static_cast<size_t>(n_chains), 0);
    for (int cid = 0; cid < n_chains; ++cid) {
        const auto& c = map.chains[static_cast<size_t>(cid)];
        if (c.on_border || c.curves.empty()) continue;
        std::vector<Point> poly = FlattenChain(c.curves, 0.08);
        if (poly.size() < 2) continue;
        const size_t n = poly.size();
        const size_t m = c.closed ? (Dist(poly.front(), poly.back()) < 1e-4 ? n - 1 : n) : (n - 1);
        for (size_t i = 0; i < m; ++i) {
            const Point a = poly[i];
            const Point b = poly[(i + 1) % n];
            const int x0 =
                std::clamp(static_cast<int>(std::floor(std::min(a.x, b.x) / cell_sz)), 0, gx);
            const int x1 =
                std::clamp(static_cast<int>(std::floor(std::max(a.x, b.x) / cell_sz)), 0, gx);
            const int y0 = std::max(0, static_cast<int>(std::floor(std::min(a.y, b.y) / cell_sz)));
            const int y1 = std::max(0, static_cast<int>(std::floor(std::max(a.y, b.y) / cell_sz)));
            for (int cy = y0; cy <= y1; ++cy) {
                for (int cx = x0; cx <= x1; ++cx) {
                    auto& bucket = grid[key_of(cx, cy)];
                    for (const auto& other : bucket) {
                        if (other.chain_id == cid) continue;
                        // Skip shared junction endpoint touches
                        if (Dist(a, other.a) < 1e-3 || Dist(a, other.b) < 1e-3 ||
                            Dist(b, other.a) < 1e-3 || Dist(b, other.b) < 1e-3)
                            continue;
                        if (SegmentsProperlyIntersect(a, b, other.a, other.b)) {
                            offending[static_cast<size_t>(cid)]            = 1;
                            offending[static_cast<size_t>(other.chain_id)] = 1;
                        }
                    }
                    bucket.push_back({cid, a, b});
                }
            }
        }
    }

    // Locally tighten ONLY offending chains (preserves smooth curves everywhere else!)
    for (int cid = 0; cid < n_chains; ++cid) {
        if (!offending[static_cast<size_t>(cid)]) continue;
        auto& chain           = map.chains[static_cast<size_t>(cid)];
        chain.primitive       = PrimitiveShape{};
        FitStyle tight        = style;
        tight.tol             = std::min(style.tol * 0.35, 0.12);
        tight.sigma           = 0.0;
        tight.restore_corners = false;
        tight.snap_upright    = false;
        chain.curves =
            FitPolylineInternal(chain.samples, chain.closed, tight, !chain.closed,
                                EdgeClass::CrispAA, img.width, img.height, &chain.is_corner);
        if (!chain.closed && !chain.curves.empty()) {
            if (chain.start_junction >= 0)
                chain.curves.front().p0 = map.junctions[chain.start_junction].pos;
            if (chain.end_junction >= 0)
                chain.curves.back().p3 = map.junctions[chain.end_junction].pos;
        }
    }
}

} // namespace neroued::vectorizer::detail
