#include "detail/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

constexpr double kKappa = 0.55228474983079356; // 4 * (sqrt(2) - 1) / 3

Point RotatePoint(Point p, double cos_a, double sin_a) {
    return {p.x * cos_a - p.y * sin_a, p.x * sin_a + p.y * cos_a};
}

/// Exact distance from local point p to axis-aligned ellipse (rx, ry).
double DistToEllipse(Point p, double rx, double ry) {
    const double ax = std::abs(p.x);
    const double ay = std::abs(p.y);
    if (rx < 1e-6 || ry < 1e-6) return std::hypot(ax, ay);
    double t = std::atan2(ay * rx, ax * ry);
    // 4 Newton steps on f(t) = (rx*cos t - ax)*(-rx*sin t) + (ry*sin t - ay)*(ry*cos t) = 0
    for (int iter = 0; iter < 5; ++iter) {
        const double ct = std::cos(t), st = std::sin(t);
        const double ex = rx * ct - ax;
        const double ey = ry * st - ay;
        const double f  = -rx * st * ex + ry * ct * ey;
        const double df = (rx * rx - ry * ry) * (st * st - ct * ct) + rx * ax * ct + ry * ay * st;
        if (std::abs(df) < 1e-12) break;
        t = std::clamp(t - f / df, 0.0, 0.5 * std::numbers::pi);
    }
    const double dx = rx * std::cos(t) - ax;
    const double dy = ry * std::sin(t) - ay;
    return std::hypot(dx, dy);
}

/// Exact unsigned distance to boundary of axis-aligned rounded box (half-extents hx, hy, radius r).
double DistToRoundedBoxBoundary(Point p, double hx, double hy, double r) {
    const double qx      = std::abs(p.x) - (hx - r);
    const double qy      = std::abs(p.y) - (hy - r);
    const double outside = std::hypot(std::max(qx, 0.0), std::max(qy, 0.0));
    const double inside  = std::min(std::max(qx, qy), 0.0);
    const double sdf     = outside + inside - r;
    return std::abs(sdf);
}

/// Weighted polyline moments via Green's theorem.
struct PolyMoments {
    double signed_area = 0.0;
    double abs_area    = 0.0;
    double perimeter   = 0.0;
    Point centroid{};
    double cov_xx = 0.0;
    double cov_yy = 0.0;
    double cov_xy = 0.0;
};

PolyMoments ComputePolyMoments(const std::vector<Point>& pts) {
    PolyMoments m;
    const size_t n = pts.size();
    if (n < 3) return m;
    double area2 = 0.0, cx = 0.0, cy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const Point& a = pts[i];
        const Point& b = pts[(i + 1) % n];
        const double c = Cross(a, b);
        area2 += c;
        cx += (a.x + b.x) * c;
        cy += (a.y + b.y) * c;
        m.perimeter += Dist(a, b);
    }
    m.signed_area = 0.5 * area2;
    m.abs_area    = std::abs(m.signed_area);
    if (m.abs_area < 1e-6) return m;
    m.centroid = {cx / (3.0 * area2), cy / (3.0 * area2)};

    double ixx = 0.0, iyy = 0.0, ixy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const Point a  = pts[i] - m.centroid;
        const Point b  = pts[(i + 1) % n] - m.centroid;
        const double c = Cross(a, b);
        ixx += (a.x * a.x + a.x * b.x + b.x * b.x) * c;
        iyy += (a.y * a.y + a.y * b.y + b.y * b.y) * c;
        ixy += (2.0 * a.x * a.y + a.x * b.y + b.x * a.y + 2.0 * b.x * b.y) * c;
    }
    // Divide by signed_area so signs cancel regardless of CW/CCW winding.
    m.cov_xx = ixx / (12.0 * m.signed_area);
    m.cov_yy = iyy / (12.0 * m.signed_area);
    m.cov_xy = ixy / (24.0 * m.signed_area);
    return m;
}

/// Resample closed polygon densely by arc length for uniform error weighting.
std::vector<Point> ResampleClosedUniform(const std::vector<Point>& pts, double step) {
    std::vector<Point> out;
    if (pts.size() < 3) return out;
    const size_t n = pts.size();
    double total   = 0.0;
    for (size_t i = 0; i < n; ++i) total += Dist(pts[i], pts[(i + 1) % n]);
    if (total < 1e-6) return out;
    const int count = std::clamp(static_cast<int>(std::ceil(total / step)), 32, 1024);
    const double ds = total / count;
    out.reserve(static_cast<size_t>(count));

    size_t seg       = 0;
    double seg_start = 0.0;
    double seg_len   = Dist(pts[0], pts[1 % n]);
    for (int k = 0; k < count; ++k) {
        const double target = k * ds;
        while (seg + 1 < n && seg_start + seg_len < target) {
            seg_start += seg_len;
            ++seg;
            seg_len = Dist(pts[seg], pts[(seg + 1) % n]);
        }
        const double t =
            seg_len > 1e-12 ? std::clamp((target - seg_start) / seg_len, 0.0, 1.0) : 0.0;
        const Point& a = pts[seg];
        const Point& b = pts[(seg + 1) % n];
        out.push_back(a + (b - a) * t);
    }
    return out;
}

/// Dominant edge angle modulo pi/2 weighted by squared segment length (for squares/rects).
double DominantRectAngle(const std::vector<Point>& pts) {
    double re = 0.0, im = 0.0;
    const size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec2 d   = pts[(i + 1) % n] - pts[i];
        const double l = Norm(d);
        if (l < 1e-6) continue;
        const double ang = std::atan2(d.y, d.x);
        const double w   = l * l;
        re += w * std::cos(4.0 * ang);
        im += w * std::sin(4.0 * ang);
    }
    if (std::hypot(re, im) < 1e-9) return 0.0;
    return 0.25 * std::atan2(im, re);
}

double SnapCardinalAngle(double angle, double snap_rad) {
    constexpr double kHalfPi = 0.5 * std::numbers::pi;
    const double nearest     = std::round(angle / kHalfPi) * kHalfPi;
    return std::abs(angle - nearest) <= snap_rad ? nearest : angle;
}

} // namespace

std::vector<Cubic> PrimitiveShape::ToCubics(bool clockwise) const {
    std::vector<Cubic> segs;
    const double ca = std::cos(rotation);
    const double sa = std::sin(rotation);
    auto xform      = [&](Point local) { return center + RotatePoint(local, ca, sa); };

    if (kind == PrimitiveKind::Circle || kind == PrimitiveKind::Ellipse) {
        const double rx = 0.5 * width;
        const double ry = 0.5 * height;
        const double kx = kKappa * rx;
        const double ky = kKappa * ry;
        // 4 CW arcs in screen (y-down) coordinates: (rx,0) -> (0,ry) -> (-rx,0) -> (0,-ry) ->
        // (rx,0)
        segs = {
            {xform({rx, 0.0}), xform({rx, ky}), xform({kx, ry}), xform({0.0, ry}), false},
            {xform({0.0, ry}), xform({-kx, ry}), xform({-rx, ky}), xform({-rx, 0.0}), false},
            {xform({-rx, 0.0}), xform({-rx, -ky}), xform({-kx, -ry}), xform({0.0, -ry}), false},
            {xform({0.0, -ry}), xform({kx, -ry}), xform({rx, -ky}), xform({rx, 0.0}), false},
        };
    } else if (kind == PrimitiveKind::Rectangle) {
        const double hx = 0.5 * width;
        const double hy = 0.5 * height;
        const Point tl  = xform({-hx, -hy});
        const Point tr  = xform({hx, -hy});
        const Point br  = xform({hx, hy});
        const Point bl  = xform({-hx, hy});
        segs            = {
            Cubic::MakeLine(tl, tr),
            Cubic::MakeLine(tr, br),
            Cubic::MakeLine(br, bl),
            Cubic::MakeLine(bl, tl),
        };
    } else if (kind == PrimitiveKind::RoundedRect) {
        const double hx = 0.5 * width;
        const double hy = 0.5 * height;
        const double r  = std::clamp(radius, 0.0, std::min(hx, hy));
        if (r < 1e-3) {
            PrimitiveShape rect = *this;
            rect.kind           = PrimitiveKind::Rectangle;
            return rect.ToCubics(clockwise);
        }
        const double kr = kKappa * r;
        const double ix = hx - r;
        const double iy = hy - r;
        // Top edge (-ix, -hy) -> (ix, -hy)
        if (ix > 1e-4) segs.push_back(Cubic::MakeLine(xform({-ix, -hy}), xform({ix, -hy})));
        // Top-right arc: (ix, -hy) -> (hx, -iy)
        segs.push_back({xform({ix, -hy}), xform({ix + kr, -hy}), xform({hx, -iy - kr}),
                        xform({hx, -iy}), false});
        // Right edge
        if (iy > 1e-4) segs.push_back(Cubic::MakeLine(xform({hx, -iy}), xform({hx, iy})));
        // Bottom-right arc: (hx, iy) -> (ix, hy)
        segs.push_back(
            {xform({hx, iy}), xform({hx, iy + kr}), xform({ix + kr, hy}), xform({ix, hy}), false});
        // Bottom edge
        if (ix > 1e-4) segs.push_back(Cubic::MakeLine(xform({ix, hy}), xform({-ix, hy})));
        // Bottom-left arc: (-ix, hy) -> (-hx, iy)
        segs.push_back({xform({-ix, hy}), xform({-ix - kr, hy}), xform({-hx, iy + kr}),
                        xform({-hx, iy}), false});
        // Left edge
        if (iy > 1e-4) segs.push_back(Cubic::MakeLine(xform({-hx, iy}), xform({-hx, -iy})));
        // Top-left arc: (-hx, -iy) -> (-ix, -hy)
        segs.push_back({xform({-hx, -iy}), xform({-hx, -iy - kr}), xform({-ix - kr, -hy}),
                        xform({-ix, -hy}), false});
    } else if (kind == PrimitiveKind::RegularPolygon && sides >= 3) {
        segs.reserve(static_cast<size_t>(sides));
        const double step = 2.0 * std::numbers::pi / sides;
        for (int k = 0; k < sides; ++k) {
            const double a0 = rotation + step * k;
            const double a1 = rotation + step * ((k + 1) % sides);
            const Point p0  = center + Point(radius * std::cos(a0), radius * std::sin(a0));
            const Point p1  = center + Point(radius * std::cos(a1), radius * std::sin(a1));
            segs.push_back(Cubic::MakeLine(p0, p1));
        }
    }

    if (!clockwise) segs = ReverseCubics(std::move(segs));
    return segs;
}

PrimitiveShape RecognizePrimitive(const std::vector<Cubic>& loop, bool is_hard) {
    PrimitiveShape none;
    if (loop.empty()) return none;

    std::vector<Point> poly = FlattenChain(loop, 0.03);
    if (poly.size() < 4) return none;
    if (Dist(poly.front(), poly.back()) < 1e-4) poly.pop_back();
    if (poly.size() < 3) return none;

    const PolyMoments m = ComputePolyMoments(poly);
    if (m.abs_area < 20.0 || m.perimeter < 16.0) return none;

    const double trace   = m.cov_xx + m.cov_yy;
    const double diff    = m.cov_xx - m.cov_yy;
    const double disc    = std::hypot(diff, 2.0 * m.cov_xy);
    const double lam_max = 0.5 * (trace + disc);
    const double lam_min = std::max(0.0, 0.5 * (trace - disc));
    if (lam_min < 0.25) return none;

    const double est_diam = 4.0 * std::sqrt(lam_max);
    const double max_tol =
        std::clamp(std::max(is_hard ? 0.52 : 0.28, 0.0055 * est_diam), 0.28, 0.80);
    const double rms_tol  = 0.52 * max_tol;
    const double area_tol = is_hard ? 0.035 : 0.022;

    const std::vector<Point> samples = ResampleClosedUniform(poly, 0.5);
    if (samples.size() < 16) return none;

    const double moment_angle = 0.5 * std::atan2(2.0 * m.cov_xy, diff);
    const double snap_rad     = 1.8 * std::numbers::pi / 180.0;

    // 1. Circle
    {
        double cx = m.centroid.x, cy = m.centroid.y;
        double r = std::sqrt(m.abs_area / std::numbers::pi);
        // 4 Gauss-Newton iterations minimizing sum((|p - c| - r)^2)
        for (int iter = 0; iter < 4; ++iter) {
            double h00 = 0, h01 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0;
            double g0 = 0, g1 = 0, g2 = 0;
            for (const auto& p : samples) {
                const double dx = p.x - cx, dy = p.y - cy;
                const double d = std::hypot(dx, dy);
                if (d < 1e-6) continue;
                const double res = d - r;
                const double j0  = -dx / d;
                const double j1  = -dy / d;
                const double j2  = -1.0;
                h00 += j0 * j0;
                h01 += j0 * j1;
                h02 += j0 * j2;
                h11 += j1 * j1;
                h12 += j1 * j2;
                h22 += j2 * j2;
                g0 += j0 * res;
                g1 += j1 * res;
                g2 += j2 * res;
            }
            const cv::Matx33d H(h00 + 1e-6, h01, h02, h01, h11 + 1e-6, h12, h02, h12, h22 + 1e-6);
            const cv::Vec3d rhs(-g0, -g1, -g2);
            cv::Vec3d delta;
            if (!cv::solve(H, rhs, delta, cv::DECOMP_CHOLESKY)) break;
            cx += delta[0];
            cy += delta[1];
            r = std::max(1.0, r + delta[2]);
            if (cv::norm(delta) < 1e-5) break;
        }
        double max_e = 0.0, sum_sq = 0.0;
        for (const auto& p : samples) {
            const double e = std::abs(std::hypot(p.x - cx, p.y - cy) - r);
            max_e          = std::max(max_e, e);
            sum_sq += e * e;
        }
        const double rms      = std::sqrt(sum_sq / samples.size());
        const double area_err = std::abs(std::numbers::pi * r * r - m.abs_area) / m.abs_area;
        if (max_e <= max_tol && rms <= rms_tol && area_err <= area_tol) {
            PrimitiveShape s;
            s.kind   = PrimitiveKind::Circle;
            s.center = {cx, cy};
            s.width  = 2.0 * r;
            s.height = 2.0 * r;
            return s;
        }
    }

    // 2. Ellipse
    {
        double rx    = 2.0 * std::sqrt(lam_max);
        double ry    = 2.0 * std::sqrt(lam_min);
        double angle = SnapCardinalAngle(moment_angle, snap_rad);
        Point ctr    = m.centroid;

        auto eval_ellipse = [&](Point c, double a, double b, double ang, double& rms_out) {
            const double ca = std::cos(ang), sa = std::sin(ang);
            double mx = 0.0, sq = 0.0;
            for (const auto& p : samples) {
                const Point d = p - c;
                const Point lp{d.x * ca + d.y * sa, -d.x * sa + d.y * ca};
                const double e = DistToEllipse(lp, a, b);
                mx             = std::max(mx, e);
                sq += e * e;
            }
            rms_out = std::sqrt(sq / samples.size());
            return mx;
        };

        double rms_e = 0.0;
        double max_e = eval_ellipse(ctr, rx, ry, angle, rms_e);
        if (max_e <= 2.2 * max_tol) {
            // Brief coordinate refinement on (rx, ry, angle, cx, cy)
            for (double step : {0.25, 0.08, 0.025}) {
                for (int param = 0; param < 5; ++param) {
                    for (int dir : {-1, 1}) {
                        Point tc   = ctr;
                        double trx = rx, try_ = ry, tang = angle;
                        if (param == 0)
                            trx += dir * step;
                        else if (param == 1)
                            try_ += dir * step;
                        else if (param == 2)
                            tang += dir * step * 0.04;
                        else if (param == 3)
                            tc.x += dir * step;
                        else
                            tc.y += dir * step;
                        if (trx < 1.0 || try_ < 1.0) continue;
                        double trms      = 0.0;
                        const double tmx = eval_ellipse(tc, trx, try_, tang, trms);
                        if (trms < rms_e - 1e-5 && tmx <= max_e + 0.05) {
                            ctr   = tc;
                            rx    = trx;
                            ry    = try_;
                            angle = tang;
                            rms_e = trms;
                            max_e = tmx;
                        }
                    }
                }
            }
            const double snapped = SnapCardinalAngle(angle, snap_rad);
            double srms          = 0.0;
            const double smx     = eval_ellipse(ctr, rx, ry, snapped, srms);
            if (smx <= max_tol && srms <= rms_tol) {
                angle = snapped;
                max_e = smx;
                rms_e = srms;
            }
            const double area_err = std::abs(std::numbers::pi * rx * ry - m.abs_area) / m.abs_area;
            if (max_e <= max_tol && rms_e <= rms_tol && area_err <= area_tol) {
                PrimitiveShape s;
                s.kind     = PrimitiveKind::Ellipse;
                s.center   = ctr;
                s.width    = 2.0 * rx;
                s.height   = 2.0 * ry;
                s.rotation = angle;
                return s;
            }
        }
    }

    // 3 & 4. Rectangle and RoundedRect
    {
        const double edge_angle = DominantRectAngle(poly);
        std::array<double, 4> cand_angles{
            0.0,
            SnapCardinalAngle(edge_angle, snap_rad),
            edge_angle,
            SnapCardinalAngle(moment_angle, snap_rad),
        };

        auto test_box = [&](double ang, PrimitiveShape& best_shape, double& best_score) {
            const double ca = std::cos(ang), sa = std::sin(ang);
            double min_u = 1e18, max_u = -1e18, min_v = 1e18, max_v = -1e18;
            for (const auto& p : samples) {
                const Point d  = p - m.centroid;
                const double u = d.x * ca + d.y * sa;
                const double v = -d.x * sa + d.y * ca;
                min_u          = std::min(min_u, u);
                max_u          = std::max(max_u, u);
                min_v          = std::min(min_v, v);
                max_v          = std::max(max_v, v);
            }
            const double w = max_u - min_u;
            const double h = max_v - min_v;
            if (w < 2.0 || h < 2.0) return;
            const double cu = 0.5 * (min_u + max_u);
            const double cv = 0.5 * (min_v + max_v);
            const Point ctr = m.centroid + Point(cu * ca - cv * sa, cu * sa + cv * ca);
            const double hx = 0.5 * w;
            const double hy = 0.5 * h;

            auto eval_r = [&](double r, double& rms_out) {
                double mx = 0.0, sq = 0.0;
                for (const auto& p : samples) {
                    const Point d = p - ctr;
                    const Point lp{d.x * ca + d.y * sa, -d.x * sa + d.y * ca};
                    const double e = DistToRoundedBoxBoundary(lp, hx, hy, r);
                    mx             = std::max(mx, e);
                    sq += e * e;
                }
                rms_out = std::sqrt(sq / samples.size());
                return mx;
            };

            // Test sharp Rectangle first (r = 0)
            double rms_rect            = 0.0;
            const double mx_rect       = eval_r(0.0, rms_rect);
            const double rect_area_err = std::abs(w * h - m.abs_area) / m.abs_area;
            if (mx_rect <= max_tol && rms_rect <= rms_tol && rect_area_err <= area_tol) {
                if (rms_rect < best_score) {
                    best_score          = rms_rect;
                    best_shape.kind     = PrimitiveKind::Rectangle;
                    best_shape.center   = ctr;
                    best_shape.width    = w;
                    best_shape.height   = h;
                    best_shape.radius   = 0.0;
                    best_shape.rotation = ang;
                }
                return;
            }

            // Test RoundedRect with radius inferred from area shortfall
            const double r_max   = std::min(hx, hy);
            const double deficit = std::max(0.0, w * h - m.abs_area);
            double r_est         = std::sqrt(deficit / (4.0 - std::numbers::pi));
            r_est                = std::clamp(r_est, 0.0, r_max);
            if (r_est < 0.75) return;

            double best_r   = r_est;
            double best_rms = 1e18;
            double best_mx  = 1e18;
            for (double delta : {-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0}) {
                const double r   = std::clamp(r_est + delta, 0.5, r_max);
                double trms      = 0.0;
                const double tmx = eval_r(r, trms);
                if (trms < best_rms) {
                    best_rms = trms;
                    best_mx  = tmx;
                    best_r   = r;
                }
            }
            const double rr_area     = w * h - (4.0 - std::numbers::pi) * best_r * best_r;
            const double rr_area_err = std::abs(rr_area - m.abs_area) / m.abs_area;
            if (best_mx <= max_tol && best_rms <= rms_tol && rr_area_err <= area_tol &&
                best_r >= 1.0 && best_r <= 0.48 * std::min(w, h)) {
                if (best_rms < best_score) {
                    best_score          = best_rms;
                    best_shape.kind     = PrimitiveKind::RoundedRect;
                    best_shape.center   = ctr;
                    best_shape.width    = w;
                    best_shape.height   = h;
                    best_shape.radius   = best_r;
                    best_shape.rotation = ang;
                }
            }
        };

        PrimitiveShape best_box;
        double best_score = 1e18;
        for (double ang : cand_angles) test_box(ang, best_box, best_score);
        if (best_box.Valid()) return best_box;
    }

    // 5. RegularPolygon (n = 3, 5, 6, 7, 8, 10, 12)
    {
        constexpr std::array<int, 7> kSides{3, 5, 6, 7, 8, 10, 12};
        for (int n : kSides) {
            const double step  = 2.0 * std::numbers::pi / n;
            const double r_est = std::sqrt(2.0 * m.abs_area / (n * std::sin(step)));
            const double in_r  = r_est * std::cos(0.5 * step);
            // Expected perimeter of regular n-gon
            const double exp_perim = 2.0 * n * r_est * std::sin(0.5 * step);
            if (std::abs(exp_perim - m.perimeter) / exp_perim > 0.04) continue;

            // Estimate vertex phase from n-th polar harmonic of radius
            double re = 0.0, im = 0.0;
            for (const auto& p : samples) {
                const Vec2 d   = p - m.centroid;
                const double r = Norm(d);
                const double a = std::atan2(d.y, d.x);
                re += (r - in_r) * std::cos(n * a);
                im += (r - in_r) * std::sin(n * a);
            }
            double phi0 = std::atan2(im, re) / n;
            Point ctr   = m.centroid;
            double R    = r_est;

            auto eval_ngon = [&](Point c, double rad, double rot, double& rms_out) {
                std::vector<Point> verts(static_cast<size_t>(n));
                for (int k = 0; k < n; ++k) {
                    const double a = rot + step * k;
                    verts[k]       = c + Point(rad * std::cos(a), rad * std::sin(a));
                }
                double mx = 0.0, sq = 0.0;
                for (const auto& p : samples) {
                    double best_d = 1e18;
                    for (int k = 0; k < n; ++k)
                        best_d =
                            std::min(best_d, PointToSegmentDist(p, verts[k], verts[(k + 1) % n]));
                    mx = std::max(mx, best_d);
                    sq += best_d * best_d;
                }
                rms_out = std::sqrt(sq / samples.size());
                return mx;
            };

            double rms_p = 0.0;
            double mx_p  = eval_ngon(ctr, R, phi0, rms_p);
            // Also try half-step phase shift (in case harmonic picked edge midpoints)
            double rms_alt      = 0.0;
            const double mx_alt = eval_ngon(ctr, R, phi0 + 0.5 * step, rms_alt);
            if (rms_alt < rms_p) {
                phi0 += 0.5 * step;
                rms_p = rms_alt;
                mx_p  = mx_alt;
            }
            if (mx_p > 2.2 * max_tol) continue;

            for (double s : {0.2, 0.06, 0.02}) {
                for (int param = 0; param < 4; ++param) {
                    for (int dir : {-1, 1}) {
                        Point tc  = ctr;
                        double tR = R, tphi = phi0;
                        if (param == 0)
                            tR += dir * s;
                        else if (param == 1)
                            tphi += dir * s * 0.03;
                        else if (param == 2)
                            tc.x += dir * s;
                        else
                            tc.y += dir * s;
                        double trms      = 0.0;
                        const double tmx = eval_ngon(tc, tR, tphi, trms);
                        if (trms < rms_p - 1e-5 && tmx <= mx_p + 0.05) {
                            ctr   = tc;
                            R     = tR;
                            phi0  = tphi;
                            rms_p = trms;
                            mx_p  = tmx;
                        }
                    }
                }
            }
            const double poly_area = 0.5 * n * R * R * std::sin(step);
            if (mx_p <= max_tol && rms_p <= rms_tol &&
                std::abs(poly_area - m.abs_area) / m.abs_area <= area_tol) {
                PrimitiveShape s;
                s.kind     = PrimitiveKind::RegularPolygon;
                s.center   = ctr;
                s.radius   = R;
                s.rotation = phi0;
                s.sides    = n;
                return s;
            }
        }
    }

    return none;
}

} // namespace neroued::vectorizer::detail
