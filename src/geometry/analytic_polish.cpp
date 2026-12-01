#include "detail/thread_pool.h"
#include "detail/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

/// Exact closed-form area of unit square centered at `pc` inside half-plane `(p - q) · n_in >= 0`,
/// plus exact derivative `dA/ds` (length of clipped chord inside pixel) where `s = (pc - q) ·
/// n_in`.
inline void HalfPlaneUnitSquareCoverage(Point pc, Point q, Vec2 n_in, double& area,
                                        double& darea_ds) {
    const double s = (pc - q).dot(n_in);
    double a       = std::abs(n_in.x);
    double b       = std::abs(n_in.y);
    if (a < b) std::swap(a, b);
    const double h = 0.5 * (a + b);
    const double m = 0.5 * (a - b);

    if (s >= h) {
        area     = 1.0;
        darea_ds = 0.0;
        return;
    }
    if (s <= -h) {
        area     = 0.0;
        darea_ds = 0.0;
        return;
    }
    if (std::abs(s) <= m || b < 1e-9) {
        const double inv_a = 1.0 / std::max(a, 1e-9);
        area               = std::clamp(0.5 + s * inv_a, 0.0, 1.0);
        darea_ds           = inv_a;
        return;
    }
    if (s > m) {
        const double d = h - s;
        area           = std::clamp(1.0 - (d * d) / (2.0 * a * b), 0.0, 1.0);
        darea_ds       = d / (a * b);
    } else {
        const double d = h + s;
        area           = std::clamp((d * d) / (2.0 * a * b), 0.0, 1.0);
        darea_ds       = d / (a * b);
    }
}

struct BandPixel {
    int x, y;
    Premul4 obs;
    Premul4 col_r;
    Premul4 col_l;
    Premul4 dcol; // col_r - col_l
};

struct ClosestHit {
    int seg_idx = -1;
    double t    = 0.0;
    Point q{};
    Vec2 n_in{}; // unit normal pointing INTO right_face
    double dist_sq = 1e18;
};

/// Fast closest-point projection of `p` onto a chain of cubics (using coarse LUT + 2 Newton steps).
ClosestHit FindClosestOnChain(const std::vector<Cubic>& curves,
                              const std::vector<std::array<Point, 5>>& lut, Point p) {
    ClosestHit best;
    const int nseg = static_cast<int>(curves.size());
    for (int s = 0; s < nseg; ++s) {
        // Quick AABB cull via 5 LUT samples
        double best_d2 = 1e18;
        int best_k     = 0;
        for (int k = 0; k < 5; ++k) {
            const double d2 = NormSq(lut[static_cast<size_t>(s)][static_cast<size_t>(k)] - p);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k  = k;
            }
        }
        if (best_d2 > best.dist_sq + 4.0) continue;

        const Cubic& c = curves[static_cast<size_t>(s)];
        double t       = 0.25 * best_k;
        if (c.is_line) {
            const Vec2 ab  = c.p3 - c.p0;
            const double l = NormSq(ab);
            t              = l > 1e-12 ? std::clamp((p - c.p0).dot(ab) / l, 0.0, 1.0) : 0.0;
        } else {
            for (int iter = 0; iter < 3; ++iter) {
                const Vec2 q     = c.At(t) - p;
                const Vec2 d1    = c.Deriv(t);
                const Vec2 d2    = c.SecondDeriv(t);
                const double den = d1.dot(d1) + q.dot(d2);
                if (std::abs(den) < 1e-12) break;
                t = std::clamp(t - q.dot(d1) / den, 0.0, 1.0);
            }
        }
        const Point q   = c.At(t);
        const double d2 = NormSq(q - p);
        if (d2 < best.dist_sq) {
            Vec2 tan = c.Deriv(t);
            if (NormSq(tan) < 1e-12) tan = c.p3 - c.p0;
            tan = UnitVec(tan);
            // Walking forward along chain in y-down screen coords: right_face is on the RIGHT =
            // (-tan.y, tan.x)
            best.seg_idx = s;
            best.t       = t;
            best.q       = q;
            best.n_in    = {-tan.y, tan.x};
            best.dist_sq = d2;
        }
    }
    return best;
}

std::vector<std::array<Point, 5>> BuildChainLut(const std::vector<Cubic>& curves) {
    std::vector<std::array<Point, 5>> lut(curves.size());
    for (size_t s = 0; s < curves.size(); ++s) {
        lut[s][0] = curves[s].p0;
        lut[s][1] = curves[s].At(0.25);
        lut[s][2] = curves[s].At(0.50);
        lut[s][3] = curves[s].At(0.75);
        lut[s][4] = curves[s].p3;
    }
    return lut;
}

bool HasSelfIntersectionQuick(const std::vector<Cubic>& curves, bool closed) {
    std::vector<Point> poly = FlattenChain(curves, 0.08);
    if (closed && poly.size() > 1 && Dist(poly.front(), poly.back()) < 1e-4) poly.pop_back();
    return PolylineSelfIntersects(poly, closed);
}

/// Optimize control points of a single chain against analytical unit-square pixel coverage.
void PolishSingleChain(const ImageData& img, const PlanarMap& map, BoundaryChain& chain) {
    if (chain.on_border || chain.curves.empty() || chain.primitive.Valid()) return;
    if (chain.edge_class != EdgeClass::CrispAA) return;
    // Limit to reasonable chain sizes for fast interactive polish (still covers >99% of art chains)
    if (chain.curves.size() > 64) return;

    const int rf = chain.right_face;
    const int lf = chain.left_face;
    if (rf < 0 && lf < 0) return;

    const Paint empty_paint = Paint::MakeSolid({0.0, 0.0, 0.0}, 0.0);
    const Paint& paint_r =
        (rf >= 0 && !map.faces[rf].is_transparent) ? map.faces[rf].paint : empty_paint;
    const Paint& paint_l =
        (lf >= 0 && !map.faces[lf].is_transparent) ? map.faces[lf].paint : empty_paint;

    // Check contrast at chain midpoint before collecting pixels
    const Point mid_pt    = chain.curves[chain.curves.size() / 2].At(0.5);
    const double contrast = cv::norm(paint_r.PremulAt(mid_pt) - paint_l.PremulAt(mid_pt));
    if (contrast < 0.08) return;

    const int w = img.width, h = img.height;
    const cv::Mat& src = img.is_jpeg_blocked ? img.work_rgba : img.rgba;

    // Collect narrow-band pixels (within ~1.5 px of chain, not touching any 3rd face)
    std::vector<BandPixel> band;
    std::vector<uint8_t> visited;
    int min_x = w, max_x = -1, min_y = h, max_y = -1;
    const std::vector<Point> flat = FlattenChain(chain.curves, 0.15);
    for (const auto& p : flat) {
        min_x = std::min(min_x, std::max(0, static_cast<int>(std::floor(p.x)) - 2));
        max_x = std::max(max_x, std::min(w - 1, static_cast<int>(std::ceil(p.x)) + 2));
        min_y = std::min(min_y, std::max(0, static_cast<int>(std::floor(p.y)) - 2));
        max_y = std::max(max_y, std::min(h - 1, static_cast<int>(std::ceil(p.y)) + 2));
    }
    if (min_x > max_x || min_y > max_y) return;
    const int bw = max_x - min_x + 1;
    const int bh = max_y - min_y + 1;
    if (bw * bh > 65536) return;
    visited.assign(static_cast<size_t>(bw * bh), 0);

    for (const auto& p : flat) {
        const int cx = static_cast<int>(std::floor(p.x));
        const int cy = static_cast<int>(std::floor(p.y));
        for (int dy = -1; dy <= 1; ++dy) {
            const int y = cy + dy;
            if (y < min_y || y > max_y) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = cx + dx;
                if (x < min_x || x > max_x) continue;
                const size_t li = static_cast<size_t>((y - min_y) * bw + (x - min_x));
                if (visited[li]) continue;
                visited[li] = 1;

                // Ensure this pixel and its immediate 4-neighbors only involve {rf, lf}
                const int f0 = map.face_map[static_cast<size_t>(y) * w + x];
                if (f0 != rf && f0 != lf) continue;
                bool touches_third = false;
                constexpr std::array<int, 4> kDx{-1, 1, 0, 0};
                constexpr std::array<int, 4> kDy{0, 0, -1, 1};
                for (int k = 0; k < 4; ++k) {
                    const int nx = x + kDx[k], ny = y + kDy[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const int nf = map.face_map[static_cast<size_t>(ny) * w + nx];
                    if (nf != rf && nf != lf) {
                        touches_third = true;
                        break;
                    }
                }
                if (touches_third) continue;

                const Point pc(x + 0.5, y + 0.5);
                const auto sp       = src.at<cv::Vec4f>(y, x);
                const Premul4 obs   = ToPremul(Color4(sp[0], sp[1], sp[2], sp[3]));
                const Premul4 col_r = paint_r.PremulAt(pc);
                const Premul4 col_l = paint_l.PremulAt(pc);
                const Premul4 dcol  = col_r - col_l;
                if (dcol.dot(dcol) < 0.004) continue;
                band.push_back({x, y, obs, col_r, col_l, dcol});
            }
        }
    }
    if (band.size() < 4) return;

    // Parameterization: each cubic s has 4 control points (p0, p1, p2, p3).
    // We optimize independent control variables that preserve continuity AND G1 smoothness:
    //   - Free anchors (each interior anchor; and anchor 0 for closed loops): 2D translation (moves
    //   anchor + attached handles)
    //   - Non-line cubics' handles: 2D offset for p1 and p2 (projected back to G1 collinearity at
    //   smooth anchors)
    const int nseg                       = static_cast<int>(chain.curves.size());
    const int n_anchors                  = chain.closed ? nseg : (nseg + 1);
    const std::vector<Cubic> orig_curves = chain.curves;
    const double orig_area               = chain.closed ? SignedLoopArea(orig_curves) : 0.0;

    // Build per-control-point accumulator for gradient descent / diagonal Levenberg-Marquardt:
    // Variables per segment s: grad_p0, grad_p1, grad_p2, grad_p3 (and diagonal Gauss-Newton
    // curvature H)
    auto eval_loss_and_grad = [&](const std::vector<Cubic>& cur,
                                  std::vector<std::array<Vec2, 4>>& grad,
                                  std::vector<std::array<double, 4>>& hess) -> double {
        const auto lut = BuildChainLut(cur);
        grad.assign(cur.size(), {Vec2(0, 0), Vec2(0, 0), Vec2(0, 0), Vec2(0, 0)});
        hess.assign(cur.size(), {0.0, 0.0, 0.0, 0.0});

        double total_loss = 0.0;
        for (const auto& bp : band) {
            const Point pc(bp.x + 0.5, bp.y + 0.5);
            const ClosestHit hit = FindClosestOnChain(cur, lut, pc);
            if (hit.seg_idx < 0 || hit.dist_sq > 2.25) continue;

            double cov = 0.0, dcov_ds = 0.0;
            HalfPlaneUnitSquareCoverage(pc, hit.q, hit.n_in, cov, dcov_ds);

            const Premul4 pred = bp.col_l + bp.dcol * cov;
            const Premul4 res  = pred - bp.obs;
            // Squared error in premultiplied RGBA (+ extra weight on alpha)
            total_loss += res.dot(res) + 0.5 * res[3] * res[3];

            if (dcov_ds <= 1e-9) continue;
            // dL/dcov = 2 * (res · dcol + 0.5 * res[3] * dcol[3])
            // dcov/dq = -dcov_ds * n_in
            const double dL_dcov   = res.dot(bp.dcol) + 0.5 * res[3] * bp.dcol[3];
            const double d2L_dcov2 = bp.dcol.dot(bp.dcol) + 0.5 * bp.dcol[3] * bp.dcol[3];
            const Vec2 g_q         = hit.n_in * (-dL_dcov * dcov_ds);
            const double h_q       = d2L_dcov2 * dcov_ds * dcov_ds;

            const double t  = hit.t;
            const double mt = 1.0 - t;
            std::array<double, 4> b;
            if (cur[static_cast<size_t>(hit.seg_idx)].is_line) {
                b = {mt, 0.0, 0.0, t};
            } else {
                b = {mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t};
            }
            for (int k = 0; k < 4; ++k) {
                grad[static_cast<size_t>(hit.seg_idx)][k] += g_q * b[k];
                hess[static_cast<size_t>(hit.seg_idx)][k] += h_q * b[k] * b[k];
            }
        }

        // Add mild anchor-displacement prior so flat/noisy regions stay rock steady
        const double prior_w = 0.06 * contrast * contrast;
        for (int s = 0; s < nseg; ++s) {
            const std::array<Point, 4> cp{cur[s].p0, cur[s].p1, cur[s].p2, cur[s].p3};
            const std::array<Point, 4> op{orig_curves[s].p0, orig_curves[s].p1, orig_curves[s].p2,
                                          orig_curves[s].p3};
            for (int k = 0; k < 4; ++k) {
                if (cur[s].is_line && (k == 1 || k == 2)) continue;
                const Vec2 d = cp[k] - op[k];
                total_loss += prior_w * NormSq(d);
                grad[s][k] += d * prior_w;
                hess[s][k] += prior_w;
            }
        }
        return total_loss;
    };

    std::vector<Cubic> best_curves = chain.curves;
    std::vector<std::array<Vec2, 4>> grad;
    std::vector<std::array<double, 4>> hess;
    double best_loss = eval_loss_and_grad(best_curves, grad, hess);
    double damping   = 0.35 * contrast * contrast + 0.02;

    for (int iter = 0; iter < 5; ++iter) {
        // Aggregate anchor gradients across incident segments (preserving C0 continuity)
        std::vector<Vec2> anchor_g(static_cast<size_t>(n_anchors), {0.0, 0.0});
        std::vector<double> anchor_h(static_cast<size_t>(n_anchors), 0.0);
        for (int s = 0; s < nseg; ++s) {
            const int a0 = s;
            const int a1 = chain.closed ? ((s + 1) % nseg) : (s + 1);
            anchor_g[a0] += grad[s][0];
            anchor_h[a0] += hess[s][0];
            anchor_g[a1] += grad[s][3];
            anchor_h[a1] += hess[s][3];
        }

        auto make_trial = [&](double step_scale) -> std::vector<Cubic> {
            std::vector<Cubic> trial = best_curves;
            // 1. Update free anchors (pin open endpoints to junctions!)
            std::vector<Vec2> anchor_dx(static_cast<size_t>(n_anchors), {0.0, 0.0});
            for (int a = 0; a < n_anchors; ++a) {
                if (!chain.closed && (a == 0 || a == n_anchors - 1)) continue;
                const double denom = anchor_h[a] + damping;
                if (denom <= 1e-9) continue;
                Vec2 step        = -anchor_g[a] * (step_scale / denom);
                const double len = Norm(step);
                if (len > 0.25) step *= (0.25 / len);
                anchor_dx[a] = step;
            }

            for (int s = 0; s < nseg; ++s) {
                const int a0 = s;
                const int a1 = chain.closed ? ((s + 1) % nseg) : (s + 1);
                trial[s].p0 += anchor_dx[a0];
                trial[s].p3 += anchor_dx[a1];
                if (trial[s].is_line) {
                    trial[s] = Cubic::MakeLine(trial[s].p0, trial[s].p3);
                } else {
                    trial[s].p1 += anchor_dx[a0];
                    trial[s].p2 += anchor_dx[a1];
                    // Independent handle refinement
                    for (int k : {1, 2}) {
                        const double denom = hess[s][k] + damping * 1.5;
                        if (denom <= 1e-9) continue;
                        Vec2 step        = -grad[s][k] * (step_scale / denom);
                        const double len = Norm(step);
                        if (len > 0.25) step *= (0.25 / len);
                        if (k == 1)
                            trial[s].p1 += step;
                        else
                            trial[s].p2 += step;
                    }
                }
            }

            // 2. Project handles back to exact G1 collinearity at smooth anchors
            for (int a = 0; a < n_anchors; ++a) {
                if (!chain.closed && (a == 0 || a == n_anchors - 1)) continue;
                const bool is_corner = (a < static_cast<int>(chain.is_corner.size())) &&
                                       (chain.is_corner[static_cast<size_t>(a)] != 0);
                if (is_corner) continue;
                const int prev_s = (a == 0) ? (nseg - 1) : (a - 1);
                const int next_s = a % nseg;
                if (trial[prev_s].is_line || trial[next_s].is_line) continue;
                const Point anchor = trial[next_s].p0;
                const Vec2 v_in    = anchor - trial[prev_s].p2;
                const Vec2 v_out   = trial[next_s].p1 - anchor;
                const double l_in  = Norm(v_in);
                const double l_out = Norm(v_out);
                if (l_in < 1e-4 || l_out < 1e-4) continue;
                const Vec2 avg_dir = UnitVec(v_in * (1.0 / l_in) + v_out * (1.0 / l_out));
                if (avg_dir.dot(v_in) > 0.0 && avg_dir.dot(v_out) > 0.0) {
                    trial[prev_s].p2 = anchor - avg_dir * l_in;
                    trial[next_s].p1 = anchor + avg_dir * l_out;
                }
            }

            // 3. Clamp total drift from original DP curve to <= 0.55 px
            for (int s = 0; s < nseg; ++s) {
                auto clamp_pt = [](Point& p, Point orig, double max_d) {
                    const Vec2 d   = p - orig;
                    const double l = Norm(d);
                    if (l > max_d) p = orig + d * (max_d / l);
                };
                clamp_pt(trial[s].p0, orig_curves[s].p0, 0.50);
                clamp_pt(trial[s].p3, orig_curves[s].p3, 0.50);
                if (trial[s].is_line) {
                    trial[s] = Cubic::MakeLine(trial[s].p0, trial[s].p3);
                } else {
                    clamp_pt(trial[s].p1, orig_curves[s].p1, 0.70);
                    clamp_pt(trial[s].p2, orig_curves[s].p2, 0.70);
                }
            }
            return trial;
        };

        bool accepted = false;
        for (double scale : {1.0, 0.5, 0.25}) {
            std::vector<Cubic> trial = make_trial(scale);
            if (chain.closed && std::abs(orig_area) > 0.5) {
                const double ta = SignedLoopArea(trial);
                if (ta * orig_area <= 0.0 || std::abs(ta) < 0.7 * std::abs(orig_area)) continue;
            }
            std::vector<std::array<Vec2, 4>> tg;
            std::vector<std::array<double, 4>> th;
            const double trial_loss = eval_loss_and_grad(trial, tg, th);
            if (trial_loss < best_loss - 1e-6 && !HasSelfIntersectionQuick(trial, chain.closed)) {
                best_curves = std::move(trial);
                grad        = std::move(tg);
                hess        = std::move(th);
                best_loss   = trial_loss;
                damping *= 0.75;
                accepted = true;
                break;
            }
        }
        if (!accepted) {
            damping *= 2.5;
            if (damping > 20.0) break;
        }
    }

    chain.curves = std::move(best_curves);
}

} // namespace

void PolishPlanarCurves(const ImageData& img, PlanarMap& map, const FitStyle& style) {
    if (!style.analytic_polish || map.chains.empty()) return;
    ParallelFor(map.chains.size(),
                [&](size_t cid) { PolishSingleChain(img, map, map.chains[cid]); });
}

} // namespace neroued::vectorizer::detail
