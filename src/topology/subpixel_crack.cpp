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

constexpr int kStairMax   = 8;
constexpr double kFlatRgb = 12.0;

struct Crack {
    int ix, iy; // inside pixel
    int dx, dy; // unit step from inside to outside pixel
    int w, h;

    Crack Flipped() const { return {ix + dx, iy + dy, -dx, -dy, w, h}; }

    int At(int k) const {
        const int x = ix + k * dx;
        const int y = iy + k * dy;
        if (x < 0 || y < 0 || x >= w || y >= h) return -1;
        return y * w + x;
    }
};

struct StepInfo {
    double near_share = 1.0;
    double far_share  = 1.0;
    double along      = std::numeric_limits<double>::quiet_NaN();
    double total      = std::numeric_limits<double>::quiet_NaN();
    double within     = std::numeric_limits<double>::quiet_NaN();
};

const StepInfo kEdgeStep{};

std::array<double, 3> LabelColor255(const LabelField& field, int label, int px_idx, bool gray) {
    const auto& paint = field.paints[label];
    const auto c4     = paint.At({(px_idx % field.width) + 0.5, (px_idx / field.width) + 0.5});
    if (gray) {
        const double g = LumaD({c4[0], c4[1], c4[2]}) * 255.0;
        return {g, g, g};
    }
    return {c4[0] * 255.0, c4[1] * 255.0, c4[2] * 255.0};
}

std::array<double, 3> SourceColor255(const ImageData& img, int px_idx, bool gray, bool bw) {
    const auto p = img.Pixel(px_idx);
    if (gray || bw) {
        const double g = LumaD({p[0], p[1], p[2]}) * 255.0;
        return {g, g, g};
    }
    return {p[0] * 255.0, p[1] * 255.0, p[2] * 255.0};
}

double ShiftOneSide(const ImageData& img, const LabelField& field, const Crack& c,
                    const VectorizerConfig& config, TraceMode mode) {
    const int i0 = c.At(0), i1 = c.At(1);
    if (i0 < 0 || i1 < 0) return 0.0;
    const int la = field.labels[i0], lb = field.labels[i1];
    if (la == lb) return 0.0;

    // Alpha cutout edge (one side visible, other side transparent): read normalized alpha coverage!
    if ((la == kTransparentLabel) != (lb == kTransparentLabel)) {
        const bool a_opaque = (la != kTransparentLabel);
        const int vis_label = a_opaque ? la : lb;
        const int vis_idx   = a_opaque ? i0 : i1;
        const Point vis_pt((vis_idx % img.width) + 0.5, (vis_idx / img.width) + 0.5);
        const double target_a =
            (vis_label >= 0 && vis_label < static_cast<int>(field.paints.size()))
                ? std::max(1.0 / 255.0, field.paints[static_cast<size_t>(vis_label)].At(vis_pt)[3])
                : 1.0;
        auto alpha_inside = [&](int k) -> double {
            const int idx = c.At(k);
            if (idx < 0) return 0.0;
            const double frac = std::clamp(img.Pixel(idx)[3] / target_a, 0.0, 1.0);
            return a_opaque ? frac : (1.0 - frac);
        };
        const double a1 = 1.0 - alpha_inside(0);
        const double b1 = alpha_inside(1);
        double a2       = 0.0;
        double b2       = 0.0;
        const int im1   = c.At(-1);
        const int i2    = c.At(2);
        if (im1 >= 0 && field.labels[im1] == la) a2 = std::min(1.0 - alpha_inside(-1), a1);
        if (i2 >= 0 && field.labels[i2] == lb) b2 = std::min(alpha_inside(2), b1);
        return std::clamp(b1 + b2 - a1 - a2, -0.5, 0.5);
    }

    if (la < 0 || lb < 0) return 0.0;

    const bool bw   = (mode == TraceMode::BlackAndWhite || mode == TraceMode::LineArt);
    const bool gray = (mode == TraceMode::Grayscale);

    double bw_white       = field.bw_tones[0] * 255.0;
    const double bw_black = field.bw_tones[1] * 255.0;
    if (bw) {
        double local_max = -1e9;
        for (int k = -3; k <= 4; ++k) {
            const int idx = c.At(k);
            if (idx < 0) continue;
            const auto p = img.Pixel(idx);
            local_max    = std::max(local_max, LumaD({p[0], p[1], p[2]}) * 255.0);
        }
        if (local_max > -1e8)
            bw_white = std::clamp(local_max, std::min(bw_black + 32.0, bw_white), bw_white);
    }

    const std::array<double, 3> ca =
        bw ? std::array<double, 3>{la == 1 ? bw_black : bw_white, la == 1 ? bw_black : bw_white,
                                   la == 1 ? bw_black : bw_white}
           : LabelColor255(field, la, i0, gray);
    const std::array<double, 3> cb =
        bw ? std::array<double, 3>{lb == 1 ? bw_black : bw_white, lb == 1 ? bw_black : bw_white,
                                   lb == 1 ? bw_black : bw_white}
           : LabelColor255(field, lb, i1, gray);

    const std::array<double, 3> d{cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
    const double len2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (len2 <= 1e-6) return 0.0;

    auto inside_frac = [&](int k) -> double {
        const int idx = c.At(k);
        if (idx < 0) return 0.0;
        const auto p = SourceColor255(img, idx, gray, bw);
        const double proj =
            ((p[0] - ca[0]) * d[0] + (p[1] - ca[1]) * d[1] + (p[2] - ca[2]) * d[2]) / len2;
        return 1.0 - std::clamp(proj, 0.0, 1.0);
    };

    auto label_at = [&](int k) -> int {
        const int idx = c.At(k);
        return idx < 0 ? kTransparentLabel : field.labels[idx];
    };

    // Thin-run centroid & width integration for 1..3 px strokes or gaps
    auto depth_run = [&](int dir, int own, int other) -> int {
        const int start = dir < 0 ? 0 : 1;
        int n           = 1;
        while (n <= 3 && label_at(start + n * dir) == own) ++n;
        return (n <= 3 && label_at(start + n * dir) == other) ? n : 0;
    };

    auto thin_centroid = [&](int from, int dir, int n, bool invert, double& mid, double& width) {
        const int near_k = from - dir;
        const int far_k  = from + n * dir;
        auto tone        = [&](int k) { return invert ? (1.0 - inside_frac(k)) : inside_frac(k); };
        std::vector<std::pair<int, double>> cells;
        cells.reserve(8);
        for (int j = 0; j < n; ++j) cells.emplace_back(from + j * dir, tone(from + j * dir));
        cells.emplace_back(near_k, tone(near_k));
        cells.emplace_back(far_k, tone(far_k));
        if (label_at(near_k - dir) == label_at(near_k))
            cells.emplace_back(near_k - dir, std::min(tone(near_k - dir), tone(near_k)));
        if (label_at(far_k + dir) == label_at(far_k))
            cells.emplace_back(far_k + dir, std::min(tone(far_k + dir), tone(far_k)));
        width      = 0.0;
        double mom = 0.0;
        for (const auto& [k, wv] : cells) {
            width += wv;
            mom += wv * (static_cast<double>(k) - 0.5);
        }
        if (width <= 1e-6) return false;
        mid = mom / width;
        return true;
    };

    double steep = 1.0;
    double shift = 0.0;
    double mid = 0.0, width = 0.0;
    if (const int na = depth_run(-1, la, lb);
        na > 0 && thin_centroid(0, -1, na, false, mid, width)) {
        shift = mid + 0.5 * width;
    } else if (const int nb = depth_run(1, lb, la);
               nb > 0 && thin_centroid(1, 1, nb, true, mid, width)) {
        shift = mid - 0.5 * width;
    } else {
        const double a1   = 1.0 - inside_frac(0);
        const double b1   = inside_frac(1);
        const bool has_a2 = (label_at(-1) == la);
        const bool has_b2 = (label_at(2) == lb);
        const double a2   = has_a2 ? std::min(1.0 - inside_frac(-1), a1) : 0.0;
        const double b2   = has_b2 ? std::min(inside_frac(2), b1) : 0.0;
        double change     = -1.0;
        if (has_a2) change = std::max(change, 1.0 - a2 - b1);
        if (has_b2) change = std::max(change, 1.0 - a1 - b2);
        if (change >= 0.0) steep = std::clamp(change * change, 0.35, 1.0);
        shift = b1 + b2 - a1 - a2;
    }

    if (bw) {
        const double turn = std::clamp((bw_white - static_cast<double>(config.threshold)) /
                                           std::max(1.0, bw_white - bw_black),
                                       0.02, 0.98);
        shift += (la == 1 ? 1.0 : -1.0) * (0.5 - turn) / steep;
    }
    return shift;
}

/// Strictly antisymmetric subpixel crack shift rounded to 1/1024 px.
double CrackShift(const ImageData& img, const LabelField& field, const Crack& c,
                  const VectorizerConfig& config, TraceMode mode) {
    const double s = 0.5 * (ShiftOneSide(img, field, c, config, mode) -
                            ShiftOneSide(img, field, c.Flipped(), config, mode));
    if (!std::isfinite(s)) return 0.0;
    return std::round(std::clamp(s, -0.5, 0.5) * 1024.0) / 1024.0;
}

StepInfo CrackStep(const ImageData& img, const LabelField& field, const Crack& c, TraceMode mode) {
    if (mode == TraceMode::BlackAndWhite || mode == TraceMode::LineArt) return kEdgeStep;
    const int i0 = c.At(0), i1 = c.At(1);
    if (i0 < 0 || i1 < 0) return kEdgeStep;
    const int la = field.labels[i0], lb = field.labels[i1];
    if (la < 0 || lb < 0 || la == lb) return kEdgeStep;

    const bool gray = (mode == TraceMode::Grayscale);
    const auto ca   = LabelColor255(field, la, i0, gray);
    const auto cb   = LabelColor255(field, lb, i1, gray);
    const std::array<double, 3> d{cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
    const double len2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (len2 <= 1e-6) return kEdgeStep;

    auto read_px = [&](int k, int req_label, std::array<double, 3>& out) -> bool {
        const int idx = c.At(k);
        if (idx < 0 || field.labels[idx] == kTransparentLabel) return false;
        if (req_label >= 0 && field.labels[idx] != req_label) return false;
        out = SourceColor255(img, idx, gray, false);
        return true;
    };
    auto mean_pair = [&](int k1, int k2, int req_label, std::array<double, 3>& out) -> bool {
        std::array<double, 3> a{}, b{};
        if (!read_px(k1, req_label, a)) return false;
        if (read_px(k2, req_label, b)) {
            out = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
        } else {
            out = a;
        }
        return true;
    };

    std::array<double, 3> a_near{}, b_near{};
    if (!mean_pair(-1, -2, la, a_near) || !mean_pair(2, 3, lb, b_near)) return kEdgeStep;

    auto along_fn = [&](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return ((b[0] - a[0]) * d[0] + (b[1] - a[1]) * d[1] + (b[2] - a[2]) * d[2]) / len2;
    };
    auto dist_fn = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return std::sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) +
                         (b[2] - a[2]) * (b[2] - a[2]));
    };

    StepInfo info;
    info.near_share = along_fn(a_near, b_near);
    info.along      = info.near_share * std::sqrt(len2);
    info.total      = dist_fn(a_near, b_near);

    std::array<double, 3> a_far{}, b_far{};
    if (mean_pair(-3, -4, -1, a_far) && mean_pair(4, 5, -1, b_far))
        info.far_share = along_fn(a_far, b_far);
    else
        info.far_share = std::numeric_limits<double>::quiet_NaN();

    double within_sum = 0.0;
    int sides         = 0;
    std::array<double, 3> p1{}, p2{};
    if (read_px(-1, la, p1) && read_px(-2, la, p2)) {
        within_sum += dist_fn(p1, p2);
        ++sides;
    }
    if (read_px(2, lb, p1) && read_px(3, lb, p2)) {
        within_sum += dist_fn(p1, p2);
        ++sides;
    }
    info.within = sides > 0 ? within_sum / sides : std::numeric_limits<double>::quiet_NaN();
    return info;
}

bool IsLowContrastStretch(const std::vector<StepInfo>& steps) {
    auto mean_of = [&](auto getter, double& out) -> bool {
        std::vector<double> vals;
        vals.reserve(steps.size());
        for (const auto& s : steps) {
            const double v = getter(s);
            if (std::isfinite(v)) vals.push_back(v);
        }
        if (vals.empty()) return false;
        std::sort(vals.begin(), vals.end());
        double sum = 0.0;
        for (double v : vals) sum += v;
        out = sum / static_cast<double>(vals.size());
        return true;
    };

    double near_m = 0.0, far_m = 0.0, along_m = 0.0, total_m = 0.0, within_m = 0.0;
    const bool has_along  = mean_of([](const StepInfo& s) { return s.along; }, along_m);
    const bool has_total  = mean_of([](const StepInfo& s) { return s.total; }, total_m);
    const bool has_within = mean_of([](const StepInfo& s) { return s.within; }, within_m);
    const bool has_near   = mean_of([](const StepInfo& s) { return s.near_share; }, near_m);
    const bool has_far    = mean_of([](const StepInfo& s) { return s.far_share; }, far_m);

    if (has_total && total_m >= 2.0 * std::max(has_along ? along_m : 0.0, kFlatRgb)) return false;
    if (!has_within || within_m <= 0.0 || within_m < (has_along ? along_m : 0.0) / 32.0)
        return false;
    if (!has_near || near_m >= 0.5) return false;
    if (!has_far) return true;
    return far_m >= 1.25 * near_m || (has_along && along_m < kFlatRgb);
}

bool IsHardShifts(const std::vector<double>& shifts) {
    if (shifts.empty()) return true;
    std::vector<double> sorted = shifts;
    std::sort(sorted.begin(), sorted.end());
    const double med = 0.5 * (sorted[sorted.size() / 2] + sorted[(sorted.size() - 1) / 2]);
    size_t varied    = 0;
    for (double s : shifts)
        if (std::abs(s - med) > 0.03) ++varied;
    return varied * 4 < shifts.size();
}

struct GridRun {
    cv::Point start;
    cv::Point dir;
    int len;
    int first_crack;
};

/// Build compressed orthogonal runs from chain.grid (unit pixel steps).
std::vector<GridRun> CompressGridRuns(const std::vector<cv::Point>& grid, bool closed) {
    std::vector<GridRun> runs;
    if (grid.size() < 2) return runs;
    const int n_cracks = static_cast<int>(grid.size()) - 1;
    int k              = 0;
    while (k < n_cracks) {
        const cv::Point d = grid[k + 1] - grid[k];
        int len           = 1;
        while (k + len < n_cracks && (grid[k + len + 1] - grid[k + len]) == d) ++len;
        runs.push_back({grid[k], d, len, k});
        k += len;
    }
    // If closed and last run has same direction as first run, merge them by rotating
    if (closed && runs.size() >= 2 && runs.front().dir == runs.back().dir) {
        runs.front().start = runs.back().start;
        runs.front().len += runs.back().len;
        runs.pop_back();
    }
    return runs;
}

/// Position a single BoundaryChain given per-crack shifts & step infos.
void PositionChainFromCracks(BoundaryChain& chain, const std::vector<double>& raw_shifts,
                             const std::vector<StepInfo>& steps, bool allow_smooth_stairs,
                             double pair_oklab_dist = 100.0, bool smooth_binary_cutout = false) {
    const int n_cracks = static_cast<int>(raw_shifts.size());
    if (n_cracks == 0) return;

    if (chain.on_border) {
        chain.edge_class = EdgeClass::Hard;
        chain.samples.clear();
        chain.samples.reserve(chain.grid.size());
        for (const auto& g : chain.grid) chain.samples.emplace_back(g.x, g.y);
        return;
    }

    const bool hard = IsHardShifts(raw_shifts) && !smooth_binary_cutout;
    bool is_contour = allow_smooth_stairs && !smooth_binary_cutout && IsLowContrastStretch(steps);
    if (!is_contour && allow_smooth_stairs && !smooth_binary_cutout && pair_oklab_dist < 7.5) {
        // Also classify quantized low-contrast tone contours as SmoothContour when adjacent
        // faces differ by < 7.5 OKLab and source pixels don't show a crisp dark/light step.
        double along_sum = 0.0;
        int along_cnt    = 0;
        for (const auto& s : steps) {
            if (std::isfinite(s.along)) {
                along_sum += s.along;
                ++along_cnt;
            }
        }
        if (along_cnt == 0 || along_sum / along_cnt < 18.0) is_contour = true;
    }
    chain.edge_class =
        is_contour ? EdgeClass::SmoothContour : (hard ? EdgeClass::Hard : EdgeClass::CrispAA);

    // Build compressed straight grid runs
    auto grid_pts              = chain.grid;
    std::vector<double> shifts = raw_shifts;
    std::vector<StepInfo> st   = steps;

    // For closed chains whose first & last cracks share a direction, rotate so runs don't split!
    if (chain.closed && n_cracks >= 4) {
        const cv::Point d_last = grid_pts[n_cracks] - grid_pts[n_cracks - 1];
        if ((grid_pts[1] - grid_pts[0]) == d_last) {
            int rot = 1;
            while (rot < n_cracks && (grid_pts[rot + 1] - grid_pts[rot]) == d_last) ++rot;
            if (rot < n_cracks) {
                std::vector<cv::Point> ng(n_cracks + 1);
                std::vector<double> ns(n_cracks);
                std::vector<StepInfo> nst(n_cracks);
                for (int k = 0; k < n_cracks; ++k) {
                    const int src = (k + rot) % n_cracks;
                    ng[k]         = grid_pts[src];
                    ns[k]         = shifts[src];
                    nst[k]        = st[src];
                }
                ng[n_cracks] = ng[0];
                grid_pts     = std::move(ng);
                shifts       = std::move(ns);
                st           = std::move(nst);
            }
        }
    }

    const auto runs = CompressGridRuns(grid_pts, false);
    const int nr    = static_cast<int>(runs.size());
    if (nr == 0) return;

    // Outward normal from right_face toward left_face (y-down screen coords: left of dir is (dir.y,
    // -dir.x))
    auto outward = [](cv::Point d) {
        return Vec2(static_cast<double>(d.y), static_cast<double>(-d.x));
    };

    // Turn sign at run vertex i (between run i-1 and run i)
    auto turn_at = [&](int i) -> int {
        if (!chain.closed && (i <= 0 || i >= nr)) return 0;
        const auto a = runs[(i + nr - 1) % nr].dir;
        const auto b = runs[i % nr].dir;
        const int cr = a.x * b.y - a.y * b.x;
        return cr > 0 ? 1 : (cr < 0 ? -1 : 0);
    };

    // 1-pixel staircase steps
    std::vector<uint8_t> is_step(nr, 0);
    for (int i = 0; i < nr; ++i) {
        if (runs[i].len == 1 && turn_at(i) * turn_at(i + 1) < 0) is_step[i] = 1;
    }

    // Longer staircase steps (1..kStairMax) in smooth gradient/photo areas, or 1..4px staircases
    // along hard binary alpha cutout silhouettes so jagged cutout masks become clean curves.
    std::vector<uint8_t> is_stair(nr, 0);
    if (smooth_binary_cutout && nr >= 3) {
        for (int i = 0; i < nr; ++i) {
            if (runs[i].len >= 1 && runs[i].len <= 4 && turn_at(i) * turn_at(i + 1) < 0)
                is_stair[i] = 1;
        }
    } else if (allow_smooth_stairs && nr >= 3) {
        std::vector<uint8_t> cand(nr, 0);
        for (int i = 0; i < nr; ++i) {
            if (runs[i].len >= 1 && runs[i].len <= kStairMax && turn_at(i) * turn_at(i + 1) < 0) {
                double sum_near = 0.0;
                int cnt         = 0;
                for (int j = 0; j < runs[i].len; ++j) {
                    const double ns = st[runs[i].first_crack + j].near_share;
                    if (std::isfinite(ns)) {
                        sum_near += ns;
                        ++cnt;
                    }
                }
                if (cnt > 0 && sum_near < 0.5 * cnt) cand[i] = 1;
            }
        }
        int start_i = 0;
        if (chain.closed) {
            for (int i = 0; i < nr; ++i)
                if (!cand[i]) {
                    start_i = i;
                    break;
                }
        }
        int off = 0;
        while (off < nr) {
            const int idx = (start_i + off) % nr;
            if (!cand[idx]) {
                ++off;
                continue;
            }
            std::vector<int> run_ids;
            while (off < nr && cand[(start_i + off) % nr]) {
                run_ids.push_back((start_i + off) % nr);
                ++off;
            }
            if (run_ids.size() >= 3) {
                std::vector<StepInfo> run_steps;
                for (int ri : run_ids)
                    for (int j = 0; j < runs[ri].len; ++j)
                        run_steps.push_back(st[runs[ri].first_crack + j]);
                if (IsLowContrastStretch(run_steps)) {
                    for (int ri : run_ids) is_stair[ri] = 1;
                }
            }
        }
    }

    // Corner-pixel dent correction: a corner pixel blends BOTH incident edges;
    // copy next crack's shift onto the crack directly at a true 90-deg corner.
    for (int i = 0; i < nr; ++i) {
        if (turn_at(i) == 0) continue;
        const int b = (i + nr - 1) % nr;
        if (is_step[b] || is_step[i] || (is_stair[b] && is_stair[i])) continue;
        if (runs[b].len >= 3) {
            shifts[runs[b].first_crack + runs[b].len - 1] =
                shifts[runs[b].first_crack + runs[b].len - 2];
        }
        if (runs[i].len >= 3) { shifts[runs[i].first_crack] = shifts[runs[i].first_crack + 1]; }
    }

    // Notch sharp-corner recovery: two 1px steps between two runs of >=3px
    std::vector<int> notch_state(nr, 0); // 1 = emit corner, 2 = skip second step
    std::vector<Point> notch_pt(nr);
    if (!hard && nr >= (chain.closed ? 6 : 4)) {
        const int i_begin = chain.closed ? 0 : 1;
        const int i_end   = chain.closed ? nr : nr - 2;
        for (int i = i_begin; i < i_end; ++i) {
            const int a  = (i + nr - 1) % nr;
            const int s1 = i;
            const int s2 = (i + 1) % nr;
            const int b  = (i + 2) % nr;
            if (!is_step[s1] || !is_step[s2]) continue;
            if (runs[a].len < 3 || runs[b].len < 3) continue;
            if (is_stair[a] || is_stair[b]) continue;
            if (runs[s1].dir != runs[b].dir || runs[s2].dir != runs[a].dir) continue;
            const Point meet(static_cast<double>(runs[s1].start.x + runs[a].dir.x),
                             static_cast<double>(runs[s1].start.y + runs[a].dir.y));
            const double sa = shifts[runs[a].first_crack + runs[a].len - 1];
            const double sb = shifts[runs[b].first_crack];
            notch_pt[s1]    = meet + outward(runs[a].dir) * sa + outward(runs[b].dir) * sb;
            notch_state[s1] = 1;
            notch_state[s2] = 2;
        }
    }

    // Emit subpixel samples
    chain.samples.clear();
    chain.samples.reserve(static_cast<size_t>(n_cracks) + 4);

    if (!chain.closed) { chain.samples.emplace_back(grid_pts.front().x, grid_pts.front().y); }

    for (int i = 0; i < nr; ++i) {
        const auto& r    = runs[i];
        const Vec2 out_n = outward(r.dir);

        // True corner at start of run i (not a step, not a stair-to-stair turn, not open endpoint)
        const bool emit_corner = (chain.closed || i > 0) && !is_step[i] &&
                                 !is_step[(i + nr - 1) % nr] &&
                                 !(is_stair[i] && is_stair[(i + nr - 1) % nr]) && turn_at(i) != 0;
        if (emit_corner) {
            const int prev_i = (i + nr - 1) % nr;
            const int c_prev = runs[prev_i].first_crack + runs[prev_i].len - 1;
            const int c_cur  = r.first_crack;
            const Point corner(static_cast<double>(r.start.x), static_cast<double>(r.start.y));
            chain.samples.push_back(corner + outward(runs[prev_i].dir) * shifts[c_prev] +
                                    out_n * shifts[c_cur]);
        }

        if (notch_state[i] == 1) {
            chain.samples.push_back(notch_pt[i]);
            continue;
        }
        if (notch_state[i] == 2) continue;

        if (is_stair[i]) {
            double mean_s = 0.0;
            for (int j = 0; j < r.len; ++j) mean_s += shifts[r.first_crack + j];
            mean_s /= static_cast<double>(r.len);
            const Point mid(r.start.x + r.dir.x * (0.5 * r.len),
                            r.start.y + r.dir.y * (0.5 * r.len));
            chain.samples.push_back(mid + out_n * mean_s);
        } else if (is_step[i] || !hard) {
            for (int j = 0; j < r.len; ++j) {
                const Point mid(r.start.x + r.dir.x * (j + 0.5), r.start.y + r.dir.y * (j + 0.5));
                chain.samples.push_back(mid + out_n * shifts[r.first_crack + j]);
            }
        }
    }

    if (!chain.closed) {
        chain.samples.emplace_back(grid_pts.back().x, grid_pts.back().y);
    } else if (chain.samples.size() < 3) {
        chain.samples.clear();
        for (int i = 0; i < n_cracks; ++i) chain.samples.emplace_back(grid_pts[i].x, grid_pts[i].y);
    }
}

// ── Unser Cubic B-Spline Plane Evaluator (for Track A SoftField) ─────────────

struct BSplinePlane {
    int w = 0, h = 0;
    std::vector<float> coef;

    static void Prefilter1D(double* c, int n) {
        if (n < 2) return;
        const double z    = std::sqrt(3.0) - 2.0;
        const double gain = (1.0 - z) * (1.0 - 1.0 / z);
        for (int i = 0; i < n; ++i) c[i] *= gain;

        const int horizon = static_cast<int>(std::ceil(std::log(1e-9) / std::log(std::abs(z))));
        double first      = c[0];
        if (horizon < n) {
            double zk = z;
            for (int k = 1; k < horizon; ++k) {
                first += zk * c[k];
                zk *= z;
            }
        } else {
            const double iz = 1.0 / z;
            double zk       = z;
            double z2n      = std::pow(z, n - 1);
            first           = c[0] + z2n * c[n - 1];
            z2n             = z2n * z2n * iz;
            for (int k = 1; k < n - 1; ++k) {
                first += (zk + z2n) * c[k];
                zk *= z;
                z2n *= iz;
            }
            first /= (1.0 - zk * zk);
        }
        c[0] = first;
        for (int k = 1; k < n; ++k) c[k] += z * c[k - 1];
        c[n - 1] = (z / (z * z - 1.0)) * (z * c[n - 2] + c[n - 1]);
        for (int k = n - 2; k >= 0; --k) c[k] = z * (c[k + 1] - c[k]);
    }

    void BuildFromSoft(const SoftField& soft, int cls_idx) {
        w = soft.width;
        h = soft.height;
        coef.resize(static_cast<size_t>(w) * h);
        std::vector<double> buf(static_cast<size_t>(std::max(w, h)));
        for (int y = 0; y < h; ++y) {
            const size_t ro = static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) buf[static_cast<size_t>(x)] = soft.Weight(cls_idx, ro + x);
            Prefilter1D(buf.data(), w);
            for (int x = 0; x < w; ++x)
                coef[ro + x] = static_cast<float>(buf[static_cast<size_t>(x)]);
        }
        for (int x = 0; x < w; ++x) {
            for (int y = 0; y < h; ++y)
                buf[static_cast<size_t>(y)] =
                    static_cast<double>(coef[static_cast<size_t>(y) * w + x]);
            Prefilter1D(buf.data(), h);
            for (int y = 0; y < h; ++y)
                coef[static_cast<size_t>(y) * w + x] =
                    static_cast<float>(buf[static_cast<size_t>(y)]);
        }
    }

    static int Mirror(int v, int n) {
        if (n < 2) return 0;
        const int period = 2 * (n - 1);
        int m            = v % period;
        if (m < 0) m += period;
        return m < n ? m : period - m;
    }

    /// Evaluate smooth B-spline coverage at continuous image coordinate (x, y)
    /// where pixel (ix, iy) center sits at (ix + 0.5, iy + 0.5).
    double Eval(double x, double y) const {
        const double gx = x - 0.5;
        const double gy = y - 0.5;
        const int ix0   = static_cast<int>(std::floor(gx));
        const int iy0   = static_cast<int>(std::floor(gy));
        const double tx = gx - ix0;
        const double ty = gy - iy0;

        auto weights = [](double t) -> std::array<double, 4> {
            const double t2 = t * t, t3 = t2 * t, u = 1.0 - t;
            return {(u * u * u) / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
                    (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0};
        };
        const auto wx = weights(tx);
        const auto wy = weights(ty);

        double val = 0.0;
        for (int j = 0; j < 4; ++j) {
            const int yy   = Mirror(iy0 - 1 + j, h);
            double row_v   = 0.0;
            const float* r = coef.data() + static_cast<size_t>(yy) * w;
            for (int i = 0; i < 4; ++i)
                row_v += wx[i] * static_cast<double>(r[Mirror(ix0 - 1 + i, w)]);
            val += wy[j] * row_v;
        }
        return std::clamp(val, 0.0, 1.0);
    }
};

} // namespace

void PositionCrackChains(const ImageData& img, const LabelField& field, PlanarMap& map,
                         const VectorizerConfig& config, TraceMode resolved_mode) {
    const int w = map.width, h = map.height;
    const bool allow_smooth_stairs =
        (resolved_mode != TraceMode::BlackAndWhite && resolved_mode != TraceMode::LineArt &&
         img.pixel_block_size < 3);

    std::vector<Color3> face_labs(map.faces.size());
    for (size_t fi = 0; fi < map.faces.size(); ++fi) {
        face_labs[fi] = SrgbToOkLab(map.faces[fi].paint.RepresentativeColor());
    }

    // 1. Compute subpixel shifts & step descriptors per chain (parallel across chains!)
    ParallelFor(map.chains.size(), [&](size_t ci) {
        auto& chain        = map.chains[ci];
        const int n_cracks = static_cast<int>(chain.grid.size()) - 1;
        if (n_cracks <= 0) return;
        if (chain.on_border) {
            PositionChainFromCracks(chain, std::vector<double>(n_cracks, 0.0),
                                    std::vector<StepInfo>(n_cracks, kEdgeStep), false);
            return;
        }

        double pair_de     = 100.0;
        bool touches_trans = false;
        const bool r_valid =
            (chain.right_face >= 0 && chain.right_face < static_cast<int>(map.faces.size()));
        const bool l_valid =
            (chain.left_face >= 0 && chain.left_face < static_cast<int>(map.faces.size()));
        if (r_valid && l_valid) {
            const auto& rf = map.faces[static_cast<size_t>(chain.right_face)];
            const auto& lf = map.faces[static_cast<size_t>(chain.left_face)];
            if (rf.is_transparent != lf.is_transparent) {
                touches_trans = true;
            } else if (!rf.is_transparent && !lf.is_transparent) {
                pair_de = OkLabDist(face_labs[static_cast<size_t>(chain.right_face)],
                                    face_labs[static_cast<size_t>(chain.left_face)]);
            }
        }
        const bool smooth_cutout =
            img.has_binary_cutout && touches_trans && img.pixel_block_size < 3 &&
            (resolved_mode != TraceMode::BlackAndWhite && resolved_mode != TraceMode::LineArt);

        std::vector<double> shifts(n_cracks, 0.0);
        std::vector<StepInfo> steps(n_cracks, kEdgeStep);

        for (int k = 0; k < n_cracks; ++k) {
            const cv::Point a = chain.grid[k];
            const cv::Point d = chain.grid[k + 1] - a;
            // Inside pixel is on the RIGHT of forward walk a->b (y-down):
            //   R(1,0): inside=(a.x, a.y),   outside=(a.x, a.y-1), step=(0,-1)
            //   D(0,1): inside=(a.x-1, a.y), outside=(a.x, a.y),   step=(1,0)
            //   L(-1,0):inside=(a.x-1,a.y-1),outside=(a.x-1,a.y),  step=(0,1)
            //   U(0,-1):inside=(a.x, a.y-1), outside=(a.x-1,a.y-1),step=(-1,0)
            int ix = 0, iy = 0, sx = 0, sy = 0;
            if (d.x == 1 && d.y == 0) {
                ix = a.x;
                iy = a.y;
                sx = 0;
                sy = -1;
            } else if (d.x == 0 && d.y == 1) {
                ix = a.x - 1;
                iy = a.y;
                sx = 1;
                sy = 0;
            } else if (d.x == -1 && d.y == 0) {
                ix = a.x - 1;
                iy = a.y - 1;
                sx = 0;
                sy = 1;
            } else {
                ix = a.x;
                iy = a.y - 1;
                sx = -1;
                sy = 0;
            }
            const Crack crack{ix, iy, sx, sy, w, h};
            shifts[k] = CrackShift(img, field, crack, config, resolved_mode);
            steps[k]  = CrackStep(img, field, crack, resolved_mode);
        }

        const bool use_smooth =
            allow_smooth_stairs &&
            (resolved_mode == TraceMode::Illustration || resolved_mode == TraceMode::Photo ||
             (resolved_mode == TraceMode::Grayscale && img.is_continuous_tone));
        PositionChainFromCracks(chain, shifts, steps, allow_smooth_stairs,
                                use_smooth ? pair_de : 100.0, smooth_cutout);
    });

    // 2. Initial junction subpixel shift (average of incident horizontal/vertical crack shifts)
    for (auto& j : map.junctions) {
        if (j.on_border) continue;
        const int x = j.grid_pos.x, y = j.grid_pos.y;
        auto try_shift = [&](int px, int py, int sx, int sy, double& sum, int& cnt) {
            if (px < 0 || py < 0 || px + sx < 0 || py + sy < 0 || px >= w || py >= h ||
                px + sx >= w || py + sy >= h)
                return;
            if (field.labels[static_cast<size_t>(py) * w + px] !=
                field.labels[static_cast<size_t>(py + sy) * w + px + sx]) {
                sum += CrackShift(img, field, {px, py, sx, sy, w, h}, config, resolved_mode);
                ++cnt;
            }
        };
        double sx_sum = 0.0, sy_sum = 0.0;
        int sx_cnt = 0, sy_cnt = 0;
        try_shift(x - 1, y - 1, 1, 0, sx_sum, sx_cnt);
        try_shift(x - 1, y, 1, 0, sx_sum, sx_cnt);
        try_shift(x - 1, y - 1, 0, 1, sy_sum, sy_cnt);
        try_shift(x, y - 1, 0, 1, sy_sum, sy_cnt);
        j.pos = {x + (sx_cnt > 0 ? sx_sum / sx_cnt : 0.0),
                 y + (sy_cnt > 0 ? sy_sum / sy_cnt : 0.0)};

        for (const auto& [cid, is_end] : j.incident) {
            auto& samples = map.chains[cid].samples;
            if (!samples.empty()) (is_end ? samples.back() : samples.front()) = j.pos;
        }
    }
}

void PositionSoftChains(const ImageData&, const SoftField& soft, PlanarMap& map) {
    const int k = soft.num_classes;

    // Build cubic B-spline evaluators for each class coverage plane (compact float storage)
    std::vector<BSplinePlane> planes(k);
    ParallelFor(static_cast<size_t>(k),
                [&](size_t c) { planes[c].BuildFromSoft(soft, static_cast<int>(c)); });

    auto class_of_face = [&](int fid) -> int {
        if (fid < 0) return -1;
        const auto& f = map.faces[fid];
        if (f.is_transparent) return soft.transparent_class;
        return f.label;
    };

    // 1. Position every chain via continuous B-spline zero crossing w_right - w_left = 0
    ParallelFor(map.chains.size(), [&](size_t ci) {
        auto& chain        = map.chains[ci];
        const int n_cracks = static_cast<int>(chain.grid.size()) - 1;
        if (n_cracks <= 0) return;

        const int cr = class_of_face(chain.right_face);
        const int cl = class_of_face(chain.left_face);
        if (chain.on_border || cr < 0 || cl < 0 || cr == cl) {
            PositionChainFromCracks(chain, std::vector<double>(n_cracks, 0.0),
                                    std::vector<StepInfo>(n_cracks, kEdgeStep), false);
            return;
        }

        std::vector<double> shifts(n_cracks, 0.0);
        if (!soft.is_aliased) {
            for (int m = 0; m < n_cracks; ++m) {
                const cv::Point a = chain.grid[m];
                const cv::Point d = chain.grid[m + 1] - a;
                const Point mid(a.x + 0.5 * d.x, a.y + 0.5 * d.y);
                const Vec2 out_n(static_cast<double>(d.y), static_cast<double>(-d.x));

                auto diff = [&](double s) {
                    const Point p = mid + out_n * s;
                    return planes[cr].Eval(p.x, p.y) - planes[cl].Eval(p.x, p.y);
                };

                // Bracket & bisect root in [-0.65, 0.65] (with fallback to closest-to-zero sample)
                double lo = -0.65, hi = 0.65;
                double flo = diff(lo), fhi = diff(hi);
                double root = 0.0;
                if (flo >= 0.0 && fhi <= 0.0) {
                    for (int it = 0; it < 12; ++it) {
                        const double mid_s = 0.5 * (lo + hi);
                        const double fm    = diff(mid_s);
                        if (fm > 0.0)
                            lo = mid_s;
                        else
                            hi = mid_s;
                    }
                    root = 0.5 * (lo + hi);
                } else {
                    double best_abs = 1e9;
                    for (int s = -6; s <= 6; ++s) {
                        const double cand = s * 0.1;
                        const double fv   = std::abs(diff(cand));
                        if (fv < best_abs) {
                            best_abs = fv;
                            root     = cand;
                        }
                    }
                }
                shifts[m] = std::round(std::clamp(root, -0.6, 0.6) * 1024.0) / 1024.0;
            }
        }

        PositionChainFromCracks(chain, shifts, std::vector<StepInfo>(n_cracks, kEdgeStep), false);
    });

    // 2. Exact 2D subpixel triple-point junction solving: minimize sum (w_ci - w_cj)^2
    if (!soft.is_aliased) {
        for (auto& j : map.junctions) {
            if (j.on_border) continue;
            std::vector<int> classes;
            for (const auto& inc : j.incident) {
                const int cid = inc.first;
                for (int fid : {map.chains[cid].left_face, map.chains[cid].right_face}) {
                    const int c = class_of_face(fid);
                    if (c >= 0 && std::find(classes.begin(), classes.end(), c) == classes.end())
                        classes.push_back(c);
                }
            }
            if (classes.size() < 3) continue;

            const Point origin(j.grid_pos.x, j.grid_pos.y);
            auto loss = [&](Point p) {
                std::array<double, 8> wv{};
                const size_t nc = std::min<size_t>(classes.size(), 8);
                double mean     = 0.0;
                for (size_t i = 0; i < nc; ++i) {
                    wv[i] = planes[classes[i]].Eval(p.x, p.y);
                    mean += wv[i];
                }
                mean /= static_cast<double>(nc);
                double err = 1e-4 * NormSq(p - origin);
                for (size_t i = 0; i < nc; ++i) err += (wv[i] - mean) * (wv[i] - mean);
                return err;
            };

            Point best       = origin;
            double best_loss = loss(best);
            for (double step : {0.25, 0.125, 0.0625, 0.03125, 0.015625}) {
                const Point start = best;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const Point cand = start + Point(dx * step, dy * step);
                        if (std::abs(cand.x - origin.x) > 0.65 ||
                            std::abs(cand.y - origin.y) > 0.65)
                            continue;
                        const double e = loss(cand);
                        if (e < best_loss) {
                            best_loss = e;
                            best      = cand;
                        }
                    }
                }
            }
            j.pos = best;
            for (const auto& [cid, is_end] : j.incident) {
                auto& samples = map.chains[cid].samples;
                if (!samples.empty()) (is_end ? samples.back() : samples.front()) = j.pos;
            }
        }
    }
}

} // namespace neroued::vectorizer::detail
