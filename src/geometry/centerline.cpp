#include "detail/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

/// Exact O(W*H) Meijster squared Euclidean Distance Transform to zero pixels.
/// Pixels with `mask[i] != 0` get squared distance to nearest `mask[j] == 0` (or outside image).
std::vector<float> ExactEDT(const std::vector<uint8_t>& mask, int w, int h) {
    constexpr int kInf = 1 << 28;
    std::vector<int> g(static_cast<size_t>(w) * h, kInf);

    // Phase 1: vertical scan
    for (int x = 0; x < w; ++x) {
        g[x] = mask[x] ? kInf : 0;
        for (int y = 1; y < h; ++y) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            if (!mask[idx])
                g[idx] = 0;
            else
                g[idx] = std::min(kInf, g[idx - w] + 1);
        }
        for (int y = h - 2; y >= 0; --y) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            if (g[idx + w] + 1 < g[idx]) g[idx] = g[idx + w] + 1;
        }
    }

    // Phase 2: horizontal lower envelope of parabolas
    std::vector<float> edt(static_cast<size_t>(w) * h, 0.0f);
    std::vector<int> s(static_cast<size_t>(w));
    std::vector<int> t(static_cast<size_t>(w));

    auto f = [&](int x, int i, int gi) -> int64_t {
        const int64_t dx = x - i;
        return dx * dx + static_cast<int64_t>(gi) * gi;
    };
    auto sep = [&](int i, int u, int gi, int gu) -> int {
        const int64_t num = static_cast<int64_t>(u) * u - static_cast<int64_t>(i) * i +
                            static_cast<int64_t>(gu) * gu - static_cast<int64_t>(gi) * gi;
        const int64_t den = 2LL * (u - i);
        // Floor division
        return static_cast<int>(num >= 0 ? num / den : (num - den + 1) / den);
    };

    for (int y = 0; y < h; ++y) {
        const size_t row = static_cast<size_t>(y) * w;
        int q            = 0;
        s[0]             = 0;
        t[0]             = 0;
        for (int u = 1; u < w; ++u) {
            while (q >= 0 && f(t[q], s[q], g[row + s[q]]) > f(t[q], u, g[row + u])) --q;
            if (q < 0) {
                q    = 0;
                s[0] = u;
                t[0] = 0;
            } else {
                const int w_sep = 1 + sep(s[q], u, g[row + s[q]], g[row + u]);
                if (w_sep < w) {
                    ++q;
                    s[q] = u;
                    t[q] = w_sep;
                }
            }
        }
        for (int u = w - 1; u >= 0; --u) {
            const int64_t d2 = f(u, s[q], g[row + s[q]]);
            edt[row + u]     = d2 >= static_cast<int64_t>(kInf) ? static_cast<float>(std::max(w, h))
                                                                : std::sqrt(static_cast<float>(d2));
            if (u == t[q]) --q;
        }
    }
    return edt;
}

/// Guo-Hall 2-subiteration morphological thinning -> 1-pixel 8-connected skeleton.
std::vector<uint8_t> GuoHallThin(std::vector<uint8_t> img, int w, int h) {
    std::vector<uint8_t> marker(static_cast<size_t>(w) * h, 0);
    bool changed = true;
    int iter     = 0;
    while (changed && iter < 64) {
        changed = false;
        for (int sub = 0; sub < 2; ++sub) {
            std::fill(marker.begin(), marker.end(), 0);
            for (int y = 1; y + 1 < h; ++y) {
                for (int x = 1; x + 1 < w; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    if (!img[i]) continue;
                    // 8-neighbors clockwise from N: p2..p9
                    const int p2 = img[i - w];
                    const int p3 = img[i - w + 1];
                    const int p4 = img[i + 1];
                    const int p5 = img[i + w + 1];
                    const int p6 = img[i + w];
                    const int p7 = img[i + w - 1];
                    const int p8 = img[i - 1];
                    const int p9 = img[i - w - 1];

                    const int C = ((!p2) & (p3 | p4)) + ((!p4) & (p5 | p6)) + ((!p6) & (p7 | p8)) +
                                  ((!p8) & (p9 | p2));
                    if (C != 1) continue;
                    const int N1 = (p9 | p2) + (p3 | p4) + (p5 | p6) + (p7 | p8);
                    const int N2 = (p2 | p3) + (p4 | p5) + (p6 | p7) + (p8 | p9);
                    const int N  = std::min(N1, N2);
                    if (N < 2 || N > 3) continue;
                    const int m = (sub == 0) ? ((p6 | p7 | (!p9)) & p8) : ((p2 | p3 | (!p5)) & p4);
                    if (m == 0) {
                        marker[i] = 1;
                        changed   = true;
                    }
                }
            }
            for (size_t i = 0; i < img.size(); ++i)
                if (marker[i]) img[i] = 0;
        }
        ++iter;
    }
    return img;
}

/// Remove redundant L-shaped corner pixels from skeleton so junctions stay clean.
void CleanSkeletonStairs(std::vector<uint8_t>& skel, int w, int h) {
    for (int y = 1; y + 1 < h; ++y) {
        for (int x = 1; x + 1 < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            if (!skel[i]) continue;
            const int n  = skel[i - w];
            const int s  = skel[i + w];
            const int e  = skel[i + 1];
            const int we = skel[i - 1];
            const int ne = skel[i - w + 1];
            const int nw = skel[i - w - 1];
            const int se = skel[i + w + 1];
            const int sw = skel[i + w - 1];
            // If pixel bridges an orthogonal 4-corner without connecting any opposite side, drop it
            if ((n && e && !s && !we && !sw) || (n && we && !s && !e && !se) ||
                (s && e && !n && !we && !nw) || (s && we && !n && !e && !ne)) {
                skel[i] = 0;
            }
        }
    }
}

struct SkelChain {
    std::vector<Point> pts;
    bool closed  = false;
    int start_nd = -1;
    int end_nd   = -1;
};

/// Trace 8-connected skeleton into chains between endpoints/junctions + closed loops.
std::vector<SkelChain> TraceSkeletonGraph(const std::vector<uint8_t>& skel,
                                          const std::vector<float>& edt, int w, int h) {
    constexpr std::array<int, 8> kDx{0, 1, 1, 1, 0, -1, -1, -1};
    constexpr std::array<int, 8> kDy{-1, -1, 0, 1, 1, 1, 0, -1};

    auto neighbors_of = [&](int x, int y) {
        std::vector<int> nb;
        for (int k = 0; k < 8; ++k) {
            const int nx = x + kDx[k], ny = y + kDy[k];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h && skel[static_cast<size_t>(ny) * w + nx])
                nb.push_back(ny * w + nx);
        }
        return nb;
    };

    // Identify node pixels (deg != 2)
    std::vector<int> node_id(static_cast<size_t>(w) * h, -1);
    std::vector<Point> node_pos;
    std::vector<int> node_deg;
    std::vector<float> node_rad;

    // Group adjacent deg>=3 junction pixels into single junction clusters
    std::vector<uint8_t> is_junc(static_cast<size_t>(w) * h, 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int idx = y * w + x;
            if (!skel[static_cast<size_t>(idx)]) continue;
            const auto nb = neighbors_of(x, y);
            if (nb.size() >= 3) is_junc[static_cast<size_t>(idx)] = 1;
        }
    }

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int idx = y * w + x;
            if (!skel[static_cast<size_t>(idx)] || node_id[static_cast<size_t>(idx)] >= 0) continue;
            if (is_junc[static_cast<size_t>(idx)]) {
                // BFS cluster of adjacent junction pixels
                const int nid = static_cast<int>(node_pos.size());
                std::queue<int> q;
                q.push(idx);
                node_id[static_cast<size_t>(idx)] = nid;
                double sx = 0.0, sy = 0.0;
                float max_r = 0.0f;
                int cnt     = 0;
                while (!q.empty()) {
                    const int cur = q.front();
                    q.pop();
                    const int cx = cur % w, cy = cur / w;
                    sx += cx + 0.5;
                    sy += cy + 0.5;
                    max_r = std::max(max_r, edt[static_cast<size_t>(cur)]);
                    ++cnt;
                    for (int nb : neighbors_of(cx, cy)) {
                        if (is_junc[static_cast<size_t>(nb)] &&
                            node_id[static_cast<size_t>(nb)] < 0) {
                            node_id[static_cast<size_t>(nb)] = nid;
                            q.push(nb);
                        }
                    }
                }
                node_pos.emplace_back(sx / cnt, sy / cnt);
                node_deg.push_back(3);
                node_rad.push_back(max_r);
            } else {
                const auto nb = neighbors_of(x, y);
                if (nb.size() <= 1) {
                    const int nid                     = static_cast<int>(node_pos.size());
                    node_id[static_cast<size_t>(idx)] = nid;
                    node_pos.emplace_back(x + 0.5, y + 0.5);
                    node_deg.push_back(static_cast<int>(nb.size()));
                    node_rad.push_back(edt[static_cast<size_t>(idx)]);
                }
            }
        }
    }

    std::vector<uint8_t> visited(static_cast<size_t>(w) * h, 0);
    std::vector<SkelChain> chains;

    // 1. Walk open chains starting from every node pixel
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int start_idx = y * w + x;
            const int start_nid = node_id[static_cast<size_t>(start_idx)];
            if (start_nid < 0) continue;

            for (int nb : neighbors_of(x, y)) {
                if (node_id[static_cast<size_t>(nb)] == start_nid) continue;
                if (visited[static_cast<size_t>(nb)]) continue;

                // Direct node-to-node edge (no interior deg-2 pixel)
                if (node_id[static_cast<size_t>(nb)] >= 0) {
                    const int end_nid = node_id[static_cast<size_t>(nb)];
                    if (start_nid < end_nid) {
                        chains.push_back(
                            {{node_pos[start_nid], node_pos[end_nid]}, false, start_nid, end_nid});
                    }
                    continue;
                }

                SkelChain ch;
                ch.start_nd = start_nid;
                ch.pts.push_back(node_pos[start_nid]);

                int prev = start_idx;
                int cur  = nb;
                while (cur >= 0) {
                    visited[static_cast<size_t>(cur)] = 1;
                    const int cx = cur % w, cy = cur / w;
                    ch.pts.emplace_back(cx + 0.5, cy + 0.5);

                    int next_node = -1;
                    int next_px   = -1;
                    for (int nn : neighbors_of(cx, cy)) {
                        if (nn == prev) continue;
                        const int nn_id = node_id[static_cast<size_t>(nn)];
                        if (nn_id >= 0) {
                            if (nn_id == start_nid && ch.pts.size() <= 3) continue;
                            next_node = nn_id;
                            break;
                        }
                        if (!visited[static_cast<size_t>(nn)]) {
                            next_px = nn;
                            break;
                        }
                    }
                    if (next_node >= 0) {
                        ch.end_nd = next_node;
                        ch.pts.push_back(node_pos[next_node]);
                        break;
                    }
                    if (next_px < 0) break;
                    prev = cur;
                    cur  = next_px;
                }
                if (ch.pts.size() >= 2) chains.push_back(std::move(ch));
            }
        }
    }

    // 2. Walk remaining unvisited degree-2 pure closed loops
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int start_idx = y * w + x;
            if (!skel[static_cast<size_t>(start_idx)] || visited[static_cast<size_t>(start_idx)] ||
                node_id[static_cast<size_t>(start_idx)] >= 0)
                continue;

            SkelChain ch;
            ch.closed = true;
            int prev  = -1;
            int cur   = start_idx;
            while (cur >= 0 && !visited[static_cast<size_t>(cur)]) {
                visited[static_cast<size_t>(cur)] = 1;
                const int cx = cur % w, cy = cur / w;
                ch.pts.emplace_back(cx + 0.5, cy + 0.5);
                int nxt = -1;
                for (int nn : neighbors_of(cx, cy)) {
                    if (nn == prev || visited[static_cast<size_t>(nn)]) continue;
                    nxt = nn;
                    break;
                }
                prev = cur;
                cur  = nxt;
            }
            if (ch.pts.size() >= 4) chains.push_back(std::move(ch));
        }
    }

    // 3. Prune short spurs attached to junctions (length <= max(2.5, 1.5 * junction_radius))
    std::vector<SkelChain> pruned;
    for (auto& ch : chains) {
        if (!ch.closed) {
            double len = 0.0;
            for (size_t i = 1; i < ch.pts.size(); ++i) len += Dist(ch.pts[i - 1], ch.pts[i]);
            const bool start_ep = (ch.start_nd >= 0 && node_deg[ch.start_nd] <= 1);
            const bool end_ep   = (ch.end_nd >= 0 && node_deg[ch.end_nd] <= 1);
            if (start_ep != end_ep) {
                const int jnd     = start_ep ? ch.end_nd : ch.start_nd;
                const double jrad = jnd >= 0 ? node_rad[jnd] : 1.0;
                if (len <= std::max(2.5, 1.6 * jrad)) continue;
            }
        }
        pruned.push_back(std::move(ch));
    }

    // 4. Join smoothly-continuing chains across degree-2 / crossing junctions
    // Compute junction incidence and pair collinear chains (dot < -0.75) through junctions!
    const int n_nodes = static_cast<int>(node_pos.size());
    std::vector<std::vector<std::pair<int, bool>>> inc(static_cast<size_t>(n_nodes));
    for (int ci = 0; ci < static_cast<int>(pruned.size()); ++ci) {
        if (pruned[ci].closed) continue;
        if (pruned[ci].start_nd >= 0) inc[pruned[ci].start_nd].emplace_back(ci, false);
        if (pruned[ci].end_nd >= 0) inc[pruned[ci].end_nd].emplace_back(ci, true);
    }

    auto out_dir = [&](int ci, bool is_end) -> Vec2 {
        const auto& pts = pruned[ci].pts;
        const size_t n  = pts.size();
        if (n < 2) return {1.0, 0.0};
        const size_t k = std::min<size_t>(n - 1, 4);
        return is_end ? UnitVec(pts[n - 1 - k] - pts.back()) : UnitVec(pts[k] - pts.front());
    };

    // Simple greedy pairwise merge of collinear chain pairs through junctions
    std::vector<uint8_t> merged_away(pruned.size(), 0);
    for (int nid = 0; nid < n_nodes; ++nid) {
        auto& list = inc[nid];
        if (list.size() < 2) continue;
        // Find best collinear pair at this junction
        std::vector<uint8_t> used(list.size(), 0);
        for (size_t a = 0; a < list.size(); ++a) {
            if (used[a] || merged_away[list[a].first]) continue;
            int best_b      = -1;
            double best_dot = -0.78; // within ~38 deg of straight continuation
            const Vec2 da   = out_dir(list[a].first, list[a].second);
            for (size_t b = a + 1; b < list.size(); ++b) {
                if (used[b] || merged_away[list[b].first] || list[b].first == list[a].first)
                    continue;
                const double dp = da.dot(out_dir(list[b].first, list[b].second));
                if (dp < best_dot) {
                    best_dot = dp;
                    best_b   = static_cast<int>(b);
                }
            }
            if (best_b < 0) continue;
            used[a]       = 1;
            used[best_b]  = 1;
            const int ca  = list[a].first;
            const bool ea = list[a].second;
            const int cb  = list[best_b].first;
            const bool eb = list[best_b].second;
            // Orient ca so junction is at ca.back(), orient cb so junction is at cb.front()
            if (!ea) {
                std::reverse(pruned[ca].pts.begin(), pruned[ca].pts.end());
                std::swap(pruned[ca].start_nd, pruned[ca].end_nd);
            }
            if (eb) {
                std::reverse(pruned[cb].pts.begin(), pruned[cb].pts.end());
                std::swap(pruned[cb].start_nd, pruned[cb].end_nd);
            }
            pruned[ca].pts.insert(pruned[ca].pts.end(), pruned[cb].pts.begin() + 1,
                                  pruned[cb].pts.end());
            pruned[ca].end_nd = pruned[cb].end_nd;
            // Update incidence references from cb to ca
            if (pruned[ca].end_nd >= 0) {
                for (auto& ref : inc[pruned[ca].end_nd]) {
                    if (ref.first == cb) {
                        ref.first  = ca;
                        ref.second = true;
                    }
                }
            }
            merged_away[cb] = 1;
        }
    }

    std::vector<SkelChain> final_chains;
    for (size_t i = 0; i < pruned.size(); ++i)
        if (!merged_away[i]) final_chains.push_back(std::move(pruned[i]));
    return final_chains;
}

/// Bilinear RGBA sample from float image.
Premul4 SamplePremul(const cv::Mat& rgba, double x, double y) {
    const int w     = rgba.cols;
    const int h     = rgba.rows;
    const double fx = std::clamp(x - 0.5, 0.0, static_cast<double>(w - 1));
    const double fy = std::clamp(y - 0.5, 0.0, static_cast<double>(h - 1));
    const int x0    = static_cast<int>(std::floor(fx));
    const int y0    = static_cast<int>(std::floor(fy));
    const int x1    = std::min(x0 + 1, w - 1);
    const int y1    = std::min(y0 + 1, h - 1);
    const double tx = fx - x0;
    const double ty = fy - y0;

    auto at = [&](int px, int py) {
        const auto p = rgba.at<cv::Vec4f>(py, px);
        return ToPremul(Color4(p[0], p[1], p[2], p[3]));
    };
    const Premul4 top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
    const Premul4 bot = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
    return top * (1.0 - ty) + bot * ty;
}

/// Subpixel normal-profile ink integration: refines centerline positions and computes stroke width.
double RefineCenterlineAndWidth(const ImageData& img, const std::vector<float>& edt,
                                const Paint& ink_paint, std::vector<Point>& pts, bool closed,
                                double max_w, bool& out_square_caps) {
    const int w = img.width, h = img.height;
    const size_t n  = pts.size();
    out_square_caps = false;
    if (n < 2) return 1.0;

    std::vector<double> widths;
    widths.reserve(n);
    std::vector<Point> refined = pts;

    for (size_t i = 0; i < n; ++i) {
        const Point p        = pts[i];
        const int ix         = std::clamp(static_cast<int>(std::floor(p.x)), 0, w - 1);
        const int iy         = std::clamp(static_cast<int>(std::floor(p.y)), 0, h - 1);
        const double local_r = std::clamp(
            static_cast<double>(edt[static_cast<size_t>(iy) * w + ix]), 0.6, 0.5 * max_w + 1.0);

        // Local tangent
        Point p_prev, p_next;
        if (closed) {
            p_prev = pts[(i + n - 1) % n];
            p_next = pts[(i + 1) % n];
        } else {
            p_prev = pts[i > 0 ? i - 1 : 0];
            p_next = pts[i + 1 < n ? i + 1 : n - 1];
        }
        const Vec2 tang = UnitVec(p_next - p_prev);
        const Vec2 norm(-tang.y, tang.x);

        const Premul4 ink = ink_paint.PremulAt(p);
        const double bg_d = local_r + 2.0;
        const Premul4 bg1 = SamplePremul(img.rgba, p.x + norm.x * bg_d, p.y + norm.y * bg_d);
        const Premul4 bg2 = SamplePremul(img.rgba, p.x - norm.x * bg_d, p.y - norm.y * bg_d);
        const Premul4 bg  = (bg1 + bg2) * 0.5;
        const Premul4 dif = ink - bg;
        const double dif2 = dif.dot(dif);
        if (dif2 < 0.005) {
            widths.push_back(2.0 * local_r);
            continue;
        }

        const double scan = std::min(local_r + 1.8, 0.5 * max_w + 2.2);
        const double ds   = 0.25;
        double sum_a = 0.0, sum_sa = 0.0;
        for (double s = -scan; s <= scan + 1e-6; s += ds) {
            const Premul4 sample = SamplePremul(img.rgba, p.x + norm.x * s, p.y + norm.y * s);
            const double alpha   = std::clamp((sample - bg).dot(dif) / dif2, 0.0, 1.0);
            sum_a += alpha * ds;
            sum_sa += s * alpha * ds;
        }
        if (sum_a > 0.35) {
            const double shift = std::clamp(sum_sa / sum_a, -0.75, 0.75);
            refined[i]         = p + norm * shift;
            widths.push_back(std::clamp(sum_a, 0.5, max_w + 1.0));
        } else {
            widths.push_back(std::clamp(2.0 * local_r, 0.5, max_w + 1.0));
        }
    }

    pts = std::move(refined);
    if (widths.empty()) return 1.0;
    std::sort(widths.begin(), widths.end());
    const double median_w = widths[widths.size() / 2];

    // Endpoint cap-style detection for open strokes:
    // If ink fills the corners at +/-0.45*width off-axis right at the tip, prefer square/butt cap.
    if (!closed && n >= 3 && median_w >= 2.2) {
        const Point tip = pts.front();
        const Vec2 dir  = UnitVec(pts[1] - pts[0]); // pointing inward
        const Vec2 norm(-dir.y, dir.x);
        const double r    = 0.42 * median_w;
        const Premul4 ink = ink_paint.PremulAt(tip);
        const Premul4 bg =
            SamplePremul(img.rgba, tip.x - dir.x * (r + 2.0), tip.y - dir.y * (r + 2.0));
        const Premul4 dif = ink - bg;
        const double dif2 = dif.dot(dif);
        if (dif2 > 0.01) {
            const Premul4 c1 = SamplePremul(img.rgba, tip.x - dir.x * 0.35 * r + norm.x * r,
                                            tip.y - dir.y * 0.35 * r + norm.y * r);
            const Premul4 c2 = SamplePremul(img.rgba, tip.x - dir.x * 0.35 * r - norm.x * r,
                                            tip.y - dir.y * 0.35 * r - norm.y * r);
            const double a1  = std::clamp((c1 - bg).dot(dif) / dif2, 0.0, 1.0);
            const double a2  = std::clamp((c2 - bg).dot(dif) / dif2, 0.0, 1.0);
            out_square_caps  = (0.5 * (a1 + a2) > 0.55);
        }
    }

    return median_w;
}

} // namespace

std::vector<StrokePath> ExtractCenterlines(const ImageData& img, LabelField& field,
                                           const VectorizerConfig& config,
                                           std::vector<uint8_t>& claimed_mask) {
    const int w   = field.width;
    const int h   = field.height;
    const int npx = w * h;
    claimed_mask.assign(static_cast<size_t>(npx), 0);
    std::vector<StrokePath> strokes;

    if (!config.create_strokes || config.max_stroke_width <= 0.0 || npx == 0) return strokes;

    const int n_labels = static_cast<int>(field.paints.size());
    if (n_labels == 0) return strokes;

    // Identify background label (largest border-touching label) so we don't skeletonize paper!
    std::vector<int> border_count(static_cast<size_t>(n_labels), 0);
    std::vector<int> total_count(static_cast<size_t>(n_labels), 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int l = field.labels[static_cast<size_t>(y) * w + x];
            if (l < 0 || l >= n_labels) continue;
            ++total_count[l];
            if (x == 0 || x == w - 1 || y == 0 || y == h - 1) ++border_count[l];
        }
    }
    int bg_label = -1;
    int max_bc   = 0;
    for (int l = 0; l < n_labels; ++l) {
        if (border_count[l] > max_bc) {
            max_bc   = border_count[l];
            bg_label = l;
        }
    }
    if (bg_label >= 0 && total_count[bg_label] < npx / 5) bg_label = -1;

    const double max_w         = config.max_stroke_width;
    const float max_rad        = static_cast<float>(0.5 * max_w + 0.55);
    FitStyle stroke_style      = BuildFitStyle(config);
    stroke_style.detect_shapes = false;

    for (int label = 0; label < n_labels; ++label) {
        if (label == bg_label) continue;
        if (label < static_cast<int>(field.is_gradient_label.size()) &&
            field.is_gradient_label[label])
            continue;
        if (total_count[label] < 6) continue;

        std::vector<uint8_t> mask(static_cast<size_t>(npx), 0);
        for (int i = 0; i < npx; ++i)
            if (field.labels[i] == label) mask[i] = 1;

        const std::vector<float> edt = ExactEDT(mask, w, h);

        // Disc opening: separate thick body (edt > max_rad) from thin stroke arms
        std::vector<uint8_t> non_core(static_cast<size_t>(npx), 1);
        bool has_core = false;
        for (int i = 0; i < npx; ++i) {
            if (mask[i] && edt[i] > max_rad) {
                non_core[i] = 0;
                has_core    = true;
            }
        }

        std::vector<uint8_t> stroke_mask(static_cast<size_t>(npx), 0);
        if (!has_core) {
            stroke_mask = mask;
        } else {
            const std::vector<float> dist_to_core = ExactEDT(non_core, w, h);
            const float dilate_r                  = max_rad + 1.0f;
            for (int i = 0; i < npx; ++i)
                if (mask[i] && dist_to_core[i] > dilate_r) stroke_mask[i] = 1;
        }

        // Filter connected components of stroke_mask: require real elongated stroke (not tiny dots)
        std::vector<int> comp_id(static_cast<size_t>(npx), -1);
        std::vector<uint8_t> kept_stroke_mask(static_cast<size_t>(npx), 0);
        int kept_pixels = 0;
        constexpr std::array<int, 8> kDx{-1, 0, 1, -1, 1, -1, 0, 1};
        constexpr std::array<int, 8> kDy{-1, -1, -1, 0, 0, 1, 1, 1};

        for (int i = 0; i < npx; ++i) {
            if (!stroke_mask[i] || comp_id[i] >= 0) continue;
            std::vector<int> pixels;
            std::queue<int> q;
            q.push(i);
            comp_id[i] = 1;
            int min_x = w, max_x = 0, min_y = h, max_y = 0;
            float comp_max_edt = 0.0f;
            while (!q.empty()) {
                const int cur = q.front();
                q.pop();
                pixels.push_back(cur);
                const int cx = cur % w, cy = cur / w;
                min_x        = std::min(min_x, cx);
                max_x        = std::max(max_x, cx);
                min_y        = std::min(min_y, cy);
                max_y        = std::max(max_y, cy);
                comp_max_edt = std::max(comp_max_edt, edt[cur]);
                for (int k = 0; k < 8; ++k) {
                    const int nx = cx + kDx[k], ny = cy + kDy[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const int ni = ny * w + nx;
                    if (stroke_mask[ni] && comp_id[ni] < 0) {
                        comp_id[ni] = 1;
                        q.push(ni);
                    }
                }
            }
            const double diag = std::hypot(max_x - min_x + 1, max_y - min_y + 1);
            // Keep if elongated or clearly thin stroke (not a tiny circular speckle)
            if (static_cast<int>(pixels.size()) >= 6 && diag >= 4.0 &&
                comp_max_edt <= max_rad + 0.35f) {
                for (int px : pixels) kept_stroke_mask[px] = 1;
                kept_pixels += static_cast<int>(pixels.size());
            }
        }
        if (kept_pixels == 0) continue;

        // Thin to 1-pixel skeleton & extract chains
        std::vector<uint8_t> skel = GuoHallThin(kept_stroke_mask, w, h);
        CleanSkeletonStairs(skel, w, h);
        std::vector<SkelChain> chains = TraceSkeletonGraph(skel, edt, w, h);
        if (chains.empty()) continue;

        bool produced_any = false;
        for (auto& ch : chains) {
            double len = 0.0;
            for (size_t k = 1; k < ch.pts.size(); ++k) len += Dist(ch.pts[k - 1], ch.pts[k]);
            if (ch.closed && ch.pts.size() >= 2) len += Dist(ch.pts.back(), ch.pts.front());
            if (len < 3.0) continue;

            bool square_caps = false;
            const double sw  = RefineCenterlineAndWidth(img, edt, field.paints[label], ch.pts,
                                                        ch.closed, max_w, square_caps);
            std::vector<Cubic> curves = FitPolylineToCubics(ch.pts, ch.closed, stroke_style,
                                                            !ch.closed, EdgeClass::CrispAA);
            if (curves.empty()) continue;

            StrokePath sp;
            sp.curves      = std::move(curves);
            sp.closed      = ch.closed;
            sp.paint       = field.paints[label];
            sp.width       = sw;
            sp.square_caps = square_caps;
            sp.pixel_count = static_cast<int>(std::round(len * sw));
            strokes.push_back(std::move(sp));
            produced_any = true;
        }

        if (produced_any) {
            for (int i = 0; i < npx; ++i)
                if (kept_stroke_mask[i]) claimed_mask[i] = 1;
        }
    }

    // Inpaint claimed stroke pixels in field.labels with nearest non-claimed neighbor label
    // so underlying fills remain solid and seamless underneath the extracted stroke paths!
    std::queue<int> bfs;
    std::vector<int> inpaint_label = field.labels;
    constexpr std::array<int, 4> kDx4{-1, 1, 0, 0};
    constexpr std::array<int, 4> kDy4{0, 0, -1, 1};
    for (int i = 0; i < npx; ++i) {
        if (!claimed_mask[i]) continue;
        inpaint_label[i] = -999; // unresolved
        const int x = i % w, y = i / w;
        for (int k = 0; k < 4; ++k) {
            const int nx = x + kDx4[k], ny = y + kDy4[k];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            const int ni = ny * w + nx;
            if (!claimed_mask[ni]) {
                inpaint_label[i] = field.labels[ni];
                bfs.push(i);
                break;
            }
        }
    }
    while (!bfs.empty()) {
        const int cur = bfs.front();
        bfs.pop();
        const int x = cur % w, y = cur / w;
        for (int k = 0; k < 4; ++k) {
            const int nx = x + kDx4[k], ny = y + kDy4[k];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            const int ni = ny * w + nx;
            if (inpaint_label[ni] == -999) {
                inpaint_label[ni] = inpaint_label[cur];
                bfs.push(ni);
            }
        }
    }
    for (int i = 0; i < npx; ++i) {
        if (claimed_mask[i]) {
            field.labels[i] = (inpaint_label[i] == -999) ? kTransparentLabel : inpaint_label[i];
        }
    }

    return strokes;
}

} // namespace neroued::vectorizer::detail
