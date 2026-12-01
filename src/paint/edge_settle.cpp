#include "detail/thread_pool.h"
#include "detail/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <tuple>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

constexpr int kBlendReach   = 8;
constexpr int kOwnNear      = 4;
constexpr size_t kNearCap   = 8;
constexpr double kSameFit   = 1e-6;
constexpr double kBetterFit = 0.25;
constexpr double kOnLine    = 0.15;
constexpr double kNearApart = 10.0; // OKLab x 100
constexpr double kNearRatio = 0.10;
constexpr int kRareKeepArea = 4;

inline std::array<double, 3> ReadColor255(const cv::Mat& rgba8, int x, int y, bool gray) {
    const auto& p = rgba8.at<cv::Vec4b>(y, x);
    if (gray) {
        const double l = static_cast<double>(LumaU8(p[0], p[1], p[2]));
        return {l, l, l};
    }
    return {static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2])};
}

inline double Dist2(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    const double d0 = a[0] - b[0], d1 = a[1] - b[1], d2 = a[2] - b[2];
    return d0 * d0 + d1 * d1 + d2 * d2;
}

void SettleCutoutEdges(const ImageData& img, LabelField& field, bool gray) {
    const int w = img.width, h = img.height;
    const size_t n = static_cast<size_t>(w) * h;
    field.blended_cut_edge.assign(n, 0);
    if (img.alpha_kind != AlphaKind::CutoutAA) return;

    const auto orig_labels = field.labels;
    const int k            = static_cast<int>(field.paints.size());
    std::vector<std::array<double, 3>> colors(k);
    for (int i = 0; i < k; ++i) {
        const auto c = field.paints[i].RepresentativeColor();
        colors[i]    = {c[0] * 255.0, c[1] * 255.0, c[2] * 255.0};
    }

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            const int cur_l  = orig_labels[idx];
            if (cur_l < 0 || cur_l >= k) continue;
            const uint8_t a = img.rgba8.at<cv::Vec4b>(y, x)[3];
            if (a < 128 || a == 255) continue;

            bool touches_trans = false;
            for (const auto& [dx, dy] : {std::pair{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
                const int xx = x + dx, yy = y + dy;
                if (xx >= 0 && yy >= 0 && xx < w && yy < h &&
                    img.rgba8.at<cv::Vec4b>(yy, xx)[3] < 128) {
                    touches_trans = true;
                    break;
                }
            }
            if (!touches_trans) continue;

            // Collect fully opaque pixels within 2 steps reachable through alpha >= 128
            std::vector<std::pair<int, int>> counts;
            bool own_present = false;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int xx = x + dx, yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                    if (img.rgba8.at<cv::Vec4b>(yy, xx)[3] != 255) continue;
                    const int nl = orig_labels[static_cast<size_t>(yy) * w + xx];
                    if (nl < 0 || nl >= k) continue;
                    if (nl == cur_l) own_present = true;
                    auto it = std::find_if(counts.begin(), counts.end(),
                                           [&](const auto& kv) { return kv.first == nl; });
                    if (it != counts.end())
                        ++it->second;
                    else
                        counts.emplace_back(nl, 1);
                }
            }
            if (counts.empty()) continue;

            const auto p    = ReadColor255(img.work_rgba8, x, y, gray);
            const double af = a / 255.0;
            // Check if pixel looks like a neighbor color premultiplied/blended against black or
            // white
            int best_l    = -1;
            int best_cnt  = -1;
            double best_d = 1e18;
            bool is_blend = false;
            for (const auto& [nl, cnt] : counts) {
                const auto& nc = colors[nl];
                // Distance to segment [0, nc] (black fringe) or [nc, 255] (white fringe) or nc
                // itself
                const std::array<double, 3> dark{nc[0] * af, nc[1] * af, nc[2] * af};
                const std::array<double, 3> light{nc[0] * af + 255.0 * (1.0 - af),
                                                  nc[1] * af + 255.0 * (1.0 - af),
                                                  nc[2] * af + 255.0 * (1.0 - af)};
                const double d_self =
                    std::sqrt(std::min({Dist2(p, nc), Dist2(p, dark), Dist2(p, light)}));
                if (d_self <= 36.0) {
                    is_blend           = true;
                    const double d_raw = Dist2(p, nc);
                    if (cnt > best_cnt || (cnt == best_cnt && d_raw < best_d)) {
                        best_cnt = cnt;
                        best_d   = d_raw;
                        best_l   = nl;
                    }
                }
            }
            if (is_blend) {
                field.blended_cut_edge[idx] = 1;
                if (!own_present && best_l >= 0) field.labels[idx] = best_l;
            }
        }
    }
}

void SettleBlendsNarrow(const ImageData& img, LabelField& field, bool gray) {
    const int w = img.width, h = img.height;
    const int k = static_cast<int>(field.paints.size());
    if (k < 3) return;

    const auto before = field.labels;
    std::vector<std::array<double, 3>> colors(k);
    for (int i = 0; i < k; ++i) {
        const auto c = field.paints[i].RepresentativeColor();
        colors[i]    = {c[0] * 255.0, c[1] * 255.0, c[2] * 255.0};
    }

    ParallelChunks(
        static_cast<size_t>(h), std::max<size_t>(1, 65536 / std::max(w, 1)),
        [&](size_t y0, size_t y1) {
            std::vector<int> near;
            near.reserve(16);
            for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const int mine = before[i];
                    if (img.own_mask[i] || mine < 0 || mine >= k || field.is_gradient_label[mine])
                        continue;

                    near.clear();
                    bool mine_near = false;
                    for (int yy = std::max(0, y - 2); yy <= std::min(h - 1, y + 2); ++yy) {
                        for (int xx = std::max(0, x - 2); xx <= std::min(w - 1, x + 2); ++xx) {
                            const size_t j = static_cast<size_t>(yy) * w + xx;
                            const int l    = before[j];
                            if (!img.own_mask[j] || l < 0 || l >= k) continue;
                            if (l == mine) {
                                mine_near = true;
                                break;
                            }
                            if (std::find(near.begin(), near.end(), l) == near.end())
                                near.push_back(l);
                        }
                        if (mine_near) break;
                    }
                    if (mine_near || near.size() < 2) continue;

                    const auto p       = ReadColor255(img.work_rgba8, x, y, gray);
                    const double mine2 = Dist2(p, colors[mine]);
                    double best_off2   = std::numeric_limits<double>::infinity();
                    int best_to        = mine;
                    for (size_t a_i = 0; a_i < near.size(); ++a_i) {
                        const auto& ca = colors[near[a_i]];
                        for (size_t b_i = a_i + 1; b_i < near.size(); ++b_i) {
                            const auto& cb = colors[near[b_i]];
                            const std::array<double, 3> d{cb[0] - ca[0], cb[1] - ca[1],
                                                          cb[2] - ca[2]};
                            const double l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            const double t =
                                l2 > 0.0
                                    ? std::clamp(((p[0] - ca[0]) * d[0] + (p[1] - ca[1]) * d[1] +
                                                  (p[2] - ca[2]) * d[2]) /
                                                     l2,
                                                 0.0, 1.0)
                                    : 0.0;
                            const std::array<double, 3> proj{ca[0] + t * d[0], ca[1] + t * d[1],
                                                             ca[2] + t * d[2]};
                            const double off2 = Dist2(p, proj);
                            if (off2 < best_off2) {
                                best_off2 = off2;
                                best_to   = t < 0.5 ? near[a_i] : near[b_i];
                            }
                        }
                    }
                    if (best_off2 < kBetterFit * mine2) field.labels[i] = best_to;
                }
            }
        });
}

void SettleBlendsWide(const ImageData& img, LabelField& field, bool gray) {
    const int w = img.width, h = img.height;
    const int k = static_cast<int>(field.paints.size());
    if (k < 3) return;

    const auto before = field.labels;
    std::vector<std::array<double, 3>> colors(k);
    for (int i = 0; i < k; ++i) {
        const auto c = field.paints[i].RepresentativeColor();
        colors[i]    = {c[0] * 255.0, c[1] * 255.0, c[2] * 255.0};
    }

    const size_t words = std::max<size_t>(1, (static_cast<size_t>(k) + 63) / 64);

    // Precompute horizontal sliding-window bitmasks of own-color labels per pixel
    // (row-parallel, compact, O(w * h * words)).
    std::vector<uint64_t> row_bits(static_cast<size_t>(w) * h * words, 0);
    ParallelChunks(static_cast<size_t>(h), std::max<size_t>(1, 32768 / std::max(w, 1)),
                   [&](size_t y0, size_t y1) {
                       std::vector<uint32_t> counts(k, 0);
                       std::vector<uint64_t> win(words, 0);
                       for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
                           std::fill(counts.begin(), counts.end(), 0);
                           std::fill(win.begin(), win.end(), 0);
                           auto step = [&](int x, bool add) {
                               const size_t idx = static_cast<size_t>(y) * w + x;
                               const int l      = before[idx];
                               if (!img.own_mask[idx] || l < 0 || l >= k) return;
                               if (add) {
                                   if (++counts[l] == 1)
                                       win[static_cast<size_t>(l) / 64] |= (1ULL << (l % 64));
                               } else {
                                   if (--counts[l] == 0)
                                       win[static_cast<size_t>(l) / 64] &= ~(1ULL << (l % 64));
                               }
                           };
                           for (int x = 0; x < std::min(w, kBlendReach); ++x) step(x, true);
                           for (int x = 0; x < w; ++x) {
                               if (x + kBlendReach < w) step(x + kBlendReach, true);
                               if (x - kBlendReach - 1 >= 0) step(x - kBlendReach - 1, false);
                               const size_t dst = (static_cast<size_t>(y) * w + x) * words;
                               for (size_t wi = 0; wi < words; ++wi) row_bits[dst + wi] = win[wi];
                           }
                       }
                   });

    ParallelChunks(
        static_cast<size_t>(h), std::max<size_t>(1, 32768 / std::max(w, 1)),
        [&](size_t y0, size_t y1) {
            std::vector<uint64_t> bits(words, 0);
            std::vector<int> near;
            std::vector<std::pair<double, int>> by_dist;
            near.reserve(32);
            by_dist.reserve(32);

            for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const int mine = before[i];
                    if (img.own_mask[i] || mine < 0 || mine >= k || field.is_gradient_label[mine])
                        continue;

                    // Keep color if an own pixel of the same color lies within kOwnNear
                    bool mine_near = false;
                    for (int yy = std::max(0, y - kOwnNear);
                         yy <= std::min(h - 1, y + kOwnNear) && !mine_near; ++yy) {
                        for (int xx = std::max(0, x - kOwnNear);
                             xx <= std::min(w - 1, x + kOwnNear); ++xx) {
                            const size_t j = static_cast<size_t>(yy) * w + xx;
                            if (img.own_mask[j] && before[j] == mine) {
                                mine_near = true;
                                break;
                            }
                        }
                    }
                    if (mine_near) continue;

                    std::fill(bits.begin(), bits.end(), 0);
                    for (int yy = std::max(0, y - kBlendReach);
                         yy <= std::min(h - 1, y + kBlendReach); ++yy) {
                        const size_t src = (static_cast<size_t>(yy) * w + x) * words;
                        for (size_t wi = 0; wi < words; ++wi) bits[wi] |= row_bits[src + wi];
                    }

                    near.clear();
                    for (size_t wi = 0; wi < words; ++wi) {
                        uint64_t b = bits[wi];
                        while (b != 0) {
                            const uint64_t lsb = b & (~b + 1);
                            int bit            = 0;
                            uint64_t tmp       = lsb;
                            while (tmp >>= 1) ++bit;
                            const int l = static_cast<int>(wi * 64 + bit);
                            if (l < k) near.push_back(l);
                            b ^= lsb;
                        }
                    }
                    if (near.size() < 2) continue;

                    const auto p = ReadColor255(img.work_rgba8, x, y, gray);
                    if (near.size() > kNearCap) {
                        by_dist.clear();
                        for (int l : near) by_dist.emplace_back(Dist2(p, colors[l]), l);
                        std::nth_element(by_dist.begin(), by_dist.begin() + kNearCap,
                                         by_dist.end());
                        by_dist.resize(kNearCap);
                        near.clear();
                        for (const auto& [d2, l] : by_dist) near.push_back(l);
                    }

                    bool has_best   = false;
                    double best_off = 1e18, best_l2 = 1e18;
                    int best_a = -1, best_b = -1, best_to = mine;
                    bool best_between = false;

                    for (size_t ai = 0; ai < near.size(); ++ai) {
                        const int a    = near[ai];
                        const auto& ca = colors[a];
                        for (size_t bi = ai + 1; bi < near.size(); ++bi) {
                            const int b    = near[bi];
                            const auto& cb = colors[b];
                            const std::array<double, 3> d{cb[0] - ca[0], cb[1] - ca[1],
                                                          cb[2] - ca[2]};
                            const double l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            const double along =
                                l2 > 0.0 ? ((p[0] - ca[0]) * d[0] + (p[1] - ca[1]) * d[1] +
                                            (p[2] - ca[2]) * d[2]) /
                                               l2
                                         : 0.0;
                            const double t = std::clamp(along, 0.0, 1.0);
                            const std::array<double, 3> proj{ca[0] + t * d[0], ca[1] + t * d[1],
                                                             ca[2] + t * d[2]};
                            const double off2 = Dist2(p, proj);
                            if (!has_best || off2 < best_off - kSameFit ||
                                (off2 <= best_off + kSameFit && l2 < best_l2)) {
                                has_best     = true;
                                best_off     = off2;
                                best_l2      = l2;
                                best_a       = a;
                                best_b       = b;
                                best_to      = t < 0.5 ? a : b;
                                best_between = (along > 0.0 && along < 1.0);
                            }
                        }
                    }

                    if (has_best && best_a != mine && best_b != mine) {
                        const double mine2 = Dist2(p, colors[mine]);
                        if (best_off < kBetterFit * mine2 ||
                            (best_between && best_off < kOnLine * kOnLine * best_l2)) {
                            field.labels[i] = best_to;
                        }
                    }
                }
            }
        });
}

} // namespace

void SettleCutEdgesAndBlends(const ImageData& img, LabelField& field,
                             const VectorizerConfig& config, TraceMode resolved_mode) {
    if (resolved_mode == TraceMode::BlackAndWhite || resolved_mode == TraceMode::LineArt) return;
    const bool gray = (resolved_mode == TraceMode::Grayscale);
    SettleCutoutEdges(img, field, gray);

    const bool use_wide = (gray && !img.is_continuous_tone && config.max_colors <= 16) ||
                          (config.palette == PaletteMode::Limited && !img.is_continuous_tone &&
                           config.max_colors <= 16) ||
                          (resolved_mode == TraceMode::FlatGraphic && field.paints.size() <= 16);
    if (use_wide)
        SettleBlendsWide(img, field, gray);
    else if (!gray || !img.is_continuous_tone)
        SettleBlendsNarrow(img, field, gray);
}

void RegularizeLabelsSpatial(const ImageData& img, LabelField& field, TraceMode resolved_mode) {
    if (resolved_mode == TraceMode::FlatGraphic || resolved_mode == TraceMode::BlackAndWhite ||
        resolved_mode == TraceMode::LineArt)
        return;
    const int w    = field.width;
    const int h    = field.height;
    const size_t n = static_cast<size_t>(w) * h;
    const int k    = static_cast<int>(field.paints.size());
    if (w < 4 || h < 4 || k < 2 || field.labels.size() != n) return;

    std::vector<Color3> paint_labs(k);
    for (int i = 0; i < k; ++i) paint_labs[i] = SrgbToOkLab(field.paints[i].RepresentativeColor());

    // Precompute OKLab of working image once for fast energy evaluation.
    std::vector<Color3> px_lab(n);
    ParallelChunks(static_cast<size_t>(h), std::max<size_t>(1, 32768 / std::max(w, 1)),
                   [&](size_t y0, size_t y1) {
                       for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
                           const auto* row = img.work_rgba8.ptr<cv::Vec4b>(y);
                           const size_t ro = static_cast<size_t>(y) * w;
                           for (int x = 0; x < w; ++x) {
                               px_lab[ro + x] = SrgbU8ToOkLab(row[x][0], row[x][1], row[x][2]);
                           }
                       }
                   });

    // Edge-aware 4-color Gauss-Seidel Potts-MRF relaxation.
    // Only smoothes gentle, low-contrast interior quantization boundaries so crisp outlines,
    // sharp corners, highlights, gradients, and rare salient colors remain untouched.
    const double lambda      = (resolved_mode == TraceMode::Photo) ? 6.5 : 4.8;
    constexpr double kMaxDE  = 12.0; // never switch across colors farther than 12 OKLab
    constexpr double kEdgeTh = 10.0; // skip pixels sitting on sharp source edges
    constexpr double kInv2S2 = 1.0 / (2.0 * 5.0 * 5.0);
    const int iterations     = (resolved_mode == TraceMode::Photo) ? 3 : 2;

    static constexpr std::array<std::tuple<int, int, double>, 8> kNbrs{{
        {-1, 0, 1.0},
        {1, 0, 1.0},
        {0, -1, 1.0},
        {0, 1, 1.0},
        {-1, -1, 0.5},
        {1, -1, 0.5},
        {-1, 1, 0.5},
        {1, 1, 0.5},
    }};

    for (int iter = 0; iter < iterations; ++iter) {
        for (int phase = 0; phase < 4; ++phase) {
            const int py = phase >> 1;
            const int px = phase & 1;
            ParallelChunks(
                static_cast<size_t>((h - py + 1) / 2), std::max<size_t>(1, 16384 / std::max(w, 1)),
                [&](size_t r0, size_t r1) {
                    std::array<int, 9> cands{};
                    for (size_t ri = r0; ri < r1; ++ri) {
                        const int y = static_cast<int>(ri) * 2 + py;
                        if (y < 1 || y >= h - 1) continue;
                        const size_t ro = static_cast<size_t>(y) * w;
                        for (int x = (px == 0 ? 2 : 1); x < w - 1; x += 2) {
                            const size_t idx = ro + x;
                            const int l0     = field.labels[idx];
                            if (l0 < 0 || l0 >= k || field.is_gradient_label[l0] ||
                                field.is_rare_label[l0])
                                continue;

                            // Gather unique neighbor labels; fast-skip homogeneous interiors.
                            int nc        = 0;
                            cands[nc++]   = l0;
                            bool has_diff = false;
                            for (const auto& [dx, dy, wt] : kNbrs) {
                                (void)wt;
                                const int nl =
                                    field.labels[static_cast<size_t>(y + dy) * w + (x + dx)];
                                if (nl == l0) continue;
                                has_diff = true;
                                if (nl < 0 || nl >= k || field.is_gradient_label[nl] ||
                                    field.is_rare_label[nl])
                                    continue;
                                bool seen = false;
                                for (int ci = 0; ci < nc; ++ci) {
                                    if (cands[ci] == nl) {
                                        seen = true;
                                        break;
                                    }
                                }
                                if (!seen && nc < 9) cands[nc++] = nl;
                            }
                            if (!has_diff || nc <= 1) continue;

                            // Check local source gradient (4-connected) to protect crisp edges.
                            const Color3& lab0 = px_lab[idx];
                            double g2          = 0.0;
                            g2                 = std::max(g2, OkLabDistSq(lab0, px_lab[idx - 1]));
                            g2                 = std::max(g2, OkLabDistSq(lab0, px_lab[idx + 1]));
                            g2                 = std::max(g2, OkLabDistSq(lab0, px_lab[idx - w]));
                            g2                 = std::max(g2, OkLabDistSq(lab0, px_lab[idx + w]));
                            if (g2 >= kEdgeTh * kEdgeTh) continue;

                            const double beta = lambda * std::exp(-g2 * kInv2S2);
                            const Color3& c0  = paint_labs[l0];

                            int best_l    = l0;
                            double best_e = std::numeric_limits<double>::infinity();
                            for (int ci = 0; ci < nc; ++ci) {
                                const int c = cands[ci];
                                if (c != l0 && OkLabDist(paint_labs[c], c0) >= kMaxDE) continue;
                                double e = OkLabDistSq(lab0, paint_labs[c]);
                                for (const auto& [dx, dy, wt] : kNbrs) {
                                    const int nl =
                                        field.labels[static_cast<size_t>(y + dy) * w + (x + dx)];
                                    if (nl != c) e += wt * beta;
                                }
                                if (e < best_e) {
                                    best_e = e;
                                    best_l = c;
                                }
                            }
                            field.labels[idx] = best_l;
                        }
                    }
                });
        }
    }
}

void DenoiseRegions(const ImageData& img, LabelField& field, int min_area, bool grayscale,
                    bool contrast_aware) {
    const int w = field.width, h = field.height;
    const size_t n = static_cast<size_t>(w) * h;
    if (min_area <= 1 || w <= 0 || h <= 0 || field.labels.size() != n) return;

    constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> at(n, kNone);
    std::vector<uint32_t> next_px(n, kNone);
    std::vector<uint32_t> head, tail, size_of, parent;
    std::vector<int> label_of;

    for (size_t start = 0; start < n; ++start) {
        if (at[start] != kNone || field.labels[start] == kTransparentLabel) continue;
        const uint32_t id = static_cast<uint32_t>(head.size());
        const int lbl     = field.labels[start];
        at[start]         = id;
        uint32_t last     = static_cast<uint32_t>(start);
        uint32_t count    = 1;
        uint32_t cur      = static_cast<uint32_t>(start);
        for (;;) {
            const int x = static_cast<int>(cur % w), y = static_cast<int>(cur / w);
            auto visit = [&](size_t j) {
                if (at[j] == kNone && field.labels[j] == lbl) {
                    at[j]         = id;
                    next_px[last] = static_cast<uint32_t>(j);
                    last          = static_cast<uint32_t>(j);
                    ++count;
                }
            };
            if (x > 0) visit(cur - 1);
            if (x + 1 < w) visit(cur + 1);
            if (y > 0) visit(cur - w);
            if (y + 1 < h) visit(cur + w);
            if (next_px[cur] == kNone) break;
            cur = next_px[cur];
        }
        head.push_back(static_cast<uint32_t>(start));
        tail.push_back(last);
        size_of.push_back(count);
        label_of.push_back(lbl);
        parent.push_back(id);
    }

    auto find_root = [&](uint32_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a         = parent[a];
        }
        return a;
    };

    const int k = static_cast<int>(field.paints.size());
    std::vector<Color3> paint_labs(k);
    for (int i = 0; i < k; ++i) paint_labs[i] = SrgbToOkLab(field.paints[i].RepresentativeColor());

    const int low_contrast_cap =
        contrast_aware
            ? std::max(min_area, std::min(static_cast<int>(std::lround(min_area * 3.5)), 160))
            : min_area;

    using HeapEntry = std::pair<uint32_t, uint32_t>; // (area, region_id)
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq;
    for (uint32_t id = 0; id < static_cast<uint32_t>(size_of.size()); ++id) {
        if (static_cast<int>(size_of[id]) < low_contrast_cap) pq.emplace(size_of[id], id);
    }

    std::vector<std::pair<uint32_t, int>> borders;
    std::vector<std::pair<int, int>> by_label;

    auto fold_pairs = [](auto& vec) {
        std::sort(vec.begin(), vec.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t out = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (out > 0 && vec[out - 1].first == vec[i].first)
                vec[out - 1].second += vec[i].second;
            else
                vec[out++] = vec[i];
        }
        vec.resize(out);
    };

    while (!pq.empty()) {
        const auto [area, id] = pq.top();
        pq.pop();
        if (size_of[id] != area) continue;
        const int own_l = label_of[id];
        if (area >= static_cast<uint32_t>(kRareKeepArea) && own_l >= 0 && own_l < k &&
            field.is_rare_label[own_l])
            continue;

        borders.clear();
        for (uint32_t px = head[id]; px != kNone; px = next_px[px]) {
            const int x = static_cast<int>(px % w), y = static_cast<int>(px / w);
            auto check = [&](size_t j) {
                if (at[j] == kNone) return;
                const uint32_t other = find_root(at[j]);
                if (other != id) borders.emplace_back(other, 1);
            };
            if (x > 0) check(px - 1);
            if (x + 1 < w) check(px + 1);
            if (y > 0) check(px - w);
            if (y + 1 < h) check(px + w);
        }
        if (borders.empty()) continue; // isolated opaque island inside transparency stays intact
        fold_pairs(borders);

        by_label.clear();
        for (const auto& [other, cnt] : borders) by_label.emplace_back(label_of[other], cnt);
        fold_pairs(by_label);

        int chosen_l = -1, longest_border = -1, tie_count = 0;
        for (const auto& [lbl, cnt] : by_label) {
            if (cnt > longest_border || (cnt == longest_border && lbl < chosen_l)) {
                if (cnt > longest_border) tie_count = 1;
                longest_border = cnt;
                chosen_l       = lbl;
            } else if (cnt == longest_border) {
                ++tie_count;
            }
        }
        if (chosen_l < 0) continue;

        // Contrast-weighted effective area threshold:
        // Protect high-contrast micro-features (eye catchlights, text dots, fine accents)
        // while aggressively absorbing low-contrast mottled quantization blotches.
        if (contrast_aware && own_l >= 0 && own_l < k && chosen_l < k) {
            const bool is_grad = field.is_gradient_label[own_l] != 0;
            const double de    = OkLabDist(paint_labs[own_l], paint_labs[chosen_l]);
            int eff_min_area   = min_area;
            if (!is_grad) {
                if (de >= 22.0) {
                    eff_min_area = std::max(2, min_area / 3);
                } else if (de < 12.0) {
                    const double t = 1.0 - de / 12.0;
                    eff_min_area =
                        std::min(low_contrast_cap,
                                 static_cast<int>(std::lround(min_area * (1.0 + 2.5 * t * t))));
                }
            }
            if (static_cast<int>(area) >= eff_min_area) continue;
        } else if (static_cast<int>(area) >= min_area) {
            continue;
        }

        // Thin-line protection: if longest-border color is perceptually far (>= 10 OKLab),
        // redirect to the neighboring color closest to the speck's actual source pixels.
        if ((area >= 2 || tie_count == 1) && own_l >= 0 && own_l < k && chosen_l < k &&
            OkLabDist(paint_labs[own_l], paint_labs[chosen_l]) >= kNearApart) {
            std::array<double, 3> sum{};
            int cnt_src = 0;
            for (uint32_t px = head[id]; px != kNone; px = next_px[px]) {
                if (!field.blended_cut_edge.empty() && field.blended_cut_edge[px]) continue;
                const auto c = ReadColor255(img.work_rgba8, static_cast<int>(px % w),
                                            static_cast<int>(px / w), grayscale);
                for (int ch = 0; ch < 3; ++ch) sum[ch] += c[ch];
                ++cnt_src;
            }
            if (cnt_src > 0) {
                const Color3 mean_lab =
                    Srgb255ToOkLab(sum[0] / cnt_src, sum[1] / cnt_src, sum[2] / cnt_src);
                double best_d   = std::numeric_limits<double>::infinity();
                int best_border = -1;
                int nearest_l   = chosen_l;
                for (const auto& [lbl, cnt] : by_label) {
                    if (lbl < 0 || lbl >= k) continue;
                    if (static_cast<double>(cnt) < kNearRatio * longest_border) continue;
                    const double d = OkLabDist(mean_lab, paint_labs[lbl]);
                    if (d < best_d - 1e-9 || (std::abs(d - best_d) <= 1e-9 && cnt > best_border)) {
                        best_d      = d;
                        best_border = cnt;
                        nearest_l   = lbl;
                    }
                }
                chosen_l = nearest_l;
            }
        }

        // Absorb id and all touching regions of chosen_l into the largest neighbor of chosen_l
        uint32_t target = kNone;
        for (const auto& entry : borders) {
            const uint32_t other = entry.first;
            if (label_of[other] != chosen_l) continue;
            if (target == kNone || size_of[other] > size_of[target] ||
                (size_of[other] == size_of[target] && other < target)) {
                target = other;
            }
        }
        if (target == kNone) continue;

        auto absorb = [&](uint32_t src) {
            if (src == target || size_of[src] == 0) return;
            next_px[tail[target]] = head[src];
            tail[target]          = tail[src];
            size_of[target] += size_of[src];
            size_of[src] = 0;
            parent[src]  = target;
        };
        absorb(id);
        for (const auto& entry : borders) {
            const uint32_t other = entry.first;
            if (other != target && label_of[other] == chosen_l) absorb(other);
        }
        if (static_cast<int>(size_of[target]) < low_contrast_cap)
            pq.emplace(size_of[target], target);
    }

    for (size_t i = 0; i < n; ++i) {
        if (at[i] != kNone) field.labels[i] = label_of[find_root(at[i])];
    }
}

} // namespace neroued::vectorizer::detail
