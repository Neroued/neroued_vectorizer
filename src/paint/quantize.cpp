#include "detail/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

constexpr int kFullToneMax  = 256;
constexpr int kRareBudget   = 8;
constexpr double kRareApart = 2.5; // OKLab x 100
constexpr int kRareRegion   = 8;
constexpr int kRareIsland   = 4;
constexpr int kRareIslands  = 3;

struct HistKey {
    std::array<uint8_t, 3> lo{255, 255, 255};
    std::array<uint8_t, 3> shift{0, 0, 0};

    void Fit(const cv::Mat& rgba8, const std::vector<uint8_t>* active,
             bool translucent_all = false) {
        std::array<uint8_t, 3> hi{0, 0, 0};
        const int w = rgba8.cols, h = rgba8.rows;
        const uint8_t min_a = translucent_all ? 1 : 128;
        for (int y = 0; y < h; ++y) {
            const auto* row = rgba8.ptr<cv::Vec4b>(y);
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                if (row[x][3] < min_a || (active && !(*active)[idx])) continue;
                for (int c = 0; c < 3; ++c) {
                    lo[c] = std::min(lo[c], row[x][c]);
                    hi[c] = std::max(hi[c], row[x][c]);
                }
            }
        }
        for (int c = 0; c < 3; ++c) {
            if (lo[c] > hi[c]) {
                lo[c] = 0;
                continue;
            }
            const uint8_t range = hi[c] - lo[c];
            while (shift[c] < 3 && (range >> shift[c]) > 31) ++shift[c];
        }
    }

    size_t Key(uint8_t r, uint8_t g, uint8_t b) const {
        const size_t kr = std::min<size_t>(31, (r > lo[0] ? r - lo[0] : 0) >> shift[0]);
        const size_t kg = std::min<size_t>(31, (g > lo[1] ? g - lo[1] : 0) >> shift[1]);
        const size_t kb = std::min<size_t>(31, (b > lo[2] ? b - lo[2] : 0) >> shift[2]);
        return (kr << 10) | (kg << 5) | kb;
    }
};

struct BinAcc {
    uint64_t n = 0;
    std::array<uint64_t, 3> sum{};

    void Add(uint8_t r, uint8_t g, uint8_t b) {
        ++n;
        sum[0] += r;
        sum[1] += g;
        sum[2] += b;
    }

    std::array<double, 3> Mean() const {
        const double inv = 1.0 / static_cast<double>(std::max<uint64_t>(1, n));
        return {sum[0] * inv, sum[1] * inv, sum[2] * inv};
    }
};

struct UsedBin {
    size_t bin_id;
    std::array<double, 3> color; // [0, 255]
    double weight;
};

struct ColorBox {
    std::array<double, 3> mean{};
    double weight = 0.0;
    double peak   = 0.0;
};

int NearestOkLab(const std::vector<Color3>& labs, const Color3& target, double chroma_w = 1.0) {
    int best       = 0;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < labs.size(); ++i) {
        const double dl = labs[i][0] - target[0];
        const double da = labs[i][1] - target[1];
        const double db = labs[i][2] - target[2];
        const double d2 = dl * dl + chroma_w * (da * da + db * db);
        if (d2 < best_d2) {
            best_d2 = d2;
            best    = static_cast<int>(i);
        }
    }
    return best;
}

std::vector<ColorBox> OtsuMedianCut(const std::vector<UsedBin>& used, int max_k, double min_spread,
                                    double dark_apart, int min_k) {
    if (used.empty()) return {{{255.0, 255.0, 255.0}, 0.0, 0.0}};

    struct CutNode {
        std::vector<int> items;
        double widest = 0.0;
        double gain   = -1.0;
        int cut_at    = 0;
        std::vector<int> sorted;
    };

    auto dark_weight = [&](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        if (dark_apart <= 0.0) return 1.0;
        const auto la     = Srgb255ToOkLab(a[0], a[1], a[2]);
        const auto lb     = Srgb255ToOkLab(b[0], b[1], b[2]);
        auto is_dark_gray = [](const Color3& c) {
            return c[0] < 30.0 && std::hypot(c[1], c[2]) < 3.0;
        };
        if (!is_dark_gray(la) || !is_dark_gray(lb)) return 1.0;
        return std::min(1.0, OkLabDistSq(la, lb) / (dark_apart * dark_apart));
    };

    auto plan = [&](std::vector<int> items, int boxes_after) -> CutNode {
        CutNode node;
        node.items    = std::move(items);
        double widest = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            double mn = 1e9, mx = -1e9;
            for (int idx : node.items) {
                mn = std::min(mn, used[idx].color[ch]);
                mx = std::max(mx, used[idx].color[ch]);
            }
            widest = std::max(widest, mx - mn);
        }
        node.widest            = widest;
        const double narrowest = boxes_after < min_k ? 0.0 : std::max(0.0, min_spread);
        if (node.items.size() < 2 || widest <= narrowest) return node;

        const bool weigh_dark = dark_apart > 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<int> s = node.items;
            std::sort(s.begin(), s.end(),
                      [&](int a, int b) { return used[a].color[ch] < used[b].color[ch]; });
            double total_w = 0.0, total_s = 0.0;
            std::array<double, 3> total_c{};
            for (int idx : s) {
                total_w += used[idx].weight;
                total_s += used[idx].color[ch] * used[idx].weight;
                if (weigh_dark)
                    for (int q = 0; q < 3; ++q) total_c[q] += used[idx].color[q] * used[idx].weight;
            }
            double w = 0.0, sum = 0.0;
            std::array<double, 3> side{};
            double ch_best_gain = -1.0;
            int ch_best_at      = 0;
            for (size_t j = 0; j + 1 < s.size(); ++j) {
                const int idx = s[j];
                w += used[idx].weight;
                sum += used[idx].color[ch] * used[idx].weight;
                if (weigh_dark)
                    for (int q = 0; q < 3; ++q) side[q] += used[idx].color[q] * used[idx].weight;
                const double rest = total_w - w;
                if (w > 0.0 && rest > 0.0) {
                    const double diff = sum / w - (total_s - sum) / rest;
                    double g          = (w * rest / total_w) * diff * diff;
                    if (weigh_dark && g > std::max(ch_best_gain, node.gain)) {
                        const std::array<double, 3> ma{side[0] / w, side[1] / w, side[2] / w};
                        const std::array<double, 3> mb{(total_c[0] - side[0]) / rest,
                                                       (total_c[1] - side[1]) / rest,
                                                       (total_c[2] - side[2]) / rest};
                        g *= dark_weight(ma, mb);
                    }
                    if (g > ch_best_gain) {
                        ch_best_gain = g;
                        ch_best_at   = static_cast<int>(j + 1);
                    }
                }
            }
            if (ch_best_gain > node.gain) {
                node.gain   = ch_best_gain;
                node.cut_at = ch_best_at;
                node.sorted = std::move(s);
            }
        }
        return node;
    };

    std::vector<int> all(used.size());
    std::iota(all.begin(), all.end(), 0);
    std::vector<CutNode> boxes;
    boxes.push_back(plan(std::move(all), 1));

    while (static_cast<int>(boxes.size()) < max_k) {
        auto pick_best = [&](bool wide_only) -> int {
            int best      = -1;
            double best_g = 0.0;
            for (size_t i = 0; i < boxes.size(); ++i) {
                if (boxes[i].gain <= 0.0) continue;
                if (wide_only && boxes[i].widest <= std::max(0.0, min_spread)) continue;
                if (boxes[i].gain > best_g) {
                    best_g = boxes[i].gain;
                    best   = static_cast<int>(i);
                }
            }
            return best;
        };
        int chosen = pick_best(true);
        if (chosen < 0 && static_cast<int>(boxes.size()) < min_k) chosen = pick_best(false);
        if (chosen < 0) break;

        auto node = std::move(boxes[chosen]);
        boxes.erase(boxes.begin() + chosen);
        std::vector<int> left(node.sorted.begin(), node.sorted.begin() + node.cut_at);
        std::vector<int> right(node.sorted.begin() + node.cut_at, node.sorted.end());
        const int after = static_cast<int>(boxes.size()) + 2;
        boxes.push_back(plan(std::move(left), after));
        boxes.push_back(plan(std::move(right), after));
    }

    std::vector<ColorBox> result;
    result.reserve(boxes.size());
    for (const auto& b : boxes) {
        std::array<double, 3> s{};
        double w = 0.0, peak = 0.0;
        for (int idx : b.items) {
            for (int q = 0; q < 3; ++q) s[q] += used[idx].color[q] * used[idx].weight;
            w += used[idx].weight;
            peak = std::max(peak, used[idx].weight);
        }
        if (w > 0.0) result.push_back({{s[0] / w, s[1] / w, s[2] / w}, w, peak});
    }
    return result;
}

std::vector<std::array<double, 3>> RefineOkLabLloyd(const std::vector<UsedBin>& used,
                                                    std::vector<std::array<double, 3>> centers,
                                                    size_t mutable_count) {
    std::vector<Color3> bin_labs;
    bin_labs.reserve(used.size());
    for (const auto& u : used)
        bin_labs.push_back(Srgb255ToOkLab(u.color[0], u.color[1], u.color[2]));

    for (int iter = 0; iter < 12; ++iter) {
        std::vector<Color3> c_labs;
        c_labs.reserve(centers.size());
        for (const auto& c : centers) c_labs.push_back(Srgb255ToOkLab(c[0], c[1], c[2]));

        std::vector<std::array<double, 3>> sum(centers.size(), {0.0, 0.0, 0.0});
        std::vector<double> cnt(centers.size(), 0.0);
        for (size_t i = 0; i < used.size(); ++i) {
            const int j = NearestOkLab(c_labs, bin_labs[i], 1.4);
            for (int ch = 0; ch < 3; ++ch) sum[j][ch] += used[i].color[ch] * used[i].weight;
            cnt[j] += used[i].weight;
        }
        double max_move  = 0.0;
        const size_t lim = std::min(mutable_count, centers.size());
        for (size_t j = 0; j < lim; ++j) {
            if (cnt[j] <= 0.0) continue;
            const std::array<double, 3> m{sum[j][0] / cnt[j], sum[j][1] / cnt[j],
                                          sum[j][2] / cnt[j]};
            const double d2 = (m[0] - centers[j][0]) * (m[0] - centers[j][0]) +
                              (m[1] - centers[j][1]) * (m[1] - centers[j][1]) +
                              (m[2] - centers[j][2]) * (m[2] - centers[j][2]);
            max_move   = std::max(max_move, d2);
            centers[j] = m;
        }
        if (max_move < 0.25) break;
    }
    return centers;
}

bool DetectFlatAutoCount(const std::vector<UsedBin>& used, double detail, int& out_n,
                         int& out_clean_levels) {
    out_clean_levels = 0;
    double total     = 0.0;
    for (const auto& u : used) total += u.weight;
    if (total <= 0.0) {
        out_n = 2;
        return true;
    }
    std::vector<double> weights;
    weights.reserve(used.size());
    for (const auto& u : used) weights.push_back(u.weight);
    std::sort(weights.begin(), weights.end(), std::greater<double>());
    double covered   = 0.0;
    size_t main_bins = 0;
    for (double w : weights) {
        if (covered >= 0.9 * total) break;
        covered += w;
        ++main_bins;
    }
    if (main_bins > 96) return false;

    const auto boxes       = OtsuMedianCut(used, 64, 24.0, 0.0, 0);
    const double min_share = (0.04 - 0.035 * detail) * total;
    int color_count        = 0;
    double weight_sum = 0.0, peak_sum = 0.0;
    for (const auto& b : boxes) {
        if (b.weight >= min_share) {
            ++color_count;
            weight_sum += b.weight;
            peak_sum += b.peak;
        }
    }
    if (weight_sum < 0.9 * total || peak_sum < 0.5 * weight_sum || color_count > 32) return false;
    out_n = std::max(2, color_count);

    // Check if image consists of 2..16 clean discrete levels (>=12 levels apart)
    if (used.size() >= 2 && used.size() <= 16) {
        bool all_heavy = true, all_apart = true;
        for (const auto& u : used)
            if (u.weight < min_share) all_heavy = false;
        for (size_t i = 0; i < used.size() && all_apart; ++i)
            for (size_t j = i + 1; j < used.size(); ++j) {
                const bool far = std::abs(used[i].color[0] - used[j].color[0]) >= 12.0 ||
                                 std::abs(used[i].color[1] - used[j].color[1]) >= 12.0 ||
                                 std::abs(used[i].color[2] - used[j].color[2]) >= 12.0;
                if (!far) {
                    all_apart = false;
                    break;
                }
            }
        if (all_heavy && all_apart) out_clean_levels = static_cast<int>(used.size());
    }
    return true;
}

bool IsBetweenPaletteColors(const std::array<double, 3>& c,
                            const std::vector<std::array<double, 3>>& palette) {
    for (size_t i = 0; i < palette.size(); ++i) {
        for (size_t j = i + 1; j < palette.size(); ++j) {
            const double d0 = palette[j][0] - palette[i][0];
            const double d1 = palette[j][1] - palette[i][1];
            const double d2 = palette[j][2] - palette[i][2];
            const double l2 = d0 * d0 + d1 * d1 + d2 * d2;
            if (l2 < 100.0) continue;
            const double t = ((c[0] - palette[i][0]) * d0 + (c[1] - palette[i][1]) * d1 +
                              (c[2] - palette[i][2]) * d2) /
                             l2;
            if (t <= 0.08 || t >= 0.92) continue;
            const double e0 = c[0] - palette[i][0] - t * d0;
            const double e1 = c[1] - palette[i][1] - t * d1;
            const double e2 = c[2] - palette[i][2] - t * d2;
            if (e0 * e0 + e1 * e1 + e2 * e2 < 0.04 * l2) return true;
        }
    }
    return false;
}

std::vector<std::array<double, 3>> FindRareSalientColors(
    const cv::Mat& rgba8, const std::vector<uint8_t>& own, const std::vector<uint8_t>& active,
    const HistKey& hk, const std::vector<std::array<double, 3>>& centers,
    bool allow_single_px = false, bool suppress_jpeg = false, bool translucent_all = false) {
    if (centers.empty()) return {};
    const int w         = rgba8.cols;
    const int h         = rgba8.rows;
    const size_t n      = static_cast<size_t>(w) * h;
    const uint8_t min_a = translucent_all ? 1 : 128;

    std::vector<BinAcc> bins(1u << 15);
    for (size_t i = 0; i < n; ++i) {
        if ((!allow_single_px && !own[i]) || !active[i]) continue;
        const auto& p = rgba8.at<cv::Vec4b>(static_cast<int>(i) / w, static_cast<int>(i) % w);
        if (p[3] < min_a) continue;
        bins[hk.Key(p[0], p[1], p[2])].Add(p[0], p[1], p[2]);
    }

    std::vector<UsedBin> used;
    std::vector<Color3> used_labs;
    for (size_t b = 0; b < bins.size(); ++b) {
        if (bins[b].n == 0) continue;
        const auto m = bins[b].Mean();
        used.push_back({b, m, static_cast<double>(bins[b].n)});
        used_labs.push_back(Srgb255ToOkLab(m[0], m[1], m[2]));
    }

    std::vector<Color3> c_labs;
    c_labs.reserve(centers.size());
    for (const auto& c : centers) c_labs.push_back(Srgb255ToOkLab(c[0], c[1], c[2]));

    // Track heaviest bin per palette center too
    std::vector<std::pair<double, Color3>> peaks(centers.size(), {-1.0, {}});
    for (size_t i = 0; i < used.size(); ++i) {
        const int ci = NearestOkLab(c_labs, used_labs[i]);
        if (used[i].weight > peaks[ci].first) peaks[ci] = {used[i].weight, used_labs[i]};
    }

    auto far_from_all = [&](const Color3& lab) {
        for (const auto& cl : c_labs)
            if (OkLabDist(lab, cl) < kRareApart) return false;
        for (const auto& [pw, pl] : peaks)
            if (pw > 0.0 && OkLabDist(lab, pl) < kRareApart) return false;
        return true;
    };

    std::vector<size_t> far_idx;
    for (size_t i = 0; i < used.size(); ++i)
        if (far_from_all(used_labs[i])) far_idx.push_back(i);
    std::sort(far_idx.begin(), far_idx.end(),
              [&](size_t a, size_t b) { return used[a].weight > used[b].weight; });

    std::vector<uint16_t> group_of(1u << 15, 65535);
    std::vector<std::vector<size_t>> groups;
    for (size_t idx : far_idx) {
        int g = -1;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            if (OkLabDist(used_labs[groups[gi].front()], used_labs[idx]) < kRareApart) {
                g = static_cast<int>(gi);
                break;
            }
        }
        if (g < 0) {
            if (groups.size() >= 64) continue;
            g = static_cast<int>(groups.size());
            groups.emplace_back();
        }
        groups[g].push_back(idx);
        group_of[used[idx].bin_id] = static_cast<uint16_t>(g);
    }
    if (groups.empty()) return {};

    auto group_at = [&](size_t i) -> uint16_t {
        if ((!allow_single_px && !own[i]) || !active[i]) return 65535;
        const auto& p = rgba8.at<cv::Vec4b>(static_cast<int>(i) / w, static_cast<int>(i) % w);
        if (p[3] < min_a) return 65535;
        return group_of[hk.Key(p[0], p[1], p[2])];
    };

    std::vector<int> largest(groups.size(), 0);
    std::vector<int> islands(groups.size(), 0);
    std::vector<int> inner_cnt(groups.size(), 0);
    std::vector<uint8_t> seen(n, 0);
    std::vector<size_t> stack;

    for (size_t start = 0; start < n; ++start) {
        if (seen[start]) continue;
        const uint16_t g = group_at(start);
        if (g == 65535) continue;
        seen[start] = 1;
        stack.clear();
        stack.push_back(start);
        int comp_sz = 0;
        while (!stack.empty()) {
            const size_t i = stack.back();
            stack.pop_back();
            ++comp_sz;
            const int x = static_cast<int>(i % w), y = static_cast<int>(i / w);
            int alike  = 0;
            auto check = [&](size_t j) {
                if (group_at(j) == g) {
                    ++alike;
                    if (!seen[j]) {
                        seen[j] = 1;
                        stack.push_back(j);
                    }
                }
            };
            if (x > 0) check(i - 1);
            if (x + 1 < w) check(i + 1);
            if (y > 0) check(i - w);
            if (y + 1 < h) check(i + w);
            if (alike == 4) ++inner_cnt[g];
        }
        largest[g] = std::max(largest[g], comp_sz);
        if (comp_sz >= kRareIsland) ++islands[g];
    }

    struct RareCand {
        int largest_region;
        double weight;
        std::array<double, 3> mean;
    };

    std::vector<RareCand> cands;
    const int min_region = allow_single_px ? 1 : (suppress_jpeg ? kRareRegion * 3 : kRareRegion);
    for (size_t g = 0; g < groups.size(); ++g) {
        const bool coherent =
            largest[g] >= min_region || (!suppress_jpeg && islands[g] >= kRareIslands);
        if (!coherent) continue;
        double weight = 0.0;
        std::array<double, 3> mean{};
        for (size_t idx : groups[g]) {
            weight += used[idx].weight;
            for (int c = 0; c < 3; ++c) mean[c] += used[idx].color[c] * used[idx].weight;
        }
        if (weight <= 0.0) continue;
        const double heaviest = used[groups[g].front()].weight;
        if (heaviest < 0.5 * weight) continue;
        for (double& m : mean) m /= weight;
        // A rare color lying between two existing colors needs a solid interior (not an AA/JPEG
        // fringe). Under JPEG compression, also reject 1px-thin ringing ribbons with minimal core.
        const bool between = IsBetweenPaletteColors(mean, centers);
        if (between && (suppress_jpeg || inner_cnt[g] < kRareIsland)) continue;
        if (!allow_single_px && suppress_jpeg && inner_cnt[g] < 2) continue;
        if (suppress_jpeg) {
            const Color3 mlab = Srgb255ToOkLab(mean[0], mean[1], mean[2]);
            double min_d      = 1e9;
            for (const auto& cl : c_labs) min_d = std::min(min_d, OkLabDist(mlab, cl));
            if (min_d < 8.0) continue;
        }
        cands.push_back({largest[g], weight, mean});
    }
    std::sort(cands.begin(), cands.end(), [](const RareCand& a, const RareCand& b) {
        return std::tie(a.largest_region, a.weight) > std::tie(b.largest_region, b.weight);
    });
    std::vector<std::array<double, 3>> out;
    for (size_t i = 0; i < std::min<size_t>(cands.size(), kRareBudget); ++i)
        out.push_back(cands[i].mean);
    return out;
}

void CompactLabels(LabelField& field) {
    const int k = static_cast<int>(field.paints.size());
    std::vector<uint8_t> used(k, 0);
    for (int l : field.labels)
        if (l >= 0 && l < k) used[l] = 1;

    std::vector<int> remap(k, -1);
    std::vector<Paint> new_paints;
    std::vector<uint8_t> new_rare, new_grad;
    for (int i = 0; i < k; ++i) {
        if (!used[i]) continue;
        int match = -1;
        if (field.paints[i].IsSolid() && !field.is_gradient_label[i]) {
            const auto& c  = field.paints[i].stops.front().color;
            const double a = field.paints[i].stops.front().opacity;
            for (size_t j = 0; j < new_paints.size(); ++j) {
                if (!new_paints[j].IsSolid() || new_grad[j]) continue;
                const auto& o   = new_paints[j].stops.front().color;
                const double oa = new_paints[j].stops.front().opacity;
                if (std::lround(c[0] * 255.0) == std::lround(o[0] * 255.0) &&
                    std::lround(c[1] * 255.0) == std::lround(o[1] * 255.0) &&
                    std::lround(c[2] * 255.0) == std::lround(o[2] * 255.0) &&
                    std::lround(a * 255.0) == std::lround(oa * 255.0)) {
                    match = static_cast<int>(j);
                    break;
                }
            }
        }
        if (match >= 0) {
            remap[i] = match;
            new_rare[match] |= field.is_rare_label[i];
        } else {
            remap[i] = static_cast<int>(new_paints.size());
            new_paints.push_back(field.paints[i]);
            new_rare.push_back(field.is_rare_label[i]);
            new_grad.push_back(field.is_gradient_label[i]);
        }
    }
    for (int& l : field.labels)
        if (l >= 0 && l < k) l = remap[l];
    field.paints            = std::move(new_paints);
    field.is_rare_label     = std::move(new_rare);
    field.is_gradient_label = std::move(new_grad);
}

bool MergeMixedNoiseColors(LabelField& field, bool use_oklab) {
    const int k = static_cast<int>(field.paints.size());
    const int w = field.width, h = field.height;
    if (k < 2) return false;

    std::vector<double> count(k, 0.0);
    std::vector<double> touch(static_cast<size_t>(k) * k, 0.0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int a = field.labels[static_cast<size_t>(y) * w + x];
            if (a < 0 || a >= k) continue;
            count[a] += 1.0;
            if (x + 1 < w) {
                const int b = field.labels[static_cast<size_t>(y) * w + x + 1];
                if (b >= 0 && b < k && b != a) {
                    touch[static_cast<size_t>(a) * k + b] += 1.0;
                    touch[static_cast<size_t>(b) * k + a] += 1.0;
                }
            }
            if (y + 1 < h) {
                const int b = field.labels[static_cast<size_t>(y + 1) * w + x];
                if (b >= 0 && b < k && b != a) {
                    touch[static_cast<size_t>(a) * k + b] += 1.0;
                    touch[static_cast<size_t>(b) * k + a] += 1.0;
                }
            }
        }
    }

    std::vector<std::array<double, 3>> col(k);
    std::vector<Color3> lab(k);
    for (int i = 0; i < k; ++i) {
        const auto c = field.paints[i].RepresentativeColor();
        col[i]       = {c[0] * 255.0, c[1] * 255.0, c[2] * 255.0};
        if (use_oklab) lab[i] = SrgbToOkLab(c);
    }

    std::vector<int> into(k);
    std::iota(into.begin(), into.end(), 0);
    bool any_merged = false;

    for (;;) {
        double best_mix = -1.0;
        int best_a = -1, best_b = -1;
        for (int a = 0; a < k; ++a) {
            if (into[a] != a || count[a] <= 0.0 || field.is_rare_label[a] ||
                field.is_gradient_label[a])
                continue;
            for (int b = a + 1; b < k; ++b) {
                if (into[b] != b || count[b] <= 0.0 || field.is_rare_label[b] ||
                    field.is_gradient_label[b])
                    continue;
                const double mixed =
                    touch[static_cast<size_t>(a) * k + b] / std::min(count[a], count[b]);
                if (mixed <= 0.15) continue;
                bool merges = false;
                if (use_oklab) {
                    const double d = OkLabDist(lab[a], lab[b]);
                    merges         = (mixed > 0.5 && d < 5.0) || d < 1.5;
                } else {
                    const double d = std::sqrt((col[a][0] - col[b][0]) * (col[a][0] - col[b][0]) +
                                               (col[a][1] - col[b][1]) * (col[a][1] - col[b][1]) +
                                               (col[a][2] - col[b][2]) * (col[a][2] - col[b][2]));
                    merges         = (mixed > 0.5 && d < 30.0) || d < 12.0;
                }
                if (merges && mixed > best_mix) {
                    best_mix = mixed;
                    best_a   = a;
                    best_b   = b;
                }
            }
        }
        if (best_a < 0) break;
        any_merged         = true;
        const double total = count[best_a] + count[best_b];
        for (int c = 0; c < 3; ++c)
            col[best_a][c] =
                (col[best_a][c] * count[best_a] + col[best_b][c] * count[best_b]) / total;
        if (use_oklab) lab[best_a] = Srgb255ToOkLab(col[best_a][0], col[best_a][1], col[best_a][2]);
        count[best_a] = total;
        count[best_b] = 0.0;
        into[best_b]  = best_a;
        for (int c = 0; c < k; ++c) {
            if (c != best_a && c != best_b) {
                touch[static_cast<size_t>(best_a) * k + c] +=
                    touch[static_cast<size_t>(best_b) * k + c];
                touch[static_cast<size_t>(c) * k + best_a] =
                    touch[static_cast<size_t>(best_a) * k + c];
            }
        }
    }

    if (!any_merged) return false;
    for (int i = 0; i < k; ++i) {
        int r = into[i];
        while (into[r] != r) r = into[r];
        into[i] = r;
    }
    for (int& l : field.labels)
        if (l >= 0 && l < k) l = into[l];
    for (int i = 0; i < k; ++i) {
        if (into[i] == i && !field.is_gradient_label[i]) {
            field.paints[i] = Paint::MakeSolid({std::clamp(col[i][0] / 255.0, 0.0, 1.0),
                                                std::clamp(col[i][1] / 255.0, 0.0, 1.0),
                                                std::clamp(col[i][2] / 255.0, 0.0, 1.0)},
                                               field.paints[i].stops.front().opacity);
        }
    }
    CompactLabels(field);
    return true;
}

std::vector<double> KMeans1D(const std::array<uint64_t, 256>& hist, int k) {
    int lo = 0, hi = 255;
    while (lo < 255 && hist[lo] == 0) ++lo;
    while (hi > lo && hist[hi] == 0) --hi;
    std::vector<double> levels(k);
    for (int i = 0; i < k; ++i)
        levels[i] = k == 1 ? lo : lo + (hi - lo) * static_cast<double>(i) / (k - 1);

    for (int iter = 0; iter < 20; ++iter) {
        std::vector<double> sum(k, 0.0), cnt(k, 0.0);
        for (int v = 0; v < 256; ++v) {
            if (hist[v] == 0) continue;
            int best     = 0;
            double min_d = std::abs(levels[0] - v);
            for (int j = 1; j < k; ++j) {
                const double d = std::abs(levels[j] - v);
                if (d < min_d) {
                    min_d = d;
                    best  = j;
                }
            }
            sum[best] += v * static_cast<double>(hist[v]);
            cnt[best] += static_cast<double>(hist[v]);
        }
        bool moved = false;
        for (int j = 0; j < k; ++j) {
            if (cnt[j] > 0.0) {
                const double m = sum[j] / cnt[j];
                if (std::abs(m - levels[j]) > 0.01) moved = true;
                levels[j] = m;
            }
        }
        if (!moved) break;
    }
    return levels;
}

void AssignPerLabelOpacity(const ImageData& img, LabelField& field) {
    if (img.alpha_kind != AlphaKind::Translucent) return;
    const int k = static_cast<int>(field.paints.size());
    std::vector<double> a_sum(k, 0.0);
    std::vector<int> a_cnt(k, 0);
    const int w = img.width, h = img.height;
    for (int y = 0; y < h; ++y) {
        const auto* row = img.rgba.ptr<cv::Vec4f>(y);
        for (int x = 0; x < w; ++x) {
            const int l = field.labels[static_cast<size_t>(y) * w + x];
            if (l >= 0 && l < k) {
                a_sum[l] += row[x][3];
                ++a_cnt[l];
            }
        }
    }
    for (int i = 0; i < k; ++i) {
        if (a_cnt[i] > 0 && field.paints[i].IsSolid()) {
            field.paints[i].stops.front().opacity = std::clamp(a_sum[i] / a_cnt[i], 0.0, 1.0);
        }
    }
}

} // namespace

LabelField QuantizeImage(const ImageData& img, const VectorizerConfig& config,
                         const GradientExtraction* grads, TraceMode resolved_mode) {
    LabelField field;
    const int w = img.width, h = img.height;
    const size_t n = static_cast<size_t>(w) * h;
    field.width    = w;
    field.height   = h;
    field.labels.assign(n, kTransparentLabel);

    const bool translucent_all = img.alpha_kind == AlphaKind::Translucent;
    auto is_visible            = [&](int x, int y) -> bool {
        if (translucent_all) return img.rgba.at<cv::Vec4f>(y, x)[3] > 0.5f / 255.0f;
        return img.work_rgba8.at<cv::Vec4b>(y, x)[3] >= 128;
    };

    // ── Mode 1: Black & White / LineArt ──────────────────────────────────────
    if (resolved_mode == TraceMode::BlackAndWhite || resolved_mode == TraceMode::LineArt) {
        const int thresh = std::clamp(config.threshold, 0, 255);
        std::array<uint64_t, 256> white_hist{}, black_hist{};
        for (int y = 0; y < h; ++y) {
            const auto* row = img.work_rgba8.ptr<cv::Vec4b>(y);
            for (int x = 0; x < w; ++x) {
                if (!is_visible(x, y)) continue;
                const uint8_t l = LumaU8(row[x][0], row[x][1], row[x][2]);
                if (l < thresh) {
                    field.labels[static_cast<size_t>(y) * w + x] = 1;
                    ++black_hist[l];
                } else {
                    field.labels[static_cast<size_t>(y) * w + x] = 0;
                    ++white_hist[l];
                }
            }
        }
        auto pct = [](const std::array<uint64_t, 256>& hist, double q, double fallback) {
            uint64_t total = 0;
            for (uint64_t c : hist) total += c;
            if (total == 0) return fallback;
            uint64_t seen = 0;
            for (int v = 0; v < 256; ++v) {
                seen += hist[v];
                if (static_cast<double>(seen) >= q * static_cast<double>(total)) return v / 255.0;
            }
            return fallback;
        };
        field.bw_tones = {pct(white_hist, 0.98, 1.0), pct(black_hist, 0.02, 0.0)};
        field.paints   = {Paint::MakeSolid({1.0, 1.0, 1.0}), Paint::MakeSolid({0.0, 0.0, 0.0})};
        field.is_rare_label     = {0, 0};
        field.is_gradient_label = {0, 0};
        return field;
    }

    // Active pixels exclude pre-extracted gradient pixels
    std::vector<uint8_t> active(n, 0);
    size_t active_count = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            if (!is_visible(x, y)) continue;
            if (grads && grads->pixel_gradient[idx] >= 0) continue;
            active[idx] = 1;
            ++active_count;
        }
    }
    if (active_count == 0) return field;

    // ── Mode 2: Grayscale ────────────────────────────────────────────────────
    if (resolved_mode == TraceMode::Grayscale) {
        std::array<uint64_t, 256> every{}, calm{};
        uint64_t every_n = 0, calm_n = 0;
        for (int y = 0; y < h; ++y) {
            const auto* row = img.work_rgba8.ptr<cv::Vec4b>(y);
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                if (!active[idx]) continue;
                const uint8_t l = LumaU8(row[x][0], row[x][1], row[x][2]);
                ++every[l];
                ++every_n;
                if (img.own_mask[idx]) {
                    ++calm[l];
                    ++calm_n;
                }
            }
        }
        const auto& hist  = (calm_n >= 16 && calm_n * 20 >= every_n) ? calm : every;
        const int k       = std::clamp(config.max_colors, 2, 256);
        const auto levels = KMeans1D(hist, k);
        std::array<int, 256> lut{};
        for (int v = 0; v < 256; ++v) {
            int best     = 0;
            double min_d = std::abs(levels[0] - v);
            for (int j = 1; j < k; ++j) {
                const double d = std::abs(levels[j] - v);
                if (d < min_d) {
                    min_d = d;
                    best  = j;
                }
            }
            lut[v] = best;
        }
        for (int y = 0; y < h; ++y) {
            const auto* row = img.work_rgba8.ptr<cv::Vec4b>(y);
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                if (!active[idx]) continue;
                field.labels[idx] = lut[LumaU8(row[x][0], row[x][1], row[x][2])];
            }
        }
        field.paints.reserve(k);
        for (double lv : levels) {
            const double g = std::clamp(lv / 255.0, 0.0, 1.0);
            field.paints.push_back(Paint::MakeSolid({g, g, g}));
        }
        field.is_rare_label.assign(k, 0);
        field.is_gradient_label.assign(k, 0);
        CompactLabels(field);
        MergeMixedNoiseColors(field, false);
        AssignPerLabelOpacity(img, field);
        return field;
    }

    // ── Mode 3: Full Color (Auto / Limited / FullTone) ───────────────────────
    // Exclude semi-transparent cutout rims from palette voting
    std::vector<uint8_t> choose = active;
    if (img.alpha_kind == AlphaKind::CutoutAA) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                if (!choose[idx]) continue;
                const uint8_t a = img.rgba8.at<cv::Vec4b>(y, x)[3];
                if (a >= 128 && a < 255) choose[idx] = 0;
            }
        }
    }
    const auto own_choosing = ComputeOwnColorMask(img.work_rgba8, &choose);

    HistKey hk;
    hk.Fit(img.work_rgba8, &active, translucent_all);

    std::vector<BinAcc> all_bins(1u << 15), every_bins(1u << 15), calm_bins(1u << 15);
    double every_n = 0.0, calm_n = 0.0;
    for (int y = 0; y < h; ++y) {
        const auto* row = img.work_rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            if (!active[idx]) continue;
            const size_t b = hk.Key(row[x][0], row[x][1], row[x][2]);
            all_bins[b].Add(row[x][0], row[x][1], row[x][2]);
            if (choose[idx]) {
                every_bins[b].Add(row[x][0], row[x][1], row[x][2]);
                every_n += 1.0;
                if (own_choosing[idx]) {
                    calm_bins[b].Add(row[x][0], row[x][1], row[x][2]);
                    calm_n += 1.0;
                }
            }
        }
    }

    auto extract_used = [](const std::vector<BinAcc>& bins) {
        std::vector<UsedBin> u;
        u.reserve(2048);
        for (size_t i = 0; i < bins.size(); ++i)
            if (bins[i].n > 0) u.push_back({i, bins[i].Mean(), static_cast<double>(bins[i].n)});
        return u;
    };

    const auto all_u   = extract_used(all_bins);
    const auto every_u = extract_used(every_bins);
    const auto calm_u  = extract_used(calm_bins);
    const auto& vote_u = (calm_n >= 16.0 && calm_n >= 0.05 * every_n) ? calm_u : every_u;
    const auto& from_u = vote_u.empty() ? all_u : vote_u;

    const double detail = std::clamp(config.color_detail, 0.0, 100.0) / 100.0;
    int flat_n = 0, clean_lv = 0;
    const bool is_flat_auto = (config.palette == PaletteMode::Auto) &&
                              DetectFlatAutoCount(from_u, detail, flat_n, clean_lv);

    auto run_reduce = [&](int force_k, bool& out_merged) -> LabelField {
        std::vector<std::array<double, 3>> centers;
        if (force_k > 0) {
            const auto boxes = OtsuMedianCut(from_u, force_k, 0.0, 0.0, 0);
            for (const auto& b : boxes) centers.push_back(b.mean);
            centers = RefineOkLabLloyd(from_u, std::move(centers), centers.size());
        } else if (config.palette == PaletteMode::Limited) {
            int grad_stops_budget = 0;
            if (grads) {
                for (const auto& gp : grads->gradients)
                    grad_stops_budget += static_cast<int>(gp.stops.size());
            }
            const int k =
                std::max(2, std::clamp(config.max_colors, 2, 256) -
                                std::min(grad_stops_budget, std::max(0, config.max_colors - 2)));
            const double dark_sep = (k >= 9 && k <= 16) ? 3.0 : 0.0;
            const auto boxes      = OtsuMedianCut(from_u, k, 0.0, dark_sep, 0);
            for (const auto& b : boxes) centers.push_back(b.mean);
            centers = RefineOkLabLloyd(from_u, std::move(centers), centers.size());
        } else if (config.palette == PaletteMode::FullTone) {
            const double spread = 96.0 - 88.0 * detail;
            const int min_k     = static_cast<int>(std::lround(detail * 100.0));
            const auto boxes    = OtsuMedianCut(from_u, kFullToneMax, spread, 0.0, min_k);
            for (const auto& b : boxes) centers.push_back(b.mean);
            centers = RefineOkLabLloyd(from_u, std::move(centers), centers.size());
        } else {
            // Auto
            if (is_flat_auto) {
                const auto boxes = OtsuMedianCut(from_u, flat_n, 0.0, 0.0, 0);
                for (const auto& b : boxes) centers.push_back(b.mean);
                centers = RefineOkLabLloyd(from_u, std::move(centers), centers.size());
            } else {
                const double spread = 96.0 - 88.0 * detail;
                const auto boxes    = OtsuMedianCut(from_u, kFullToneMax, spread, 0.0, 0);
                for (const auto& b : boxes) centers.push_back(b.mean);
                centers = RefineOkLabLloyd(from_u, std::move(centers), centers.size());
            }
        }

        size_t common_count = centers.size();
        if (is_flat_auto) {
            const bool allow_1px = (config.noise_min_area == 0);
            const auto rare =
                FindRareSalientColors(img.work_rgba8, own_choosing, choose, hk, centers, allow_1px,
                                      img.is_jpeg_blocked, translucent_all);
            if (!rare.empty()) {
                centers.insert(centers.end(), rare.begin(), rare.end());
                centers = RefineOkLabLloyd(from_u, std::move(centers), common_count);
            }
        }

        std::vector<Color3> c_labs;
        c_labs.reserve(centers.size());
        for (const auto& c : centers) c_labs.push_back(Srgb255ToOkLab(c[0], c[1], c[2]));

        std::vector<int> lut(1u << 15, 0);
        for (const auto& u : all_u)
            lut[u.bin_id] =
                NearestOkLab(c_labs, Srgb255ToOkLab(u.color[0], u.color[1], u.color[2]), 1.4);
        for (const auto& u : every_u)
            lut[u.bin_id] =
                NearestOkLab(c_labs, Srgb255ToOkLab(u.color[0], u.color[1], u.color[2]), 1.4);

        LabelField lf;
        lf.width  = w;
        lf.height = h;
        lf.labels.assign(n, kTransparentLabel);
        for (int y = 0; y < h; ++y) {
            const auto* row = img.work_rgba8.ptr<cv::Vec4b>(y);
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                if (!active[idx]) continue;
                lf.labels[idx] = lut[hk.Key(row[x][0], row[x][1], row[x][2])];
            }
        }
        lf.paints.reserve(centers.size());
        lf.is_rare_label.resize(centers.size(), 0);
        lf.is_gradient_label.assign(centers.size(), 0);
        for (size_t i = 0; i < centers.size(); ++i) {
            lf.paints.push_back(Paint::MakeSolid({std::clamp(centers[i][0] / 255.0, 0.0, 1.0),
                                                  std::clamp(centers[i][1] / 255.0, 0.0, 1.0),
                                                  std::clamp(centers[i][2] / 255.0, 0.0, 1.0)}));
            if (i >= common_count) lf.is_rare_label[i] = 1;
        }
        CompactLabels(lf);
        const bool use_oklab = (config.palette == PaletteMode::FullTone);
        out_merged           = MergeMixedNoiseColors(lf, use_oklab);
        return lf;
    };

    bool merged = false;
    if (is_flat_auto && clean_lv >= 2) {
        auto clean_res = run_reduce(clean_lv, merged);
        field          = merged ? run_reduce(0, merged) : std::move(clean_res);
    } else {
        field = run_reduce(0, merged);
    }

    AssignPerLabelOpacity(img, field);
    return field;
}

} // namespace neroued::vectorizer::detail
