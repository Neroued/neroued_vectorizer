#include "detail/thread_pool.h"
#include "detail/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

constexpr double kLambda     = 30.0;
constexpr double kPure       = 4.0 / 255.0;
constexpr double kReproduces = kPure * kPure;
constexpr double kFlatTol    = 2.0 / 255.0;
constexpr int kNearby        = 6;
constexpr int kWalkSteps     = 5;
constexpr int kMinLineRun    = 2 * kNearby + 1;
constexpr int kMaxFlatColors = 14;

struct Subset {
    std::array<int, 3> idx{};
    int n = 0;
    std::array<double, 9> ninv{};
    std::array<std::array<double, 4>, 3> cols{};
    double penalty = 0.0;
};

bool Inv2(const std::array<double, 4>& m, std::array<double, 4>& out) {
    const double det = m[0] * m[3] - m[1] * m[2];
    if (std::abs(det) <= 1e-9) return false;
    out = {m[3] / det, -m[1] / det, -m[2] / det, m[0] / det};
    return true;
}

bool Inv3(const std::array<double, 9>& m, std::array<double, 9>& out) {
    std::array<double, 9> c{
        m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
        m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
        m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3]};
    const double det = m[0] * c[0] + m[1] * c[3] + m[2] * c[6];
    if (std::abs(det) <= 1e-9) return false;
    const double inv = 1.0 / det;
    for (int i = 0; i < 9; ++i) out[i] = c[i] * inv;
    return true;
}

std::vector<Subset> BuildSubsets(const std::vector<std::array<double, 4>>& classes) {
    const int k = static_cast<int>(classes.size());
    std::vector<Subset> subs;
    auto push = [&](std::array<int, 3> idx, int n, double penalty) {
        Subset s;
        s.idx     = idx;
        s.n       = n;
        s.penalty = penalty;
        for (int a = 0; a < n; ++a) s.cols[a] = classes[idx[a]];
        std::array<double, 9> nm{};
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
                double dot = 0.0;
                for (int c = 0; c < 4; ++c) dot += s.cols[a][c] * s.cols[b][c];
                nm[a * n + b] = dot + kLambda * kLambda;
            }
        }
        if (n == 2) {
            std::array<double, 4> inv{};
            if (!Inv2({nm[0], nm[1], nm[2], nm[3]}, inv)) return;
            for (int i = 0; i < 4; ++i) s.ninv[i] = inv[i];
            subs.push_back(s);
        } else if (n == 3) {
            if (!Inv3(nm, s.ninv)) return;
            subs.push_back(s);
        }
    };
    for (int a = 0; a < k; ++a)
        for (int b = a + 1; b < k; ++b) push({a, b, 0}, 2, 4e-4);
    if (k <= 12) {
        for (int a = 0; a < k; ++a)
            for (int b = a + 1; b < k; ++b)
                for (int c = b + 1; c < k; ++c) push({a, b, c}, 3, 1.2e-3);
    }
    return subs;
}

struct MixWeights {
    int n = 0;
    std::array<int, 3> cls{};
    std::array<double, 3> w{};
    double err2 = 1e18;
};

struct MixResult {
    MixWeights best;
    std::vector<MixWeights> tied2; // alternative 2-class mixes that also reproduce pixel
};

MixResult SolveBestMixes(const std::array<double, 4>& p, int near_c, double near_d2,
                         const std::vector<Subset>& subs) {
    MixResult res;
    res.best.n      = 1;
    res.best.cls[0] = near_c;
    res.best.w[0]   = 1.0;
    res.best.err2   = near_d2;
    double best_obj = near_d2;

    for (const auto& s : subs) {
        std::array<double, 3> rhs{};
        for (int a = 0; a < s.n; ++a) {
            double dot = 0.0;
            for (int c = 0; c < 4; ++c) dot += s.cols[a][c] * p[c];
            rhs[a] = dot + kLambda * kLambda;
        }
        std::array<double, 3> w{};
        double wsum = 0.0;
        bool valid  = true;
        for (int a = 0; a < s.n; ++a) {
            double v = 0.0;
            for (int b = 0; b < s.n; ++b) v += s.ninv[a * s.n + b] * rhs[b];
            if (v < -0.02 || v > 1.02) {
                valid = false;
                break;
            }
            w[a] = std::clamp(v, 0.0, 1.0);
            wsum += w[a];
        }
        if (!valid || wsum <= 1e-6) continue;
        for (int a = 0; a < s.n; ++a) w[a] /= wsum;

        double err2 = 0.0;
        for (int c = 0; c < 4; ++c) {
            double pred = 0.0;
            for (int a = 0; a < s.n; ++a) pred += w[a] * s.cols[a][c];
            const double d = pred - p[c];
            err2 += d * d;
        }
        const double obj = err2 + s.penalty;
        if (obj < best_obj) {
            best_obj = obj;
            res.best = {s.n, s.idx, w, err2};
        }
        if (s.n == 2 && err2 <= kReproduces && w[0] > 0.02 && w[1] > 0.02) {
            res.tied2.push_back({2, s.idx, w, err2});
        }
    }
    return res;
}

struct PxKey {
    std::array<uint16_t, 4> q{};

    bool operator==(const PxKey& o) const { return q == o.q; }
};

struct PxKeyHash {
    size_t operator()(const PxKey& k) const {
        uint64_t v = (static_cast<uint64_t>(k.q[0]) << 48) ^ (static_cast<uint64_t>(k.q[1]) << 32) ^
                     (static_cast<uint64_t>(k.q[2]) << 16) ^ k.q[3];
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return static_cast<size_t>(v);
    }
};

std::array<double, 4> EncodePremul(const Color4& rgba, bool linear_blend) {
    const double a = rgba[3];
    if (a <= 0.0) return {0.0, 0.0, 0.0, 0.0};
    if (linear_blend) {
        return {SrgbToLinearD(rgba[0]) * a, SrgbToLinearD(rgba[1]) * a, SrgbToLinearD(rgba[2]) * a,
                a};
    }
    return {rgba[0] * a, rgba[1] * a, rgba[2] * a, a};
}

bool InFlatArea(const std::vector<std::array<double, 4>>& pix, int w, int h, int x, int y) {
    const auto& p = pix[static_cast<size_t>(y) * w + x];
    for (const auto& [dx, dy] : {std::pair{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
        const int xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        const auto& q = pix[static_cast<size_t>(yy) * w + xx];
        double d2     = 0.0;
        for (int c = 0; c < 4; ++c) d2 += (p[c] - q[c]) * (p[c] - q[c]);
        if (d2 > kFlatTol * kFlatTol) return false;
    }
    return true;
}

/// Checks if pixel i lies on a monotonic edge transition between classes (a, b) across
/// any intermediate class present in `best`. Returns max step count if confirmed, else -1.
int AcrossEdgeWalk(const std::vector<std::array<double, 4>>& pix, const std::vector<int>& flat_cls,
                   const std::vector<int>& stands_for, int w, int h, int i,
                   const std::vector<std::array<double, 4>>& classes, const MixWeights& best,
                   const MixWeights& other) {
    if (other.n != 2) return -1;
    const int a = other.cls[0], b = other.cls[1];
    const auto& ca = classes[a];
    const auto& cb = classes[b];
    std::array<double, 4> ab{};
    double len2 = 0.0;
    for (int c = 0; c < 4; ++c) {
        ab[c] = cb[c] - ca[c];
        len2 += ab[c] * ab[c];
    }
    if (len2 <= 1e-12) return -1;
    const double len = std::sqrt(len2);

    auto place_t = [&](const std::array<double, 4>& v, double& out_off) {
        double t = 0.0;
        for (int c = 0; c < 4; ++c) t += (v[c] - ca[c]) * ab[c];
        t /= len2;
        double off2 = 0.0;
        for (int c = 0; c < 4; ++c) {
            const double e = v[c] - ca[c] - t * ab[c];
            off2 += e * e;
        }
        out_off = std::sqrt(off2);
        return t;
    };

    auto walk_dir = [&](int target_cls, double target_t, double mid_t, bool toward_high) -> int {
        int cur        = i;
        double cur_off = 0.0;
        double cur_t   = place_t(pix[i], cur_off);
        for (int step = 1; step <= kWalkSteps; ++step) {
            const int x = cur % w, y = cur / w;
            int best_nb   = -1;
            double best_t = cur_t;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int xx = x + dx, yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                    const int j     = yy * w + xx;
                    double off      = 0.0;
                    const double tj = place_t(pix[j], off);
                    if (off > 2.5 * kPure) continue;
                    if (toward_high ? (tj > best_t + 1e-4) : (tj < best_t - 1e-4)) {
                        best_t  = tj;
                        best_nb = j;
                    }
                }
            }
            if (best_nb < 0) return -1;
            cur   = best_nb;
            cur_t = best_t;
            if (stands_for[cur] == target_cls || flat_cls[cur] == target_cls ||
                (toward_high
                     ? (cur_t > mid_t + 0.05 && std::abs(cur_t - target_t) * len <= 2.0 * kPure)
                     : (cur_t < mid_t - 0.05 && std::abs(cur_t - target_t) * len <= 2.0 * kPure))) {
                return step;
            }
        }
        return (toward_high ? (cur_t > mid_t + 0.08) : (cur_t < mid_t - 0.08)) ? kWalkSteps : -1;
    };

    int worst_steps = 0;
    bool checked    = false;
    for (int m = 0; m < best.n; ++m) {
        const int mc = best.cls[m];
        if (mc == a || mc == b || best.w[m] <= 0.01) continue;
        double m_off    = 0.0;
        const double mt = place_t(classes[mc], m_off);
        if (mt > 0.02 && mt < 0.98) {
            // Intermediate class lies strictly between a and b: both sides must reach past mt
            const int sa = walk_dir(a, 0.0, mt, false);
            const int sb = walk_dir(b, 1.0, mt, true);
            if (sa < 0 || sb < 0) return -1;
            worst_steps = std::max(worst_steps, std::max(sa, sb));
            checked     = true;
        }
    }
    return checked ? worst_steps : -1;
}

} // namespace

bool TrySoftUnmix(const ImageData& img, const VectorizerConfig& config, SoftField& out) {
    const int w = img.width, h = img.height;
    const size_t n = static_cast<size_t>(w) * h;
    if (w < 2 || h < 2 || img.empty) return false;
    if (img.alpha_kind == AlphaKind::Translucent) return false;

    // Require flat graphic unless explicitly requested via FlatGraphic mode
    if (config.mode != TraceMode::FlatGraphic &&
        (img.is_continuous_tone || img.flat_fraction < 0.55))
        return false;

    // Extract clean flat palette using our perceptual quantizer (with rare colors preserved!)
    VectorizerConfig flat_cfg = config;
    flat_cfg.mode             = TraceMode::Illustration;
    flat_cfg.palette          = PaletteMode::Auto;
    flat_cfg.max_colors       = std::clamp(config.max_colors, 2, kMaxFlatColors);
    flat_cfg.detect_gradients = false;
    auto q                    = QuantizeImage(img, flat_cfg, nullptr, TraceMode::Illustration);
    if (q.paints.empty() || static_cast<int>(q.paints.size()) > kMaxFlatColors) return false;

    // Build class list (+ transparent class if CutoutAA)
    std::vector<Paint> paints = q.paints;
    int trans_cls             = -1;
    if (img.alpha_kind == AlphaKind::CutoutAA) {
        trans_cls = static_cast<int>(paints.size());
        paints.push_back(Paint::MakeSolid({0.0, 0.0, 0.0}, 0.0));
    }
    const int k = static_cast<int>(paints.size());
    if (k < 2) return false;

    // Auto-select linear-light vs sRGB blend space by checking boundary pixel unmix residual
    auto eval_blend_space = [&](bool linear_blend) -> double {
        std::vector<std::array<double, 4>> cls(k);
        for (int c = 0; c < k; ++c) {
            const auto& s = paints[c].stops.front();
            cls[c] = EncodePremul({s.color[0], s.color[1], s.color[2], s.opacity}, linear_blend);
        }
        const auto subs     = BuildSubsets(cls);
        double err_sum      = 0.0;
        int sampled         = 0;
        const size_t stride = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += stride) {
            if (img.own_mask[i]) continue;
            const auto p = EncodePremul(img.Pixel(static_cast<int>(i)), linear_blend);
            int near_c   = 0;
            double near2 = 1e18;
            for (int c = 0; c < k; ++c) {
                double d2 = 0.0;
                for (int qch = 0; qch < 4; ++qch)
                    d2 += (p[qch] - cls[c][qch]) * (p[qch] - cls[c][qch]);
                if (d2 < near2) {
                    near2  = d2;
                    near_c = c;
                }
            }
            if (std::sqrt(near2) < kPure) continue;
            const auto m = SolveBestMixes(p, near_c, near2, subs);
            err_sum += m.best.err2;
            ++sampled;
        }
        return sampled > 0 ? err_sum / sampled : 0.0;
    };

    const double err_srgb = eval_blend_space(false);
    const double err_lin  = eval_blend_space(true);
    const bool use_linear = (err_lin < err_srgb * 0.85);

    std::vector<std::array<double, 4>> classes(k);
    for (int c = 0; c < k; ++c) {
        const auto& s = paints[c].stops.front();
        classes[c]    = EncodePremul({s.color[0], s.color[1], s.color[2], s.opacity}, use_linear);
    }
    const auto subs = BuildSubsets(classes);

    std::vector<std::array<double, 4>> pix(n);
    ParallelChunks(static_cast<size_t>(h), std::max<size_t>(1, 32768 / std::max(w, 1)),
                   [&](size_t y0, size_t y1) {
                       for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
                           const size_t ro = static_cast<size_t>(y) * w;
                           for (int x = 0; x < w; ++x) {
                               pix[ro + x] = EncodePremul(img.PixelAt(x, y), use_linear);
                           }
                       }
                   });

    out.width             = w;
    out.height            = h;
    out.num_classes       = k;
    out.transparent_class = trans_cls;
    out.linear_blend      = use_linear;
    out.class_paints      = std::move(paints);
    out.mix.assign(n, SoftMix{});
    out.dominant.assign(n, kTransparentLabel);

    std::vector<int> stands_for(n, -1);
    std::vector<int> pure_cls(n, -1);

    // Parallelize per-pixel unmixing across row stripes with thread-local pixel caches.
    const size_t stripe_rows = std::max<size_t>(1, 16384 / std::max(w, 1));
    const size_t n_stripes   = (static_cast<size_t>(h) + stripe_rows - 1) / stripe_rows;
    std::vector<std::vector<std::pair<int, MixResult>>> stripe_tied(n_stripes);
    std::vector<size_t> stripe_unexplained(n_stripes, 0);

    ParallelFor(n_stripes, [&](size_t si) {
        const int y0 = static_cast<int>(si * stripe_rows);
        const int y1 = std::min(h, static_cast<int>((si + 1) * stripe_rows));
        std::unordered_map<PxKey, MixResult, PxKeyHash> local_cache;
        local_cache.reserve(512);
        auto& local_tied    = stripe_tied[si];
        size_t local_unexpl = 0;

        for (int y = y0; y < y1; ++y) {
            const size_t ro = static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                const size_t i = ro + x;
                const auto& p  = pix[i];
                int near_c     = 0;
                double near2 = 1e18, second2 = 1e18;
                for (int c = 0; c < k; ++c) {
                    double d2 = 0.0;
                    for (int qch = 0; qch < 4; ++qch)
                        d2 += (p[qch] - classes[c][qch]) * (p[qch] - classes[c][qch]);
                    if (d2 < near2) {
                        second2 = near2;
                        near2   = d2;
                        near_c  = c;
                    } else if (d2 < second2) {
                        second2 = d2;
                    }
                }
                if (4.0 * near2 <= second2) stands_for[i] = near_c;

                PxKey key;
                for (int c = 0; c < 4; ++c)
                    key.q[c] =
                        static_cast<uint16_t>(std::lround(std::clamp(p[c], 0.0, 1.0) * 1024.0));

                if (std::sqrt(near2) < kPure) {
                    out.mix[i].SetSingle(near_c);
                    pure_cls[i] = near_c;
                    if (!InFlatArea(pix, w, h, x, y)) {
                        auto [it, ins] = local_cache.try_emplace(key);
                        if (ins) it->second = SolveBestMixes(p, near_c, near2, subs);
                        if (!it->second.tied2.empty())
                            local_tied.emplace_back(static_cast<int>(i), it->second);
                    }
                    continue;
                }

                auto [it, ins] = local_cache.try_emplace(key);
                if (ins) it->second = SolveBestMixes(p, near_c, near2, subs);
                const auto& mr = it->second;
                if (mr.best.err2 > 0.015) ++local_unexpl;
                SoftMix sm;
                sm.n = static_cast<uint8_t>(mr.best.n);
                for (int a = 0; a < mr.best.n; ++a) {
                    sm.cls[a] = static_cast<int8_t>(mr.best.cls[a]);
                    sm.w[a]   = static_cast<float>(mr.best.w[a]);
                }
                out.mix[i] = sm;
                if (!mr.tied2.empty() && !InFlatArea(pix, w, h, x, y)) {
                    local_tied.emplace_back(static_cast<int>(i), mr);
                }
            }
        }
        stripe_unexplained[si] = local_unexpl;
    });

    size_t unexplained_total = 0;
    size_t total_tied        = 0;
    for (size_t si = 0; si < n_stripes; ++si) {
        unexplained_total += stripe_unexplained[si];
        total_tied += stripe_tied[si].size();
    }

    // If auto-routed and too many pixels aren't explained by flat mixes, fall back to Illustration
    if (config.mode == TraceMode::Auto &&
        static_cast<double>(unexplained_total) > 0.05 * static_cast<double>(n))
        return false;

    // Spatial cross-edge ambiguity resolution (eliminates false intermediate-color fringes)
    if (total_tied > 0) {
        std::vector<int> flat_cls(n, -1);
        ParallelChunks(static_cast<size_t>(h), std::max<size_t>(1, 32768 / std::max(w, 1)),
                       [&](size_t y0, size_t y1) {
                           for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
                               const size_t ro = static_cast<size_t>(y) * w;
                               for (int x = 0; x < w; ++x) {
                                   const size_t i = ro + x;
                                   if (stands_for[i] >= 0 && InFlatArea(pix, w, h, x, y)) {
                                       flat_cls[i] = stands_for[i];
                                   }
                               }
                           }
                       });
        // Protect connected pure thin lines (>= kMinLineRun pixels)
        std::vector<int> pure_run_sz(n, 0);
        std::vector<uint8_t> seen(n, 0);
        std::vector<size_t> comp, stk;
        for (size_t start = 0; start < n; ++start) {
            if (seen[start] || pure_cls[start] < 0) continue;
            const int c = pure_cls[start];
            comp.clear();
            stk.clear();
            seen[start] = 1;
            stk.push_back(start);
            while (!stk.empty()) {
                const size_t idx = stk.back();
                stk.pop_back();
                comp.push_back(idx);
                const int x = static_cast<int>(idx % w), y = static_cast<int>(idx / w);
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int xx = x + dx, yy = y + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        const size_t j = static_cast<size_t>(yy) * w + xx;
                        if (!seen[j] && pure_cls[j] == c) {
                            seen[j] = 1;
                            stk.push_back(j);
                        }
                    }
            }
            for (size_t idx : comp) pure_run_sz[idx] = static_cast<int>(comp.size());
        }

        // Compute nearest flat-class distance for each tied pixel within kNearby
        auto flat_dist = [&](int idx, int cls) -> int {
            const int cx = idx % w, cy = idx / w;
            int best = kNearby + 1;
            for (int dy = -kNearby; dy <= kNearby; ++dy) {
                const int yy = cy + dy;
                if (yy < 0 || yy >= h) continue;
                for (int dx = -kNearby; dx <= kNearby; ++dx) {
                    const int xx = cx + dx;
                    if (xx < 0 || xx >= w) continue;
                    if (flat_cls[static_cast<size_t>(yy) * w + xx] == cls)
                        best = std::min(best, std::max(std::abs(dx), std::abs(dy)));
                }
            }
            return best;
        };

        ParallelFor(n_stripes, [&](size_t si) {
            for (const auto& [idx, mr] : stripe_tied[si]) {
                if (pure_cls[idx] >= 0 && pure_run_sz[idx] >= kMinLineRun) continue;

                int best_now_d = 0;
                for (int a = 0; a < mr.best.n; ++a)
                    best_now_d = std::max(best_now_d, flat_dist(idx, mr.best.cls[a]));

                const MixWeights* replacement = nullptr;
                int replacement_d             = best_now_d;
                for (const auto& cand : mr.tied2) {
                    const int walk_d = AcrossEdgeWalk(pix, flat_cls, stands_for, w, h, idx, classes,
                                                      mr.best, cand);
                    if (walk_d < 0) continue;
                    const int fd =
                        std::max(flat_dist(idx, cand.cls[0]), flat_dist(idx, cand.cls[1]));
                    const int d = std::min(fd, walk_d);
                    if (d < replacement_d) {
                        replacement_d = d;
                        replacement   = &cand;
                    }
                }
                if (replacement) {
                    SoftMix sm;
                    sm.n         = 2;
                    sm.cls[0]    = static_cast<int8_t>(replacement->cls[0]);
                    sm.cls[1]    = static_cast<int8_t>(replacement->cls[1]);
                    sm.w[0]      = static_cast<float>(replacement->w[0]);
                    sm.w[1]      = static_cast<float>(replacement->w[1]);
                    out.mix[idx] = sm;
                }
            }
        });
    }

    // Dominant class map & hard-edge (aliased) detection
    size_t boundary_px = 0, blended_px = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& sm = out.mix[i];
        int best_c     = 0;
        float best_w   = -1.0f;
        for (uint8_t a = 0; a < sm.n; ++a) {
            if (sm.w[a] > best_w) {
                best_w = sm.w[a];
                best_c = sm.cls[a];
            }
        }
        out.dominant[i] = (best_c == trans_cls) ? kTransparentLabel : best_c;
        if (best_w < 0.9f) ++blended_px;
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            if ((x + 1 < w && out.dominant[i] != out.dominant[i + 1]) ||
                (y + 1 < h && out.dominant[i] != out.dominant[i + w]))
                ++boundary_px;
        }
    }
    out.is_aliased = (boundary_px > 0 && blended_px * 4 < boundary_px);

    // Optional light noise cleanup on dominant map (merging tiny specks < noise_min_area)
    if (config.noise_min_area > 1) {
        LabelField tmp;
        tmp.width  = w;
        tmp.height = h;
        tmp.labels = out.dominant;
        tmp.paints = out.class_paints;
        tmp.is_rare_label.assign(k, 0);
        tmp.is_gradient_label.assign(k, 0);
        DenoiseRegions(img, tmp, config.noise_min_area, false, false);
        for (size_t i = 0; i < n; ++i) {
            if (tmp.labels[i] != out.dominant[i]) {
                out.dominant[i] = tmp.labels[i];
                const int cls   = (tmp.labels[i] == kTransparentLabel) ? trans_cls : tmp.labels[i];
                if (cls >= 0 && cls < k) out.mix[i].SetSingle(cls);
            }
        }
    }

    return true;
}

} // namespace neroued::vectorizer::detail
