#include "detail/types.h"

#include <neroued/vectorizer/error.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

struct HistBin {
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
    std::array<double, 3> color;
    double weight;
};

std::array<double, 3> MainEigenvector(const std::array<std::array<double, 3>, 3>& cov, bool& ok) {
    auto norm = [](const std::array<double, 3>& v) {
        return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    };
    std::array<double, 3> v = cov[0];
    double best_n           = norm(v);
    for (int i = 1; i < 3; ++i) {
        const double ni = norm(cov[i]);
        if (ni > best_n) {
            best_n = ni;
            v      = cov[i];
        }
    }
    for (int iter = 0; iter < 64; ++iter) {
        const double len = norm(v);
        if (len <= 1e-9) {
            ok = false;
            return {1.0, 0.0, 0.0};
        }
        const std::array<double, 3> u{v[0] / len, v[1] / len, v[2] / len};
        for (int i = 0; i < 3; ++i) v[i] = cov[i][0] * u[0] + cov[i][1] * u[1] + cov[i][2] * u[2];
    }
    const double len = norm(v);
    if (len <= 1e-9) {
        ok = false;
        return {1.0, 0.0, 0.0};
    }
    ok = true;
    return {v[0] / len, v[1] / len, v[2] / len};
}

uint64_t CountOnOneToneCurve(const cv::Mat& rgba8) {
    const int w = rgba8.cols, h = rgba8.rows;
    double n = 0.0;
    std::array<double, 3> sum{};
    std::array<std::array<double, 3>, 3> prod{};
    for (int y = 0; y < h; ++y) {
        const auto* row = rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            if (row[x][3] < 128) continue;
            n += 1.0;
            for (int i = 0; i < 3; ++i) {
                sum[i] += row[x][i];
                for (int j = 0; j < 3; ++j)
                    prod[i][j] += static_cast<double>(row[x][i]) * row[x][j];
            }
        }
    }
    if (n <= 0.0) return 0;
    const std::array<double, 3> mean{sum[0] / n, sum[1] / n, sum[2] / n};
    std::array<std::array<double, 3>, 3> cov{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) cov[i][j] = prod[i][j] / n - mean[i] * mean[j];

    bool ok_axis    = false;
    const auto axis = MainEigenvector(cov, ok_axis);
    if (!ok_axis) return 0;

    auto dot = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    std::array<double, 3> cov_axis{};
    for (int i = 0; i < 3; ++i) cov_axis[i] = dot(cov[i], axis);
    const double eig1 = dot(cov_axis, axis);

    std::array<std::array<double, 3>, 3> rest{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) rest[i][j] = cov[i][j] - eig1 * axis[i] * axis[j];

    bool ok_b          = false;
    const auto b_vec   = MainEigenvector(rest, ok_b);
    bool has_off_plane = false;
    std::array<double, 3> off_plane{};
    if (ok_b) {
        off_plane      = {axis[1] * b_vec[2] - axis[2] * b_vec[1],
                          axis[2] * b_vec[0] - axis[0] * b_vec[2],
                          axis[0] * b_vec[1] - axis[1] * b_vec[0]};
        const double l = std::sqrt(dot(off_plane, off_plane));
        if (l > 1e-9) {
            for (double& v : off_plane) v /= l;
            has_off_plane = true;
        }
    }

    constexpr double kReach  = 448.0;
    constexpr double kStep   = 8.0;
    constexpr double kOff    = 6.0;
    constexpr int kStretches = static_cast<int>(2.0 * kReach / kStep);

    auto stretch_of = [&](const std::array<double, 3>& c) -> int {
        const double along =
            (c[0] - mean[0]) * axis[0] + (c[1] - mean[1]) * axis[1] + (c[2] - mean[2]) * axis[2];
        const int idx = static_cast<int>(std::floor((along + kReach) / kStep));
        return std::clamp(idx, 0, kStretches - 1);
    };

    std::vector<std::array<std::array<uint32_t, 256>, 3>> hist(kStretches);
    for (int y = 0; y < h; ++y) {
        const auto* row = rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            if (row[x][3] < 128) continue;
            const std::array<double, 3> c{static_cast<double>(row[x][0]),
                                          static_cast<double>(row[x][1]),
                                          static_cast<double>(row[x][2])};
            const int s = stretch_of(c);
            for (int ch = 0; ch < 3; ++ch) hist[s][ch][row[x][ch]] += 1;
        }
    }

    std::vector<std::array<double, 3>> middles(kStretches);
    for (int s = 0; s < kStretches; ++s) {
        for (int ch = 0; ch < 3; ++ch) {
            uint64_t total = 0;
            for (uint32_t v : hist[s][ch]) total += v;
            const uint64_t half = (total + 1) / 2;
            uint64_t seen       = 0;
            double med          = 0.0;
            for (int v = 0; v < 256; ++v) {
                seen += hist[s][ch][v];
                if (seen >= half && seen > 0) {
                    med = static_cast<double>(v);
                    break;
                }
            }
            middles[s][ch] = med;
        }
    }

    uint64_t on_curve = 0;
    for (int y = 0; y < h; ++y) {
        const auto* row = rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            if (row[x][3] < 128) continue;
            const std::array<double, 3> c{static_cast<double>(row[x][0]),
                                          static_cast<double>(row[x][1]),
                                          static_cast<double>(row[x][2])};
            const auto& mid = middles[stretch_of(c)];
            const std::array<double, 3> d{c[0] - mid[0], c[1] - mid[1], c[2] - mid[2]};
            const double along = dot(d, axis);
            const double perp2 = dot(d, d) - along * along;
            double plane_off   = 0.0;
            if (has_off_plane) {
                const std::array<double, 3> cm{c[0] - mean[0], c[1] - mean[1], c[2] - mean[2]};
                plane_off = std::abs(dot(cm, off_plane));
            }
            if (perp2 <= kOff * kOff && plane_off <= kOff) ++on_curve;
        }
    }
    return on_curve;
}

double QuickOtsuUnsaidRms(const std::vector<UsedBin>& used, int k) {
    if (used.empty()) return 0.0;

    struct Box {
        std::vector<int> idx;
        double gain = -1.0;
        int cut_ch  = 0;
        int cut_at  = 0;
        std::vector<int> sorted_idx;
    };

    auto plan_box = [&](std::vector<int> idx) -> Box {
        Box box;
        box.idx = std::move(idx);
        if (box.idx.size() < 2) return box;
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<int> s = box.idx;
            std::sort(s.begin(), s.end(),
                      [&](int a, int b) { return used[a].color[ch] < used[b].color[ch]; });
            double total_w = 0.0, total_s = 0.0;
            for (int id : s) {
                total_w += used[id].weight;
                total_s += used[id].color[ch] * used[id].weight;
            }
            double w = 0.0, sum = 0.0;
            for (size_t j = 0; j + 1 < s.size(); ++j) {
                const int id = s[j];
                w += used[id].weight;
                sum += used[id].color[ch] * used[id].weight;
                const double rest = total_w - w;
                if (w > 0.0 && rest > 0.0) {
                    const double diff = sum / w - (total_s - sum) / rest;
                    const double g    = (w * rest / total_w) * diff * diff;
                    if (g > box.gain) {
                        box.gain       = g;
                        box.cut_ch     = ch;
                        box.cut_at     = static_cast<int>(j + 1);
                        box.sorted_idx = s;
                    }
                }
            }
        }
        return box;
    };

    std::vector<int> all(used.size());
    std::iota(all.begin(), all.end(), 0);
    std::vector<Box> boxes;
    boxes.push_back(plan_box(std::move(all)));

    while (static_cast<int>(boxes.size()) < k) {
        int best_b    = -1;
        double best_g = 0.0;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].gain > best_g) {
                best_g = boxes[i].gain;
                best_b = static_cast<int>(i);
            }
        }
        if (best_b < 0) break;
        auto chosen = std::move(boxes[best_b]);
        boxes.erase(boxes.begin() + best_b);
        std::vector<int> left(chosen.sorted_idx.begin(), chosen.sorted_idx.begin() + chosen.cut_at);
        std::vector<int> right(chosen.sorted_idx.begin() + chosen.cut_at, chosen.sorted_idx.end());
        boxes.push_back(plan_box(std::move(left)));
        boxes.push_back(plan_box(std::move(right)));
    }

    std::vector<std::array<double, 3>> centers;
    centers.reserve(boxes.size());
    for (const auto& b : boxes) {
        std::array<double, 3> s{};
        double w = 0.0;
        for (int id : b.idx) {
            for (int c = 0; c < 3; ++c) s[c] += used[id].color[c] * used[id].weight;
            w += used[id].weight;
        }
        if (w > 0.0) centers.push_back({s[0] / w, s[1] / w, s[2] / w});
    }

    double err_sum = 0.0, weight_sum = 0.0;
    for (const auto& u : used) {
        double best_d2 = std::numeric_limits<double>::infinity();
        for (const auto& m : centers) {
            const double d0 = m[0] - u.color[0];
            const double d1 = m[1] - u.color[1];
            const double d2 = m[2] - u.color[2];
            best_d2         = std::min(best_d2, d0 * d0 + d1 * d1 + d2 * d2);
        }
        err_sum += best_d2 * u.weight;
        weight_sum += u.weight;
    }
    return weight_sum > 0.0 ? std::sqrt(err_sum / weight_sum) : 0.0;
}

bool DetectContinuousTone(const cv::Mat& rgba8) {
    const int w = rgba8.cols, h = rgba8.rows;
    std::array<uint8_t, 3> lo{255, 255, 255}, hi{0, 0, 0};
    uint64_t opaque = 0, neutral = 0;
    for (int y = 0; y < h; ++y) {
        const auto* row = rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            if (row[x][3] < 128) continue;
            ++opaque;
            const uint8_t mn = std::min({row[x][0], row[x][1], row[x][2]});
            const uint8_t mx = std::max({row[x][0], row[x][1], row[x][2]});
            if (mx - mn <= 8) ++neutral;
            for (int c = 0; c < 3; ++c) {
                lo[c] = std::min(lo[c], row[x][c]);
                hi[c] = std::max(hi[c], row[x][c]);
            }
        }
    }
    if (opaque < 32) return false;

    std::array<uint8_t, 3> shift{};
    for (int c = 0; c < 3; ++c) {
        const uint8_t range = hi[c] - lo[c];
        while (shift[c] < 3 && (range >> shift[c]) > 31) ++shift[c];
    }

    std::vector<HistBin> bins(1u << 15);
    for (int y = 0; y < h; ++y) {
        const auto* row = rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            if (row[x][3] < 128) continue;
            const size_t r = std::min<size_t>(31, (row[x][0] - lo[0]) >> shift[0]);
            const size_t g = std::min<size_t>(31, (row[x][1] - lo[1]) >> shift[1]);
            const size_t b = std::min<size_t>(31, (row[x][2] - lo[2]) >> shift[2]);
            bins[(r << 10) | (g << 5) | b].Add(row[x][0], row[x][1], row[x][2]);
        }
    }

    std::vector<UsedBin> used;
    used.reserve(2048);
    for (const auto& bin : bins)
        if (bin.n > 0) used.push_back({bin.Mean(), static_cast<double>(bin.n)});

    const double eight = QuickOtsuUnsaidRms(used, 8);
    if (eight <= 6.0) return false;
    const double one = QuickOtsuUnsaidRms(used, 1);
    if (eight <= 0.065 * one) return false;

    auto is_one_line = [&]() -> bool {
        return 20 * neutral >= 19 * opaque || 20 * CountOnOneToneCurve(rgba8) >= 19 * opaque;
    };
    if (eight > 0.1 * one) {
        return !(QuickOtsuUnsaidRms(used, 16) <= 0.1 * eight && is_one_line());
    }
    return QuickOtsuUnsaidRms(used, 16) > 0.1 * eight && is_one_line();
}

AlphaKind ClassifyAlpha(const cv::Mat& rgba) {
    const int w = rgba.cols, h = rgba.rows;
    int partial_count    = 0;
    int interior_partial = 0;
    int zero_count       = 0;
    int full_count       = 0;

    for (int y = 0; y < h; ++y) {
        const auto* row = rgba.ptr<cv::Vec4f>(y);
        for (int x = 0; x < w; ++x) {
            const float a = row[x][3];
            if (a <= 1e-4f) {
                ++zero_count;
            } else if (a >= 1.0f - 1.5f / 255.0f) {
                ++full_count;
            } else {
                ++partial_count;
                // Check if within 2px of a near-transparent pixel (cutout AA rim)
                bool near_zero = false;
                for (int dy = -2; dy <= 2 && !near_zero; ++dy) {
                    const int yy = y + dy;
                    if (yy < 0 || yy >= h) continue;
                    const auto* nrow = rgba.ptr<cv::Vec4f>(yy);
                    for (int dx = -2; dx <= 2; ++dx) {
                        const int xx = x + dx;
                        if (xx < 0 || xx >= w) continue;
                        if (nrow[xx][3] <= 0.02f) {
                            near_zero = true;
                            break;
                        }
                    }
                }
                if (!near_zero) ++interior_partial;
            }
        }
    }

    if (zero_count == 0 && partial_count == 0) return AlphaKind::Opaque;
    if (interior_partial > 0) return AlphaKind::Translucent;
    // Semi-transparent pixels exist only along transparent rims (or pure binary cutout)
    if (full_count == 0 && partial_count > 0) return AlphaKind::Translucent;
    return AlphaKind::CutoutAA;
}

} // namespace

FitStyle BuildFitStyle(const VectorizerConfig& config) {
    const double fidelity = std::clamp(config.path_fidelity, 0.0, 100.0) / 100.0;
    const double corners  = std::clamp(config.corners, 0.0, 100.0) / 100.0;

    FitStyle st;
    st.tol             = 0.08 + 0.68 * std::pow(1.0 - fidelity, 1.5);
    st.corner_deg      = 90.0 - 55.0 * corners; // 90 deg at 0, 35 deg at 100
    st.sigma           = 0.45;
    st.snap_lines      = true;
    st.snap_arcs       = config.snap_curves_to_lines;
    st.snap_upright    = config.snap_curves_to_lines;
    st.line_tol        = config.snap_curves_to_lines ? 0.45 : 0.18;
    st.circle_tol      = config.snap_curves_to_lines ? 0.30 : 0.15;
    st.restore_corners = true;
    st.detect_shapes   = config.detect_shapes;
    st.analytic_polish = config.analytic_polish;
    return st;
}

ImageData NormalizeAndAnalyze(const cv::Mat& input, const VectorizerConfig& config) {
    if (input.empty()) throw InputError("image must not be empty");
    if (input.dims != 2 ||
        (input.channels() != 1 && input.channels() != 3 && input.channels() != 4))
        throw InputError("image must be a 2D gray, BGR, or BGRA image");
    if (input.depth() != CV_8U && input.depth() != CV_16U)
        throw InputError("image samples must be uint8 or uint16");
    if (input.total() > static_cast<size_t>(std::numeric_limits<int>::max() / 8))
        throw InputError("image dimensions exceed maximum supported pixel count");

    ImageData img;
    img.width  = input.cols;
    img.height = input.rows;
    img.rgba.create(img.height, img.width, CV_32FC4);
    img.rgba8.create(img.height, img.width, CV_8UC4);

    cv::Mat normalized;
    input.convertTo(normalized, CV_32F, input.depth() == CV_8U ? 1.0 / 255.0 : 1.0 / 65535.0);

    const int ch = input.channels();
    for (int y = 0; y < img.height; ++y) {
        const float* src = normalized.ptr<float>(y);
        auto* dst        = img.rgba.ptr<cv::Vec4f>(y);
        auto* dst8       = img.rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < img.width; ++x) {
            const float* p = src + x * ch;
            const float a =
                (ch == 4 && config.preserve_alpha) ? std::clamp(p[3], 0.0f, 1.0f) : 1.0f;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            if (a > 0.0f) {
                r         = std::clamp(ch == 1 ? p[0] : p[2], 0.0f, 1.0f);
                g         = std::clamp(ch == 1 ? p[0] : p[1], 0.0f, 1.0f);
                b         = std::clamp(p[0], 0.0f, 1.0f);
                img.empty = false;
            }
            img.alpha_min = std::min(img.alpha_min, static_cast<double>(a));
            img.alpha_max = std::max(img.alpha_max, static_cast<double>(a));
            dst[x]        = {r, g, b, a};
            dst8[x]       = {static_cast<uint8_t>(std::lround(r * 255.0f)),
                             static_cast<uint8_t>(std::lround(g * 255.0f)),
                             static_cast<uint8_t>(std::lround(b * 255.0f)),
                             static_cast<uint8_t>(std::lround(a * 255.0f))};
        }
    }

    if (img.empty) return img;

    img.alpha_kind = ClassifyAlpha(img.rgba);

    // JPEG deblocking strength by mode / palette size
    int deblock_strength = 1;
    if (config.mode == TraceMode::BlackAndWhite || config.mode == TraceMode::LineArt)
        deblock_strength = 0;
    else if (config.palette == PaletteMode::FullTone || config.max_colors > 16 ||
             config.mode == TraceMode::Photo)
        deblock_strength = 2;

    cv::Mat working8;
    if (DeblockJpeg(img.rgba8, working8, deblock_strength)) {
        img.is_jpeg_blocked = true;
    } else {
        working8 = img.rgba8.clone();
    }

    // In B&W / LineArt mode, normalize uneven scanned paper illumination
    if (config.mode == TraceMode::BlackAndWhite || config.mode == TraceMode::LineArt) {
        working8 = NormalizePaperIllumination(working8);
    }

    img.is_continuous_tone = DetectContinuousTone(working8);

    // Compute flat fraction (how many opaque pixels sit in clean flat interiors)
    int opaque_px = 0, flat_px = 0;
    for (int y = 0; y < img.height; ++y) {
        const auto* row = working8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < img.width; ++x) {
            if (row[x][3] < 128) continue;
            ++opaque_px;
            bool flat = true;
            for (const auto& [dx, dy] : {std::pair{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
                const int xx = x + dx, yy = y + dy;
                if (xx < 0 || yy < 0 || xx >= img.width || yy >= img.height) continue;
                const auto& nb = working8.at<cv::Vec4b>(yy, xx);
                if (nb[3] < 128) continue;
                if (std::abs(int(row[x][0]) - nb[0]) > 3 || std::abs(int(row[x][1]) - nb[1]) > 3 ||
                    std::abs(int(row[x][2]) - nb[2]) > 3) {
                    flat = false;
                    break;
                }
            }
            if (flat) ++flat_px;
        }
    }
    img.flat_fraction = opaque_px > 0 ? static_cast<double>(flat_px) / opaque_px : 0.0;

    // Apply edge-preserving bilateral filter ONLY for continuous-tone images (never flat art / B&W)
    const bool apply_smooth =
        (config.mode == TraceMode::Photo) ||
        (config.mode != TraceMode::BlackAndWhite && config.mode != TraceMode::LineArt &&
         config.mode != TraceMode::FlatGraphic && img.is_continuous_tone);

    if (apply_smooth) {
        img.work_rgba8 = BilateralSmooth(working8, 3, 20.0);
    } else {
        img.work_rgba8 = std::move(working8);
    }

    img.work_rgba.create(img.height, img.width, CV_32FC4);
    for (int y = 0; y < img.height; ++y) {
        const auto* src8 = img.work_rgba8.ptr<cv::Vec4b>(y);
        const auto* orig = img.rgba.ptr<cv::Vec4f>(y);
        auto* dst        = img.work_rgba.ptr<cv::Vec4f>(y);
        for (int x = 0; x < img.width; ++x) {
            dst[x] = {src8[x][0] / 255.0f, src8[x][1] / 255.0f, src8[x][2] / 255.0f, orig[x][3]};
        }
    }

    img.own_mask = ComputeOwnColorMask(img.work_rgba8);
    return img;
}

} // namespace neroued::vectorizer::detail
