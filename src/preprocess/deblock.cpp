#include "detail/thread_pool.h"
#include "detail/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

constexpr int kBlock        = 8;
constexpr int kSpan         = 2 * kBlock;
constexpr double kEdgeLimit = 16.0;
constexpr double kPeakRatio = 1.5;
constexpr double kLeastStep = 2.5;
constexpr double kScale     = 16.0;

struct DeblockStrength {
    double reach;
    double guard;
    double row_share;
};

struct BlockGrid {
    int across   = 0;
    int down     = 0;
    double extra = 0.0;
};

bool FindPeak(const std::array<double, kSpan>& sum, const std::array<uint64_t, kSpan>& count,
              int& out_pos, double& out_extra, bool& out_flat) {
    for (uint64_t c : count)
        if (c == 0) return false;
    std::array<double, kSpan> mean{};
    for (int i = 0; i < kSpan; ++i) mean[i] = sum[i] / static_cast<double>(count[i]);

    int best_at     = 0;
    double best_min = -1.0;
    for (int i = 0; i < kBlock; ++i) {
        const double m = std::min(mean[i], mean[i + kBlock]);
        if (m > best_min) {
            best_min = m;
            best_at  = i;
        }
    }
    const double first  = mean[best_at];
    const double second = mean[best_at + kBlock];
    double rest_sum     = 0.0;
    bool all_zero       = true;
    for (int i = 0; i < kSpan; ++i) {
        if (i == best_at || i == best_at + kBlock) continue;
        rest_sum += mean[i];
        if (mean[i] != 0.0) all_zero = false;
    }
    const double rest = rest_sum / static_cast<double>(kSpan - 2);
    if (std::min(first, second) <= kPeakRatio * rest) return false;
    out_pos   = best_at;
    out_extra = 0.5 * (first + second) - rest;
    out_flat  = all_zero;
    return true;
}

bool DetectGrid(const cv::Mat& rgba8, BlockGrid& out) {
    const int w = rgba8.cols, h = rgba8.rows;
    if (w < 2 * kSpan || h < 2 * kSpan) return false;

    std::array<double, kSpan> across_sum{}, down_sum{};
    std::array<uint64_t, kSpan> across_cnt{}, down_cnt{};

    for (int y = 0; y < h; ++y) {
        const auto* row  = rgba8.ptr<cv::Vec4b>(y);
        const auto* prev = y > 0 ? rgba8.ptr<cv::Vec4b>(y - 1) : nullptr;
        for (int x = 0; x < w; ++x) {
            if (row[x][3] != 255) continue;
            const double cur = static_cast<double>(LumaU8(row[x][0], row[x][1], row[x][2]));
            if (x > 0 && row[x - 1][3] == 255) {
                const double o =
                    static_cast<double>(LumaU8(row[x - 1][0], row[x - 1][1], row[x - 1][2]));
                const double s = std::abs(cur - o);
                if (s < kEdgeLimit) {
                    across_sum[x % kSpan] += s;
                    across_cnt[x % kSpan] += 1;
                }
            }
            if (prev && prev[x][3] == 255) {
                const double o = static_cast<double>(LumaU8(prev[x][0], prev[x][1], prev[x][2]));
                const double s = std::abs(cur - o);
                if (s < kEdgeLimit) {
                    down_sum[y % kSpan] += s;
                    down_cnt[y % kSpan] += 1;
                }
            }
        }
    }

    int across = 0, down = 0;
    double extra_a = 0.0, extra_d = 0.0;
    bool flat_a = false, flat_d = false;
    if (!FindPeak(across_sum, across_cnt, across, extra_a, flat_a)) return false;
    if (!FindPeak(down_sum, down_cnt, down, extra_d, flat_d)) return false;
    if (flat_a && flat_d) return false; // 8x upscaled flat pixel art

    out.across = across;
    out.down   = down;
    out.extra  = std::min(extra_a, extra_d);
    return true;
}

template <typename IndexFn, typename OpaqueFn>
void SmoothEdge(std::vector<int16_t>& buf, int lines, IndexFn index_fn, OpaqueFn opaque_fn,
                double limit, const DeblockStrength& st) {
    if (lines <= 0 || lines > kBlock) return;
    for (int l = 0; l < lines; ++l)
        for (int i = 0; i < kBlock; ++i)
            if (!opaque_fn(l, i)) return;

    auto at = [&](int l, int i, int c) -> double {
        return static_cast<double>(buf[index_fn(l, i) + c]) / kScale;
    };

    std::array<std::array<double, 3>, kBlock> steps{};
    double inner_max = 0.0;
    for (int l = 0; l < lines; ++l) {
        for (int c = 0; c < 3; ++c) {
            std::array<double, kBlock> p{};
            for (int i = 0; i < kBlock; ++i) p[i] = at(l, i, c);
            steps[l][c] = (p[4] - p[3]) - 0.5 * ((p[3] - p[2]) + (p[5] - p[4]));
            for (int i = 0; i < kBlock - 1; ++i) {
                if (i == 3) continue;
                inner_max = std::max(inner_max, std::abs(p[i + 1] - p[i]));
            }
            if (l + 1 < lines) {
                for (int i = 0; i < kBlock; ++i)
                    inner_max = std::max(inner_max, std::abs(at(l + 1, i, c) - p[i]));
            }
        }
    }

    std::array<double, 3> mean{};
    for (int c = 0; c < 3; ++c) {
        double s = 0.0;
        for (int l = 0; l < lines; ++l) s += steps[l][c];
        mean[c] = s / static_cast<double>(lines);
    }
    if (inner_max >= st.guard) return;
    for (int c = 0; c < 3; ++c)
        if (std::abs(mean[c]) >= limit) return;

    const double own_cap = limit * st.row_share;
    for (int l = 0; l < lines; ++l) {
        for (int c = 0; c < 3; ++c) {
            const double step = mean[c] + std::clamp(steps[l][c] - mean[c], -own_cap, own_cap);
            for (int i = 0; i < kBlock / 2; ++i) {
                const int16_t shift = static_cast<int16_t>(
                    std::lround(step * (3.5 - static_cast<double>(i)) / kBlock * kScale));
                const size_t idx_l = index_fn(l, 3 - i) + c;
                const size_t idx_r = index_fn(l, 4 + i) + c;
                buf[idx_l]         = static_cast<int16_t>(
                    std::clamp<int>(static_cast<int>(buf[idx_l]) + shift, -32000, 32000));
                buf[idx_r] = static_cast<int16_t>(
                    std::clamp<int>(static_cast<int>(buf[idx_r]) - shift, -32000, 32000));
            }
        }
    }
}

std::vector<std::pair<int, int>> BuildStretches(int len, int offset) {
    std::vector<std::pair<int, int>> out;
    if (offset > 0) out.emplace_back(0, std::min(offset, len));
    for (int s = offset; s < len; s += kBlock) out.emplace_back(s, std::min(kBlock, len - s));
    return out;
}

} // namespace

bool DeblockJpeg(const cv::Mat& src_rgba8, cv::Mat& dst_rgba8, int strength_level) {
    BlockGrid grid;
    if (!DetectGrid(src_rgba8, grid)) return false;

    // 0 = B&W, 1 = few colors (<=16), 2 = many colors / photo
    DeblockStrength st{8.0, 13.0, 0.5};
    if (strength_level == 0)
        st = {2.0, 8.0, 0.5};
    else if (strength_level >= 2)
        st = {4.0, kEdgeLimit, 0.0};

    const double limit = std::clamp(st.reach * grid.extra, kLeastStep, kEdgeLimit);
    const int w = src_rgba8.cols, h = src_rgba8.rows;

    std::vector<int16_t> buf(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        const auto* row = src_rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            const size_t base = (static_cast<size_t>(y) * w + x) * 3;
            buf[base + 0]     = static_cast<int16_t>(row[x][0] * static_cast<int>(kScale));
            buf[base + 1]     = static_cast<int16_t>(row[x][1] * static_cast<int>(kScale));
            buf[base + 2]     = static_cast<int16_t>(row[x][2] * static_cast<int>(kScale));
        }
    }

    auto opaque = [&](int y, int x) -> bool {
        return y >= 0 && y < h && x >= 0 && x < w && src_rgba8.at<cv::Vec4b>(y, x)[3] == 255;
    };

    const int first_x = grid.across >= kBlock / 2 ? grid.across : grid.across + kBlock;
    const int first_y = grid.down >= kBlock / 2 ? grid.down : grid.down + kBlock;

    // Pass 1: smooth vertical block edges (parallel across horizontal row bands)
    const auto row_stretches = BuildStretches(h, grid.down);
    ParallelFor(row_stretches.size(), [&](size_t si) {
        const auto [y0, rows] = row_stretches[si];
        for (int e = first_x; e <= w - kBlock / 2; e += kBlock) {
            SmoothEdge(
                buf, rows,
                [&](int l, int i) -> size_t {
                    return (static_cast<size_t>(y0 + l) * w + (e - kBlock / 2 + i)) * 3;
                },
                [&](int l, int i) -> bool { return opaque(y0 + l, e - kBlock / 2 + i); }, limit,
                st);
        }
    });

    // Pass 2: smooth horizontal block edges (parallel across vertical column bands)
    const auto col_stretches = BuildStretches(w, grid.across);
    ParallelFor(col_stretches.size(), [&](size_t si) {
        const auto [x0, cols] = col_stretches[si];
        for (int e = first_y; e <= h - kBlock / 2; e += kBlock) {
            SmoothEdge(
                buf, cols,
                [&](int l, int i) -> size_t {
                    return (static_cast<size_t>(e - kBlock / 2 + i) * w + (x0 + l)) * 3;
                },
                [&](int l, int i) -> bool { return opaque(e - kBlock / 2 + i, x0 + l); }, limit,
                st);
        }
    });

    dst_rgba8 = src_rgba8.clone();
    for (int y = 0; y < h; ++y) {
        auto* row = dst_rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < w; ++x) {
            const size_t base = (static_cast<size_t>(y) * w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                const int v = (static_cast<int>(buf[base + c]) + 8) >> 4;
                row[x][c]   = static_cast<uint8_t>(std::clamp(v, 0, 255));
            }
        }
    }
    return true;
}

} // namespace neroued::vectorizer::detail
