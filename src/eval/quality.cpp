#include "detail/types.h"

#include <neroued/vectorizer/error.h>
#include <lunasvg.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

cv::Mat RenderSvgToFloatRgba(const std::string& svg, int w, int h) {
    auto doc = lunasvg::Document::loadFromData(svg);
    if (!doc) throw InternalError("generated SVG could not be parsed by LunaSVG");
    auto bmp = doc->renderToBitmap(w, h);
    if (bmp.isNull()) throw InternalError("LunaSVG failed to render generated SVG");
    bmp.convertToRGBA();
    cv::Mat rgba;
    cv::Mat(h, w, CV_8UC4, bmp.data(), bmp.stride()).convertTo(rgba, CV_32F, 1.0 / 255.0);
    return rgba;
}

cv::Mat DownsamplePremulHalf(const cv::Mat& src_rgba) {
    const int hw = std::max(1, src_rgba.cols / 2);
    const int hh = std::max(1, src_rgba.rows / 2);
    cv::Mat premul(src_rgba.rows, src_rgba.cols, CV_32FC4);
    for (int y = 0; y < src_rgba.rows; ++y) {
        const auto* sr = src_rgba.ptr<cv::Vec4f>(y);
        auto* dr       = premul.ptr<cv::Vec4f>(y);
        for (int x = 0; x < src_rgba.cols; ++x) {
            const float a = sr[x][3];
            dr[x]         = {sr[x][0] * a, sr[x][1] * a, sr[x][2] * a, a};
        }
    }
    cv::Mat resized;
    cv::resize(premul, resized, cv::Size(hw, hh), 0.0, 0.0, cv::INTER_AREA);
    for (int y = 0; y < hh; ++y) {
        auto* dr = resized.ptr<cv::Vec4f>(y);
        for (int x = 0; x < hw; ++x) {
            const float a = dr[x][3];
            if (a > 1e-6f) {
                dr[x][0] = std::clamp(dr[x][0] / a, 0.0f, 1.0f);
                dr[x][1] = std::clamp(dr[x][1] / a, 0.0f, 1.0f);
                dr[x][2] = std::clamp(dr[x][2] / a, 0.0f, 1.0f);
            } else {
                dr[x] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
    }
    return resized;
}

} // namespace

QualityMetrics EvaluateSvgQuality(const ImageData& img, const std::string& svg) {
    QualityMetrics q;
    if (img.width <= 0 || img.height <= 0) return q;

    const int w        = img.width;
    const int h        = img.height;
    const cv::Mat full = RenderSvgToFloatRgba(svg, w, h);

    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> errs;
    errs.reserve(n);
    double sum_err   = 0.0;
    double edge_wsum = 0.0;
    double edge_esum = 0.0;
    double max_err   = 0.0;
    double max_aerr  = 0.0;

    for (int y = 0; y < h; ++y) {
        const auto* rend = full.ptr<cv::Vec4f>(y);
        const auto* targ = img.rgba.ptr<cv::Vec4f>(y);
        for (int x = 0; x < w; ++x) {
            const Color4 a(rend[x][0], rend[x][1], rend[x][2], rend[x][3]);
            const Color4 b(targ[x][0], targ[x][1], targ[x][2], targ[x][3]);
            const double e  = VisibleError(a, b);
            const double ae = std::abs(a[3] - b[3]);
            errs.push_back(static_cast<float>(e));
            sum_err += e;
            max_err  = std::max(max_err, e);
            max_aerr = std::max(max_aerr, ae);

            // Gradient magnitude weight for edge_delta_e
            const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
            const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
            const Premul4 gx = ToPremul(img.PixelAt(xp, y)) - ToPremul(img.PixelAt(xm, y));
            const Premul4 gy = ToPremul(img.PixelAt(x, yp)) - ToPremul(img.PixelAt(x, ym));
            const double gm  = std::sqrt(gx.dot(gx) + gy.dot(gy));
            if (gm > 0.06) {
                edge_esum += e * gm;
                edge_wsum += gm;
            }
        }
    }

    std::sort(errs.begin(), errs.end());
    q.computed        = true;
    q.mean_delta_e    = sum_err / std::max<size_t>(1, n);
    q.p95_delta_e     = errs.empty() ? 0.0 : errs[static_cast<size_t>((errs.size() - 1) * 0.95)];
    q.p99_delta_e     = errs.empty() ? 0.0 : errs[static_cast<size_t>((errs.size() - 1) * 0.99)];
    q.max_delta_e     = max_err;
    q.edge_delta_e    = edge_wsum > 1e-9 ? (edge_esum / edge_wsum) : q.mean_delta_e;
    q.max_alpha_error = max_aerr;

    // Half-scale consistency check
    const int hw        = std::max(1, w / 2);
    const int hh        = std::max(1, h / 2);
    const cv::Mat hrend = RenderSvgToFloatRgba(svg, hw, hh);
    const cv::Mat htarg = DownsamplePremulHalf(img.rgba);
    std::vector<float> herrs;
    herrs.reserve(static_cast<size_t>(hw) * hh);
    double hsum = 0.0;
    for (int y = 0; y < hh; ++y) {
        const auto* rrow = hrend.ptr<cv::Vec4f>(y);
        const auto* trow = htarg.ptr<cv::Vec4f>(y);
        for (int x = 0; x < hw; ++x) {
            const double e = VisibleError(Color4(rrow[x][0], rrow[x][1], rrow[x][2], rrow[x][3]),
                                          Color4(trow[x][0], trow[x][1], trow[x][2], trow[x][3]));
            herrs.push_back(static_cast<float>(e));
            hsum += e;
        }
    }
    std::sort(herrs.begin(), herrs.end());
    q.half_scale_mean_delta_e = hsum / std::max<size_t>(1, herrs.size());
    q.half_scale_p95_delta_e =
        herrs.empty() ? 0.0 : herrs[static_cast<size_t>((herrs.size() - 1) * 0.95)];
    return q;
}

} // namespace neroued::vectorizer::detail
