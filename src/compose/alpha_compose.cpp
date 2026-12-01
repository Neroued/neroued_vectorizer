#include "detail/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

void StripSceneShapeOpacities(SvgScene& scene) {
    auto force_opaque = [](Paint& p) {
        for (auto& s : p.stops) s.opacity = 1.0;
    };
    for (auto& sh : scene.shapes) {
        sh.opacity = 1.0;
        force_opaque(sh.paint);
    }
    for (auto& st : scene.seam_strokes) {
        st.opacity = 1.0;
        force_opaque(st.paint);
    }
    if (scene.has_background) force_opaque(scene.background_paint);
}

std::vector<Cubic> FullCanvasRect(int w, int h) {
    const Point tl(0.0, 0.0), tr(w, 0.0), br(w, h), bl(0.0, h);
    return {Cubic::MakeLine(tl, tr), Cubic::MakeLine(tr, br), Cubic::MakeLine(br, bl),
            Cubic::MakeLine(bl, tl)};
}

/// Try fitting a global linear alpha gradient a(x,y) = gx*x + gy*y + c across the entire canvas.
bool TryLinearAlphaMask(const ImageData& img, SvgShape& out_mask_rect) {
    const int w = img.width, h = img.height;
    const int n = w * h;
    if (n < 16) return false;

    const double cx = 0.5 * w;
    const double cy = 0.5 * h;
    double sum_a = 0.0, sum_x2 = 0.0, sum_y2 = 0.0, sum_ax = 0.0, sum_ay = 0.0;
    for (int y = 0; y < h; ++y) {
        const double dy = (y + 0.5) - cy;
        for (int x = 0; x < w; ++x) {
            const double dx = (x + 0.5) - cx;
            const double a  = img.rgba.at<cv::Vec4f>(y, x)[3];
            sum_a += a;
            sum_x2 += dx * dx;
            sum_y2 += dy * dy;
            sum_ax += a * dx;
            sum_ay += a * dy;
        }
    }
    const double mean_a = sum_a / n;
    const double gx     = sum_x2 > 1e-9 ? sum_ax / sum_x2 : 0.0;
    const double gy     = sum_y2 > 1e-9 ? sum_ay / sum_y2 : 0.0;
    const double gnorm  = std::hypot(gx, gy);
    if (gnorm * std::hypot(w, h) < 4.0 / 255.0) return false;

    // Project all pixels onto unit gradient direction and check residual of linear fit
    const Vec2 dir(gx / gnorm, gy / gnorm);
    double t_min = 1e18, t_max = -1e18;
    for (Point corner : {Point(0, 0), Point(w, 0), Point(0, h), Point(w, h)}) {
        const double t = (corner - Point(cx, cy)).dot(dir);
        t_min          = std::min(t_min, t);
        t_max          = std::max(t_max, t);
    }
    const double span = t_max - t_min;
    if (span < 1.0) return false;

    double max_err = 0.0;
    int bad_cnt    = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double dx   = (x + 0.5) - cx;
            const double dy   = (y + 0.5) - cy;
            const double pred = std::clamp(mean_a + gx * dx + gy * dy, 0.0, 1.0);
            const double a    = img.rgba.at<cv::Vec4f>(y, x)[3];
            const double err  = std::abs(pred - a);
            max_err           = std::max(max_err, err);
            if (err > 2.5 / 255.0) ++bad_cnt;
        }
    }
    if (max_err > 5.0 / 255.0 || bad_cnt > std::max(4, n / 200)) return false;

    // Build exact linear luminance gradient paint for <mask>
    const double a0 = std::clamp(mean_a + gnorm * t_min, 0.0, 1.0);
    const double a1 = std::clamp(mean_a + gnorm * t_max, 0.0, 1.0);
    Paint mp;
    mp.kind   = PaintKind::LinearGradient;
    mp.origin = Point(cx, cy) + dir * t_min;
    mp.axis   = dir * span;
    mp.stops  = {
        {0.0, Color3(a0, a0, a0), 1.0},
        {1.0, Color3(a1, a1, a1), 1.0},
    };
    out_mask_rect.paint    = std::move(mp);
    out_mask_rect.subpaths = {FullCanvasRect(w, h)};
    return true;
}

/// Check if existing per-shape opacity already explains the image alpha (e.g. uniform translucent
/// flat regions whose alpha steps coincide with RGB color edges).
bool AlphaAlignedWithRgbRegions(const ImageData& img) {
    const int w = img.width, h = img.height;
    int mismatch = 0;
    int checked  = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x + 1 < w; ++x) {
            const auto p0 = img.rgba.at<cv::Vec4f>(y, x);
            const auto p1 = img.rgba.at<cv::Vec4f>(y, x + 1);
            if (p0[3] < 0.02f || p1[3] < 0.02f) continue;
            const double da = std::abs(p0[3] - p1[3]);
            const double dr = std::max(
                {std::abs(p0[0] - p1[0]), std::abs(p0[1] - p1[1]), std::abs(p0[2] - p1[2])});
            ++checked;
            // Independent alpha variation where RGB is flat -> needs a separate alpha layer!
            if (da > 4.0 / 255.0 && dr < 2.0 / 255.0) ++mismatch;
        }
    }
    for (int y = 0; y + 1 < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const auto p0 = img.rgba.at<cv::Vec4f>(y, x);
            const auto p1 = img.rgba.at<cv::Vec4f>(y + 1, x);
            if (p0[3] < 0.02f || p1[3] < 0.02f) continue;
            const double da = std::abs(p0[3] - p1[3]);
            const double dr = std::max(
                {std::abs(p0[0] - p1[0]), std::abs(p0[1] - p1[1]), std::abs(p0[2] - p1[2])});
            ++checked;
            if (da > 4.0 / 255.0 && dr < 2.0 / 255.0) ++mismatch;
        }
    }
    // Also verify whether alpha varies continuously (gradient-like) within flat RGB regions
    if (checked == 0) return true;
    // Check total range of non-zero interior alpha values: if alpha smoothly sweeps > 0.05
    // across pixels with smooth RGB, even 1-step da might be < 4/255!
    double min_a = 1.0, max_a = 0.0;
    int mid_count = 0;
    for (int y = 1; y + 1 < h; ++y) {
        for (int x = 1; x + 1 < w; ++x) {
            const float a = img.rgba.at<cv::Vec4f>(y, x)[3];
            if (a > 0.04f && a < 0.96f) {
                min_a = std::min<double>(min_a, a);
                max_a = std::max<double>(max_a, a);
                ++mid_count;
            }
        }
    }
    if (mid_count > (w * h) / 20 && (max_a - min_a) > 0.06) {
        // Count distinct alpha histogram buckets; smooth fade has many intermediate levels
        std::array<int, 32> bins{};
        for (int y = 1; y + 1 < h; ++y) {
            for (int x = 1; x + 1 < w; ++x) {
                const float a = img.rgba.at<cv::Vec4f>(y, x)[3];
                if (a > 0.04f && a < 0.96f) {
                    const int b = std::clamp(static_cast<int>(a * 32.0f), 0, 31);
                    ++bins[b];
                }
            }
        }
        int populated = 0;
        for (int c : bins)
            if (c >= std::max(4, (w * h) / 400)) ++populated;
        if (populated >= 4) return false;
    }
    return mismatch <= std::max(4, checked / 200);
}

} // namespace

void ComposeAlphaLayer(const ImageData& img, SvgScene& scene, const VectorizerConfig& config) {
    if (scene.empty || img.alpha_kind != AlphaKind::Translucent) return;

    // 1. Fast path: global linear alpha gradient (e.g. orthogonal to color gradient -> exact!)
    SvgShape grad_rect;
    if (TryLinearAlphaMask(img, grad_rect)) {
        StripSceneShapeOpacities(scene);
        scene.uses_alpha_mask = true;
        scene.alpha_mask_shapes.clear();
        scene.alpha_mask_shapes.push_back(std::move(grad_rect));
        return;
    }

    // 2. Fast path: alpha is uniform per RGB region -> native fill-opacity already handles it!
    if (AlphaAlignedWithRgbRegions(img)) return;

    // 3. General spatially varying translucent alpha matte -> vectorize alpha channel cleanly
    // into an SVG luminance <mask> using our V3 grayscale pipeline (16-bit preserves full
    // precision)
    const int w = img.width, h = img.height;
    cv::Mat alpha_gray(h, w, CV_16UC4);
    for (int y = 0; y < h; ++y) {
        const auto* srow = img.rgba.ptr<cv::Vec4f>(y);
        auto* drow       = alpha_gray.ptr<cv::Vec4w>(y);
        for (int x = 0; x < w; ++x) {
            const float a  = std::clamp(srow[x][3], 0.0f, 1.0f);
            const auto v16 = static_cast<uint16_t>(std::lround(a * 65535.0f));
            drow[x]        = cv::Vec4w(v16, v16, v16, 65535);
        }
    }

    VectorizerConfig alpha_cfg  = config;
    alpha_cfg.mode              = TraceMode::Grayscale;
    alpha_cfg.method            = TraceMethod::Overlapping;
    alpha_cfg.max_colors        = std::clamp(config.max_colors, 16, 24);
    alpha_cfg.path_fidelity     = std::max(config.path_fidelity, 75.0);
    alpha_cfg.detect_gradients  = true;
    alpha_cfg.detect_shapes     = false;
    alpha_cfg.create_fills      = true;
    alpha_cfg.create_strokes    = false;
    alpha_cfg.ignore_background = false;
    alpha_cfg.auto_grouping     = false;
    alpha_cfg.analytic_polish   = false;
    alpha_cfg.compute_quality   = false;

    ImageData alpha_img      = NormalizeAndAnalyze(alpha_gray, alpha_cfg);
    GradientExtraction grads = ExtractGradients(alpha_img, alpha_cfg, /*grayscale=*/true);
    LabelField field         = QuantizeImage(alpha_img, alpha_cfg, &grads, TraceMode::Grayscale);
    SettleGradientEdges(alpha_img, grads, field, /*grayscale=*/true);
    const int alpha_denoise =
        (w * h > 256 * 256) ? std::min(4, std::max(0, config.noise_min_area)) : 0;
    if (alpha_denoise > 1) {
        DenoiseRegions(alpha_img, field, alpha_denoise, /*grayscale=*/true,
                       /*contrast_aware=*/false);
    }

    PlanarMap alpha_map = BuildCrackPlanarMap(alpha_img, field, alpha_cfg, TraceMode::Grayscale);
    RefineFacePaints(alpha_img, alpha_map, alpha_cfg, TraceMode::Grayscale);
    AnalyzeAndRefineJunctions(alpha_img, alpha_map);
    FitPlanarCurves(alpha_img, alpha_map, BuildFitStyle(alpha_cfg));

    std::vector<StrokePath> no_strokes;
    SvgScene alpha_scene = ComposeOverlapping(alpha_img, alpha_map, no_strokes, alpha_cfg);
    if (alpha_scene.shapes.empty()) return;

    StripSceneShapeOpacities(scene);
    scene.uses_alpha_mask   = true;
    scene.alpha_mask_shapes = std::move(alpha_scene.shapes);
}

} // namespace neroued::vectorizer::detail
