#include "pipeline.h"

#include "detail/thread_pool.h"
#include "detail/types.h"

#include <neroued/vectorizer/error.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

void ValidateConfig(const VectorizerConfig& cfg) {
    if (cfg.max_colors < 2 || cfg.max_colors > 256)
        throw InputError("max_colors must be in [2, 256]");
    if (!std::isfinite(cfg.color_detail) || cfg.color_detail < 0.0 || cfg.color_detail > 100.0)
        throw InputError("color_detail must be in [0, 100]");
    if (cfg.threshold < 0 || cfg.threshold > 255) throw InputError("threshold must be in [0, 255]");
    if (!std::isfinite(cfg.path_fidelity) || cfg.path_fidelity < 0.0 || cfg.path_fidelity > 100.0)
        throw InputError("path_fidelity must be in [0, 100]");
    if (!std::isfinite(cfg.corners) || cfg.corners < 0.0 || cfg.corners > 100.0)
        throw InputError("corners must be in [0, 100]");
    if (cfg.noise_min_area < 0) throw InputError("noise_min_area must be >= 0");
    if (!std::isfinite(cfg.max_stroke_width) || cfg.max_stroke_width < 0.0)
        throw InputError("max_stroke_width must be >= 0");
    if (!cfg.create_fills && !cfg.create_strokes)
        throw InputError("at least one of create_fills or create_strokes must be enabled");
    if (cfg.max_anchors <= 0) throw InputError("max_anchors must be > 0");
    if (cfg.max_threads < 0) throw InputError("max_threads must be >= 0");
}

/// Fast strided probe on large inputs (> 1280px) to distinguish flat/B&W artwork from shaded art.
bool QuickProbeLooksFlatOrBw(const cv::Mat& input) {
    if (input.empty() || (input.depth() != CV_8U && input.depth() != CV_16U)) return false;
    const int w = input.cols, h = input.rows, ch = input.channels();
    const int step  = std::max(2, std::max(w, h) / 256);
    const double s8 = (input.depth() == CV_16U) ? (1.0 / 257.0) : 1.0;

    auto read_u8 = [&](int x, int y, int c) -> int {
        if (input.depth() == CV_8U) return input.ptr<uint8_t>(y)[x * ch + c];
        return static_cast<int>(std::lround(input.ptr<uint16_t>(y)[x * ch + c] * s8));
    };

    int total = 0, flat = 0, chrom = 0;
    for (int y = 0; y + 1 < h; y += step) {
        for (int x = 0; x + 1 < w; x += step) {
            if (ch == 4 && read_u8(x, y, 3) < 128) continue;
            ++total;
            const int b = read_u8(x, y, 0);
            const int g = (ch >= 3) ? read_u8(x, y, 1) : b;
            const int r = (ch >= 3) ? read_u8(x, y, 2) : b;
            if (std::max({r, g, b}) - std::min({r, g, b}) > 5) ++chrom;

            const int br = read_u8(x + 1, y, 0);
            const int gr = (ch >= 3) ? read_u8(x + 1, y, 1) : br;
            const int rr = (ch >= 3) ? read_u8(x + 1, y, 2) : br;
            const int bd = read_u8(x, y + 1, 0);
            const int gd = (ch >= 3) ? read_u8(x, y + 1, 1) : bd;
            const int rd = (ch >= 3) ? read_u8(x, y + 1, 2) : bd;
            if (std::max({std::abs(r - rr), std::abs(g - gr), std::abs(b - br), std::abs(r - rd),
                          std::abs(g - gd), std::abs(b - bd)}) <= 3) {
                ++flat;
            }
        }
    }
    if (total < 32) return true;
    const double flat_ratio = static_cast<double>(flat) / total;
    const bool gray         = chrom * 200 <= total;
    return flat_ratio >= 0.72 || (gray && flat_ratio >= 0.55);
}

/// Downsample an input Mat to (tw, th) using premultiplied INTER_AREA for 4-channel alpha safety.
cv::Mat DownsamplePremul(const cv::Mat& input, int tw, int th) {
    if (input.channels() != 4) {
        cv::Mat out;
        cv::resize(input, out, {tw, th}, 0, 0, cv::INTER_AREA);
        return out;
    }

    const double scale = (input.depth() == CV_16U) ? (1.0 / 65535.0) : (1.0 / 255.0);
    cv::Mat f4;
    input.convertTo(f4, CV_32FC4, scale);
    for (int y = 0; y < f4.rows; ++y) {
        auto* row = f4.ptr<cv::Vec4f>(y);
        for (int x = 0; x < f4.cols; ++x) {
            const float a = std::clamp(row[x][3], 0.0f, 1.0f);
            row[x][0] *= a;
            row[x][1] *= a;
            row[x][2] *= a;
            row[x][3] = a;
        }
    }
    cv::Mat small_f4;
    cv::resize(f4, small_f4, {tw, th}, 0, 0, cv::INTER_AREA);

    const bool is16 = (input.depth() == CV_16U);
    cv::Mat out(th, tw, is16 ? CV_16UC4 : CV_8UC4);
    const double maxv = is16 ? 65535.0 : 255.0;
    for (int y = 0; y < th; ++y) {
        const auto* src = small_f4.ptr<cv::Vec4f>(y);
        for (int x = 0; x < tw; ++x) {
            const float a = std::clamp(src[x][3], 0.0f, 1.0f);
            float b = 0.0f, g = 0.0f, r = 0.0f;
            if (a > 1e-6f) {
                b = std::clamp(src[x][0] / a, 0.0f, 1.0f);
                g = std::clamp(src[x][1] / a, 0.0f, 1.0f);
                r = std::clamp(src[x][2] / a, 0.0f, 1.0f);
            }
            if (is16) {
                out.at<cv::Vec4w>(y, x) = {static_cast<uint16_t>(std::lround(b * maxv)),
                                           static_cast<uint16_t>(std::lround(g * maxv)),
                                           static_cast<uint16_t>(std::lround(r * maxv)),
                                           static_cast<uint16_t>(std::lround(a * maxv))};
            } else {
                out.at<cv::Vec4b>(y, x) = {static_cast<uint8_t>(std::lround(b * maxv)),
                                           static_cast<uint8_t>(std::lround(g * maxv)),
                                           static_cast<uint8_t>(std::lround(r * maxv)),
                                           static_cast<uint8_t>(std::lround(a * maxv))};
            }
        }
    }
    return out;
}

/// Exact integer block-center sampling for clean nearest-neighbor upscaled pixel art.
cv::Mat DownsamplePixelArtGrid(const cv::Mat& input, int block) {
    const int gw = input.cols / block;
    const int gh = input.rows / block;
    cv::Mat out(gh, gw, input.type());
    const int half  = block / 2;
    const int px_sz = static_cast<int>(input.elemSize());
    for (int y = 0; y < gh; ++y) {
        const uint8_t* src_row = input.ptr<uint8_t>(y * block + half);
        uint8_t* dst_row       = out.ptr<uint8_t>(y);
        for (int x = 0; x < gw; ++x) {
            std::copy_n(src_row + static_cast<size_t>(x * block + half) * px_sz, px_sz,
                        dst_row + static_cast<size_t>(x) * px_sz);
        }
    }
    return out;
}

void RescalePoint(Point& p, double sx, double sy) {
    p.x *= sx;
    p.y *= sy;
}

void RescaleCubic(Cubic& c, double sx, double sy) {
    RescalePoint(c.p0, sx, sy);
    RescalePoint(c.p1, sx, sy);
    RescalePoint(c.p2, sx, sy);
    RescalePoint(c.p3, sx, sy);
}

void RescalePaint(Paint& p, double sx, double sy) {
    if (p.IsSolid()) return;
    RescalePoint(p.origin, sx, sy);
    if (p.kind == PaintKind::LinearGradient) {
        RescalePoint(p.axis, sx, sy);
    } else if (p.kind == PaintKind::RadialGradient) {
        p.radii.x *= sx;
        p.radii.y *= sy;
    }
}

void RescalePrimitive(PrimitiveShape& pr, double sx, double sy) {
    if (!pr.Valid()) return;
    RescalePoint(pr.center, sx, sy);
    pr.width *= sx;
    pr.height *= sy;
    pr.radius *= 0.5 * (sx + sy);
    if (pr.kind == PrimitiveKind::Circle && std::abs(sx - sy) > 1e-3 * std::max(sx, sy)) {
        pr.kind = PrimitiveKind::Ellipse;
    }
}

void RescaleShape(SvgShape& sh, double sx, double sy) {
    RescalePaint(sh.paint, sx, sy);
    for (auto& sp : sh.subpaths)
        for (auto& c : sp) RescaleCubic(c, sx, sy);
    RescalePrimitive(sh.primitive, sx, sy);
    if (sh.is_stroke) sh.stroke_width *= 0.5 * (sx + sy);
}

void RescaleScene(SvgScene& scene, int orig_w, int orig_h) {
    if (scene.width == orig_w && scene.height == orig_h) return;
    const double sx = static_cast<double>(orig_w) / std::max(1, scene.width);
    const double sy = static_cast<double>(orig_h) / std::max(1, scene.height);
    scene.width     = orig_w;
    scene.height    = orig_h;
    if (scene.has_background) RescalePaint(scene.background_paint, sx, sy);
    for (auto& st : scene.seam_strokes) RescaleShape(st, sx, sy);
    for (auto& sp : scene.opaque_clip)
        for (auto& c : sp) RescaleCubic(c, sx, sy);
    for (auto& sh : scene.shapes) RescaleShape(sh, sx, sy);
    for (auto& msh : scene.alpha_mask_shapes) RescaleShape(msh, sx, sy);
}

ImageData BuildQualityRefImage(const cv::Mat& input, bool preserve_alpha) {
    ImageData ref;
    ref.width  = input.cols;
    ref.height = input.rows;
    ref.rgba.create(ref.height, ref.width, CV_32FC4);
    cv::Mat norm;
    input.convertTo(norm, CV_32F, input.depth() == CV_8U ? 1.0 / 255.0 : 1.0 / 65535.0);
    const int ch = input.channels();
    for (int y = 0; y < ref.height; ++y) {
        const float* src = norm.ptr<float>(y);
        auto* dst        = ref.rgba.ptr<cv::Vec4f>(y);
        for (int x = 0; x < ref.width; ++x) {
            const float* p = src + x * ch;
            const float a  = (ch == 4 && preserve_alpha) ? std::clamp(p[3], 0.0f, 1.0f) : 1.0f;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            if (a > 0.0f) {
                r         = std::clamp(ch == 1 ? p[0] : p[2], 0.0f, 1.0f);
                g         = std::clamp(ch == 1 ? p[0] : p[1], 0.0f, 1.0f);
                b         = std::clamp(p[0], 0.0f, 1.0f);
                ref.empty = false;
            }
            dst[x] = {r, g, b, a};
        }
    }
    return ref;
}

/// Fast-path check for a uniform solid color canvas (opaque or constant alpha).
bool TryUniformSolidScene(const ImageData& img, const VectorizerConfig& config, SvgScene& out) {
    if (img.alpha_kind == AlphaKind::CutoutAA) return false;
    const Color4 ref = img.PixelAt(0, 0);
    double max_diff  = 0.0;
    double max_adiff = 0.0;
    Color4 sum(0, 0, 0, 0);
    const int n = img.width * img.height;
    for (int y = 0; y < img.height; ++y) {
        const auto* row = img.rgba.ptr<cv::Vec4f>(y);
        for (int x = 0; x < img.width; ++x) {
            const Color4 c(row[x][0], row[x][1], row[x][2], row[x][3]);
            max_adiff = std::max(max_adiff, std::abs(c[3] - ref[3]));
            for (int k = 0; k < 3; ++k) max_diff = std::max(max_diff, std::abs(c[k] - ref[k]));
            sum += c;
            if (max_diff > 2.5 / 255.0) return false;
        }
    }
    if (config.ignore_background) {
        out.width  = img.width;
        out.height = img.height;
        out.empty  = true;
        return true;
    }

    const Color4 avg = sum * (1.0 / std::max(1, n));
    out.width        = img.width;
    out.height       = img.height;
    out.empty        = false;

    const Point tl(0, 0), tr(img.width, 0), br(img.width, img.height), bl(0, img.height);
    SvgShape rect;
    rect.paint =
        Paint::MakeSolid({avg[0], avg[1], avg[2]}, (max_adiff <= 2.5 / 255.0) ? avg[3] : 1.0);
    rect.subpaths = {{Cubic::MakeLine(tl, tr), Cubic::MakeLine(tr, br), Cubic::MakeLine(br, bl),
                      Cubic::MakeLine(bl, tl)}};
    out.shapes.push_back(std::move(rect));
    if (max_adiff > 2.5 / 255.0) ComposeAlphaLayer(img, out, config);
    return true;
}

void PopulateResultStats(const SvgScene& scene, int num_regions, VectorizerResult& res) {
    int n_fills      = 0;
    int n_strokes    = 0;
    int n_anchors    = 0;
    int n_primitives = 0;
    std::set<std::string> grad_keys;
    std::vector<Color3> unique_srgb;

    auto record_color = [&](const Color3& c) {
        for (const auto& u : unique_srgb) {
            if (std::abs(u[0] - c[0]) < 1.5 / 255.0 && std::abs(u[1] - c[1]) < 1.5 / 255.0 &&
                std::abs(u[2] - c[2]) < 1.5 / 255.0)
                return;
        }
        unique_srgb.push_back(c);
    };

    auto record_paint = [&](const Paint& p) {
        if (p.IsSolid()) {
            if (!p.stops.empty()) record_color(p.stops.front().color);
        } else {
            // Count unique gradients approximately by kind + origin + stop count
            std::string key = std::to_string(static_cast<int>(p.kind)) + ":" +
                              std::to_string(std::lround(p.origin.x * 10.0)) + "," +
                              std::to_string(std::lround(p.origin.y * 10.0)) + ":" +
                              std::to_string(p.stops.size());
            grad_keys.insert(key);
            for (const auto& s : p.stops) record_color(s.color);
        }
    };

    if (scene.has_background) record_paint(scene.background_paint);

    for (const auto& sh : scene.shapes) {
        if (sh.is_stroke)
            ++n_strokes;
        else
            ++n_fills;
        if (sh.primitive.Valid()) ++n_primitives;
        record_paint(sh.paint);
        for (const auto& sp : sh.subpaths) n_anchors += static_cast<int>(sp.size());
    }

    res.num_shapes          = n_fills;
    res.num_strokes         = n_strokes;
    res.num_anchors         = n_anchors;
    res.num_regions         = num_regions;
    res.num_gradients       = static_cast<int>(grad_keys.size());
    res.num_primitives      = n_primitives;
    res.uses_alpha_mask     = scene.uses_alpha_mask;
    res.resolved_num_colors = static_cast<int>(unique_srgb.size());
    res.palette.reserve(unique_srgb.size());
    for (const auto& c : unique_srgb) {
        res.palette.push_back({
            static_cast<uint8_t>(
                std::clamp<int>(static_cast<int>(std::lround(c[0] * 255.0)), 0, 255)),
            static_cast<uint8_t>(
                std::clamp<int>(static_cast<int>(std::lround(c[1] * 255.0)), 0, 255)),
            static_cast<uint8_t>(
                std::clamp<int>(static_cast<int>(std::lround(c[2] * 255.0)), 0, 255)),
        });
    }
}

QualityMetrics MaybeEvaluateQuality(const ImageData& ref, const std::string& svg) {
#ifdef NV_ENABLE_QUALITY_EVAL
    return EvaluateSvgQuality(ref, svg);
#else
    (void)ref;
    (void)svg;
    throw InputError("quality evaluation (LunaSVG) was disabled at build time");
#endif
}

} // namespace

VectorizerResult RunPipeline(const cv::Mat& input, const VectorizerConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    auto finish        = [&](VectorizerResult&& r) -> VectorizerResult {
        r.elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
                .count();
        return std::move(r);
    };

    ValidateConfig(config);
    ScopedMaxThreads thread_guard(config.max_threads);
    if (input.empty()) throw InputError("image must not be empty");
    if (input.dims != 2 ||
        (input.channels() != 1 && input.channels() != 3 && input.channels() != 4))
        throw InputError("image must be a 2D gray, BGR, or BGRA image");
    if (input.depth() != CV_8U && input.depth() != CV_16U)
        throw InputError("image samples must be uint8 or uint16");

    const int orig_w = input.cols;
    const int orig_h = input.rows;

    // Smart working-resolution cap + clean upscaled pixel-art grid reduction.
    cv::Mat work_input   = input;
    bool work_scaled     = false;
    bool pixel_art_exact = false;
    {
        int px = 0, py = 0;
        const int block = (config.mode == TraceMode::Auto || config.mode == TraceMode::FlatGraphic)
                              ? DetectUpscaledPixelArt(input, &px, &py)
                              : 1;
        if (block >= 3 && px == 0 && py == 0 && (orig_w % block) == 0 && (orig_h % block) == 0) {
            work_input      = DownsamplePixelArtGrid(input, block);
            work_scaled     = true;
            pixel_art_exact = true;
        } else if (config.max_working_dim >= 0) {
            const int max_dim = std::max(orig_w, orig_h);
            int cap           = 0;
            if (config.max_working_dim > 0) {
                cap = std::max(64, config.max_working_dim);
            } else if (max_dim > 1280) {
                if (config.mode == TraceMode::FlatGraphic ||
                    config.mode == TraceMode::BlackAndWhite || config.mode == TraceMode::LineArt) {
                    cap = 2048;
                } else if (config.mode == TraceMode::Photo ||
                           config.mode == TraceMode::Illustration ||
                           config.mode == TraceMode::Grayscale) {
                    cap = 1280;
                } else {
                    cap = QuickProbeLooksFlatOrBw(input) ? 2048 : 1280;
                }
            }
            if (cap > 0 && max_dim > cap) {
                const double scale = static_cast<double>(cap) / static_cast<double>(max_dim);
                const int tw       = std::max(1, static_cast<int>(std::lround(orig_w * scale)));
                const int th       = std::max(1, static_cast<int>(std::lround(orig_h * scale)));
                work_input         = DownsamplePremul(input, tw, th);
                work_scaled        = true;
            }
        }
    }

    // Stage 0: Input normalization, color analysis & adaptive pre-filtering
    VectorizerConfig norm_cfg = config;
    if (pixel_art_exact) {
        norm_cfg.mode           = TraceMode::FlatGraphic;
        norm_cfg.noise_min_area = 0;
    }
    ImageData img = NormalizeAndAnalyze(work_input, norm_cfg);

    VectorizerResult res;
    res.width  = orig_w;
    res.height = orig_h;

    // Resolve TraceMode via 6-class ImageProfile
    TraceMode resolved_mode = config.mode;
    if (resolved_mode == TraceMode::Auto) {
        if (pixel_art_exact || img.profile == ImageProfile::UpscaledPixelArt) {
            resolved_mode = TraceMode::FlatGraphic;
        } else if (img.profile == ImageProfile::BlackAndWhite || img.is_grayscale) {
            resolved_mode = TraceMode::Grayscale;
        } else if (img.profile == ImageProfile::FlatLogo) {
            resolved_mode = TraceMode::FlatGraphic;
        } else if (img.profile == ImageProfile::Illustration) {
            resolved_mode = TraceMode::Illustration;
        } else {
            resolved_mode = TraceMode::Photo;
        }
    }
    res.resolved_mode = resolved_mode;

    // Resolve TraceMethod (Auto selects Overlapping for flat/illustration/photo/gray, Abutting for
    // B&W/line-art and exact pixel-art grids; explicit user Abutting/Overlapping is strictly
    // respected).
    TraceMethod resolved_method = config.method;
    if (resolved_method == TraceMethod::Auto) {
        resolved_method =
            (pixel_art_exact || img.profile == ImageProfile::BlackAndWhite ||
             resolved_mode == TraceMode::BlackAndWhite || resolved_mode == TraceMode::LineArt)
                ? TraceMethod::Abutting
                : TraceMethod::Overlapping;
    }
    res.resolved_method = resolved_method;

    // Empty / fully transparent fast path
    if (img.empty) {
        SvgScene empty_scene;
        empty_scene.width  = orig_w;
        empty_scene.height = orig_h;
        empty_scene.empty  = true;
        res.svg            = WriteSvg(empty_scene);
        if (config.compute_quality) {
            res.quality = MaybeEvaluateQuality(
                work_scaled ? BuildQualityRefImage(input, config.preserve_alpha) : img, res.svg);
        }
        return finish(std::move(res));
    }

    // Uniform solid color fast path (e.g. solid swatch or solid RGB + alpha gradient!)
    {
        SvgScene solid_scene;
        if (!config.create_strokes && TryUniformSolidScene(img, config, solid_scene)) {
            if (work_scaled) RescaleScene(solid_scene, orig_w, orig_h);
            res.svg = WriteSvg(solid_scene);
            PopulateResultStats(solid_scene, solid_scene.empty ? 0 : 1, res);
            if (config.compute_quality) {
                res.quality = MaybeEvaluateQuality(
                    work_scaled ? BuildQualityRefImage(input, config.preserve_alpha) : img,
                    res.svg);
            }
            return finish(std::move(res));
        }
    }

    // Effective configuration adjustments for resolved mode & auto parameter linkage
    VectorizerConfig eff_cfg = config;
    eff_cfg.method           = resolved_method;
    if (resolved_mode == TraceMode::LineArt) { eff_cfg.create_strokes = true; }
    if (pixel_art_exact || img.profile == ImageProfile::UpscaledPixelArt) {
        eff_cfg.noise_min_area     = 0;
        eff_cfg.detect_gradients   = false;
        eff_cfg.analytic_polish    = false;
        eff_cfg.refine_face_colors = false;
        if (pixel_art_exact && config.method == TraceMethod::Auto) {
            eff_cfg.seam_strategy = SeamStrategy::None;
        }
    } else if (config.mode == TraceMode::Auto && config.noise_min_area > 0 &&
               (resolved_mode == TraceMode::Illustration || resolved_mode == TraceMode::Photo)) {
        // Scale minimum speck area gently with working canvas area so high-res artwork stays clean
        // (high-contrast micro-features like eye catchlights remain protected in DenoiseRegions).
        const double px_area     = static_cast<double>(img.width) * static_cast<double>(img.height);
        const double area_factor = std::clamp(px_area / (640.0 * 640.0), 1.0, 2.5);
        eff_cfg.noise_min_area =
            std::max(config.noise_min_area,
                     static_cast<int>(std::lround(config.noise_min_area * area_factor)));
    }

    const FitStyle fit_style = BuildFitStyle(eff_cfg);

    // Track A: Continuous Multi-Class Subpixel Soft-Unmix (Flat logos, icons, clean AA art)
    const bool allow_soft_unmix =
        !pixel_art_exact &&
        (resolved_mode == TraceMode::FlatGraphic ||
         (config.mode == TraceMode::Auto && resolved_mode == TraceMode::Grayscale &&
          img.flat_fraction >= 0.72)) &&
        eff_cfg.create_fills && !eff_cfg.create_strokes && eff_cfg.palette == PaletteMode::Auto;

    PlanarMap map;
    std::vector<StrokePath> strokes;
    bool used_soft_track  = false;
    bool has_probed_grads = false;
    GradientExtraction probed_grads;

    if (allow_soft_unmix) {
        bool has_major_gradient = false;
        if (eff_cfg.detect_gradients && resolved_mode != TraceMode::BlackAndWhite) {
            const bool gray_mode = (resolved_mode == TraceMode::Grayscale);
            probed_grads         = ExtractGradients(img, eff_cfg, gray_mode);
            has_probed_grads     = true;
            if (!probed_grads.gradients.empty()) has_major_gradient = true;
        }

        if (!has_major_gradient) {
            SoftField soft;
            if (TrySoftUnmix(img, eff_cfg, soft)) {
                map             = BuildSoftPlanarMap(img, soft, eff_cfg);
                used_soft_track = true;
            }
        }
    }

    // Track B / C: Gradient-Aware Perceptual Palette Quantization + Edge Settling + Crack Map
    if (!used_soft_track) {
        const bool is_gray =
            (resolved_mode == TraceMode::Grayscale || resolved_mode == TraceMode::BlackAndWhite);

        GradientExtraction grads;
        const bool run_grads = eff_cfg.detect_gradients &&
                               resolved_mode != TraceMode::BlackAndWhite &&
                               resolved_mode != TraceMode::LineArt;
        if (run_grads) {
            grads = has_probed_grads ? std::move(probed_grads)
                                     : ExtractGradients(img, eff_cfg, is_gray);
        }

        const TraceMode quant_mode =
            (resolved_mode == TraceMode::LineArt) ? TraceMode::BlackAndWhite : resolved_mode;
        LabelField field = QuantizeImage(img, eff_cfg, run_grads ? &grads : nullptr, quant_mode);

        if (run_grads && !grads.gradients.empty()) {
            SettleGradientEdges(img, grads, field, is_gray);
        }

        SettleCutEdgesAndBlends(img, field, eff_cfg, quant_mode);
        if (eff_cfg.noise_min_area > 0) {
            RegularizeLabelsSpatial(img, field, quant_mode);
            const bool contrast_denoise =
                (quant_mode == TraceMode::Illustration || quant_mode == TraceMode::Photo ||
                 (quant_mode == TraceMode::Grayscale && img.is_continuous_tone));
            DenoiseRegions(img, field, eff_cfg.noise_min_area, is_gray, contrast_denoise);
        }

        if (eff_cfg.create_strokes) {
            std::vector<uint8_t> claimed;
            strokes = ExtractCenterlines(img, field, eff_cfg, claimed);
        }

        if (eff_cfg.create_fills) {
            map = BuildCrackPlanarMap(img, field, eff_cfg, quant_mode);
            if (eff_cfg.refine_face_colors) { RefineFacePaints(img, map, eff_cfg, resolved_mode); }
        }
    }

    // Stage 3 & 4: Junction Analysis, DP Optimal Bézier Fitting & Differentiable Analytical Polish
    int num_regions = 0;
    if (eff_cfg.create_fills && !map.faces.empty()) {
        for (const auto& f : map.faces)
            if (!f.is_transparent && !f.is_ignored) ++num_regions;

        if (!pixel_art_exact) { AnalyzeAndRefineJunctions(img, map); }
        FitPlanarCurves(img, map, fit_style);

        // Safety guard: if fitted anchor count exceeds max_anchors, re-fit with relaxed tolerance
        int total_anchors = 0;
        for (const auto& ch : map.chains) total_anchors += static_cast<int>(ch.curves.size());
        if (total_anchors > eff_cfg.max_anchors) {
            FitStyle relaxed        = fit_style;
            const double ratio      = static_cast<double>(total_anchors) / eff_cfg.max_anchors;
            relaxed.tol             = std::min(4.0, fit_style.tol * std::max(1.5, ratio));
            relaxed.analytic_polish = false;
            FitPlanarCurves(img, map, relaxed);
        } else if (fit_style.analytic_polish) {
            PolishPlanarCurves(img, map, fit_style);
        }
    }

    // Stage 5: Composition (Abutting 水密法 vs Overlapping 覆盖叠层法) + Alpha Layer
    SvgScene scene;
    if (!eff_cfg.create_fills) {
        scene.width  = img.width;
        scene.height = img.height;
        for (const auto& sp : strokes) {
            SvgShape sh;
            sh.paint        = sp.paint;
            sh.is_stroke    = true;
            sh.stroke_width = sp.width;
            sh.square_caps  = sp.square_caps;
            sh.subpaths.push_back(sp.curves);
            scene.shapes.push_back(std::move(sh));
        }
        scene.empty = scene.shapes.empty();
    } else if (eff_cfg.method == TraceMethod::Overlapping) {
        scene = ComposeOverlapping(img, map, strokes, eff_cfg);
    } else {
        scene = ComposeAbutting(img, map, strokes, eff_cfg);
    }

    if (eff_cfg.preserve_alpha) { ComposeAlphaLayer(img, scene, eff_cfg); }

    if (work_scaled) { RescaleScene(scene, orig_w, orig_h); }

    // Stage 6: Serialize SVG & Optional Diagnostics
    res.svg = WriteSvg(scene);
    PopulateResultStats(scene, num_regions, res);

    if (config.compute_quality) {
        res.quality = MaybeEvaluateQuality(
            work_scaled ? BuildQualityRefImage(input, config.preserve_alpha) : img, res.svg);
    }

    return finish(std::move(res));
}

} // namespace neroued::vectorizer::detail
