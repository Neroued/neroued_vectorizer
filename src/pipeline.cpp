#include "pipeline.h"

#include "detail/types.h"

#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/logging.h>

#include <algorithm>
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
}

bool IsImageStrictlyGrayscale(const ImageData& img) {
    int total = 0, chrom = 0;
    for (int y = 0; y < img.height; ++y) {
        const auto* row = img.rgba8.ptr<cv::Vec4b>(y);
        for (int x = 0; x < img.width; ++x) {
            if (row[x][3] < 16) continue;
            ++total;
            const int hi = std::max({row[x][0], row[x][1], row[x][2]});
            const int lo = std::min({row[x][0], row[x][1], row[x][2]});
            if (hi - lo > 3) ++chrom;
        }
    }
    return total > 0 && chrom <= std::max(2, total / 500);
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
        res.palette.emplace_back(::neroued::vectorizer::SrgbToLinear(static_cast<float>(c[0])),
                                 ::neroued::vectorizer::SrgbToLinear(static_cast<float>(c[1])),
                                 ::neroued::vectorizer::SrgbToLinear(static_cast<float>(c[2])));
    }
}

} // namespace

VectorizerResult RunPipeline(const cv::Mat& input, const VectorizerConfig& config) {
    ValidateConfig(config);

    // Stage 0: Input normalization, color analysis & adaptive pre-filtering
    ImageData img = NormalizeAndAnalyze(input, config);

    VectorizerResult res;
    res.width           = img.width;
    res.height          = img.height;
    res.resolved_method = config.method;

    // Resolve TraceMode
    TraceMode resolved_mode = config.mode;
    if (resolved_mode == TraceMode::Auto) {
        if (img.is_continuous_tone) {
            resolved_mode = TraceMode::Photo;
        } else if (IsImageStrictlyGrayscale(img)) {
            resolved_mode = TraceMode::Grayscale;
        } else if (img.flat_fraction >= 0.72) {
            resolved_mode = TraceMode::FlatGraphic;
        } else {
            resolved_mode = TraceMode::Illustration;
        }
    }
    res.resolved_mode = resolved_mode;

    // Empty / fully transparent fast path
    if (img.empty) {
        SvgScene empty_scene;
        empty_scene.width  = img.width;
        empty_scene.height = img.height;
        empty_scene.empty  = true;
        res.svg_content    = WriteSvg(empty_scene);
        if (config.compute_quality) res.quality = EvaluateSvgQuality(img, res.svg_content);
        return res;
    }

    // Uniform solid color fast path (e.g. solid swatch or solid RGB + alpha gradient!)
    {
        SvgScene solid_scene;
        if (!config.create_strokes && TryUniformSolidScene(img, config, solid_scene)) {
            res.svg_content = WriteSvg(solid_scene);
            PopulateResultStats(solid_scene, solid_scene.empty ? 0 : 1, res);
            if (config.compute_quality) res.quality = EvaluateSvgQuality(img, res.svg_content);
            return res;
        }
    }

    const FitStyle fit_style = BuildFitStyle(config);

    // Effective configuration adjustments for LineArt mode
    VectorizerConfig eff_cfg = config;
    if (resolved_mode == TraceMode::LineArt) { eff_cfg.create_strokes = true; }

    // Track A: Continuous Multi-Class Subpixel Soft-Unmix (Flat logos, icons, clean AA art)
    // Eligible when mode is FlatGraphic (or Auto on flat art), palette is Auto, fills enabled,
    // no strokes requested, and no strong smooth gradient covers the image.
    const bool allow_soft_unmix =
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
        // Check if image actually contains a prominent smooth gradient first when detect_gradients
        // is on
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
            DenoiseRegions(img, field, eff_cfg.noise_min_area, is_gray);
        }

        // Optional centerline stroke extraction (for LineArt / TechnicalDrawing / mixed
        // fills+strokes)
        if (eff_cfg.create_strokes) {
            std::vector<uint8_t> claimed;
            strokes = ExtractCenterlines(img, field, eff_cfg, claimed);
        }

        if (eff_cfg.create_fills) { map = BuildCrackPlanarMap(img, field, eff_cfg, quant_mode); }
    }

    // Stage 3 & 4: Junction Analysis, DP Optimal Bézier Fitting & Differentiable Analytical Polish
    int num_regions = 0;
    if (eff_cfg.create_fills && !map.faces.empty()) {
        for (const auto& f : map.faces)
            if (!f.is_transparent && !f.is_ignored) ++num_regions;

        AnalyzeAndRefineJunctions(img, map);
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

    // Stage 6: Serialize SVG & Optional Diagnostics
    res.svg_content = WriteSvg(scene);
    PopulateResultStats(scene, num_regions, res);

    if (config.compute_quality) { res.quality = EvaluateSvgQuality(img, res.svg_content); }

    return res;
}

} // namespace neroued::vectorizer::detail
