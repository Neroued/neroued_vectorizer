#pragma once

/// \file result.h
/// \brief Result types and optional render-based quality diagnostics.

#include <neroued/vectorizer/color.h>
#include <neroued/vectorizer/config.h>

#include <string>
#include <vector>

namespace neroued::vectorizer {

/// Optional perceptual metrics computed by rasterizing the serialized SVG against the source image.
struct QualityMetrics {
    bool computed                  = false; ///< True when compute_quality was enabled.
    double mean_delta_e            = 0.0;   ///< Mean 100*OKLab error over black/white backgrounds.
    double p95_delta_e             = 0.0;   ///< 95th percentile 100*OKLab error.
    double p99_delta_e             = 0.0;   ///< 99th percentile 100*OKLab error.
    double max_delta_e             = 0.0;   ///< Maximum 100*OKLab error.
    double edge_delta_e            = 0.0; ///< Gradient-weighted 100*OKLab error along image edges.
    double max_alpha_error         = 0.0; ///< Maximum alpha channel error in [0, 1].
    double half_scale_mean_delta_e = 0.0; ///< Mean 100*OKLab error at half resolution.
    double half_scale_p95_delta_e  = 0.0; ///< 95th percentile 100*OKLab error at half resolution.
};

/// Output of the V3 raster-to-SVG vectorization pipeline.
struct VectorizerResult {
    std::string svg_content;         ///< Complete standalone SVG document.
    int width                   = 0; ///< Source image width in pixels.
    int height                  = 0; ///< Source image height in pixels.
    TraceMode resolved_mode     = TraceMode::Auto;
    TraceMethod resolved_method = TraceMethod::Abutting;
    int num_shapes              = 0; ///< Filled shapes emitted (excluding seam strokes/mask).
    int num_strokes             = 0; ///< Centerline stroke paths emitted.
    int num_anchors             = 0; ///< Total Bézier anchor count in main shapes & strokes.
    int num_regions             = 0; ///< Connected planar regions before composition.
    int num_gradients           = 0; ///< Number of unique linear/radial gradients in <defs>.
    int num_primitives          = 0; ///< Shapes recognized as exact geometric primitives.
    int resolved_num_colors     = 0; ///< Distinct colors in palette.
    std::vector<Rgb> palette;        ///< Distinct paint colors in linear sRGB.
    bool uses_alpha_mask = false;    ///< Whether SVG output uses a luminance <mask>.
    QualityMetrics quality;          ///< Populated when config.compute_quality == true.
};

} // namespace neroued::vectorizer
