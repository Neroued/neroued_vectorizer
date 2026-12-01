#pragma once

/// \file result.h
/// \brief Output types, 8-bit sRGB palette colors, and optional quality diagnostics.

#include <neroued/vectorizer/config.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace neroued::vectorizer {

/// Encoded 8-bit sRGB color matching SVG hex notation (#rrggbb).
struct Rgb {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;

    constexpr bool operator==(const Rgb&) const = default;

    std::string ToHex() const {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", r, g, b);
        return std::string(buf);
    }
};

/// Optional perceptual metrics computed by rasterizing the serialized SVG against the source image.
struct QualityMetrics {
    bool computed                  = false; ///< True when compute_quality was enabled.
    double mean_delta_e            = 0.0;   ///< Mean 100*OKLab error over black/white backgrounds.
    double p95_delta_e             = 0.0;   ///< 95th percentile 100*OKLab error.
    double p99_delta_e             = 0.0;   ///< 99th percentile 100*OKLab error.
    double max_delta_e             = 0.0;   ///< Maximum 100*OKLab error.
    double edge_delta_e            = 0.0;   ///< Gradient-weighted 100*OKLab error along edges.
    double max_alpha_error         = 0.0;   ///< Maximum alpha channel error in [0, 1].
    double half_scale_mean_delta_e = 0.0;   ///< Mean 100*OKLab error at half resolution.
    double half_scale_p95_delta_e  = 0.0;   ///< 95th percentile 100*OKLab error at half resolution.
};

/// Output of the raster-to-SVG vectorization pipeline.
struct VectorizerResult {
    std::string svg; ///< Complete standalone SVG document.
    int width                   = 0;
    int height                  = 0;
    TraceMode resolved_mode     = TraceMode::Auto;
    TraceMethod resolved_method = TraceMethod::Overlapping;
    int num_shapes              = 0; ///< Filled shapes emitted (excluding seam strokes/mask).
    int num_strokes             = 0; ///< Centerline stroke paths emitted.
    int num_anchors             = 0; ///< Total Bézier anchor count in main shapes & strokes.
    int num_regions             = 0; ///< Connected planar regions before composition.
    int num_gradients           = 0; ///< Unique linear/radial gradients in <defs>.
    int num_primitives          = 0; ///< Shapes recognized as exact geometric primitives.
    int resolved_num_colors     = 0; ///< Distinct colors in palette.
    std::vector<Rgb> palette;        ///< Distinct paint colors in 8-bit sRGB.
    bool uses_alpha_mask = false;    ///< Whether SVG output uses a luminance <mask>.
    double elapsed_ms    = 0.0;      ///< End-to-end C++ pipeline duration in milliseconds.
    QualityMetrics quality;          ///< Populated when config.compute_quality == true.
};

} // namespace neroued::vectorizer
