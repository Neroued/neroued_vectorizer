#pragma once

/// \file config.h
/// \brief Configuration options and presets for the raster-to-SVG vectorization engine.

#include <string>

namespace neroued::vectorizer {

/// High-level tracing mode controlling the segmentation and geometry strategy.
enum class TraceMode {
    Auto,          ///< Automatically classifies flat graphic, illustration, or photo.
    FlatGraphic,   ///< Continuous multi-class subpixel unmixing for logos, icons, and flat art.
    Illustration,  ///< Gradient-aware perceptual palette tracing for illustrations and posters.
    Photo,         ///< Edge-preserving smoothing + smooth-contour full-tone tracing for photos.
    Grayscale,     ///< Perceptual luminance quantization with optional grayscale gradients.
    BlackAndWhite, ///< Local-paper-aware luminance thresholding for ink and high-contrast art.
    LineArt,       ///< Centerline extraction with subpixel ink-centroid widths for sketches/CAD.
};

/// Composition topology for adjacent color regions.
enum class TraceMethod {
    Auto,        ///< Automatically selects Overlapping for flat/illustration/photo and Abutting for
                 ///< B&W/line-art.
    Abutting,    ///< Watertight planar partition: adjacent shapes share exact Bézier boundaries.
    Overlapping, ///< Layered stacking: outer shapes fill enclosed holes solid; siblings overlap
                 ///< cleanly.
};

/// Seam mitigation strategy for Abutting mode in independent-AA SVG renderers.
enum class SeamStrategy {
    None,               ///< Pure geometric abutting paths with zero extra elements.
    ClippedSeamStrokes, ///< Exact-Bézier under-strokes along interior shared edges, clipped to
                        ///< opaque silhouette.
    MicroOverlap,       ///< Subpixel analytic normal offset on lower shared interior curves.
};

/// Color palette selection strategy (for Illustration / Photo / Auto modes).
enum class PaletteMode {
    Auto, ///< Exact flat colors (+ rare salient colors) on flat art; adaptive full-tone on photos.
    Limited,  ///< Fixed upper bound of max_colors via OKLab-Otsu divisive clustering + Lloyd
              ///< refinement.
    FullTone, ///< Dense tone representation controlled by color_detail [0, 100] with noise-split
              ///< merging.
};

/// Built-in presets matching common vectorization workflows.
enum class TracePreset {
    Auto,
    FlatLogo,
    Illustration,
    HighFidelityPhoto,
    LowFidelityPhoto,
    Colors3,
    Colors6,
    Colors16,
    ShadesOfGray,
    BlackAndWhiteLogo,
    TechnicalDrawing,
    LineArt,
};

/// Complete configuration for the raster-to-SVG vectorization pipeline.
struct VectorizerConfig {
    // ── Mode & Topology ──────────────────────────────────────────────────────
    TraceMode mode             = TraceMode::Auto;
    TraceMethod method         = TraceMethod::Auto;
    SeamStrategy seam_strategy = SeamStrategy::ClippedSeamStrokes;

    // ── Color & Tone ─────────────────────────────────────────────────────────
    PaletteMode palette = PaletteMode::Auto;
    int max_colors      = 16;   ///< Target color count for Limited/Grayscale, in [2, 256].
    double color_detail = 85.0; ///< Detail level for Auto/FullTone, in [0, 100].
    int threshold       = 128;  ///< Luminance threshold for BlackAndWhite, in [0, 255].

    // ── Geometry & Denoising ─────────────────────────────────────────────────
    double path_fidelity = 60.0; ///< Curve fitting tightness [0, 100] (higher = tighter).
    double corners       = 65.0; ///< Sharp-corner sensitivity [0, 100] (higher = more corners).
    int noise_min_area   = 8;    ///< Minimum connected component area (px^2) to keep, >= 0.

    // ── Advanced Features ────────────────────────────────────────────────────
    bool detect_gradients =
        true; ///< Extract linear and elliptical radial gradients before quantization.
    bool detect_shapes =
        false; ///< Snap clean closed loops to exact circles/ellipses/rects/polygons.
    bool snap_curves_to_lines =
        false; ///< Straighten nearly-linear spans, circular arcs, and H/V lines.
    bool create_fills       = true;  ///< Emit filled area shapes.
    bool create_strokes     = false; ///< Extract thin features as stroked centerlines.
    double max_stroke_width = 10.0;  ///< Maximum feature width (px) traced as a centerline stroke.
    bool preserve_alpha     = true;  ///< Preserve transparency (cutout AA, opacity, or alpha mask).
    bool ignore_background  = false; ///< Omit background regions touching the image border.
    bool auto_grouping = true; ///< Emit nested <g> groups reflecting visual containment hierarchy.
    bool analytic_polish = true; ///< Refine shared Bézier curves against analytical pixel coverage.
    bool refine_face_colors =
        true; ///< Post-topology per-face local color polish and face-level smooth gradient upgrade.
    int max_working_dim = 0;  ///< Working long-edge cap: 0 = auto (1280 photo/art, 2048 logo), >0 =
                              ///< explicit, <0 = off.
    int max_threads      = 0; ///< Worker thread limit: 0 = auto hardware concurrency.
    bool compute_quality = false;   ///< Render final SVG via LunaSVG to populate QualityMetrics.
    int max_anchors      = 2000000; ///< Memory/complexity safety guard on total Bézier anchors.

    bool operator==(const VectorizerConfig&) const = default;

    /// Construct a configuration from a built-in preset.
    static VectorizerConfig FromPreset(TracePreset preset);

    /// Construct a configuration from a case-insensitive preset name (e.g. "flat_logo", "High
    /// Fidelity Photo").
    static VectorizerConfig FromPresetName(const std::string& name);
};

} // namespace neroued::vectorizer
