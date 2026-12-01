#pragma once

/// \file types.h
/// \brief Unified internal data model for the V3 vectorization pipeline.

#include "detail/color_space.h"

#include <neroued/vectorizer/config.h>
#include <neroued/vectorizer/result.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace neroued::vectorizer::detail {

using Point = cv::Point2d;
using Vec2  = cv::Point2d;

constexpr int kTransparentLabel = -1;

// ── Geometry Helpers ─────────────────────────────────────────────────────────

inline double Cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }

inline double NormSq(Vec2 v) { return v.x * v.x + v.y * v.y; }

inline double Norm(Vec2 v) { return std::hypot(v.x, v.y); }

inline double Dist(Point a, Point b) { return std::hypot(a.x - b.x, a.y - b.y); }

inline Vec2 UnitVec(Vec2 v) {
    const double len = Norm(v);
    return len > 1e-12 ? Vec2(v.x / len, v.y / len) : Vec2(1.0, 0.0);
}

inline double PointToSegmentDist(Point p, Point a, Point b) {
    const Vec2 ab  = b - a;
    const double l = NormSq(ab);
    if (l <= 1e-24) return Dist(p, a);
    const double t = std::clamp((p - a).dot(ab) / l, 0.0, 1.0);
    return Dist(p, a + ab * t);
}

inline double PolylineSignedArea(const std::vector<Point>& pts) {
    if (pts.size() < 3) return 0.0;
    double area = 0.0;
    for (size_t i = 0; i < pts.size(); ++i) area += Cross(pts[i], pts[(i + 1) % pts.size()]);
    return 0.5 * area;
}

inline bool SegmentsProperlyIntersect(Point a, Point b, Point c, Point d) {
    if (std::max(a.x, b.x) < std::min(c.x, d.x) - 1e-9 ||
        std::max(c.x, d.x) < std::min(a.x, b.x) - 1e-9 ||
        std::max(a.y, b.y) < std::min(c.y, d.y) - 1e-9 ||
        std::max(c.y, d.y) < std::min(a.y, b.y) - 1e-9) {
        return false;
    }
    const double o1       = Cross(b - a, c - a);
    const double o2       = Cross(b - a, d - a);
    const double o3       = Cross(d - c, a - c);
    const double o4       = Cross(d - c, b - c);
    constexpr double kEps = 1e-7;
    return ((o1 > kEps && o2 < -kEps) || (o1 < -kEps && o2 > kEps)) &&
           ((o3 > kEps && o4 < -kEps) || (o3 < -kEps && o4 > kEps));
}

inline bool PolylineSelfIntersects(const std::vector<Point>& pts, bool closed) {
    const size_t n = pts.size();
    if (n < 4) return false;
    const size_t m = closed ? n : (n - 1);
    for (size_t i = 0; i < m; ++i) {
        const Point& a = pts[i];
        const Point& b = pts[(i + 1) % n];
        for (size_t j = i + 2; j < m; ++j) {
            if (closed && i == 0 && j == m - 1) continue;
            if (SegmentsProperlyIntersect(a, b, pts[j], pts[(j + 1) % n])) return true;
        }
    }
    return false;
}

// ── Cubic Bézier ─────────────────────────────────────────────────────────────

struct Cubic {
    Point p0, p1, p2, p3;
    bool is_line = false;

    Point At(double t) const {
        if (is_line) return p0 + (p3 - p0) * t;
        const double u = 1.0 - t;
        return p0 * (u * u * u) + p1 * (3.0 * u * u * t) + p2 * (3.0 * u * t * t) +
               p3 * (t * t * t);
    }

    Vec2 Deriv(double t) const {
        if (is_line) return p3 - p0;
        const double u = 1.0 - t;
        return (p1 - p0) * (3.0 * u * u) + (p2 - p1) * (6.0 * u * t) + (p3 - p2) * (3.0 * t * t);
    }

    Vec2 SecondDeriv(double t) const {
        if (is_line) return {0.0, 0.0};
        const double u = 1.0 - t;
        return (p2 - p1 * 2.0 + p0) * (6.0 * u) + (p3 - p2 * 2.0 + p1) * (6.0 * t);
    }

    Cubic Reversed() const { return {p3, p2, p1, p0, is_line}; }

    /// Exact signed area contribution about origin (shoelace / Green's theorem).
    double SignedAreaAbout(Point origin) const {
        const Point a = p0 - origin;
        const Point b = p1 - origin;
        const Point c = p2 - origin;
        const Point d = p3 - origin;
        if (is_line) return 0.5 * Cross(a, d);
        return (6.0 * Cross(a, b) + 3.0 * Cross(a, c) + Cross(a, d) + 3.0 * Cross(b, c) +
                3.0 * Cross(b, d) + 6.0 * Cross(c, d)) /
               20.0;
    }

    static Cubic MakeLine(Point a, Point b) {
        return {a, a + (b - a) / 3.0, a + (b - a) * (2.0 / 3.0), b, true};
    }
};

inline double SignedLoopArea(const std::vector<Cubic>& segs) {
    if (segs.empty()) return 0.0;
    const Point origin = segs.front().p0;
    double area        = 0.0;
    for (const auto& c : segs) area += c.SignedAreaAbout(origin);
    return area;
}

inline std::vector<Cubic> ReverseCubics(std::vector<Cubic> segs) {
    std::reverse(segs.begin(), segs.end());
    for (auto& c : segs) c = c.Reversed();
    return segs;
}

// ── Geometric Primitives ─────────────────────────────────────────────────────

enum class PrimitiveKind { None, Circle, Ellipse, Rectangle, RoundedRect, RegularPolygon };

struct PrimitiveShape {
    PrimitiveKind kind = PrimitiveKind::None;
    Point center{};
    double width    = 0.0; // full width (or 2*rx for ellipse/circle)
    double height   = 0.0; // full height (or 2*ry for ellipse/circle)
    double radius   = 0.0; // corner radius for RoundedRect, or circumradius for RegularPolygon
    double rotation = 0.0; // radians (clockwise in screen y-down coords)
    int sides       = 0;   // for RegularPolygon

    bool Valid() const { return kind != PrimitiveKind::None; }

    std::vector<Cubic> ToCubics(bool clockwise = true) const;
};

// ── Paint (Solid, Linear Gradient, Elliptical Radial Gradient) ───────────────

enum class PaintKind { Solid, LinearGradient, RadialGradient };

struct GradientStop {
    double offset = 0.0;
    Color3 color{}; // encoded sRGB [0, 1]
    double opacity = 1.0;
};

struct Paint {
    PaintKind kind = PaintKind::Solid;
    std::vector<GradientStop> stops{{0.0, Color3(0.0, 0.0, 0.0), 1.0}};
    Point origin{};
    Point axis{1.0, 0.0};  // Linear: end - origin
    Point radii{1.0, 1.0}; // Radial: rx, ry
    double angle = 0.0;    // Radial: rotation in radians
    Point focal{0.0, 0.0}; // Radial: normalized focal point inside unit circle (|focal| < 1)

    static Paint MakeSolid(Color3 srgb, double opacity = 1.0) {
        Paint p;
        p.kind  = PaintKind::Solid;
        p.stops = {{0.0, srgb, std::clamp(opacity, 0.0, 1.0)}};
        return p;
    }

    static Paint MakeSolidU8(uint8_t r, uint8_t g, uint8_t b, double opacity = 1.0) {
        return MakeSolid({r / 255.0, g / 255.0, b / 255.0}, opacity);
    }

    bool IsSolid() const { return kind == PaintKind::Solid || stops.size() <= 1; }

    bool IsFullyTransparent() const {
        for (const auto& s : stops)
            if (s.opacity > 1e-6) return false;
        return true;
    }

    bool HasUniformOpacity() const {
        if (stops.empty()) return true;
        const double a0 = stops.front().opacity;
        for (const auto& s : stops)
            if (std::abs(s.opacity - a0) > 1e-4) return false;
        return true;
    }

    double Coordinate(Point p) const {
        const Vec2 d = p - origin;
        if (kind == PaintKind::LinearGradient) {
            const double len2 = NormSq(axis);
            return len2 > 1e-20 ? d.dot(axis) / len2 : 0.0;
        }
        if (kind == PaintKind::RadialGradient) {
            const double c = std::cos(angle), s = std::sin(angle);
            const double lx = (c * d.x + s * d.y) / std::max(radii.x, 1e-6);
            const double ly = (-s * d.x + c * d.y) / std::max(radii.y, 1e-6);
            const double f2 = focal.x * focal.x + focal.y * focal.y;
            if (f2 <= 1e-12) return std::hypot(lx, ly);
            const double qx   = lx - focal.x;
            const double qy   = ly - focal.y;
            const double a_cf = std::max(1e-6, 1.0 - f2);
            const double b_cf = qx * focal.x + qy * focal.y;
            const double c_cf = qx * qx + qy * qy;
            return (b_cf + std::sqrt(std::max(0.0, b_cf * b_cf + a_cf * c_cf))) / a_cf;
        }
        return 0.0;
    }

    Color4 At(Point p) const {
        if (stops.empty()) return {0.0, 0.0, 0.0, 0.0};
        if (IsSolid()) {
            const auto& s = stops.front();
            return {s.color[0], s.color[1], s.color[2], s.opacity};
        }
        const double t = Coordinate(p);
        if (t <= stops.front().offset) {
            const auto& s = stops.front();
            return {s.color[0], s.color[1], s.color[2], s.opacity};
        }
        for (size_t i = 1; i < stops.size(); ++i) {
            if (t <= stops[i].offset) {
                const auto& a   = stops[i - 1];
                const auto& b   = stops[i];
                const double dt = b.offset - a.offset;
                const double u  = dt > 1e-12 ? std::clamp((t - a.offset) / dt, 0.0, 1.0) : 1.0;
                const Color3 c  = a.color * (1.0 - u) + b.color * u;
                const double al = a.opacity * (1.0 - u) + b.opacity * u;
                return {c[0], c[1], c[2], al};
            }
        }
        const auto& s = stops.back();
        return {s.color[0], s.color[1], s.color[2], s.opacity};
    }

    Premul4 PremulAt(Point p) const { return ToPremul(At(p)); }

    Color3 RepresentativeColor() const {
        if (stops.empty()) return {0.0, 0.0, 0.0};
        if (IsSolid()) return stops.front().color;
        const auto c = At(origin + axis * 0.5);
        return {c[0], c[1], c[2]};
    }
};

// ── Image Representation & Preprocessing Output ──────────────────────────────

enum class AlphaKind { Opaque, CutoutAA, Translucent };

enum class ImageProfile {
    FlatLogo,
    GradientHybrid,
    Illustration,
    Photo,
    BlackAndWhite,
    UpscaledPixelArt,
};

struct ImageData {
    int width            = 0;
    int height           = 0;
    bool empty           = true;
    AlphaKind alpha_kind = AlphaKind::Opaque;
    double alpha_min     = 1.0;
    double alpha_max     = 0.0;

    cv::Mat rgba;       // CV_32FC4: original straight encoded sRGB [0,1], RGB=0 when alpha==0
    cv::Mat rgba8;      // CV_8UC4: original 8-bit RGBA [0,255]
    cv::Mat work_rgba;  // CV_32FC4: deblocked (+ bilateral for photo/art) for segmentation
    cv::Mat work_rgba8; // CV_8UC4: corresponding 8-bit working view

    bool is_jpeg_blocked    = false;
    bool is_continuous_tone = false;
    bool is_grayscale       = false;
    bool has_binary_cutout  = false;
    double flat_fraction    = 0.0;
    double smooth_fraction  = 0.0;
    double color_rms_16     = 0.0;
    int pixel_block_size    = 1;
    ImageProfile profile    = ImageProfile::Illustration;
    std::vector<uint8_t> own_mask; // 1 = pure non-blend pixel, 0 = blend or transparent

    Color4 PixelAt(int x, int y) const {
        const auto p = rgba.at<cv::Vec4f>(y, x);
        return {p[0], p[1], p[2], p[3]};
    }

    Color4 Pixel(int idx) const { return PixelAt(idx % width, idx / width); }

    Color4 WorkPixelAt(int x, int y) const {
        const auto p = work_rgba.at<cv::Vec4f>(y, x);
        return {p[0], p[1], p[2], p[3]};
    }

    Color4 WorkPixel(int idx) const { return WorkPixelAt(idx % width, idx / width); }
};

// ── Segmentation / Soft Unmix Output ─────────────────────────────────────────

struct LabelField {
    int width  = 0;
    int height = 0;
    std::vector<int> labels;                // w*h, palette/gradient index or kTransparentLabel (-1)
    std::vector<Paint> paints;              // one Paint per label id (solid or gradient)
    std::vector<uint8_t> is_rare_label;     // 1 = preserved salient rare color
    std::vector<uint8_t> is_gradient_label; // 1 = gradient region
    std::vector<uint8_t> blended_cut_edge;  // w*h: 1 = semi-transparent cut-edge pixel
    std::array<double, 2> bw_tones{1.0, 0.0}; // [white_luma, black_luma] in [0,1] for B&W
};

/// Compact per-pixel sparse class weights (up to 3 active classes per pixel, 16 bytes/pixel).
struct SoftMix {
    std::array<int8_t, 3> cls{-1, -1, -1};
    uint8_t n = 0;
    std::array<float, 3> w{0.0f, 0.0f, 0.0f};

    void SetSingle(int c) {
        n      = 1;
        cls[0] = static_cast<int8_t>(c);
        cls[1] = -1;
        cls[2] = -1;
        w[0]   = 1.0f;
        w[1]   = 0.0f;
        w[2]   = 0.0f;
    }

    float WeightOf(int c) const {
        for (uint8_t k = 0; k < n; ++k) {
            if (cls[k] == c) return w[k];
        }
        return 0.0f;
    }
};

struct SoftField {
    int width             = 0;
    int height            = 0;
    int num_classes       = 0;
    int transparent_class = -1; // index of transparent class if present
    bool linear_blend     = false;
    bool is_aliased       = false;
    std::vector<Paint> class_paints; // size = num_classes
    std::vector<SoftMix> mix;        // w*h compact sparse top-3 weights
    std::vector<int> dominant;       // w*h argmax class (or kTransparentLabel)

    float Weight(int c, size_t idx) const { return mix[idx].WeightOf(c); }
};

// ── Planar Topology (Half-Edge / DCEL) ───────────────────────────────────────

enum class EdgeClass { Hard, CrispAA, SmoothContour };

struct BoundaryChain {
    int id               = -1;
    int left_face        = -1; // face to left of forward walk (y-down screen coords)
    int right_face       = -1; // face to right of forward walk
    int start_junction   = -1; // -1 if closed loop
    int end_junction     = -1; // -1 if closed loop
    bool closed          = false;
    bool on_border       = false;
    EdgeClass edge_class = EdgeClass::CrispAA;

    std::vector<cv::Point> grid;    // integer pixel corners (from crack graph)
    std::vector<Point> samples;     // subpixel positioned polyline
    std::vector<Cubic> curves;      // canonical fitted cubics (start -> end)
    std::vector<uint8_t> is_corner; // per anchor corner flag
    PrimitiveShape primitive;       // exact recognized primitive if closed & unsplit
};

struct Junction {
    int id = -1;
    cv::Point grid_pos{};
    Point pos{};
    bool on_border = false;
    // Incident chains sorted CCW by outgoing direction: (chain_id, is_chain_end)
    std::vector<std::pair<int, bool>> incident;
    int t_bar_a       = -1; // index into incident if T-junction
    int t_bar_b       = -1;
    int occluder_face = -1; // face whose boundary continues across T-bar
    int occluded_face = -1; // face whose boundary terminates at T-stem
};

struct ArcRef {
    int chain     = -1;
    bool reversed = false;
};

struct Ring {
    std::vector<ArcRef> arcs;
    bool is_hole       = false;
    double signed_area = 0.0;
};

struct Face {
    int id              = -1;
    int label           = -1;
    bool is_transparent = false;
    bool is_ignored     = false;
    int pixel_count     = 0;
    cv::Rect bounds{};
    Paint paint;
    std::vector<Ring> rings; // rings[0] = outer, rings[1..] = holes
    int parent_face = -1;    // enclosing face if strictly inside a hole
};

struct PlanarMap {
    int width  = 0;
    int height = 0;
    std::vector<Junction> junctions;
    std::vector<BoundaryChain> chains;
    std::vector<Face> faces;
    std::vector<int> face_map; // w*h, face id per pixel
};

// ── Centerline Strokes ───────────────────────────────────────────────────────

struct StrokePath {
    std::vector<Cubic> curves;
    bool closed = false;
    Paint paint;
    double width     = 1.0;
    bool square_caps = false;
    int pixel_count  = 0;
};

// ── Final SVG Scene ──────────────────────────────────────────────────────────

struct SvgShape {
    int face_id      = -1;
    int parent_shape = -1; // index into SvgScene::shapes for semantic <g> nesting
    Paint paint;
    std::vector<std::vector<Cubic>> subpaths;
    bool is_stroke      = false;
    double stroke_width = 0.0;
    bool square_caps    = false;
    double opacity      = 1.0;
    PrimitiveShape primitive;
};

struct SvgScene {
    int width            = 0;
    int height           = 0;
    bool empty           = false;
    bool uses_alpha_mask = false;
    Paint background_paint;
    bool has_background = false;
    std::vector<SvgShape> seam_strokes;
    std::vector<std::vector<Cubic>> opaque_clip;
    std::vector<SvgShape> shapes;
    std::vector<SvgShape> alpha_mask_shapes;
};

// ── Fitting Style Parameters ─────────────────────────────────────────────────

struct FitStyle {
    double tol           = 0.25; // geometric error tolerance (px)
    double corner_deg    = 55.0; // turning angle threshold (degrees)
    double sigma         = 0.45; // light smoothing sigma (px)
    double line_tol      = 0.20; // line snapping tolerance (px)
    double circle_tol    = 0.22; // circle/arc snapping tolerance (px)
    bool snap_lines      = true;
    bool snap_arcs       = false;
    bool snap_upright    = false;
    bool restore_corners = true;
    bool detect_shapes   = false;
    bool analytic_polish = true;
};

FitStyle BuildFitStyle(const VectorizerConfig& config);

// ── Pipeline Stage Declarations ──────────────────────────────────────────────

// Preprocess
ImageData NormalizeAndAnalyze(const cv::Mat& input, const VectorizerConfig& config);
int DetectUpscaledPixelArt(const cv::Mat& bgr_or_bgra, int* out_phase_x = nullptr,
                           int* out_phase_y = nullptr);
bool DeblockJpeg(const cv::Mat& src_rgba8, cv::Mat& dst_rgba8, int strength_level);
cv::Mat BilateralSmooth(const cv::Mat& src_rgba8, int passes = 3, double color_sigma = 20.0);
cv::Mat BilateralSmoothMultiscale(const cv::Mat& src_rgba8, double color_sigma = 20.0,
                                  bool strong = false);
cv::Mat DeringJpegChroma(const cv::Mat& src_rgba8);
std::vector<uint8_t> ComputeOwnColorMask(const cv::Mat& rgba8,
                                         const std::vector<uint8_t>* mask = nullptr);
cv::Mat NormalizePaperIllumination(const cv::Mat& src_rgba8);

// Paint: Gradients, Quantization, Edge Settling, Soft Unmix
struct GradientExtraction {
    std::vector<int> pixel_gradient; // w*h, index into gradients or -1
    std::vector<Paint> gradients;
};

GradientExtraction ExtractGradients(const ImageData& img, const VectorizerConfig& config,
                                    bool grayscale);
void SettleGradientEdges(const ImageData& img, GradientExtraction& grad, LabelField& labels,
                         bool grayscale);
LabelField QuantizeImage(const ImageData& img, const VectorizerConfig& config,
                         const GradientExtraction* grads, TraceMode resolved_mode);
void SettleCutEdgesAndBlends(const ImageData& img, LabelField& field,
                             const VectorizerConfig& config, TraceMode resolved_mode);
void RegularizeLabelsSpatial(const ImageData& img, LabelField& field, TraceMode resolved_mode);
void DenoiseRegions(const ImageData& img, LabelField& field, int min_area, bool grayscale,
                    bool contrast_aware = true);
bool TrySoftUnmix(const ImageData& img, const VectorizerConfig& config, SoftField& out);

// Topology
PlanarMap BuildCrackPlanarMap(const ImageData& img, const LabelField& field,
                              const VectorizerConfig& config, TraceMode resolved_mode);
PlanarMap BuildSoftPlanarMap(const ImageData& img, const SoftField& field,
                             const VectorizerConfig& config);
void AnalyzeAndRefineJunctions(const ImageData& img, PlanarMap& map);
void RefineFacePaints(const ImageData& img, PlanarMap& map, const VectorizerConfig& config,
                      TraceMode resolved_mode);

// Geometry
std::vector<Point> FlattenCubic(const Cubic& c, double tolerance = 0.02);
std::vector<Point> FlattenChain(const std::vector<Cubic>& segs, double tolerance = 0.02);
std::vector<Cubic> FitPolylineToCubics(const std::vector<Point>& pts, bool closed,
                                       const FitStyle& style, bool pin_endpoints = true,
                                       EdgeClass edge_class                = EdgeClass::CrispAA,
                                       std::vector<uint8_t>* out_is_corner = nullptr);
void FitPlanarCurves(const ImageData& img, PlanarMap& map, const FitStyle& style);
void PolishPlanarCurves(const ImageData& img, PlanarMap& map, const FitStyle& style);
PrimitiveShape RecognizePrimitive(const std::vector<Cubic>& loop, bool is_hard);
std::vector<StrokePath> ExtractCenterlines(const ImageData& img, LabelField& field,
                                           const VectorizerConfig& config,
                                           std::vector<uint8_t>& claimed_mask);

// Compose & Output
SvgScene ComposeAbutting(const ImageData& img, const PlanarMap& map,
                         const std::vector<StrokePath>& strokes, const VectorizerConfig& config);
SvgScene ComposeOverlapping(const ImageData& img, const PlanarMap& map,
                            const std::vector<StrokePath>& strokes, const VectorizerConfig& config);
void ComposeAlphaLayer(const ImageData& img, SvgScene& scene, const VectorizerConfig& config);
std::string WriteSvg(const SvgScene& scene);

// Optional Quality Evaluation (LunaSVG, outside main optimization loop)
QualityMetrics EvaluateSvgQuality(const ImageData& img, const std::string& svg);

} // namespace neroued::vectorizer::detail
