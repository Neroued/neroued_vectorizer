#include <gtest/gtest.h>
#include <lunasvg.h>
#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/vectorizer.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <vector>

#ifdef NV_TEST_LCMS2
#    include <lcms2.h>
#    include <zlib.h>
#endif

using namespace neroued::vectorizer;

namespace {

cv::Mat RenderSize(const std::string& svg, int width, int height) {
    auto document = lunasvg::Document::loadFromData(svg);
    if (!document) throw std::runtime_error("invalid SVG");
    auto bitmap = document->renderToBitmap(width, height);
    bitmap.convertToRGBA();
    cv::Mat rgba(bitmap.height(), bitmap.width(), CV_8UC4, bitmap.data(), bitmap.stride());
    cv::Mat bgra;
    cv::cvtColor(rgba, bgra, cv::COLOR_RGBA2BGRA);
    return bgra;
}

cv::Mat Render(const VectorizerResult& result, int scale = 1) {
    return RenderSize(result.svg_content, result.width * scale, result.height * scale);
}

void ExpectNear(const cv::Mat& actual, const cv::Mat& expected, double maximum = 2.0) {
    cv::Mat bgra;
    if (expected.channels() == 4)
        bgra = expected;
    else if (expected.channels() == 3)
        cv::cvtColor(expected, bgra, cv::COLOR_BGR2BGRA);
    else
        cv::cvtColor(expected, bgra, cv::COLOR_GRAY2BGRA);
    EXPECT_LE(cv::norm(actual, bgra, cv::NORM_INF), maximum);
}

/// Rasterize an SVG document at 1x via LunaSVG as clean anti-aliased ground truth.
cv::Mat RasterizeGroundTruthSvg(const std::string& svg, int w, int h) {
    return RenderSize(svg, w, h);
}

VectorizerConfig QualityConfig(VectorizerConfig cfg = {}) {
    cfg.compute_quality = true;
    return cfg;
}

// ── 1. Input, Alpha, Format & Edge-Case Contracts ────────────────────────────

TEST(Vectorize, SolidAndUniformTransparency) {
    for (int alpha : {255, 128, 1}) {
        cv::Mat input(17, 23, CV_8UC4, cv::Scalar(0, 0, 255, alpha));
        const auto result = Vectorize(input, QualityConfig());
        EXPECT_EQ(result.width, 23);
        EXPECT_EQ(result.height, 17);
        EXPECT_TRUE(result.quality.computed);
        EXPECT_LT(result.quality.mean_delta_e, 0.5);
        EXPECT_LE(result.quality.max_alpha_error, 2.0 / 255.0);
        ExpectNear(Render(result), input, 1);
    }
}

TEST(Vectorize, TransparentHiddenRgbIsIrrelevant) {
    cv::Mat a(24, 28, CV_8UC4, cv::Scalar(0, 255, 0, 0));
    cv::Mat b(24, 28, CV_8UC4, cv::Scalar(255, 0, 0, 0));
    a(cv::Rect(5, 4, 16, 12)).setTo(cv::Scalar(0, 0, 255, 128));
    b(cv::Rect(5, 4, 16, 12)).setTo(cv::Scalar(0, 0, 255, 128));
    const auto first  = Vectorize(a, QualityConfig());
    const auto second = Vectorize(b, QualityConfig());
    EXPECT_EQ(first.svg_content, second.svg_content);
    const auto rendered = Render(first);
    EXPECT_NEAR(rendered.at<cv::Vec4b>(10, 10)[3], 128, 2);
    EXPECT_EQ(rendered.at<cv::Vec4b>(0, 0)[3], 0);
    EXPECT_EQ(rendered.at<cv::Vec4b>(10, 10)[2], 255);
}

TEST(Vectorize, EmptyTransparency) {
    const auto result =
        Vectorize(cv::Mat(3, 7, CV_8UC4, cv::Scalar(128, 200, 31, 0)), QualityConfig());
    EXPECT_EQ(result.num_shapes, 0);
    EXPECT_EQ(cv::norm(Render(result), cv::NORM_INF), 0);
    EXPECT_DOUBLE_EQ(result.quality.max_delta_e, 0.0);
}

TEST(Vectorize, EncodedInputAndSixteenBit) {
    cv::Mat input(9, 12, CV_16UC4, cv::Scalar(0, 0, 65535, 32768));
    std::vector<uint8_t> png;
    ASSERT_TRUE(cv::imencode(".png", input, png));
    const auto array   = Vectorize(input);
    const auto encoded = Vectorize(png.data(), png.size());
    EXPECT_EQ(array.svg_content, encoded.svg_content);
    EXPECT_NEAR(Render(encoded).at<cv::Vec4b>(4, 4)[3], 128, 1);
}

TEST(Vectorize, DegenerateDimensionsAndRoi) {
    for (const auto size : {cv::Size(1, 1), cv::Size(1, 13), cv::Size(17, 1)}) {
        cv::Mat input(size, CV_8UC3, cv::Scalar(255, 255, 255));
        input.at<cv::Vec3b>(0, 0) = {0, 0, 0};
        VectorizerConfig cfg;
        cfg.noise_min_area = 0;
        ExpectNear(Render(Vectorize(input, cfg)), input, 3);
    }
    cv::Mat parent(32, 32, CV_8UC3, cv::Scalar(30, 60, 90));
    ExpectNear(Render(Vectorize(parent(cv::Rect(2, 3, 20, 11)))), parent(cv::Rect(2, 3, 20, 11)),
               1);
}

TEST(Vectorize, RejectsInvalidInputAndConfiguration) {
    EXPECT_THROW(Vectorize(cv::Mat()), InputError);
    EXPECT_THROW(Vectorize(cv::Mat(2, 3, CV_8UC2)), InputError);
    EXPECT_THROW(Vectorize(cv::Mat(2, 3, CV_32FC3)), InputError);
    EXPECT_THROW(Vectorize(nullptr, 0), std::runtime_error);
    const uint8_t invalid[] = {1, 2, 3};
    EXPECT_THROW(Vectorize(invalid, sizeof(invalid)), std::runtime_error);

    VectorizerConfig cfg;
    cfg.path_fidelity = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(Vectorize(cv::Mat(2, 3, CV_8UC3), cfg), InputError);

    VectorizerConfig cfg2;
    cfg2.max_colors = 1;
    EXPECT_THROW(Vectorize(cv::Mat(2, 3, CV_8UC3), cfg2), InputError);

    EXPECT_THROW(VectorizerConfig::FromPresetName("nonexistent_preset"), InputError);
}

TEST(Vectorize, ExifOrientationIsAppliedExactlyOnce) {
    cv::Mat input(7, 11, CV_8UC3, cv::Scalar(40, 80, 120));
    std::vector<uint8_t> jpeg;
    ASSERT_TRUE(cv::imencode(".jpg", input, jpeg));
    const std::vector<uint8_t> exif{0xff, 0xe1, 0, 34, 'E', 'x', 'i', 'f', 0,    0,    'I', 'I',
                                    42,   0,    8, 0,  0,   0,   1,   0,   0x12, 0x01, 3,   0,
                                    1,    0,    0, 0,  6,   0,   0,   0,   0,    0,    0,   0};
    jpeg.insert(jpeg.begin() + 2, exif.begin(), exif.end());
    const auto result = Vectorize(jpeg.data(), jpeg.size());
    EXPECT_EQ(result.width, 7);
    EXPECT_EQ(result.height, 11);
}

#ifdef NV_TEST_LCMS2
TEST(Vectorize, PngIccPreservesSixteenBitAlpha) {
    cv::Mat input(9, 13, CV_16UC4, cv::Scalar(12000, 23000, 40000, 32768));
    std::vector<uint8_t> png;
    ASSERT_TRUE(cv::imencode(".png", input, png));
    auto profile           = cmsCreate_sRGBProfile();
    cmsUInt32Number length = 0;
    ASSERT_TRUE(cmsSaveProfileToMem(profile, nullptr, &length));
    std::vector<uint8_t> icc(length);
    ASSERT_TRUE(cmsSaveProfileToMem(profile, icc.data(), &length));
    cmsCloseProfile(profile);
    uLongf compressed_length = compressBound(length);
    std::vector<uint8_t> compressed(compressed_length);
    ASSERT_EQ(compress(compressed.data(), &compressed_length, icc.data(), length), Z_OK);
    compressed.resize(compressed_length);
    std::vector<uint8_t> payload{'s', 'R', 'G', 'B', 0, 0};
    payload.insert(payload.end(), compressed.begin(), compressed.end());
    std::vector<uint8_t> chunk;
    auto big32 = [&](uint32_t value) {
        for (int shift : {24, 16, 8, 0}) chunk.push_back(static_cast<uint8_t>(value >> shift));
    };
    big32(static_cast<uint32_t>(payload.size()));
    chunk.insert(chunk.end(), {'i', 'C', 'C', 'P'});
    chunk.insert(chunk.end(), payload.begin(), payload.end());
    big32(static_cast<uint32_t>(crc32(0, chunk.data() + 4, static_cast<uInt>(chunk.size() - 4))));
    png.insert(png.begin() + 33, chunk.begin(), chunk.end());
    const auto actual   = Vectorize(png.data(), png.size());
    const auto expected = Vectorize(input);
    ExpectNear(Render(actual), Render(expected), 1);
    EXPECT_NEAR(Render(actual).at<cv::Vec4b>(4, 4)[3], 128, 1);
}
#endif

// ── 2. Gradients & Independent Alpha Masks ───────────────────────────────────

TEST(Vectorize, LinearColorAndIndependentAlphaGradients) {
    cv::Mat input(48, 64, CV_8UC4);
    for (int y = 0; y < input.rows; ++y)
        for (int x = 0; x < input.cols; ++x)
            input.at<cv::Vec4b>(y, x) = {static_cast<uint8_t>(std::lround(40 + 160.0 * x / 63)), 80,
                                         static_cast<uint8_t>(std::lround(220 - 140.0 * x / 63)),
                                         static_cast<uint8_t>(std::lround(50 + 200.0 * y / 47))};

    const auto result = Vectorize(input, QualityConfig());
    EXPECT_NE(result.svg_content.find("linearGradient"), std::string::npos);
    EXPECT_TRUE(result.uses_alpha_mask);
    EXPECT_LT(result.quality.p95_delta_e, 1.5);
    EXPECT_LE(result.quality.max_alpha_error, 3.0 / 255.0);
}

TEST(Vectorize, RadialGradient) {
    cv::Mat input(64, 64, CV_8UC3);
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) {
            const double t =
                std::min(1.0, std::hypot((x + 0.5 - 32.0) / 40.0, (y + 0.5 - 32.0) / 40.0));
            input.at<cv::Vec3b>(y, x) = {static_cast<uint8_t>(std::lround(25 + 180 * t)), 100,
                                         static_cast<uint8_t>(std::lround(230 - 160 * t))};
        }

    const auto result = Vectorize(input, QualityConfig());
    EXPECT_NE(result.svg_content.find("radialGradient"), std::string::npos);
    EXPECT_LT(result.quality.p95_delta_e, 1.8);
}

// ── 3. Pixel-Exact Geometry, Anti-Aliasing & 4x Subpixel Accuracy ────────────

TEST(Vectorize, OnePixelHolesAndThinLines) {
    cv::Mat input(24, 32, CV_8UC3, cv::Scalar(255, 255, 255));
    input(cv::Rect(4, 4, 20, 16)).setTo(cv::Scalar(0, 0, 0));
    input.at<cv::Vec3b>(10, 12) = {255, 255, 255};
    input.row(1).setTo(cv::Scalar(0, 0, 255));
    input.at<cv::Vec3b>(22, 30) = {255, 0, 0};

    VectorizerConfig cfg = QualityConfig();
    cfg.noise_min_area   = 0;
    const auto result    = Vectorize(input, cfg);
    ExpectNear(Render(result), input, 4);
    const auto zoom = Render(result, 4);
    EXPECT_GT(zoom.at<cv::Vec4b>(42, 50)[0], 200);
    EXPECT_GT(zoom.at<cv::Vec4b>(6, 50)[2], 200);
}

TEST(Vectorize, DiagonalContactsAndFourWayJunctions) {
    cv::Mat input(8, 8, CV_8UC4);
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            input.at<cv::Vec4b>(y, x) =
                (x + y) % 2 ? cv::Vec4b(0, 0, 0, 255) : cv::Vec4b(255, 255, 255, 255);
    VectorizerConfig cfg = QualityConfig();
    cfg.noise_min_area   = 0;
    const auto result    = Vectorize(input, cfg);
    ExpectNear(Render(result), input, 3);
    ExpectNear(RenderSize(result.svg_content, 4, 4),
               cv::Mat(4, 4, CV_8UC4, cv::Scalar(128, 128, 128, 255)), 4);
}

TEST(Vectorize, AntiAliasedCircle4xGeometricAccuracy) {
    cv::Mat input(64, 64, CV_8UC3);
    constexpr double kCx = 31.25, kCy = 32.125, kR = 20.4;
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) {
            int inside = 0;
            for (int sy = 0; sy < 16; ++sy)
                for (int sx = 0; sx < 16; ++sx)
                    inside +=
                        std::hypot(x + (sx + 0.5) / 16.0 - kCx, y + (sy + 0.5) / 16.0 - kCy) < kR;
            const auto color = static_cast<uint8_t>(std::lround(255.0 * (1.0 - inside / 256.0)));
            input.at<cv::Vec3b>(y, x) = {color, color, color};
        }

    // Default Auto mode (analytic curves)
    const auto result = Vectorize(input, QualityConfig());
    EXPECT_LT(result.quality.mean_delta_e, 0.8);
    EXPECT_LT(result.quality.p95_delta_e, 1.0);
    EXPECT_NE(result.svg_content.find('C'), std::string::npos);

    const auto zoom     = Render(result, 4);
    double max_disp     = 0.0;
    double sum_disp     = 0.0;
    int mismatch_pixels = 0;
    for (int y = 0; y < zoom.rows; ++y)
        for (int x = 0; x < zoom.cols; ++x) {
            const double radius = std::hypot((x + 0.5) / 4.0 - kCx, (y + 0.5) / 4.0 - kCy);
            const bool inside   = zoom.at<cv::Vec4b>(y, x)[0] < 128;
            if (inside != (radius < kR)) {
                const double d = std::abs(radius - kR);
                max_disp       = std::max(max_disp, d);
                sum_disp += d;
                ++mismatch_pixels;
            }
        }
    EXPECT_LT(max_disp, 0.25);

    // FlatLogo preset with primitive shape recognition -> exact native <circle>
    VectorizerConfig logo_cfg = VectorizerConfig::FromPreset(TracePreset::FlatLogo);
    logo_cfg.compute_quality  = true;
    const auto logo_res       = Vectorize(input, logo_cfg);
    EXPECT_GE(logo_res.num_primitives, 1);
    EXPECT_NE(logo_res.svg_content.find("<circle"), std::string::npos);
    EXPECT_LT(logo_res.quality.mean_delta_e, 0.8);
}

// ── 4. Adobe Illustrator Parity: Abutting vs Overlapping + T-Junctions ───────

TEST(Vectorize, AbuttingAndOverlappingNestedLogo) {
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <rect width="128" height="128" fill="#f5f0e6"/>
  <circle cx="64" cy="64" r="48" fill="#1e3a5f"/>
  <rect x="34" y="34" width="60" height="60" rx="12" ry="12" fill="#e65c3c"/>
  <circle cx="64" cy="64" r="18" fill="#f7c948"/>
</svg>)";
    const cv::Mat input      = RasterizeGroundTruthSvg(gt_svg, 128, 128);

    // 1. Abutting (水密法) with ClippedSeamStrokes
    VectorizerConfig abut_cfg = QualityConfig();
    abut_cfg.method           = TraceMethod::Abutting;
    abut_cfg.seam_strategy    = SeamStrategy::ClippedSeamStrokes;
    const auto abut_res       = Vectorize(input, abut_cfg);
    EXPECT_EQ(abut_res.resolved_method, TraceMethod::Abutting);
    EXPECT_LT(abut_res.quality.mean_delta_e, 1.0);
    EXPECT_LT(abut_res.quality.p95_delta_e, 1.5);
    EXPECT_LT(abut_res.quality.edge_delta_e, 4.5);

    // 2. Overlapping (覆盖叠层法) — drops enclosed opaque holes cleanly, zero seams!
    VectorizerConfig over_cfg = QualityConfig();
    over_cfg.method           = TraceMethod::Overlapping;
    over_cfg.detect_shapes    = true;
    const auto over_res       = Vectorize(input, over_cfg);
    EXPECT_EQ(over_res.resolved_method, TraceMethod::Overlapping);
    EXPECT_LT(over_res.quality.mean_delta_e, 1.0);
    EXPECT_LT(over_res.quality.p95_delta_e, 1.5);
    EXPECT_GE(over_res.num_primitives, 2); // outer circle, rounded rect, inner circle!
    // Semantic <g> grouping emitted cleanly for nested shapes
    EXPECT_NE(over_res.svg_content.find("<g>"), std::string::npos);
}

TEST(Vectorize, OverlappingPreservesTransparentCutoutHole) {
    // Letter 'O' ring on transparent canvas: center hole is transparent -> MUST NOT be filled over!
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96">
  <path fill="#d62828" fill-rule="evenodd"
        d="M48 10 A38 38 0 1 0 48 86 A38 38 0 1 0 48 10 Z
           M48 28 A20 20 0 1 1 48 68 A20 20 0 1 1 48 28 Z"/>
</svg>)";
    const cv::Mat input      = RasterizeGroundTruthSvg(gt_svg, 96, 96);

    VectorizerConfig cfg = QualityConfig();
    cfg.method           = TraceMethod::Overlapping;
    const auto res       = Vectorize(input, cfg);
    const cv::Mat rend   = Render(res);
    // Center of the 'O' MUST remain completely transparent!
    EXPECT_EQ(rend.at<cv::Vec4b>(48, 48)[3], 0);
    // Ring body MUST remain solid opaque red
    EXPECT_GT(rend.at<cv::Vec4b>(48, 20)[3], 250);
    EXPECT_LT(res.quality.mean_delta_e, 1.2);
}

TEST(Vectorize, TJunctionOcclusionAndSideBySideSiblings) {
    // Two colored vertical halves occluded by an angled foreground bar (creates 4 clean
    // T-junctions)
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="96" viewBox="0 0 128 96">
  <rect x="0" y="0" width="64" height="96" fill="#2a9d8f"/>
  <rect x="64" y="0" width="64" height="96" fill="#e9c46a"/>
  <rect x="20" y="34" width="88" height="28" fill="#264653"/>
</svg>)";
    const cv::Mat input      = RasterizeGroundTruthSvg(gt_svg, 128, 96);

    VectorizerConfig cfg = QualityConfig();
    cfg.method           = TraceMethod::Overlapping;
    const auto res       = Vectorize(input, cfg);
    EXPECT_LT(res.quality.mean_delta_e, 0.8);
    EXPECT_LT(res.quality.max_delta_e, 8.0);
}

// ── 5. Blurred Corners, JPEG Resilience, Centerlines & Continuous Tone ───────

TEST(Vectorize, BlurCornerRestorationAndJpegResilience) {
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <rect width="128" height="128" fill="#ffffff"/>
  <polygon points="64,14 78,48 114,48 85,70 96,106 64,84 32,106 43,70 14,48 50,48" fill="#d90429"/>
</svg>)";
    const cv::Mat clean      = RasterizeGroundTruthSvg(gt_svg, 128, 128);
    cv::Mat clean_bgr;
    cv::cvtColor(clean, clean_bgr, cv::COLOR_BGRA2BGR);

    // 1. Gaussian-blurred star -> corners restored sharply
    cv::Mat blurred;
    cv::GaussianBlur(clean_bgr, blurred, cv::Size(5, 5), 1.0);
    const auto blur_res = Vectorize(blurred, QualityConfig());
    EXPECT_LT(blur_res.quality.mean_delta_e, 4.0);
    EXPECT_GT(blur_res.num_shapes, 0);

    // 2. JPEG Q=55 compressed star -> deblocking + clean shapes
    std::vector<uint8_t> jpg;
    ASSERT_TRUE(cv::imencode(".jpg", clean_bgr, jpg, {cv::IMWRITE_JPEG_QUALITY, 55}));
    const auto jpg_res = Vectorize(jpg.data(), jpg.size(), QualityConfig());
    EXPECT_LT(jpg_res.quality.mean_delta_e, 3.0);
    EXPECT_LE(jpg_res.resolved_num_colors, 4);
}

TEST(Vectorize, CenterlineLineArtExtraction) {
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="96" viewBox="0 0 128 96">
  <rect width="128" height="96" fill="#ffffff"/>
  <path fill="none" stroke="#000000" stroke-width="3" stroke-linecap="round"
        d="M16 76 C40 16 88 16 112 76"/>
  <line x1="20" y1="24" x2="108" y2="24" stroke="#000000" stroke-width="2.5" stroke-linecap="round"/>
</svg>)";
    const cv::Mat input      = RasterizeGroundTruthSvg(gt_svg, 128, 96);

    VectorizerConfig cfg = VectorizerConfig::FromPreset(TracePreset::LineArt);
    cfg.compute_quality  = true;
    const auto res       = Vectorize(input, cfg);
    EXPECT_EQ(res.resolved_mode, TraceMode::LineArt);
    EXPECT_EQ(res.num_shapes, 0);
    EXPECT_GE(res.num_strokes, 2);
    EXPECT_NE(res.svg_content.find("stroke-width="), std::string::npos);
}

TEST(Vectorize, PhotoAndPresetsSmokeAndQuality) {
    // Smooth shaded multi-tone sphere on warm gradient backdrop (continuous-tone test)
    cv::Mat photo(128, 128, CV_8UC3);
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < 128; ++x) {
            double r        = 0.85 - 0.35 * y / 127.0;
            double g        = 0.78 - 0.25 * x / 127.0;
            double b        = 0.65 + 0.25 * y / 127.0;
            const double dx = (x + 0.5 - 64.0) / 42.0;
            const double dy = (y + 0.5 - 64.0) / 42.0;
            const double d2 = dx * dx + dy * dy;
            if (d2 < 1.0) {
                const double dz   = std::sqrt(1.0 - d2);
                const double diff = std::max(0.0, -0.45 * dx - 0.55 * dy + 0.70 * dz);
                const double spec = std::pow(std::max(0.0, -0.3 * dx - 0.4 * dy + 0.86 * dz), 18.0);
                r                 = std::clamp(0.15 + 0.75 * diff + 0.35 * spec, 0.0, 1.0);
                g                 = std::clamp(0.10 + 0.45 * diff + 0.35 * spec, 0.0, 1.0);
                b                 = std::clamp(0.20 + 0.65 * diff + 0.35 * spec, 0.0, 1.0);
            }
            photo.at<cv::Vec3b>(y, x) = {static_cast<uint8_t>(std::lround(b * 255)),
                                         static_cast<uint8_t>(std::lround(g * 255)),
                                         static_cast<uint8_t>(std::lround(r * 255))};
        }
    }

    auto hi_cfg            = VectorizerConfig::FromPreset(TracePreset::HighFidelityPhoto);
    hi_cfg.compute_quality = true;
    const auto hi_res      = Vectorize(photo, hi_cfg);
    EXPECT_LT(hi_res.quality.mean_delta_e, 2.5);
    EXPECT_LT(hi_res.quality.p95_delta_e, 5.0);

    auto lo_cfg            = VectorizerConfig::FromPreset(TracePreset::LowFidelityPhoto);
    lo_cfg.compute_quality = true;
    const auto lo_res      = Vectorize(photo, lo_cfg);
    EXPECT_LE(lo_res.resolved_num_colors, 22);
    EXPECT_LT(lo_res.quality.mean_delta_e, 4.5);

    // Check remaining named presets parse cleanly
    for (const char* name : {"auto", "flat_logo", "illustration", "3_colors", "6_colors",
                             "16_colors", "shades_of_gray", "bw_logo", "technical_drawing"}) {
        EXPECT_NO_THROW(VectorizerConfig::FromPresetName(name));
    }
}

// ── 6. Quantitative Benchmark Report (Printed to stdout for regression audit) ─

TEST(Vectorize, QuantitativeBenchmarkReport) {
    struct BenchCase {
        std::string name;
        cv::Mat img;
        VectorizerConfig cfg;
    };

    const std::string complex_logo_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#ffffff"/>
  <circle cx="128" cy="128" r="102" fill="#1d3557"/>
  <path fill="#e63946" d="M52 178 C64 80 144 48 206 98 C164 104 128 138 118 196 Z"/>
  <circle cx="164" cy="154" r="32" fill="#f1faee"/>
  <circle cx="164" cy="154" r="14" fill="#457b9d"/>
  <rect x="54" y="64" width="44" height="44" rx="10" fill="#a8dadc"/>
</svg>)";
    const cv::Mat logo_img             = RasterizeGroundTruthSvg(complex_logo_svg, 256, 256);

    const std::string grad_icon_svg = R"svg(
<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="256" y2="256" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#ff6b6b"/>
      <stop offset="1" stop-color="#4ecdc4"/>
    </linearGradient>
  </defs>
  <rect x="20" y="20" width="216" height="216" rx="44" fill="url(#bg)"/>
  <circle cx="128" cy="128" r="56" fill="#ffffff"/>
  <polygon points="112,96 164,128 112,160" fill="#2d3436"/>
</svg>)svg";
    const cv::Mat grad_img          = RasterizeGroundTruthSvg(grad_icon_svg, 256, 256);

    std::vector<BenchCase> cases;
    {
        auto c   = QualityConfig();
        c.method = TraceMethod::Abutting;
        cases.push_back({"Logo256_Abutting", logo_img, c});
    }
    {
        auto c   = QualityConfig();
        c.method = TraceMethod::Overlapping;
        cases.push_back({"Logo256_Overlapping", logo_img, c});
    }
    {
        auto c            = VectorizerConfig::FromPreset(TracePreset::FlatLogo);
        c.compute_quality = true;
        cases.push_back({"Logo256_FlatLogoPreset", logo_img, c});
    }
    {
        auto c   = QualityConfig();
        c.method = TraceMethod::Overlapping;
        cases.push_back({"GradIcon256_Overlapping", grad_img, c});
    }

    std::cout << "\n=== V3 Vectorizer Quantitative Quality Benchmark ===\n";
    for (const auto& bc : cases) {
        const auto t0  = std::chrono::steady_clock::now();
        const auto res = Vectorize(bc.img, bc.cfg);
        const auto ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        std::cout << std::left << std::setw(26) << bc.name << " | mean_dE=" << std::fixed
                  << std::setprecision(3) << res.quality.mean_delta_e
                  << " p95=" << res.quality.p95_delta_e << " edge=" << res.quality.edge_delta_e
                  << " half=" << res.quality.half_scale_mean_delta_e
                  << " | shapes=" << res.num_shapes << " anchors=" << res.num_anchors
                  << " grads=" << res.num_gradients << " prims=" << res.num_primitives << " | "
                  << std::setprecision(1) << ms << " ms\n";
        EXPECT_LT(res.quality.mean_delta_e, 1.5) << bc.name;
        EXPECT_LT(res.quality.p95_delta_e, 2.5) << bc.name;
    }
    std::cout << "====================================================\n";
}

} // namespace
