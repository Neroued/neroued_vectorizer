#include <gtest/gtest.h>
#include <lunasvg.h>
#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/logging.h>
#include <neroued/vectorizer/opencv.h>
#include <neroued/vectorizer/vectorizer.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <thread>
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
    return RenderSize(result.svg, result.width * scale, result.height * scale);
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

// ── 1. Input, Format, Alpha & API Contracts ──────────────────────────────────

TEST(Vectorize, SolidAndUniformTransparency) {
    for (int alpha : {255, 128, 1}) {
        cv::Mat input(17, 23, CV_8UC4, cv::Scalar(0, 0, 255, alpha));
        const auto result = Vectorize(input);
        EXPECT_EQ(result.width, 23);
        EXPECT_EQ(result.height, 17);
        ExpectNear(Render(result), input, 1);
    }
}

TEST(Vectorize, TransparentHiddenRgbIsIrrelevant) {
    cv::Mat a(24, 28, CV_8UC4, cv::Scalar(0, 255, 0, 0));
    cv::Mat b(24, 28, CV_8UC4, cv::Scalar(255, 0, 0, 0));
    a(cv::Rect(5, 4, 16, 12)).setTo(cv::Scalar(0, 0, 255, 128));
    b(cv::Rect(5, 4, 16, 12)).setTo(cv::Scalar(0, 0, 255, 128));
    const auto first  = Vectorize(a);
    const auto second = Vectorize(b);
    EXPECT_EQ(first.svg, second.svg);
    const auto rendered = Render(first);
    EXPECT_NEAR(rendered.at<cv::Vec4b>(10, 10)[3], 128, 2);
    EXPECT_EQ(rendered.at<cv::Vec4b>(0, 0)[3], 0);
    EXPECT_EQ(rendered.at<cv::Vec4b>(10, 10)[2], 255);
}

TEST(Vectorize, EmptyTransparency) {
    const auto result = Vectorize(cv::Mat(3, 7, CV_8UC4, cv::Scalar(128, 200, 31, 0)));
    EXPECT_EQ(result.num_shapes, 0);
    EXPECT_EQ(cv::norm(Render(result), cv::NORM_INF), 0);
}

TEST(Vectorize, EncodedInputAndSixteenBit) {
    cv::Mat input(9, 12, CV_16UC4, cv::Scalar(0, 0, 65535, 32768));
    std::vector<uint8_t> png;
    ASSERT_TRUE(cv::imencode(".png", input, png));
    const auto array   = Vectorize(input);
    const auto encoded = Vectorize(std::span<const uint8_t>(png));
    EXPECT_EQ(array.svg, encoded.svg);
    EXPECT_NEAR(Render(encoded).at<cv::Vec4b>(4, 4)[3], 128, 1);
}

TEST(Vectorize, ImageViewFormatsStrideAndMetadata) {
    // 12x8 RGB8 buffer with 4 bytes of trailing row padding (stride = 12 * 3 + 4 = 40).
    constexpr int kW = 12, kH = 8;
    constexpr size_t kStride = kW * 3 + 4;
    std::vector<uint8_t> buf(kH * kStride, 0);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            uint8_t* p = buf.data() + y * kStride + x * 3;
            if (x < kW / 2) {
                p[0] = 220;
                p[1] = 40;
                p[2] = 30;
            } else {
                p[0] = 30;
                p[1] = 90;
                p[2] = 210;
            }
        }
    }
    ImageView view{buf.data(), kW, kH, kStride, PixelFormat::Rgb8};
    const auto res = Vectorize(view);
    EXPECT_EQ(res.width, kW);
    EXPECT_EQ(res.height, kH);
    EXPECT_GE(res.elapsed_ms, 0.0);
    ASSERT_FALSE(res.palette.empty());
    EXPECT_EQ(res.palette.front().ToHex().size(), 7u);
    EXPECT_EQ(res.palette.front().ToHex().front(), '#');

    const cv::Mat rend = Render(res);
    // Left half is RGB(220, 40, 30) -> BGRA(30, 40, 220, 255).
    EXPECT_NEAR(rend.at<cv::Vec4b>(4, 2)[2], 220, 3);
    EXPECT_NEAR(rend.at<cv::Vec4b>(4, 2)[0], 30, 3);
    // Right half is RGB(30, 90, 210) -> BGRA(210, 90, 30, 255).
    EXPECT_NEAR(rend.at<cv::Vec4b>(4, 9)[0], 210, 3);
    EXPECT_NEAR(rend.at<cv::Vec4b>(4, 9)[2], 30, 3);

    EXPECT_EQ(ParseLogLevel("WARN"), LogLevel::Warn);
    EXPECT_EQ(ParseLogLevel("off"), LogLevel::Off);
    EXPECT_THROW(ParseLogLevel("invalid_level"), InputError);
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
    EXPECT_THROW(Vectorize(ImageView{}), InputError);
    EXPECT_THROW(Vectorize(std::span<const uint8_t>{}), InputError);
    const std::array<uint8_t, 3> invalid{1, 2, 3};
    EXPECT_THROW(Vectorize(std::span<const uint8_t>(invalid)), std::runtime_error);

    VectorizerConfig cfg;
    cfg.path_fidelity = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(Vectorize(cv::Mat(2, 3, CV_8UC3), cfg), InputError);

    VectorizerConfig cfg2;
    cfg2.max_colors = 1;
    EXPECT_THROW(Vectorize(cv::Mat(2, 3, CV_8UC3), cfg2), InputError);

    VectorizerConfig cfg3;
    cfg3.max_threads = -1;
    EXPECT_THROW(Vectorize(cv::Mat(2, 3, CV_8UC3), cfg3), InputError);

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
    const auto result = Vectorize(std::span<const uint8_t>(jpeg));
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
    const auto actual   = Vectorize(std::span<const uint8_t>(png));
    const auto expected = Vectorize(input);
    ExpectNear(Render(actual), Render(expected), 1);
    EXPECT_NEAR(Render(actual).at<cv::Vec4b>(4, 4)[3], 128, 1);
}
#endif

TEST(Vectorize, GifDecodeWithTransparency) {
    // Minimal 2x2 GIF89a: color 0 transparent, color 1 = RGB(220, 40, 30); pixels = [0, 1, 1, 0].
    const std::vector<uint8_t> gif{
        'G',  'I',  'F',  '8',  '9',  'a',                          // Header
        0x02, 0x00, 0x02, 0x00, 0x80, 0x00, 0x00,                   // LSD: 2x2, 2-color GCT
        0x00, 0x00, 0x00, 0xDC, 0x28, 0x1E,                         // GCT
        0x21, 0xF9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00,             // GCE: transparent idx=0
        0x2C, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x00, // Image Descriptor 2x2
        0x02, 0x03, 0x44, 0x02, 0x05, 0x00,                         // LZW stream
        0x3B                                                        // Trailer
    };
    VectorizerConfig cfg;
    cfg.noise_min_area = 0;
    const auto res     = Vectorize(std::span<const uint8_t>(gif), cfg);
    EXPECT_EQ(res.width, 2);
    EXPECT_EQ(res.height, 2);
    const cv::Mat rend = Render(res);
    EXPECT_EQ(rend.at<cv::Vec4b>(0, 0)[3], 0);
    EXPECT_EQ(rend.at<cv::Vec4b>(1, 1)[3], 0);
    EXPECT_GT(rend.at<cv::Vec4b>(0, 1)[3], 240);
    EXPECT_NEAR(rend.at<cv::Vec4b>(0, 1)[2], 220, 4);
    EXPECT_NEAR(rend.at<cv::Vec4b>(1, 0)[2], 220, 4);
}

// ── 2. Gradients & Translucent Mask Invariants ───────────────────────────────

TEST(Vectorize, LinearColorAndIndependentAlphaGradients) {
    cv::Mat input(48, 64, CV_8UC4);
    for (int y = 0; y < input.rows; ++y)
        for (int x = 0; x < input.cols; ++x)
            input.at<cv::Vec4b>(y, x) = {static_cast<uint8_t>(std::lround(40 + 160.0 * x / 63)), 80,
                                         static_cast<uint8_t>(std::lround(220 - 140.0 * x / 63)),
                                         static_cast<uint8_t>(std::lround(50 + 200.0 * y / 47))};

    const auto result = Vectorize(input);
    EXPECT_NE(result.svg.find("linearGradient"), std::string::npos);
    EXPECT_TRUE(result.uses_alpha_mask);
    const cv::Mat rend = Render(result);
    EXPECT_NEAR(rend.at<cv::Vec4b>(0, 32)[3], 50, 6);
    EXPECT_NEAR(rend.at<cv::Vec4b>(47, 32)[3], 250, 6);
}

TEST(Vectorize, RadialGradientEmitted) {
    cv::Mat input(64, 64, CV_8UC3);
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) {
            const double t =
                std::min(1.0, std::hypot((x + 0.5 - 32.0) / 40.0, (y + 0.5 - 32.0) / 40.0));
            input.at<cv::Vec3b>(y, x) = {static_cast<uint8_t>(std::lround(25 + 180 * t)), 100,
                                         static_cast<uint8_t>(std::lround(230 - 160 * t))};
        }

    const auto result = Vectorize(input);
    EXPECT_NE(result.svg.find("radialGradient"), std::string::npos);
}

TEST(Vectorize, ComplexTranslucentFeatheredPngPreservesMidAlpha) {
    // Regression guard: feathered translucent alpha must build a 16-bit <mask> without throwing
    // and without collapsing mid-opacity feathering (d=20 -> alpha~0.5) into hard 0/255.
    cv::Mat bgra(64, 64, CV_8UC4, cv::Scalar(0, 0, 0, 0));
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const double d = std::hypot(x + 0.5 - 32.0, y + 0.5 - 32.0);
            if (d < 26.0) {
                const double a           = d < 14.0 ? 1.0 : std::max(0.0, 1.0 - (d - 14.0) / 12.0);
                const uint8_t r          = static_cast<uint8_t>(std::lround(230 - 3.0 * y));
                bgra.at<cv::Vec4b>(y, x) = {60, 140, r,
                                            static_cast<uint8_t>(std::lround(a * 255.0))};
            }
        }
    }
    std::vector<uint8_t> png;
    ASSERT_TRUE(cv::imencode(".png", bgra, png));
    const auto res = Vectorize(std::span<const uint8_t>(png));
    EXPECT_TRUE(res.uses_alpha_mask);
    EXPECT_NE(res.svg.find("<mask id=\"alpha\""), std::string::npos);

    const cv::Mat rend = Render(res);
    EXPECT_EQ(rend.at<cv::Vec4b>(2, 2)[3], 0);
    EXPECT_GT(rend.at<cv::Vec4b>(32, 32)[3], 245);
    const int mid_a = rend.at<cv::Vec4b>(32, 52)[3]; // d=20.5 -> expected ~117
    EXPECT_GT(mid_a, 70);
    EXPECT_LT(mid_a, 185);
}

// ── 3. Topology, Geometry & Mode Invariants ──────────────────────────────────

TEST(Vectorize, OnePixelHolesAndThinLines) {
    cv::Mat input(24, 32, CV_8UC3, cv::Scalar(255, 255, 255));
    input(cv::Rect(4, 4, 20, 16)).setTo(cv::Scalar(0, 0, 0));
    input.at<cv::Vec3b>(10, 12) = {255, 255, 255};
    input.row(1).setTo(cv::Scalar(0, 0, 255));
    input.at<cv::Vec3b>(22, 30) = {255, 0, 0};

    VectorizerConfig cfg;
    cfg.noise_min_area = 0;
    const auto result  = Vectorize(input, cfg);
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
    VectorizerConfig cfg;
    cfg.noise_min_area = 0;
    const auto result  = Vectorize(input, cfg);
    ExpectNear(Render(result), input, 3);
    ExpectNear(RenderSize(result.svg, 4, 4), cv::Mat(4, 4, CV_8UC4, cv::Scalar(128, 128, 128, 255)),
               4);
}

TEST(Vectorize, AntiAliasedCircleSubpixelAndPrimitive) {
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

    const auto result = Vectorize(input);
    EXPECT_NE(result.svg.find('C'), std::string::npos);

    const auto zoom = Render(result, 4);
    double max_disp = 0.0;
    for (int y = 0; y < zoom.rows; ++y)
        for (int x = 0; x < zoom.cols; ++x) {
            const double radius = std::hypot((x + 0.5) / 4.0 - kCx, (y + 0.5) / 4.0 - kCy);
            const bool inside   = zoom.at<cv::Vec4b>(y, x)[0] < 128;
            if (inside != (radius < kR)) max_disp = std::max(max_disp, std::abs(radius - kR));
        }
    EXPECT_LT(max_disp, 0.30);

    VectorizerConfig logo_cfg = VectorizerConfig::FromPreset(TracePreset::FlatLogo);
    const auto logo_res       = Vectorize(input, logo_cfg);
    EXPECT_GE(logo_res.num_primitives, 1);
    EXPECT_NE(logo_res.svg.find("<circle"), std::string::npos);
}

TEST(Vectorize, AbuttingAndOverlappingNestedLogo) {
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <rect width="128" height="128" fill="#f5f0e6"/>
  <circle cx="64" cy="64" r="48" fill="#1e3a5f"/>
  <rect x="34" y="34" width="60" height="60" rx="12" ry="12" fill="#e65c3c"/>
  <circle cx="64" cy="64" r="18" fill="#f7c948"/>
</svg>)";
    const cv::Mat input      = RenderSize(gt_svg, 128, 128);

    VectorizerConfig abut_cfg;
    abut_cfg.method        = TraceMethod::Abutting;
    abut_cfg.seam_strategy = SeamStrategy::ClippedSeamStrokes;
    const auto abut_res    = Vectorize(input, abut_cfg);
    EXPECT_EQ(abut_res.resolved_method, TraceMethod::Abutting);
    EXPECT_NO_THROW(Render(abut_res));

    VectorizerConfig over_cfg;
    over_cfg.method        = TraceMethod::Overlapping;
    over_cfg.detect_shapes = true;
    const auto over_res    = Vectorize(input, over_cfg);
    EXPECT_EQ(over_res.resolved_method, TraceMethod::Overlapping);
    EXPECT_GE(over_res.num_primitives, 2);
    EXPECT_NE(over_res.svg.find("<g>"), std::string::npos);
    EXPECT_NO_THROW(Render(over_res));
}

TEST(Vectorize, OverlappingPreservesTransparentCutoutHole) {
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96">
  <path fill="#d62828" fill-rule="evenodd"
        d="M48 10 A38 38 0 1 0 48 86 A38 38 0 1 0 48 10 Z
           M48 28 A20 20 0 1 1 48 68 A20 20 0 1 1 48 28 Z"/>
</svg>)";
    const cv::Mat input      = RenderSize(gt_svg, 96, 96);

    VectorizerConfig cfg;
    cfg.method         = TraceMethod::Overlapping;
    const auto res     = Vectorize(input, cfg);
    const cv::Mat rend = Render(res);
    EXPECT_EQ(rend.at<cv::Vec4b>(48, 48)[3], 0);
    EXPECT_GT(rend.at<cv::Vec4b>(48, 20)[3], 250);
}

TEST(Vectorize, CenterlineLineArtExtraction) {
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="96" viewBox="0 0 128 96">
  <rect width="128" height="96" fill="#ffffff"/>
  <path fill="none" stroke="#000000" stroke-width="3" stroke-linecap="round"
        d="M16 76 C40 16 88 16 112 76"/>
  <line x1="20" y1="24" x2="108" y2="24" stroke="#000000" stroke-width="2.5" stroke-linecap="round"/>
</svg>)";
    const cv::Mat input      = RenderSize(gt_svg, 128, 96);

    const auto res = Vectorize(input, VectorizerConfig::FromPreset(TracePreset::LineArt));
    EXPECT_EQ(res.resolved_mode, TraceMode::LineArt);
    EXPECT_EQ(res.num_shapes, 0);
    EXPECT_GE(res.num_strokes, 2);
    EXPECT_NE(res.svg.find("stroke-width="), std::string::npos);
}

TEST(Vectorize, UpscaledPixelArtExactGrid) {
    cv::Mat small(16, 16, CV_8UC3, cv::Scalar(255, 255, 255));
    const std::array<cv::Vec3b, 4> pal{cv::Vec3b(30, 30, 30), cv::Vec3b(40, 60, 230),
                                       cv::Vec3b(60, 200, 240), cv::Vec3b(200, 120, 40)};
    for (int y = 2; y < 14; ++y)
        for (int x = 2; x < 14; ++x)
            small.at<cv::Vec3b>(y, x) =
                (x == 2 || x == 13 || y == 2 || y == 13) ? pal[0] : pal[1 + ((x / 3 + y / 3) % 3)];

    cv::Mat up;
    cv::resize(small, up, cv::Size(64, 64), 0, 0, cv::INTER_NEAREST);
    const auto res = Vectorize(up);
    EXPECT_EQ(res.width, 64);
    EXPECT_EQ(res.height, 64);
    ExpectNear(Render(res), up, 2);
    EXPECT_NE(res.svg.find('H'), std::string::npos);
    EXPECT_NE(res.svg.find('V'), std::string::npos);
}

TEST(Vectorize, WorkingResolutionCapRescalesViewBox) {
    const std::string gt_svg = R"(
<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120" viewBox="0 0 160 120">
  <rect width="160" height="120" fill="#f0f4f8"/>
  <circle cx="56" cy="60" r="36" fill="#2563eb"/>
  <rect x="92" y="28" width="48" height="64" rx="10" fill="#ef4444"/>
</svg>)";
    const cv::Mat input      = RenderSize(gt_svg, 160, 120);

    VectorizerConfig cfg;
    cfg.max_working_dim = 80;
    const auto res      = Vectorize(input, cfg);
    EXPECT_EQ(res.width, 160);
    EXPECT_EQ(res.height, 120);
    EXPECT_NE(res.svg.find("viewBox=\"0 0 160 120\""), std::string::npos);
    const cv::Mat rend = Render(res);
    // Spot-check interior of rescaled circle & rect hit the right coordinates.
    EXPECT_GT(rend.at<cv::Vec4b>(60, 56)[0], 200);  // blue circle (B in BGRA)
    EXPECT_GT(rend.at<cv::Vec4b>(60, 116)[2], 200); // red rect (R in BGRA)
}

TEST(Vectorize, ConcurrentThreadPoolAndPresetsSmoke) {
    cv::Mat img(64, 64, CV_8UC3, cv::Scalar(240, 240, 240));
    cv::circle(img, cv::Point(32, 32), 20, cv::Scalar(30, 80, 220), -1, cv::LINE_AA);

    std::vector<std::string> svgs(4);
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&, i] {
            VectorizerConfig cfg;
            cfg.max_threads = 2;
            svgs[i]         = Vectorize(img, cfg).svg;
        });
    }
    for (auto& t : workers) t.join();
    for (int i = 1; i < 4; ++i) EXPECT_EQ(svgs[i], svgs[0]);

    for (const char* name : {"auto", "flat_logo", "illustration", "high_fidelity_photo",
                             "low_fidelity_photo", "3_colors", "6_colors", "16_colors",
                             "shades_of_gray", "bw_logo", "technical_drawing", "line_art"}) {
        const auto cfg = VectorizerConfig::FromPresetName(name);
        const auto res = Vectorize(img, cfg);
        EXPECT_NO_THROW(Render(res)) << name;
    }
}

} // namespace
