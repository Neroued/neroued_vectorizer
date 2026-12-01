#pragma once

/// \file color_space.h
/// \brief Fast perceptual color conversions (sRGB, linear RGB, OKLab x 100, Rec.601 luma).

#include <neroued/vectorizer/color.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace neroued::vectorizer::detail {

using Color3  = cv::Vec3d; // Encoded sRGB in [0, 1]
using Color4  = cv::Vec4d; // Straight RGBA in [0, 1]
using Premul4 = cv::Vec4d; // Premultiplied RGBA in [0, 1]

inline const std::array<double, 256>& Srgb8ToLinearLut() {
    static const std::array<double, 256> lut = [] {
        std::array<double, 256> table{};
        for (int i = 0; i < 256; ++i) {
            const double v = i / 255.0;
            table[i]       = v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
        }
        return table;
    }();
    return lut;
}

inline double SrgbToLinearD(double c) {
    c = std::clamp(c, 0.0, 1.0);
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

inline double LinearToSrgbD(double c) {
    c = std::clamp(c, 0.0, 1.0);
    return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

/// Convert encoded sRGB in [0, 1] to OKLab scaled by 100 (black=0, white=100).
inline Color3 SrgbToOkLab(const Color3& srgb) {
    const double r = SrgbToLinearD(srgb[0]);
    const double g = SrgbToLinearD(srgb[1]);
    const double b = SrgbToLinearD(srgb[2]);
    const double l = std::cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const double m = std::cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const double s = std::cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return {100.0 * (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s),
            100.0 * (1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s),
            100.0 * (0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)};
}

/// Convert OKLab scaled by 100 back to encoded sRGB in [0, 1].
inline Color3 OkLabToSrgb(const Color3& lab) {
    const double L  = lab[0] * 0.01;
    const double a  = lab[1] * 0.01;
    const double b  = lab[2] * 0.01;
    const double l_ = L + 0.3963377774 * a + 0.2158037573 * b;
    const double m_ = L - 0.1055613458 * a - 0.0638541728 * b;
    const double s_ = L - 0.0894841775 * a - 1.2914855480 * b;
    const double l  = l_ * l_ * l_;
    const double m  = m_ * m_ * m_;
    const double s  = s_ * s_ * s_;
    const double r  = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    const double g  = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    const double bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    return {LinearToSrgbD(r), LinearToSrgbD(g), LinearToSrgbD(bl)};
}

/// Convert 8-bit sRGB [0, 255] to OKLab scaled by 100 using LUT.
inline Color3 Srgb255ToOkLab(double r255, double g255, double b255) {
    return SrgbToOkLab({r255 / 255.0, g255 / 255.0, b255 / 255.0});
}

inline Color3 SrgbU8ToOkLab(uint8_t r, uint8_t g, uint8_t b) {
    const auto& lut = Srgb8ToLinearLut();
    const double lr = lut[r], lg = lut[g], lb = lut[b];
    const double l = std::cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
    const double m = std::cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
    const double s = std::cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
    return {100.0 * (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s),
            100.0 * (1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s),
            100.0 * (0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)};
}

inline double OkLabDistSq(const Color3& a, const Color3& b) {
    const double dl = a[0] - b[0], da = a[1] - b[1], db = a[2] - b[2];
    return dl * dl + da * da + db * db;
}

inline double OkLabDist(const Color3& a, const Color3& b) { return std::sqrt(OkLabDistSq(a, b)); }

inline double SrgbColorError(const Color3& a, const Color3& b) {
    return OkLabDist(SrgbToOkLab(a), SrgbToOkLab(b));
}

/// Worst-case perceptual 100*OKLab error between straight RGBA pixels over black and white.
inline double VisibleError(const Color4& a, const Color4& b) {
    const Color3 ca_blk(a[0] * a[3], a[1] * a[3], a[2] * a[3]);
    const Color3 cb_blk(b[0] * b[3], b[1] * b[3], b[2] * b[3]);
    const double e_blk = SrgbColorError(ca_blk, cb_blk);
    if (a[3] >= 0.9999 && b[3] >= 0.9999) return e_blk;
    const Color3 ca_wht = ca_blk + Color3::all(1.0 - a[3]);
    const Color3 cb_wht = cb_blk + Color3::all(1.0 - b[3]);
    return std::max(e_blk, SrgbColorError(ca_wht, cb_wht));
}

inline uint8_t LumaU8(uint8_t r, uint8_t g, uint8_t b) {
    return static_cast<uint8_t>((static_cast<uint32_t>(r) * 299u + static_cast<uint32_t>(g) * 587u +
                                 static_cast<uint32_t>(b) * 114u + 500u) /
                                1000u);
}

inline double LumaD(const Color3& srgb) {
    return 0.299 * srgb[0] + 0.587 * srgb[1] + 0.114 * srgb[2];
}

inline Premul4 ToPremul(const Color4& c) { return {c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]}; }

inline Color4 FromPremul(const Premul4& p) {
    const double a = std::clamp(p[3], 0.0, 1.0);
    if (a <= 1e-12) return {0.0, 0.0, 0.0, 0.0};
    return {std::clamp(p[0] / a, 0.0, 1.0), std::clamp(p[1] / a, 0.0, 1.0),
            std::clamp(p[2] / a, 0.0, 1.0), a};
}

} // namespace neroued::vectorizer::detail
