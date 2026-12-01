#pragma once

#include <neroued/vectorizer/error.h>

#include <array>
#include <charconv>
#include <cmath>
#include <string>

namespace neroued::vectorizer::detail {
inline std::string SvgNumber(double value, int precision = 6) {
    if (!std::isfinite(value)) throw InternalError("non-finite SVG coordinate or paint value");
    std::array<char, 64> buffer{};
    const auto result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                                      std::chars_format::fixed, precision);
    if (result.ec != std::errc()) throw InternalError("SVG number is out of range");
    auto end = result.ptr;
    while (end > buffer.data() && end[-1] == '0') --end;
    if (end > buffer.data() && end[-1] == '.') --end;
    std::string text(buffer.data(), end);
    return text == "-0" ? "0" : text;
}
} // namespace neroued::vectorizer::detail
