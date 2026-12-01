#pragma once

/// \file vectorizer.h
/// \brief Dependency-free C++20 public entry points for raster-to-SVG vectorization.

#include <neroued/vectorizer/config.h>
#include <neroued/vectorizer/result.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace neroued::vectorizer {

/// Sample layout of an in-memory pixel buffer passed via ImageView.
enum class PixelFormat {
    Gray8,
    Rgb8,
    Rgba8,
    Bgr8,
    Bgra8,
    Gray16,
    Rgb16,
    Rgba16,
    Bgr16,
    Bgra16,
};

/// Non-owning view over a 2D raster pixel buffer (row-major, optional custom row stride).
struct ImageView {
    const void* data    = nullptr;
    int width           = 0;
    int height          = 0;
    size_t stride_bytes = 0; ///< Bytes per row; 0 means tightly packed.
    PixelFormat format  = PixelFormat::Rgb8;
};

/// Vectorize an encoded raster image file on disk (PNG, JPEG, GIF, WebP, BMP, TIFF; ICC & EXIF
/// aware).
VectorizerResult Vectorize(const std::filesystem::path& image_path,
                           const VectorizerConfig& config = {});

/// Vectorize an encoded image byte buffer in memory (PNG, JPEG, GIF, WebP, BMP, TIFF; ICC & EXIF
/// aware).
VectorizerResult Vectorize(std::span<const uint8_t> encoded_bytes,
                           const VectorizerConfig& config = {});

/// Vectorize a raw 2D pixel buffer (8-bit or 16-bit Gray / RGB / RGBA / BGR / BGRA).
/// Alpha is preserved; RGB values where alpha == 0 have no effect.
VectorizerResult Vectorize(const ImageView& pixels, const VectorizerConfig& config = {});

} // namespace neroued::vectorizer
