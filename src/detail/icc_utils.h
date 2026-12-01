/// \file detail/icc_utils.h
/// \brief ICC color profile extraction and conversion using lcms2.
///
/// Handles JPEG/PNG ICC profiles and EXIF orientation, retaining alpha and 16-bit depth.

#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace neroued::vectorizer::detail {

/// Load an image from file with ICC color management.
///
/// If the file contains an embedded ICC profile (e.g. CMYK JPEG with a print
/// profile), the pixel data is converted to sRGB. For CMYK JPEGs, the raw
/// CMYK channels are read via libjpeg and transformed through lcms2.
/// Untagged images are interpreted as sRGB. Profiled input requires lcms2/libjpeg.
///
/// \param path  Path to the image file.
/// \return Gray/BGR/BGRA uint8 or uint16 image in sRGB, after orientation.
/// \throws std::runtime_error if the file cannot be loaded.
cv::Mat LoadImageIcc(const std::string& path);

/// Load an image from an in-memory buffer with ICC color management.
///
/// Same behavior as the file-path overload but operates on raw bytes
/// (e.g. from an HTTP multipart upload).
///
/// \param data  Pointer to the image bytes.
/// \param size  Number of bytes.
/// \return Gray/BGR/BGRA uint8 or uint16 image in sRGB, after orientation.
/// \throws std::runtime_error if the buffer cannot be decoded.
cv::Mat LoadImageIcc(const uint8_t* data, size_t size);

} // namespace neroued::vectorizer::detail
