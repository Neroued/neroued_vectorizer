#pragma once

/// \file opencv.h
/// \brief Optional header-only bridge for passing cv::Mat directly to neroued::vectorizer.

#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/vectorizer.h>
#include <opencv2/core.hpp>

namespace neroued::vectorizer {

/// Vectorize a uint8 or uint16 Gray, BGR, or BGRA cv::Mat (supports non-contiguous ROIs).
inline VectorizerResult Vectorize(const cv::Mat& bgr_image, const VectorizerConfig& config = {}) {
    if (bgr_image.empty()) throw InputError("image must not be empty");
    if (bgr_image.dims != 2) throw InputError("image must be a 2D array");

    const int depth = bgr_image.depth();
    const int ch    = bgr_image.channels();
    PixelFormat fmt = PixelFormat::Bgr8;
    if (depth == CV_8U) {
        if (ch == 1)
            fmt = PixelFormat::Gray8;
        else if (ch == 3)
            fmt = PixelFormat::Bgr8;
        else if (ch == 4)
            fmt = PixelFormat::Bgra8;
        else
            throw InputError("image must have 1, 3, or 4 channels");
    } else if (depth == CV_16U) {
        if (ch == 1)
            fmt = PixelFormat::Gray16;
        else if (ch == 3)
            fmt = PixelFormat::Bgr16;
        else if (ch == 4)
            fmt = PixelFormat::Bgra16;
        else
            throw InputError("image must have 1, 3, or 4 channels");
    } else {
        throw InputError("image samples must be uint8 or uint16");
    }

    ImageView view;
    view.data         = bgr_image.data;
    view.width        = bgr_image.cols;
    view.height       = bgr_image.rows;
    view.stride_bytes = bgr_image.step[0];
    view.format       = fmt;
    return Vectorize(view, config);
}

} // namespace neroued::vectorizer
