#include "detail/icc_utils.h"
#include "pipeline.h"

#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/vectorizer.h>
#include <opencv2/imgproc.hpp>

#include <limits>

namespace neroued::vectorizer {
namespace {

cv::Mat ImageViewToBgrMat(const ImageView& pixels) {
    if (!pixels.data) throw InputError("image data pointer must not be null");
    if (pixels.width <= 0 || pixels.height <= 0)
        throw InputError("image width and height must be positive");
    if (static_cast<size_t>(pixels.width) * static_cast<size_t>(pixels.height) >
        static_cast<size_t>(std::numeric_limits<int>::max() / 8))
        throw InputError("image dimensions exceed maximum supported pixel count");

    int depth        = CV_8U;
    int channels     = 3;
    bool swap_rb     = false;
    size_t elem_size = 1;

    switch (pixels.format) {
    case PixelFormat::Gray8:
        depth    = CV_8U;
        channels = 1;
        break;
    case PixelFormat::Rgb8:
        depth    = CV_8U;
        channels = 3;
        swap_rb  = true;
        break;
    case PixelFormat::Rgba8:
        depth    = CV_8U;
        channels = 4;
        swap_rb  = true;
        break;
    case PixelFormat::Bgr8:
        depth    = CV_8U;
        channels = 3;
        break;
    case PixelFormat::Bgra8:
        depth    = CV_8U;
        channels = 4;
        break;
    case PixelFormat::Gray16:
        depth     = CV_16U;
        channels  = 1;
        elem_size = 2;
        break;
    case PixelFormat::Rgb16:
        depth     = CV_16U;
        channels  = 3;
        elem_size = 2;
        swap_rb   = true;
        break;
    case PixelFormat::Rgba16:
        depth     = CV_16U;
        channels  = 4;
        elem_size = 2;
        swap_rb   = true;
        break;
    case PixelFormat::Bgr16:
        depth     = CV_16U;
        channels  = 3;
        elem_size = 2;
        break;
    case PixelFormat::Bgra16:
        depth     = CV_16U;
        channels  = 4;
        elem_size = 2;
        break;
    default:
        throw InputError("unsupported pixel format");
    }

    const size_t min_stride =
        static_cast<size_t>(pixels.width) * static_cast<size_t>(channels) * elem_size;
    const size_t step = pixels.stride_bytes == 0 ? min_stride : pixels.stride_bytes;
    if (step < min_stride) throw InputError("image stride_bytes is smaller than one packed row");

    const cv::Mat view(pixels.height, pixels.width, CV_MAKETYPE(depth, channels),
                       const_cast<void*>(pixels.data), step);
    if (!swap_rb) return view;

    cv::Mat converted;
    cv::cvtColor(view, converted, channels == 4 ? cv::COLOR_RGBA2BGRA : cv::COLOR_RGB2BGR);
    return converted;
}

} // namespace

VectorizerResult Vectorize(const std::filesystem::path& image_path,
                           const VectorizerConfig& config) {
    return detail::RunPipeline(detail::LoadImageIcc(image_path.string()), config);
}

VectorizerResult Vectorize(std::span<const uint8_t> encoded_bytes, const VectorizerConfig& config) {
    return detail::RunPipeline(detail::LoadImageIcc(encoded_bytes.data(), encoded_bytes.size()),
                               config);
}

VectorizerResult Vectorize(const ImageView& pixels, const VectorizerConfig& config) {
    return detail::RunPipeline(ImageViewToBgrMat(pixels), config);
}

} // namespace neroued::vectorizer
