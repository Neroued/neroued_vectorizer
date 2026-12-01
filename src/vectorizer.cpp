#include <neroued/vectorizer/vectorizer.h>
#include "detail/icc_utils.h"
#include "pipeline.h"

namespace neroued::vectorizer {
VectorizerResult Vectorize(const std::string& path, const VectorizerConfig& config) {
    return detail::RunPipeline(detail::LoadImageIcc(path), config);
}

VectorizerResult Vectorize(const uint8_t* data, size_t size, const VectorizerConfig& config) {
    return detail::RunPipeline(detail::LoadImageIcc(data, size), config);
}

VectorizerResult Vectorize(const cv::Mat& image, const VectorizerConfig& config) {
    return detail::RunPipeline(image, config);
}
} // namespace neroued::vectorizer
