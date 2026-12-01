#pragma once
#include <neroued/vectorizer/vectorizer.h>

namespace neroued::vectorizer::detail {
VectorizerResult RunPipeline(const cv::Mat& input, const VectorizerConfig& config);
}
