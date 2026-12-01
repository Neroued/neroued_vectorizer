#pragma once
#include <neroued/vectorizer/vectorizer.h>
#include <opencv2/core.hpp>

namespace neroued::vectorizer::detail {
VectorizerResult RunPipeline(const cv::Mat& input, const VectorizerConfig& config);
}
