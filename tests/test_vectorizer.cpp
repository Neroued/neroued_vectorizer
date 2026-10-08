#include <gtest/gtest.h>

#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/vectorizer.h>

#include <opencv2/imgcodecs.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace neroued::vectorizer;

namespace {

cv::Mat MakeImage() {
    cv::Mat image(32, 48, CV_8UC3, cv::Scalar(230, 230, 230));
    image.colRange(0, 24).setTo(cv::Scalar(30, 30, 30));
    return image;
}

void ExpectImageResult(const VectorizerResult& result) {
    EXPECT_EQ(result.width, 48);
    EXPECT_EQ(result.height, 32);
    EXPECT_GT(result.num_shapes, 0);
    EXPECT_FALSE(result.palette.empty());
    EXPECT_NE(result.svg_content.find("<svg "), std::string::npos);
    EXPECT_NE(result.svg_content.find("</svg>"), std::string::npos);
}

class VectorizerInput : public testing::TestWithParam<PipelineMode> {
protected:
    VectorizerConfig Config() const {
        VectorizerConfig config;
        config.pipeline_mode = GetParam();
        return config;
    }
};

TEST_P(VectorizerInput, AcceptsBgrImage) { ExpectImageResult(Vectorize(MakeImage(), Config())); }

TEST_P(VectorizerInput, AcceptsGrayscaleAndOpaqueBgra) {
    cv::Mat gray(32, 48, CV_8UC1, cv::Scalar(128));
    cv::Mat bgra(32, 48, CV_8UC4, cv::Scalar(30, 80, 160, 255));
    ExpectImageResult(Vectorize(gray, Config()));
    ExpectImageResult(Vectorize(bgra, Config()));
}

TEST_P(VectorizerInput, AcceptsEncodedImageBuffer) {
    std::vector<uint8_t> encoded;
    ASSERT_TRUE(cv::imencode(".png", MakeImage(), encoded));
    ExpectImageResult(Vectorize(encoded.data(), encoded.size(), Config()));
}

INSTANTIATE_TEST_SUITE_P(Pipelines, VectorizerInput,
                         testing::Values(PipelineMode::V1, PipelineMode::V2));

TEST(VectorizerInputErrors, RejectsEmptyAndUnsupportedInputs) {
    EXPECT_THROW(Vectorize(cv::Mat()), std::runtime_error);
    EXPECT_THROW(Vectorize(nullptr, 0), std::runtime_error);
    EXPECT_THROW(Vectorize(cv::Mat(32, 48, CV_8UC2)), InputError);
    const uint8_t invalid[] = {1, 2, 3, 4};
    EXPECT_THROW(Vectorize(invalid, sizeof(invalid)), std::runtime_error);
}

} // namespace
