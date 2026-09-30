#include <gtest/gtest.h>

#include "learned_frontend.h"

TEST(LearnedFrontend, SelectsByScoreAndDistance)
{
    cv::Mat mask(100, 100, CV_8UC1, cv::Scalar(255));
    std::vector<cv::Point2f> existing{cv::Point2f(10.0f, 10.0f)};
    std::vector<LearnedKeypoint> candidates{
        {cv::Point2f(12.0f, 10.0f), 0.99f},
        {cv::Point2f(50.0f, 50.0f), 0.70f},
        {cv::Point2f(80.0f, 80.0f), 0.90f},
        {cv::Point2f(52.0f, 50.0f), 0.80f}};

    const std::vector<LearnedKeypoint> selected = selectLearnedCandidates(
        candidates, existing, mask, 3, 5.0f, 0.1f);

    ASSERT_EQ(2u, selected.size());
    EXPECT_EQ(cv::Point2f(80.0f, 80.0f), selected[0].point);
    EXPECT_EQ(cv::Point2f(52.0f, 50.0f), selected[1].point);
}

TEST(LearnedFrontend, RespectsMaskAndThreshold)
{
    cv::Mat mask(30, 30, CV_8UC1, cv::Scalar(255));
    mask.at<uchar>(10, 10) = 0;
    std::vector<LearnedKeypoint> candidates{
        {cv::Point2f(10.0f, 10.0f), 0.9f},
        {cv::Point2f(20.0f, 20.0f), 0.01f},
        {cv::Point2f(25.0f, 25.0f), 0.8f}};
    const std::vector<LearnedKeypoint> selected = selectLearnedCandidates(
        candidates, {}, mask, 10, 2.0f, 0.1f);
    ASSERT_EQ(1u, selected.size());
    EXPECT_EQ(cv::Point2f(25.0f, 25.0f), selected[0].point);
}

int main(int argc, char **argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
