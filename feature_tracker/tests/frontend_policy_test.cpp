#include <gtest/gtest.h>

#include "frontend_policy.h"

TEST(FrontendPolicy, PredictsCameraRotationFromGyroscope)
{
    std::deque<GyroSample> samples;
    samples.push_back(GyroSample{0.0, Eigen::Vector3d(0.0, 0.0, 1.0)});
    samples.push_back(GyroSample{0.1, Eigen::Vector3d(0.0, 0.0, 1.0)});
    Eigen::Matrix3d prediction;
    ASSERT_TRUE(computeCameraRotationPrediction(samples, 0.0, 0.1, 0.1,
                                                Eigen::Matrix3d::Identity(), prediction));
    const Eigen::Vector3d projected = prediction * Eigen::Vector3d::UnitX();
    EXPECT_NEAR(std::cos(0.1), projected.x(), 1e-6);
    EXPECT_NEAR(-std::sin(0.1), projected.y(), 1e-6);
}

TEST(FrontendPolicy, RejectsIncompleteOrOversizedImuIntervals)
{
    std::deque<GyroSample> samples;
    samples.push_back(GyroSample{0.01, Eigen::Vector3d::Zero()});
    samples.push_back(GyroSample{0.09, Eigen::Vector3d::Zero()});
    Eigen::Matrix3d prediction;
    EXPECT_FALSE(computeCameraRotationPrediction(samples, 0.0, 0.1, 0.1,
                                                 Eigen::Matrix3d::Identity(), prediction));
    samples.front().timestamp = 0.0;
    samples.back().timestamp = 0.2;
    EXPECT_FALSE(computeCameraRotationPrediction(samples, 0.0, 0.2, 0.1,
                                                 Eigen::Matrix3d::Identity(), prediction));
}

TEST(FrontendPolicy, UsesTrackCountAndParallaxForStereoRefresh)
{
    std::deque<std::map<int, cv::Point2f>> history(2);
    std::map<int, cv::Point2f> current;
    for (int id = 0; id < 25; ++id)
    {
        history[0][id] = cv::Point2f(float(id), 10.0f);
        history[1][id] = cv::Point2f(float(id) + 0.01f, 10.0f);
        current[id] = cv::Point2f(float(id) + 0.02f, 10.0f);
    }
    EXPECT_FALSE(shouldFullStereoRefresh(history, current, 460.0, 10.0));
    for (auto &entry : history[1])
        entry.second.x += 0.05f;
    EXPECT_TRUE(shouldFullStereoRefresh(history, current, 460.0, 10.0));
    current.erase(0);
    while (current.size() >= 20)
        current.erase(current.begin());
    EXPECT_TRUE(shouldFullStereoRefresh(history, current, 460.0, 10.0));
}

TEST(FrontendPolicy, GridSelectionIsBoundedUniformAndDeterministic)
{
    std::vector<GridFeatureCandidate> candidates;
    for (int id = 0; id < 8; ++id)
        candidates.push_back(GridFeatureCandidate{cv::Point2f(10.0f + id * 8.0f, 10.0f),
                                                   id, id + 1, float(8 - id), 1.0f, 10.0f});
    candidates.push_back(GridFeatureCandidate{cv::Point2f(75.0f, 75.0f), 20, 2, 1.0f, 1.0f, 20.0f});
    cv::Mat mask(100, 100, CV_8UC1, cv::Scalar(255));
    const std::vector<GridFeatureCandidate> selected = selectGridFeatures(
        candidates, mask, 100, 100, 2, 2, 4, 2, true);
    ASSERT_EQ(3u, selected.size());
    EXPECT_EQ(7, selected[0].id);
    EXPECT_EQ(4, selected[1].id);
    EXPECT_EQ(20, selected[2].id);
}

int main(int argc, char **argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
