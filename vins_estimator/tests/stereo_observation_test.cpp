#include <gtest/gtest.h>

#include "../src/feature_manager.h"

int NUM_OF_CAM = 1;
double INIT_DEPTH = 5.0;
double MIN_PARALLAX = 10.0 / FOCAL_LENGTH;
int FEATURE_QUALITY_PRUNING = 1;
double FEATURE_REPROJECTION_ERROR_MAX = 3.0;
int FEATURE_BAD_STREAK_LIMIT = 2;
int FEATURE_MIN_BACKEND_COUNT = 2;

namespace
{
FeatureFrameObservation makeObservation(bool with_right, double depth)
{
    FeatureFrameObservation observation;
    observation.has_left = true;
    observation.left.camera_id = 0;
    observation.left.point << 0.1, -0.2, 1.0;
    if (with_right)
    {
        observation.has_right = true;
        observation.right.camera_id = 1;
        observation.right.point << 0.08, -0.2, 1.0;
    }
    if (std::isfinite(depth))
    {
        observation.has_stereo_depth = true;
        observation.stereo_depth = depth;
    }
    return observation;
}
}

TEST(StereoObservation, KeepsRightObservationOnSameFrame)
{
    FeaturePerFrame frame(makeObservation(true, 2.5), 0.0);
    EXPECT_TRUE(frame.is_stereo);
    EXPECT_TRUE(frame.has_stereo_depth);
    EXPECT_DOUBLE_EQ(2.5, frame.stereo_depth);
    EXPECT_DOUBLE_EQ(0.08, frame.right_point.x());
}

TEST(StereoObservation, MissingDepthFallsBack)
{
    FeaturePerId feature(7, 0);
    feature.feature_per_frame.emplace_back(
        makeObservation(false, std::numeric_limits<double>::quiet_NaN()), 0.0);
    EXPECT_FALSE(feature.initializeStereoDepth());
    EXPECT_LT(feature.estimated_depth, 0.0);
}

TEST(StereoObservation, InitializesOnlyOnceFromAnchor)
{
    FeaturePerId feature(8, 0);
    feature.feature_per_frame.emplace_back(makeObservation(true, 3.0), 0.0);
    ASSERT_TRUE(feature.initializeStereoDepth());
    EXPECT_DOUBLE_EQ(3.0, feature.estimated_depth);
    feature.feature_per_frame.front().stereo_depth = 4.0;
    EXPECT_FALSE(feature.initializeStereoDepth());
    EXPECT_DOUBLE_EQ(3.0, feature.estimated_depth);
}

TEST(StereoObservation, RemovingRightObservationPreservesLeftTrack)
{
    FeaturePerFrame frame(makeObservation(true, 2.5), 0.0);
    const Eigen::Vector3d left_point = frame.point;
    const Eigen::Vector2d left_uv = frame.uv;
    frame.removeRightObservation();

    EXPECT_FALSE(frame.is_stereo);
    EXPECT_FALSE(frame.has_stereo_depth);
    EXPECT_TRUE(std::isnan(frame.stereo_depth));
    EXPECT_TRUE(frame.point.isApprox(left_point));
    EXPECT_TRUE(frame.uv.isApprox(left_uv));
}

TEST(StereoObservation, CarriesFrontendQualityMetadata)
{
    FeatureFrameObservation observation = makeObservation(false, 2.5);
    observation.left.track_age = 7;
    observation.left.tracking_error = 1.25;
    FeaturePerFrame frame(observation, 0.0);
    EXPECT_EQ(7, frame.track_age);
    EXPECT_DOUBLE_EQ(1.25, frame.tracking_error);
}

TEST(StereoObservation, PrunesOnlyAfterBadStreakAndHonorsFeatureFloor)
{
    Eigen::Matrix3d rotations[WINDOW_SIZE + 1];
    for (int index = 0; index <= WINDOW_SIZE; ++index)
        rotations[index].setIdentity();
    FeatureManager manager(rotations);
    for (int id = 0; id < 4; ++id)
    {
        manager.feature.emplace_back(id, 0);
        FeaturePerId &feature = manager.feature.back();
        feature.feature_per_frame.emplace_back(makeObservation(false, 2.0), 0.0);
        feature.feature_per_frame.emplace_back(makeObservation(false, 2.0), 0.0);
        feature.quality_bad_streak = id == 0 ? 1 : 2;
    }
    EXPECT_EQ(2, manager.pruneLowQuality());
    EXPECT_EQ(2, manager.getFeatureCount());
    EXPECT_EQ(1, manager.feature.front().quality_bad_streak);
}

int main(int argc, char **argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
