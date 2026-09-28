#include <gtest/gtest.h>

#include "../src/initial/stereo_nec_bias.h"

namespace
{
std::vector<StereoNecFrame> makeSyntheticFrames(const Eigen::Vector3d &expected_bg,
                                                const Eigen::Matrix3d &camera_to_body_rotation,
                                                std::vector<std::map<int, Eigen::Vector3d>> &observations)
{
    const int frame_count = 5;
    observations.resize(frame_count);
    std::vector<Eigen::Matrix3d> body_rotations(frame_count, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> positions(frame_count, Eigen::Vector3d::Zero());
    for (int frame = 1; frame < frame_count; ++frame)
    {
        const Eigen::Vector3d rotation_axis =
            Eigen::Vector3d(0.15 + 0.12 * frame, 0.9 - 0.08 * frame,
                            0.1 + 0.18 * (frame % 2)).normalized();
        body_rotations[frame] = body_rotations[frame - 1] *
            Eigen::AngleAxisd(0.035 + 0.004 * frame, rotation_axis).toRotationMatrix();
        positions[frame] = positions[frame - 1] + Eigen::Vector3d(0.12, 0.015, 0.01);
    }
    for (int id = 0; id < 50; ++id)
    {
        const Eigen::Vector3d world_point(-1.5 + 0.07 * id,
                                          -0.7 + 0.17 * (id % 9),
                                          3.0 + 0.11 * (id % 13));
        for (int frame = 0; frame < frame_count; ++frame)
        {
            const Eigen::Matrix3d camera_rotation =
                body_rotations[frame] * camera_to_body_rotation;
            const Eigen::Vector3d point_camera =
                camera_rotation.transpose() * (world_point - positions[frame]);
            observations[frame].emplace(id, point_camera / point_camera.z());
        }
    }

    std::vector<StereoNecFrame> frames(frame_count);
    const Eigen::Matrix3d jacobian = 0.12 * Eigen::Matrix3d::Identity();
    const Eigen::Vector3d correction = jacobian * expected_bg;
    const Eigen::Quaterniond bias_correction(
        Eigen::AngleAxisd(correction.norm(), correction.normalized()));
    for (int frame = 0; frame < frame_count; ++frame)
    {
        frames[frame].left_bearings = observations[frame];
        if (frame == 0)
            continue;
        const Eigen::Matrix3d true_delta =
            body_rotations[frame - 1].transpose() * body_rotations[frame];
        frames[frame].delta_q_from_previous =
            Eigen::Quaterniond(true_delta) * bias_correction.inverse();
        frames[frame].rotation_bias_jacobian = jacobian;
        frames[frame].linearized_bg.setZero();
        frames[frame].integration_dt = 0.12;
    }
    return frames;
}
}

TEST(StereoNecBias, RecoversSyntheticBias)
{
    const Eigen::Vector3d expected_bg(0.025, -0.018, 0.012);
    std::vector<std::map<int, Eigen::Vector3d>> observations;
    const std::vector<StereoNecFrame> frames =
        makeSyntheticFrames(expected_bg, Eigen::Matrix3d::Identity(), observations);
    StereoNecOptions options;
    options.min_tracks_per_pair = 15;
    options.min_parallax_px = 0.1;
    options.max_iterations = 30;
    Eigen::Vector3d solved_bg = Eigen::Vector3d::Zero();
    StereoNecStats stats;
    std::string reason;
    ASSERT_TRUE(solveStereoNecGyroscopeBias(frames, Eigen::Matrix3d::Identity(),
                                             Eigen::Vector3d::Zero(), options,
                                             solved_bg, stats, reason)) << reason;
    EXPECT_GE(stats.valid_pairs, 2);
    EXPECT_LT((solved_bg - expected_bg).norm(), 1e-2);
}

TEST(StereoNecBias, HandlesCameraToBodyExtrinsicRotation)
{
    const Eigen::Vector3d expected_bg(-0.02, 0.014, 0.018);
    const Eigen::Matrix3d camera_to_body_rotation =
        (Eigen::AngleAxisd(0.45, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitZ())).toRotationMatrix();
    std::vector<std::map<int, Eigen::Vector3d>> observations;
    const std::vector<StereoNecFrame> frames =
        makeSyntheticFrames(expected_bg, camera_to_body_rotation, observations);
    StereoNecOptions options;
    options.max_frames = 4;
    options.min_parallax_px = 0.1;
    options.max_iterations = 30;
    Eigen::Vector3d solved_bg = Eigen::Vector3d::Zero();
    StereoNecStats stats;
    std::string reason;
    ASSERT_TRUE(solveStereoNecGyroscopeBias(frames, camera_to_body_rotation,
                                             Eigen::Vector3d::Zero(), options,
                                             solved_bg, stats, reason)) << reason;
    EXPECT_LT((solved_bg - expected_bg).norm(), 1e-2);
}

TEST(StereoNecBias, RejectsInsufficientTracksWithoutChangingOutput)
{
    std::vector<StereoNecFrame> frames(3);
    for (int frame = 0; frame < 3; ++frame)
    {
        frames[frame].integration_dt = frame == 0 ? 0.0 : 0.1;
        frames[frame].rotation_bias_jacobian = 0.1 * Eigen::Matrix3d::Identity();
    }
    Eigen::Vector3d solved_bg(7.0, 8.0, 9.0);
    StereoNecStats stats;
    StereoNecOptions options;
    std::string reason;
    EXPECT_FALSE(solveStereoNecGyroscopeBias(frames, Eigen::Matrix3d::Identity(),
                                              Eigen::Vector3d::Zero(), options,
                                              solved_bg, stats, reason));
    EXPECT_EQ(Eigen::Vector3d(7.0, 8.0, 9.0), solved_bg);
}

int main(int argc, char **argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
