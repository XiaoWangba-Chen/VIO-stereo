#pragma once

#include <string>
#include <map>
#include <vector>

#include <eigen3/Eigen/Dense>

struct StereoNecFrame
{
    std::map<int, Eigen::Vector3d> left_bearings;
    Eigen::Quaterniond delta_q_from_previous = Eigen::Quaterniond::Identity();
    Eigen::Matrix3d rotation_bias_jacobian = Eigen::Matrix3d::Zero();
    Eigen::Vector3d linearized_bg = Eigen::Vector3d::Zero();
    double integration_dt = 0.0;
};

struct StereoNecOptions
{
    int max_frames = 5;
    int min_tracks_per_pair = 15;
    double min_parallax_px = 1.0;
    double focal_length = 460.0;
    double max_bias_norm = 0.5;
    int max_iterations = 10;
};

struct StereoNecStats
{
    int selected_frames = 0;
    int valid_pairs = 0;
    int accepted_tracks = 0;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    double solve_time_ms = 0.0;
};

bool solveStereoNecGyroscopeBias(const std::vector<StereoNecFrame> &frames,
                                 const Eigen::Matrix3d &camera_to_body_rotation,
                                 const Eigen::Vector3d &initial_bg,
                                 const StereoNecOptions &options,
                                 Eigen::Vector3d &solved_bg,
                                 StereoNecStats &stats,
                                 std::string &failure_reason);
