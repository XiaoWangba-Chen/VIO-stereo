#pragma once

#include <deque>
#include <map>
#include <vector>

#include <eigen3/Eigen/Dense>
#include <opencv2/core/core.hpp>

#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif

struct GyroSample
{
    double timestamp;
    Eigen::Vector3d angular_velocity;
};

struct GridFeatureCandidate
{
    cv::Point2f point;
    int id;
    int age;
    float error;
    float corner;
    float border;
};

std::vector<GridFeatureCandidate> selectGridFeatures(
    std::vector<GridFeatureCandidate> candidates, cv::Mat &mask,
    int image_width, int image_height, int rows, int cols,
    int maximum_count, int minimum_distance, bool grid_enabled);

bool computeCameraRotationPrediction(const std::deque<GyroSample> &samples,
                                     double start, double end, double max_dt,
                                     const Eigen::Matrix3d &camera_to_imu,
                                     Eigen::Matrix3d &camera_rotation);

bool shouldFullStereoRefresh(const std::deque<std::map<int, cv::Point2f>> &history,
                             const std::map<int, cv::Point2f> &current,
                             double focal_length, double parallax_threshold_px,
                             int minimum_tracks = 20);

#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
