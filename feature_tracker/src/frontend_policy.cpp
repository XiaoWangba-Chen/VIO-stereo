#include "frontend_policy.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc/imgproc.hpp>
#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif


namespace
{
Eigen::Vector3d interpolateGyro(const GyroSample &a, const GyroSample &b, double timestamp)
{
    const double span = b.timestamp - a.timestamp;
    if (span <= 0.0)
        return a.angular_velocity;
    const double alpha = std::max(0.0, std::min(1.0, (timestamp - a.timestamp) / span));
    return (1.0 - alpha) * a.angular_velocity + alpha * b.angular_velocity;
}
}

std::vector<GridFeatureCandidate> selectGridFeatures(
    std::vector<GridFeatureCandidate> candidates, cv::Mat &mask,
    int image_width, int image_height, int rows, int cols,
    int maximum_count, int minimum_distance, bool grid_enabled)
{
    if (grid_enabled)
        std::sort(candidates.begin(), candidates.end(),
                  [](const GridFeatureCandidate &a, const GridFeatureCandidate &b) {
            if (a.age != b.age) return a.age > b.age;
            if (a.error != b.error) return a.error < b.error;
            if (a.corner != b.corner) return a.corner > b.corner;
            if (a.border != b.border) return a.border > b.border;
            return a.id < b.id;
        });
    else
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const GridFeatureCandidate &a, const GridFeatureCandidate &b) {
            return a.age > b.age;
        });
    const int quota = (maximum_count + rows * cols - 1) / (rows * cols);
    std::vector<int> counts(rows * cols, 0);
    std::vector<GridFeatureCandidate> selected;
    selected.reserve(std::min<int>(maximum_count, candidates.size()));
    for (const GridFeatureCandidate &candidate : candidates)
    {
        const int col = std::min(cols - 1, std::max(0, int(candidate.point.x * cols / image_width)));
        const int row = std::min(rows - 1, std::max(0, int(candidate.point.y * rows / image_height)));
        const int cell = row * cols + col;
        if ((grid_enabled && counts[cell] >= quota) ||
            mask.at<uchar>(candidate.point) != 255 || int(selected.size()) >= maximum_count)
            continue;
        selected.push_back(candidate);
        counts[cell]++;
        cv::circle(mask, candidate.point, minimum_distance, 0, -1);
    }
    return selected;
}

bool computeCameraRotationPrediction(const std::deque<GyroSample> &samples,
                                     double start, double end, double max_dt,
                                     const Eigen::Matrix3d &camera_to_imu,
                                     Eigen::Matrix3d &camera_rotation)
{
    if (start < 0.0 || end <= start || end - start > max_dt || samples.size() < 2 ||
        samples.front().timestamp > start || samples.back().timestamp < end)
        return false;
    std::size_t begin = 0;
    while (begin + 1 < samples.size() && samples[begin + 1].timestamp < start)
        ++begin;
    Eigen::Quaterniond delta = Eigen::Quaterniond::Identity();
    double previous_time = start;
    Eigen::Vector3d previous_gyro = interpolateGyro(samples[begin], samples[begin + 1], start);
    for (std::size_t i = begin + 1; i < samples.size() && previous_time < end; ++i)
    {
        const double current_time = std::min(end, samples[i].timestamp);
        Eigen::Vector3d current_gyro = samples[i].angular_velocity;
        if (current_time == end && samples[i].timestamp > end)
            current_gyro = interpolateGyro(samples[i - 1], samples[i], end);
        const double dt = current_time - previous_time;
        const Eigen::Vector3d increment = 0.5 * (previous_gyro + current_gyro) * dt;
        const double angle = increment.norm();
        if (angle > 1e-12)
            delta = delta * Eigen::Quaterniond(Eigen::AngleAxisd(angle, increment / angle));
        previous_time = current_time;
        previous_gyro = current_gyro;
    }
    if (previous_time < end - 1e-9)
        return false;
    camera_rotation = camera_to_imu.transpose() *
                      delta.normalized().toRotationMatrix().transpose() * camera_to_imu;
    return camera_rotation.array().isFinite().all();
}

bool shouldFullStereoRefresh(const std::deque<std::map<int, cv::Point2f>> &history,
                             const std::map<int, cv::Point2f> &current,
                             double focal_length, double parallax_threshold_px,
                             int minimum_tracks)
{
    if (history.size() < 2)
        return true;
    const std::map<int, cv::Point2f> &older = history[0];
    const std::map<int, cv::Point2f> &newer = history[1];
    int count = 0;
    double sum = 0.0;
    for (const auto &entry : older)
    {
        const auto found = newer.find(entry.first);
        if (found == newer.end() || current.count(entry.first) == 0)
            continue;
        sum += cv::norm(entry.second - found->second) * focal_length;
        count++;
    }
    return count < minimum_tracks || count == 0 || sum / count >= parallax_threshold_px;
}

#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
