#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/image_encodings.h>
#include <sensor_msgs/PointCloud.h>
#include <std_msgs/Bool.h>
#include <cv_bridge/cv_bridge.h>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <deque>
#include <condition_variable>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <set>

#include "feature_tracker.h"
#include "frontend_policy.h"
#include "stereo_matcher.h"

#define SHOW_UNDISTORTION 0

namespace
{
const std::size_t SYNC_QUEUE_LIMIT = 100;

struct StereoSyncStats
{
    uint64_t left_received = 0;
    uint64_t right_received = 0;
    uint64_t paired = 0;
    uint64_t left_unpaired = 0;
    uint64_t right_unpaired = 0;
    uint64_t out_of_order = 0;
    uint64_t queue_overflow = 0;
    uint64_t restart_count = 0;
    std::size_t max_queue_depth = 0;
};

std::deque<sensor_msgs::ImageConstPtr> left_image_buf;
std::deque<sensor_msgs::ImageConstPtr> right_image_buf;
StereoSyncStats sync_stats;
ros::Time last_left_received;
ros::Time last_right_received;
bool image_dimensions_checked = false;
std::ofstream benchmark_trace;
std::mutex benchmark_trace_mutex;
std::mutex imu_mutex;

std::deque<GyroSample> gyro_buffer;
double last_tracker_image_time = -1.0;
uint64_t imu_prediction_used = 0;
uint64_t imu_prediction_fallback = 0;
std::deque<std::map<int, cv::Point2f>> published_feature_history;
std::unique_ptr<LearnedResultCache> learned_result_cache;
uint64_t learned_cache_hits = 0;
uint64_t learned_cache_misses = 0;

int64_t monotonicNanoseconds()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void writeFeatureTiming(uint64_t stamp_ns, int64_t start_ns, int64_t feature_end_ns,
                        double feature_ms, double stereo_ms, int64_t publish_ns,
                        std::size_t stereo_queue_depth, bool estimator_published,
                        std::size_t stereo_candidates, bool full_stereo_refresh,
                        int grid_occupied_cells, double grid_entropy,
                        int quality_rejected, bool imu_used, int active_tracks,
                        double mean_track_age, int ransac_input, int ransac_inliers,
                        int klt_input, int klt_survived, int stereo_accepted,
                        double stereo_epipolar_mean, double stereo_fb_mean,
                        int learned_keypoints, int learned_matches,
                        int learned_recovered, int learned_added)
{
    if (!benchmark_trace.is_open())
        return;
    std::lock_guard<std::mutex> lock(benchmark_trace_mutex);
    benchmark_trace << stamp_ns << ',' << start_ns << ',' << feature_end_ns << ','
                    << feature_ms << ',';
    if (stereo_ms >= 0.0)
        benchmark_trace << stereo_ms;
    benchmark_trace << ',' << publish_ns << ',' << stereo_queue_depth << ','
                    << (estimator_published ? 1 : 0) << ',' << stereo_candidates << ','
                    << (full_stereo_refresh ? 1 : 0)
                    << ',' << grid_occupied_cells << ',' << grid_entropy << ','
                    << quality_rejected << ',' << (imu_used ? 1 : 0) << ','
                    << active_tracks << ',' << mean_track_age << ',' << ransac_input << ','
                    << ransac_inliers << ',' << klt_input << ',' << klt_survived << ','
                    << stereo_accepted << ',' << stereo_epipolar_mean << ','
                    << stereo_fb_mean << ',' << learned_keypoints << ','
                    << learned_matches << ',' << learned_recovered << ','
                    << learned_added << '\n';
    benchmark_trace.flush();
}

bool rotationPrediction(double start, double end, Eigen::Matrix3d &camera_rotation)
{
    if (!IMU_GUIDED_KLT)
        return false;
    std::lock_guard<std::mutex> lock(imu_mutex);
    return computeCameraRotationPrediction(gyro_buffer, start, end, IMU_PREDICTION_MAX_DT,
                                           LEFT_CAMERA_TO_IMU_ROTATION, camera_rotation);
}

void imuCallback(const sensor_msgs::ImuConstPtr &message)
{
    const double timestamp = message->header.stamp.toSec();
    const Eigen::Vector3d gyro(message->angular_velocity.x, message->angular_velocity.y,
                               message->angular_velocity.z);
    std::lock_guard<std::mutex> lock(imu_mutex);
    if (!gyro_buffer.empty() && timestamp <= gyro_buffer.back().timestamp)
        return;
    gyro_buffer.push_back(GyroSample{timestamp, gyro});
    while (!gyro_buffer.empty() && timestamp - gyro_buffer.front().timestamp > 2.0)
        gyro_buffer.pop_front();
}

bool predictKeyframe(const std::map<int, cv::Point2f> &current)
{
    return shouldFullStereoRefresh(published_feature_history, current, FOCAL_LENGTH,
                                   KEYFRAME_PARALLAX_PX, 20);
}
}

ros::Publisher pub_img, pub_match, pub_stereo_feature;
ros::Publisher pub_restart;

FeatureTracker trackerData[MAX_NUM_OF_CAM];
double first_image_time;
int pub_count = 1;
bool first_image_flag = true;
double last_image_time = 0;
bool init_pub = false;
std::unique_ptr<StereoMatcher> stereo_matcher;

namespace
{
struct StereoMatchJob
{
    bool reset = false;
    cv::Mat left_image;
    cv::Mat right_image;
    std::vector<cv::Point2f> left_pixels;
    std::vector<cv::Point2f> left_normalized;
    std::vector<int> feature_ids;
    std::vector<int> active_feature_ids;
    std_msgs::Header header;
    sensor_msgs::PointCloudPtr estimator_features;
    int64_t frame_start_ns = 0;
    int64_t feature_end_ns = 0;
    double feature_ms = 0.0;
    std::size_t queue_depth = 0;
    bool full_stereo_refresh = false;
    int grid_occupied_cells = 0;
    double grid_entropy = 0.0;
    int quality_rejected = 0;
    bool imu_used = false;
    int active_tracks = 0;
    double mean_track_age = 0.0;
    int ransac_input = 0;
    int ransac_inliers = 0;
    int klt_input = 0;
    int klt_survived = 0;
    int learned_keypoints = 0;
    int learned_matches = 0;
    int learned_recovered = 0;
    int learned_added = 0;
};

std::deque<StereoMatchJob> stereo_job_queue;
std::mutex stereo_job_mutex;
std::condition_variable stereo_job_condition;
std::thread stereo_worker;
bool stereo_worker_stopping = false;
std::size_t stereo_job_max_depth = 0;
uint64_t stereo_jobs_processed = 0;
}

namespace
{
void printSyncStats()
{
    if (NUM_OF_CAM != 2)
        return;
    ROS_INFO("stereo sync: left=%llu right=%llu paired=%llu left_unpaired=%llu "
             "right_unpaired=%llu out_of_order=%llu overflow=%llu restarts=%llu max_queue=%zu",
             static_cast<unsigned long long>(sync_stats.left_received),
             static_cast<unsigned long long>(sync_stats.right_received),
             static_cast<unsigned long long>(sync_stats.paired),
             static_cast<unsigned long long>(sync_stats.left_unpaired),
             static_cast<unsigned long long>(sync_stats.right_unpaired),
             static_cast<unsigned long long>(sync_stats.out_of_order),
             static_cast<unsigned long long>(sync_stats.queue_overflow),
             static_cast<unsigned long long>(sync_stats.restart_count),
             sync_stats.max_queue_depth);
}

void printStereoStats()
{
    if (!stereo_matcher)
        return;
    const StereoMatchStats &stats = stereo_matcher->stats();
    const uint64_t accepted = stats.outcomes[STEREO_ACCEPTED];
    const double match_rate = stats.candidates == 0 ? 0.0 :
        100.0 * static_cast<double>(accepted) / static_cast<double>(stats.candidates);
    ROS_INFO("stereo match: frames=%llu candidates=%llu accepted=%llu rate=%.2f%% "
             "flow=%llu border=%llu fb=%llu epipolar=%llu disparity=%llu depth=%llu",
             static_cast<unsigned long long>(stats.frames),
             static_cast<unsigned long long>(stats.candidates),
             static_cast<unsigned long long>(accepted), match_rate,
             static_cast<unsigned long long>(stats.outcomes[STEREO_REJECT_FLOW]),
             static_cast<unsigned long long>(stats.outcomes[STEREO_REJECT_BORDER]),
             static_cast<unsigned long long>(stats.outcomes[STEREO_REJECT_FB]),
             static_cast<unsigned long long>(stats.outcomes[STEREO_REJECT_EPIPOLAR]),
             static_cast<unsigned long long>(stats.outcomes[STEREO_REJECT_DISPARITY]),
             static_cast<unsigned long long>(stats.outcomes[STEREO_REJECT_DEPTH_RANGE]));
}

void publishRestart()
{
    std_msgs::Bool restart_flag;
    restart_flag.data = true;
    pub_restart.publish(restart_flag);
    sync_stats.restart_count++;
}

void resetTrackerForDiscontinuity()
{
    ROS_WARN("image stream discontinued; reset the feature tracker");
    first_image_flag = true;
    first_image_time = 0;
    last_image_time = 0;
    pub_count = 1;
    init_pub = false;
    trackerData[0] = FeatureTracker();
    trackerData[0].readIntrinsicParameter(CAM_NAMES[0]);
    last_tracker_image_time = -1.0;
    published_feature_history.clear();
    {
        std::lock_guard<std::mutex> lock(imu_mutex);
        gyro_buffer.clear();
    }
    if (stereo_matcher)
    {
        StereoMatchJob job;
        job.reset = true;
        std::lock_guard<std::mutex> lock(stereo_job_mutex);
        stereo_job_queue.push_back(job);
        stereo_job_condition.notify_one();
    }
    publishRestart();
}

sensor_msgs::PointCloudPtr makeStereoDiagnosticMessage(
    const std_msgs::Header &header, const std::vector<StereoMatch> &matches)
{
    sensor_msgs::PointCloudPtr message(new sensor_msgs::PointCloud);
    message->header = header;

    const char *channel_names[] = {
        "feature_id", "left_u", "left_v", "right_x", "right_y",
        "right_u", "right_v", "right_velocity_x", "right_velocity_y",
        "stereo_depth", "fb_error", "epipolar_error", "reject_code"};
    message->channels.resize(sizeof(channel_names) / sizeof(channel_names[0]));
    for (std::size_t channel = 0; channel < message->channels.size(); ++channel)
    {
        message->channels[channel].name = channel_names[channel];
        message->channels[channel].values.reserve(matches.size());
    }
    message->points.reserve(matches.size());

    for (const StereoMatch &match : matches)
    {
        geometry_msgs::Point32 point;
        point.x = match.left_normalized.x;
        point.y = match.left_normalized.y;
        point.z = 1.0f;
        message->points.push_back(point);

        message->channels[0].values.push_back(static_cast<float>(match.feature_id));
        message->channels[1].values.push_back(match.left_pixel.x);
        message->channels[2].values.push_back(match.left_pixel.y);
        message->channels[3].values.push_back(match.right_normalized.x);
        message->channels[4].values.push_back(match.right_normalized.y);
        message->channels[5].values.push_back(match.right_pixel.x);
        message->channels[6].values.push_back(match.right_pixel.y);
        message->channels[7].values.push_back(match.right_velocity.x);
        message->channels[8].values.push_back(match.right_velocity.y);
        message->channels[9].values.push_back(match.depth);
        message->channels[10].values.push_back(match.fb_error);
        message->channels[11].values.push_back(match.epipolar_error);
        message->channels[12].values.push_back(static_cast<float>(match.reject_code));
    }
    return message;
}

sensor_msgs::PointCloudPtr makeStereoEstimatorMessage(
    const sensor_msgs::PointCloud &left_features, const std::vector<StereoMatch> &matches)
{
    sensor_msgs::PointCloudPtr message(new sensor_msgs::PointCloud);
    message->header = left_features.header;
    const char *channel_names[] = {
        "id", "u", "v", "velocity_x", "velocity_y", "stereo_depth",
        "track_age", "klt_error"};
    message->channels.resize(8);
    for (std::size_t channel = 0; channel < message->channels.size(); ++channel)
        message->channels[channel].name = channel_names[channel];

    std::map<int, const StereoMatch *> matches_by_id;
    for (const StereoMatch &match : matches)
        matches_by_id[match.feature_id] = &match;

    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (std::size_t index = 0; index < left_features.points.size(); ++index)
    {
        const int encoded_id = static_cast<int>(left_features.channels[0].values[index] + 0.5f);
        const int feature_id = encoded_id / NUM_OF_CAM;
        const auto found = matches_by_id.find(feature_id);
        const StereoMatch *match = found == matches_by_id.end() ? nullptr : found->second;
        const bool accepted = match && match->reject_code == STEREO_ACCEPTED;

        message->points.push_back(left_features.points[index]);
        for (std::size_t channel = 0; channel < 8; ++channel)
            message->channels[channel].values.push_back(left_features.channels[channel].values[index]);
        message->channels[5].values.back() = accepted ? match->depth : nan;

        if (!accepted)
            continue;
        geometry_msgs::Point32 right_point;
        right_point.x = match->right_normalized.x;
        right_point.y = match->right_normalized.y;
        right_point.z = 1.0f;
        message->points.push_back(right_point);
        message->channels[0].values.push_back(static_cast<float>(feature_id * NUM_OF_CAM + 1));
        message->channels[1].values.push_back(match->right_pixel.x);
        message->channels[2].values.push_back(match->right_pixel.y);
        message->channels[3].values.push_back(match->right_velocity.x);
        message->channels[4].values.push_back(match->right_velocity.y);
        message->channels[5].values.push_back(nan);
        message->channels[6].values.push_back(left_features.channels[6].values[index]);
        message->channels[7].values.push_back(left_features.channels[7].values[index]);
    }
    return message;
}

void stereoWorkerLoop()
{
    for (;;)
    {
        StereoMatchJob job;
        {
            std::unique_lock<std::mutex> lock(stereo_job_mutex);
            stereo_job_condition.wait(lock, [] {
                return stereo_worker_stopping || !stereo_job_queue.empty();
            });
            if (stereo_job_queue.empty() && stereo_worker_stopping)
                break;
            job = std::move(stereo_job_queue.front());
            stereo_job_queue.pop_front();
        }
        if (job.reset)
        {
            stereo_matcher->reset();
            continue;
        }
        TicToc timer;
        const std::vector<StereoMatch> matches = stereo_matcher->match(
            job.left_image, job.right_image, job.left_pixels, job.left_normalized,
            job.feature_ids, job.header.stamp.toSec(), job.active_feature_ids);
        int stereo_accepted = 0;
        double epipolar_sum = 0.0;
        double fb_sum = 0.0;
        for (const StereoMatch &match : matches)
        {
            if (match.reject_code != STEREO_ACCEPTED)
                continue;
            stereo_accepted++;
            epipolar_sum += match.epipolar_error;
            fb_sum += match.fb_error;
        }
        const double stereo_epipolar_mean = stereo_accepted == 0 ? 0.0 :
            epipolar_sum / stereo_accepted;
        const double stereo_fb_mean = stereo_accepted == 0 ? 0.0 : fb_sum / stereo_accepted;
        pub_stereo_feature.publish(makeStereoDiagnosticMessage(job.header, matches));
        if (job.estimator_features)
            pub_img.publish(makeStereoEstimatorMessage(*job.estimator_features, matches));
        const double stereo_ms = timer.toc();
        writeFeatureTiming(job.header.stamp.toNSec(), job.frame_start_ns,
                           job.feature_end_ns, job.feature_ms, stereo_ms,
                           monotonicNanoseconds(), job.queue_depth,
                           static_cast<bool>(job.estimator_features), job.feature_ids.size(),
                           job.full_stereo_refresh, job.grid_occupied_cells,
                           job.grid_entropy, job.quality_rejected, job.imu_used,
                           job.active_tracks, job.mean_track_age, job.ransac_input,
                           job.ransac_inliers, job.klt_input, job.klt_survived,
                           stereo_accepted, stereo_epipolar_mean, stereo_fb_mean,
                           job.learned_keypoints, job.learned_matches,
                           job.learned_recovered, job.learned_added);
        stereo_jobs_processed++;
        ROS_INFO("stereo matcher processing costs: %f", stereo_ms);
        if (stereo_jobs_processed % 300 == 0)
            printStereoStats();
    }
}

void stopStereoWorker()
{
    if (!stereo_worker.joinable())
        return;
    {
        std::lock_guard<std::mutex> lock(stereo_job_mutex);
        stereo_worker_stopping = true;
    }
    stereo_job_condition.notify_one();
    stereo_worker.join();
    ROS_INFO("stereo worker: processed=%llu max_queue=%zu pending=0",
             static_cast<unsigned long long>(stereo_jobs_processed), stereo_job_max_depth);
}

cv_bridge::CvImageConstPtr toMono8(const sensor_msgs::ImageConstPtr &img_msg)
{
    if (img_msg->encoding == "8UC1")
    {
        sensor_msgs::Image image = *img_msg;
        image.encoding = sensor_msgs::image_encodings::MONO8;
        return cv_bridge::toCvCopy(image, sensor_msgs::image_encodings::MONO8);
    }
    return cv_bridge::toCvCopy(img_msg, sensor_msgs::image_encodings::MONO8);
}

bool validateImageDimensions(const sensor_msgs::ImageConstPtr &left_msg,
                             const sensor_msgs::ImageConstPtr &right_msg)
{
    if (left_msg->width != static_cast<uint32_t>(COL) || left_msg->height != static_cast<uint32_t>(ROW))
    {
        ROS_FATAL("left image is %ux%u but calibration is %dx%d",
                  left_msg->width, left_msg->height, COL, ROW);
        ros::shutdown();
        return false;
    }
    if (right_msg &&
        (right_msg->width != left_msg->width || right_msg->height != left_msg->height))
    {
        ROS_FATAL("stereo image sizes differ: left=%ux%u right=%ux%u",
                  left_msg->width, left_msg->height, right_msg->width, right_msg->height);
        ros::shutdown();
        return false;
    }
    image_dimensions_checked = true;
    return true;
}

void processImage(const sensor_msgs::ImageConstPtr &img_msg,
                  const sensor_msgs::ImageConstPtr &right_msg = sensor_msgs::ImageConstPtr())
{
    const int64_t frame_start_ns = monotonicNanoseconds();
    if (!image_dimensions_checked && !validateImageDimensions(img_msg, right_msg))
        return;

    cv_bridge::CvImageConstPtr right_ptr;
    cv_bridge::CvImageConstPtr ptr;
    try
    {
        ptr = toMono8(img_msg);
        if (right_msg)
            right_ptr = toMono8(right_msg); // Phase B0 validates decoding only.
        (void)right_ptr;
    }
    catch (const cv_bridge::Exception &error)
    {
        ROS_FATAL("failed to decode stereo image: %s", error.what());
        ros::shutdown();
        return;
    }

    const double image_time = img_msg->header.stamp.toSec();
    if (first_image_flag)
    {
        first_image_flag = false;
        first_image_time = image_time;
        last_image_time = image_time;
        return;
    }
    if (image_time - last_image_time > 1.0 || image_time < last_image_time)
    {
        resetTrackerForDiscontinuity();
        return;
    }
    last_image_time = image_time;

    if (round(1.0 * pub_count / (image_time - first_image_time)) <= FREQ)
    {
        PUB_THIS_FRAME = true;
        if (abs(1.0 * pub_count / (image_time - first_image_time) - FREQ) < 0.01 * FREQ)
        {
            first_image_time = image_time;
            pub_count = 0;
        }
    }
    else
        PUB_THIS_FRAME = false;

    TicToc t_r;
    Eigen::Matrix3d predicted_rotation;
    const bool imu_used = rotationPrediction(last_tracker_image_time, image_time, predicted_rotation);
    if (IMU_GUIDED_KLT)
    {
        if (imu_used) imu_prediction_used++;
        else imu_prediction_fallback++;
    }
    const LearnedFrameResult *learned_result = nullptr;
    if (learned_result_cache)
    {
        learned_result = learned_result_cache->find(img_msg->header.stamp.toNSec());
        if (learned_result && learned_result->image_width == ptr->image.cols &&
            learned_result->image_height == ptr->image.rows)
            learned_cache_hits++;
        else
        {
            learned_result = nullptr;
            learned_cache_misses++;
        }
    }
    trackerData[0].readImage(ptr->image, image_time,
                             imu_used ? &predicted_rotation : nullptr,
                             learned_result);
    last_tracker_image_time = image_time;

#if SHOW_UNDISTORTION
    trackerData[0].showUndistortion("undistrotion_0");
#endif

    for (unsigned int i = 0; trackerData[0].updateID(i); i++)
    {
    }

    sensor_msgs::PointCloudPtr pending_stereo_features;
    bool estimator_message_published = false;
    bool predicted_keyframe = false;
    std::map<int, cv::Point2f> published_features;
    const double active_track_age_sum = std::accumulate(
        trackerData[0].track_cnt.begin(), trackerData[0].track_cnt.end(), 0.0);
    if (PUB_THIS_FRAME)
    {
        pub_count++;
        sensor_msgs::PointCloudPtr feature_points(new sensor_msgs::PointCloud);
        sensor_msgs::ChannelFloat32 id_of_point;
        sensor_msgs::ChannelFloat32 u_of_point;
        sensor_msgs::ChannelFloat32 v_of_point;
        sensor_msgs::ChannelFloat32 velocity_x_of_point;
        sensor_msgs::ChannelFloat32 velocity_y_of_point;
        sensor_msgs::ChannelFloat32 stereo_depth_of_point;
        sensor_msgs::ChannelFloat32 track_age_of_point;
        sensor_msgs::ChannelFloat32 klt_error_of_point;

        feature_points->header = img_msg->header;
        feature_points->header.frame_id = "world";

        const auto &un_pts = trackerData[0].cur_un_pts;
        const auto &cur_pts = trackerData[0].cur_pts;
        const auto &ids = trackerData[0].ids;
        const auto &pts_velocity = trackerData[0].pts_velocity;
        for (unsigned int j = 0; j < ids.size(); j++)
        {
            if (trackerData[0].track_cnt[j] <= 1)
                continue;

            geometry_msgs::Point32 point;
            point.x = un_pts[j].x;
            point.y = un_pts[j].y;
            point.z = 1;
            feature_points->points.push_back(point);
            id_of_point.values.push_back(ids[j] * NUM_OF_CAM); // camera_id is 0 in A1/B0.
            u_of_point.values.push_back(cur_pts[j].x);
            v_of_point.values.push_back(cur_pts[j].y);
            velocity_x_of_point.values.push_back(pts_velocity[j].x);
            velocity_y_of_point.values.push_back(pts_velocity[j].y);
            stereo_depth_of_point.values.push_back(std::numeric_limits<float>::quiet_NaN());
            track_age_of_point.values.push_back(trackerData[0].track_cnt[j]);
            klt_error_of_point.values.push_back(trackerData[0].track_errors[j]);
            published_features[ids[j]] = un_pts[j];
        }
        feature_points->channels.push_back(id_of_point);
        feature_points->channels.push_back(u_of_point);
        feature_points->channels.push_back(v_of_point);
        feature_points->channels.push_back(velocity_x_of_point);
        feature_points->channels.push_back(velocity_y_of_point);
        feature_points->channels.push_back(stereo_depth_of_point);
        feature_points->channels.push_back(track_age_of_point);
        feature_points->channels.push_back(klt_error_of_point);
        predicted_keyframe = predictKeyframe(published_features);
        published_feature_history.push_back(published_features);
        while (published_feature_history.size() > 2)
            published_feature_history.pop_front();
        ROS_DEBUG("publish %f, at %f", feature_points->header.stamp.toSec(), ros::Time::now().toSec());
        if (!init_pub)
            init_pub = true;
        else if (NUM_OF_CAM == 2 && (STEREO_USE_DEPTH_INIT || STEREO_USE_RIGHT_FACTORS))
            pending_stereo_features = feature_points;
        else
        {
            pub_img.publish(feature_points);
            estimator_message_published = true;
        }

        if (SHOW_TRACK)
        {
            cv_bridge::CvImagePtr color = cv_bridge::cvtColor(ptr, sensor_msgs::image_encodings::BGR8);
            for (unsigned int j = 0; j < trackerData[0].cur_pts.size(); j++)
            {
                const double len = std::min(1.0, 1.0 * trackerData[0].track_cnt[j] / WINDOW_SIZE);
                cv::circle(color->image, trackerData[0].cur_pts[j], 2,
                           cv::Scalar(255 * (1 - len), 0, 255 * len), 2);
            }
            pub_match.publish(color->toImageMsg());
        }
    }

    const double feature_ms = t_r.toc();
    const int64_t feature_end_ns = monotonicNanoseconds();
    const bool request_stereo_frame = STEREO_MATCH_POLICY == "all" ||
                                      static_cast<bool>(pending_stereo_features);
    if (STEREO_TRACK && right_ptr && stereo_matcher && request_stereo_frame)
    {
        StereoMatchJob job;
        const bool full_refresh = STEREO_MATCH_POLICY == "all" || predicted_keyframe;
        for (std::size_t index = 0; index < trackerData[0].ids.size(); ++index)
        {
            job.active_feature_ids.push_back(trackerData[0].ids[index]);
            if (STEREO_MATCH_POLICY != "all" && trackerData[0].track_cnt[index] <= 1)
                continue;
            if (!full_refresh && trackerData[0].track_cnt[index] != 2)
                continue;
            job.left_pixels.push_back(trackerData[0].cur_pts[index]);
            job.left_normalized.push_back(trackerData[0].cur_un_pts[index]);
            job.feature_ids.push_back(trackerData[0].ids[index]);
        }
        if (!job.feature_ids.empty())
        {
            job.left_image = trackerData[0].cur_img.clone();
            job.right_image = right_ptr->image.clone();
        }
        job.header = img_msg->header;
        job.estimator_features = pending_stereo_features;
        job.frame_start_ns = frame_start_ns;
        job.feature_end_ns = feature_end_ns;
        job.feature_ms = feature_ms;
        job.full_stereo_refresh = full_refresh;
        job.grid_occupied_cells = trackerData[0].grid_occupied_cells;
        job.grid_entropy = trackerData[0].grid_entropy;
        job.quality_rejected = trackerData[0].quality_rejected_count;
        job.imu_used = imu_used;
        job.active_tracks = static_cast<int>(job.active_feature_ids.size());
        job.mean_track_age = job.active_feature_ids.empty() ? 0.0 :
            active_track_age_sum / job.active_feature_ids.size();
        job.ransac_input = trackerData[0].last_ransac_input;
        job.ransac_inliers = trackerData[0].last_ransac_inliers;
        job.klt_input = trackerData[0].last_klt_input;
        job.klt_survived = trackerData[0].last_klt_survived;
        job.learned_keypoints = trackerData[0].learned_keypoint_count;
        job.learned_matches = trackerData[0].learned_match_count;
        job.learned_recovered = trackerData[0].learned_recovered_count;
        job.learned_added = trackerData[0].learned_added_count;
        {
            std::lock_guard<std::mutex> lock(stereo_job_mutex);
            stereo_job_queue.push_back(std::move(job));
            stereo_job_max_depth = std::max(stereo_job_max_depth, stereo_job_queue.size());
            stereo_job_queue.back().queue_depth = stereo_job_queue.size();
        }
        stereo_job_condition.notify_one();
    }
    else
    {
        writeFeatureTiming(img_msg->header.stamp.toNSec(), frame_start_ns,
                           feature_end_ns, feature_ms, -1.0,
                           monotonicNanoseconds(), 0, estimator_message_published, 0, false,
                           trackerData[0].grid_occupied_cells,
                           trackerData[0].grid_entropy,
                           trackerData[0].quality_rejected_count, imu_used,
                           static_cast<int>(trackerData[0].ids.size()),
                           trackerData[0].ids.empty() ? 0.0 :
                               active_track_age_sum / trackerData[0].ids.size(),
                           trackerData[0].last_ransac_input,
                           trackerData[0].last_ransac_inliers,
                           trackerData[0].last_klt_input,
                           trackerData[0].last_klt_survived, 0, 0.0, 0.0,
                           trackerData[0].learned_keypoint_count,
                           trackerData[0].learned_match_count,
                           trackerData[0].learned_recovered_count,
                           trackerData[0].learned_added_count);
    }
    ROS_INFO("whole feature tracker processing costs: %f", feature_ms);
}

void clearStereoQueuesAndRestart()
{
    sync_stats.left_unpaired += left_image_buf.size();
    sync_stats.right_unpaired += right_image_buf.size();
    left_image_buf.clear();
    right_image_buf.clear();
    last_left_received = ros::Time();
    last_right_received = ros::Time();
    resetTrackerForDiscontinuity();
}

bool checkIncomingStamp(const ros::Time &stamp, ros::Time &last_stamp)
{
    if (!last_stamp.isZero() && stamp <= last_stamp)
    {
        sync_stats.out_of_order++;
        ROS_WARN("discard out-of-order stereo image at %.9f", stamp.toSec());
        return false;
    }
    if (!last_stamp.isZero() && (stamp - last_stamp).toSec() > 1.0)
        clearStereoQueuesAndRestart();
    last_stamp = stamp;
    return true;
}

void drainStereoQueues()
{
    while (!left_image_buf.empty() && !right_image_buf.empty())
    {
        const ros::Time left_stamp = left_image_buf.front()->header.stamp;
        const ros::Time right_stamp = right_image_buf.front()->header.stamp;
        if (left_stamp == right_stamp)
        {
            const sensor_msgs::ImageConstPtr left = left_image_buf.front();
            const sensor_msgs::ImageConstPtr right = right_image_buf.front();
            left_image_buf.pop_front();
            right_image_buf.pop_front();
            sync_stats.paired++;
            processImage(left, right);
            if (sync_stats.paired % 300 == 0)
            {
                printSyncStats();
            }
        }
        else if (left_stamp < right_stamp)
        {
            left_image_buf.pop_front();
            sync_stats.left_unpaired++;
        }
        else
        {
            right_image_buf.pop_front();
            sync_stats.right_unpaired++;
        }
    }
}

void enforceQueueLimit(std::deque<sensor_msgs::ImageConstPtr> &queue, uint64_t &unpaired_count)
{
    while (queue.size() > SYNC_QUEUE_LIMIT)
    {
        queue.pop_front();
        sync_stats.queue_overflow++;
        unpaired_count++;
    }
}

void leftImageCallback(const sensor_msgs::ImageConstPtr &image)
{
    sync_stats.left_received++;
    if (!checkIncomingStamp(image->header.stamp, last_left_received))
        return;
    left_image_buf.push_back(image);
    enforceQueueLimit(left_image_buf, sync_stats.left_unpaired);
    sync_stats.max_queue_depth = std::max(sync_stats.max_queue_depth, left_image_buf.size());
    drainStereoQueues();
}

void monoImageCallback(const sensor_msgs::ImageConstPtr &image)
{
    processImage(image);
}

void rightImageCallback(const sensor_msgs::ImageConstPtr &image)
{
    sync_stats.right_received++;
    if (!checkIncomingStamp(image->header.stamp, last_right_received))
        return;
    right_image_buf.push_back(image);
    enforceQueueLimit(right_image_buf, sync_stats.right_unpaired);
    sync_stats.max_queue_depth = std::max(sync_stats.max_queue_depth, right_image_buf.size());
    drainStereoQueues();
}
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "feature_tracker");
    ros::NodeHandle node("~");
    ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Info);

    const char *benchmark_dir = std::getenv("VINS_BENCHMARK_DIR");
    if (benchmark_dir && *benchmark_dir)
    {
        benchmark_trace.open(std::string(benchmark_dir) + "/feature_timing.csv");
        benchmark_trace << "timestamp_ns,frame_start_monotonic_ns,feature_end_monotonic_ns,"
                           "feature_tracking_ms,stereo_matching_ms,publish_monotonic_ns,"
                           "stereo_queue_depth,estimator_published,stereo_candidates,"
                           "full_stereo_refresh,grid_occupied_cells,grid_entropy,quality_rejected,"
                           "imu_prediction_used,active_tracks,mean_track_age,ransac_input,"
                           "ransac_inliers,klt_input,klt_survived,stereo_accepted,"
                           "stereo_epipolar_mean,stereo_fb_mean,learned_keypoints,"
                           "learned_matches,learned_recovered,learned_added\n";
    }

    try
    {
        readParameters(node);
    }
    catch (const std::exception &error)
    {
        ROS_FATAL("invalid feature tracker configuration: %s", error.what());
        return 1;
    }

    if (LEARNED_FRONTEND_ENABLE)
    {
        learned_result_cache.reset(new LearnedResultCache());
        std::string cache_error;
        if (!learned_result_cache->load(LEARNED_RESULT_CACHE, cache_error))
        {
            ROS_FATAL("%s", cache_error.c_str());
            return 1;
        }
        ROS_INFO("loaded %zu learned frontend frames from %s",
                 learned_result_cache->size(), LEARNED_RESULT_CACHE.c_str());
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
        trackerData[i].readIntrinsicParameter(CAM_NAMES[i]);

    if (STEREO_TRACK)
    {
        StereoMatcherOptions options;
        options.baseline_x = STEREO_BASELINE_X;
        options.fb_threshold = STEREO_FB_THRESHOLD;
        options.epipolar_threshold = STEREO_EPIPOLAR_THRESHOLD;
        options.min_depth = STEREO_MIN_DEPTH;
        options.max_depth = STEREO_MAX_DEPTH;
        options.equalize = EQUALIZE != 0;
        stereo_matcher.reset(new StereoMatcher(trackerData[1].m_camera, options));
    }

    if (FISHEYE)
    {
        trackerData[0].fisheye_mask = cv::imread(FISHEYE_MASK, 0);
        if (!trackerData[0].fisheye_mask.data)
        {
            ROS_FATAL("failed to load fisheye mask");
            return 1;
        }
    }

    pub_img = node.advertise<sensor_msgs::PointCloud>("feature", 1000);
    pub_match = node.advertise<sensor_msgs::Image>("feature_img", 1000);
    pub_stereo_feature = node.advertise<sensor_msgs::PointCloud>("stereo_feature", 1000);
    pub_restart = node.advertise<std_msgs::Bool>("restart", 1000);
    if (STEREO_TRACK)
        stereo_worker = std::thread(stereoWorkerLoop);

    ros::Subscriber mono_subscriber;
    ros::Subscriber left_subscriber;
    ros::Subscriber right_subscriber;
    ros::Subscriber imu_subscriber;
    if (IMU_GUIDED_KLT)
        imu_subscriber = node.subscribe(IMU_TOPIC, 2000, imuCallback,
                                        ros::TransportHints().tcpNoDelay());
    if (NUM_OF_CAM == 1)
    {
        mono_subscriber = node.subscribe(IMAGE_TOPIC, 100, monoImageCallback);
    }
    else
    {
        left_subscriber = node.subscribe(IMAGE_TOPIC, 100, leftImageCallback);
        right_subscriber = node.subscribe(IMAGE1_TOPIC, 100, rightImageCallback);
        ROS_INFO("strict stereo synchronization enabled: left=%s right=%s",
                 IMAGE_TOPIC.c_str(), IMAGE1_TOPIC.c_str());
    }

    ros::spin();
    stopStereoWorker();
    sync_stats.left_unpaired += left_image_buf.size();
    sync_stats.right_unpaired += right_image_buf.size();
    left_image_buf.clear();
    right_image_buf.clear();
    printSyncStats();
    printStereoStats();
    if (learned_result_cache)
        ROS_INFO("learned result cache: hits=%llu misses=%llu",
                 static_cast<unsigned long long>(learned_cache_hits),
                 static_cast<unsigned long long>(learned_cache_misses));
    if (NUM_OF_CAM == 2)
    {
        std::fprintf(stdout,
                     "FINAL stereo sync: left=%llu right=%llu paired=%llu left_unpaired=%llu "
                     "right_unpaired=%llu out_of_order=%llu overflow=%llu restarts=%llu max_queue=%zu\n",
                     static_cast<unsigned long long>(sync_stats.left_received),
                     static_cast<unsigned long long>(sync_stats.right_received),
                     static_cast<unsigned long long>(sync_stats.paired),
                     static_cast<unsigned long long>(sync_stats.left_unpaired),
                     static_cast<unsigned long long>(sync_stats.right_unpaired),
                     static_cast<unsigned long long>(sync_stats.out_of_order),
                     static_cast<unsigned long long>(sync_stats.queue_overflow),
                     static_cast<unsigned long long>(sync_stats.restart_count),
                     sync_stats.max_queue_depth);
        std::fflush(stdout);
    }
    return 0;
}
