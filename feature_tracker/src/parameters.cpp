#include "parameters.h"

#include <algorithm>
#include <cmath>
#include <eigen3/Eigen/Dense>
#include <opencv2/core/eigen.hpp>
#include <stdexcept>

#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif

std::string IMAGE_TOPIC;
std::string IMAGE1_TOPIC;
std::string IMU_TOPIC;
std::vector<std::string> CAM_NAMES;
std::string FISHEYE_MASK;
int MAX_CNT;
int MIN_DIST;
int WINDOW_SIZE;
int FREQ;
double F_THRESHOLD;
int SHOW_TRACK;
int STEREO_TRACK;
double STEREO_BASELINE_X = 0.0;
double STEREO_FB_THRESHOLD = 0.5;
double STEREO_EPIPOLAR_THRESHOLD = 1.0;
double STEREO_MIN_DEPTH = 0.2;
double STEREO_MAX_DEPTH = 15.0;
int EQUALIZE;
int ROW;
int COL;
int FOCAL_LENGTH;
int FISHEYE;
bool PUB_THIS_FRAME;
int NUM_OF_CAM = 1;
int STEREO_USE_DEPTH_INIT = 0;
int STEREO_USE_METRIC_INIT = 0;
int STEREO_USE_RIGHT_FACTORS = 0;
int FEATURE_GRID_ENABLE = 0;
int FEATURE_GRID_ROWS = 6;
int FEATURE_GRID_COLS = 8;
int FEATURE_BORDER_MARGIN = 10;
double FEATURE_KLT_ERROR_MAX = 30.0;
int FEATURE_QUALITY_PRUNING = 0;
double FEATURE_REPROJECTION_ERROR_MAX = 3.0;
int FEATURE_BAD_STREAK_LIMIT = 2;
int FEATURE_MIN_BACKEND_COUNT = 30;
std::string STEREO_MATCH_POLICY = "all";
int IMU_GUIDED_KLT = 0;
double IMU_PREDICTION_MAX_DT = 0.1;
double KEYFRAME_PARALLAX_PX = 10.0;
int LEARNED_FRONTEND_ENABLE = 0;
std::string LEARNED_RESULT_CACHE;
double LEARNED_MIN_DETECTION_SCORE = 0.0005;
double LEARNED_MIN_MATCH_SCORE = 0.1;
double LEARNED_ASSOCIATION_RADIUS = 3.0;
double LEARNED_FB_THRESHOLD = 1.0;
double LEARNED_KLT_SURVIVAL_TRIGGER = 0.72;
int LEARNED_MIN_ACTIVE_TRACKS = 75;
int LEARNED_BOOTSTRAP_FRAMES = 320;
int LEARNED_SUPPLEMENT_TRIGGER_TRACKS = 75;
Eigen::Matrix3d LEFT_CAMERA_TO_IMU_ROTATION = Eigen::Matrix3d::Identity();

#ifndef VINS_STANDALONE
template <typename T>
T readParam(ros::NodeHandle &n, std::string name)
{
    T ans;
    if (n.getParam(name, ans))
    {
        ROS_INFO_STREAM("Loaded " << name << ": " << ans);
    }
    else
    {
        ROS_ERROR_STREAM("Failed to load " << name);
        n.shutdown();
    }
    return ans;
}

namespace
{
std::string resolveConfigPath(const std::string &config_file, const std::string &path)
{
    if (path.empty() || path[0] == '/')
        return path;
    const std::string::size_type separator = config_file.find_last_of("/\\");
    if (separator == std::string::npos)
        return path;
    return config_file.substr(0, separator + 1) + path;
}

int readOptionalInt(const cv::FileStorage &settings, const std::string &name, int default_value)
{
    const cv::FileNode node = settings[name];
    return node.empty() ? default_value : static_cast<int>(node);
}

double readOptionalDouble(const cv::FileStorage &settings, const std::string &name, double default_value)
{
    const cv::FileNode node = settings[name];
    return node.empty() ? default_value : static_cast<double>(node);
}

std::string readOptionalString(const cv::FileStorage &settings, const std::string &name,
                               const std::string &default_value)
{
    const cv::FileNode node = settings[name];
    if (node.empty())
        return default_value;
    std::string value;
    node >> value;
    return value;
}

std::string readRequiredString(const cv::FileStorage &settings, const std::string &name)
{
    std::string value;
    const cv::FileNode node = settings[name];
    if (!node.empty())
        node >> value;
    if (value.empty())
        throw std::runtime_error("missing required stereo setting: " + name);
    return value;
}

struct PinholeMetadata
{
    int width;
    int height;
    double fx;
    double fy;
    double cx;
    double cy;
};

PinholeMetadata readPinholeMetadata(const std::string &path)
{
    cv::FileStorage calibration(path, cv::FileStorage::READ);
    if (!calibration.isOpened())
        throw std::runtime_error("cannot open camera calibration: " + path);

    std::string model_type;
    calibration["model_type"] >> model_type;
    if (model_type != "PINHOLE" && model_type != "pinhole")
        throw std::runtime_error("stereo camera model must be PINHOLE: " + path);

    PinholeMetadata result;
    result.width = static_cast<int>(calibration["image_width"]);
    result.height = static_cast<int>(calibration["image_height"]);
    const cv::FileNode projection = calibration["projection_parameters"];
    result.fx = static_cast<double>(projection["fx"]);
    result.fy = static_cast<double>(projection["fy"]);
    result.cx = static_cast<double>(projection["cx"]);
    result.cy = static_cast<double>(projection["cy"]);
    return result;
}

void validateStereoIntrinsics(const std::string &cam0_path, const std::string &cam1_path)
{
    const PinholeMetadata cam0 = readPinholeMetadata(cam0_path);
    const PinholeMetadata cam1 = readPinholeMetadata(cam1_path);
    if (cam0.width != cam1.width || cam0.height != cam1.height)
        throw std::runtime_error("stereo calibration resolutions differ");
    if (cam0.width != COL || cam0.height != ROW)
        throw std::runtime_error("stereo calibration resolution differs from the main configuration");

    const double fx_relative = std::abs(cam0.fx - cam1.fx) / std::max(std::abs(cam0.fx), 1.0);
    const double fy_relative = std::abs(cam0.fy - cam1.fy) / std::max(std::abs(cam0.fy), 1.0);
    if (fx_relative > 0.01 || fy_relative > 0.01)
        throw std::runtime_error("stereo focal lengths differ by more than 1 percent");
    if (std::abs(cam0.cy - cam1.cy) > 1.0)
        throw std::runtime_error("stereo principal-point y coordinates differ by more than 1 pixel");

    ROS_INFO("validated stereo intrinsics: %dx%d, fx=(%.9f, %.9f), fy=(%.9f, %.9f), cy=(%.9f, %.9f)",
             cam0.width, cam0.height, cam0.fx, cam1.fx, cam0.fy, cam1.fy, cam0.cy, cam1.cy);
}

double readAndValidateStereoBaseline(const cv::FileStorage &settings)
{
    Eigen::Matrix3d rotations[2];
    Eigen::Vector3d translations[2];
    for (int camera_id = 0; camera_id < 2; ++camera_id)
    {
        const std::string suffix = camera_id == 0 ? "" : "1";
        const std::string rotation_name = "extrinsicRotation" + suffix;
        const std::string translation_name = "extrinsicTranslation" + suffix;
        if (settings[rotation_name].empty() || settings[translation_name].empty())
            throw std::runtime_error("missing stereo extrinsic: " + rotation_name + " or " + translation_name);

        cv::Mat cv_rotation;
        cv::Mat cv_translation;
        settings[rotation_name] >> cv_rotation;
        settings[translation_name] >> cv_translation;
        if (cv_rotation.rows != 3 || cv_rotation.cols != 3 ||
            cv_translation.rows != 3 || cv_translation.cols != 1)
            throw std::runtime_error("invalid stereo extrinsic dimensions");
        cv::cv2eigen(cv_rotation, rotations[camera_id]);
        cv::cv2eigen(cv_translation, translations[camera_id]);
        rotations[camera_id] = Eigen::Quaterniond(rotations[camera_id]).normalized().toRotationMatrix();
    }

    const Eigen::Matrix3d relative_rotation = rotations[1].transpose() * rotations[0];
    const double cosine = std::max(-1.0, std::min(1.0, (relative_rotation.trace() - 1.0) / 2.0));
    const double angle_degrees = std::acos(cosine) * 180.0 / 3.14159265358979323846;
    const Eigen::Vector3d baseline_cam0 = rotations[0].transpose() * (translations[1] - translations[0]);
    const double baseline = baseline_cam0.norm();
    if (angle_degrees > 1.0)
        throw std::runtime_error("stereo relative rotation exceeds 1 degree");
    if (baseline <= 0.01)
        throw std::runtime_error("stereo baseline must be greater than 1 cm");
    if (baseline_cam0.x() <= 0.0)
        throw std::runtime_error("stereo baseline x component must be positive");
    if (baseline_cam0.tail<2>().norm() > baseline * 0.05)
        throw std::runtime_error("stereo baseline y/z component exceeds 5 percent");

    ROS_INFO("stereo matcher baseline x=%.9f m, rotation=%.6f deg",
             baseline_cam0.x(), angle_degrees);
    return baseline_cam0.x();
}
}

void readParameters(ros::NodeHandle &n)
{
    std::string config_file;
    config_file = readParam<std::string>(n, "config_file");
    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
        throw std::runtime_error("cannot open settings file: " + config_file);
    }
    std::string VINS_FOLDER_PATH = readParam<std::string>(n, "vins_folder");

    fsSettings["image_topic"] >> IMAGE_TOPIC;
    fsSettings["imu_topic"] >> IMU_TOPIC;
    NUM_OF_CAM = readOptionalInt(fsSettings, "num_of_cam", 1);
    if (NUM_OF_CAM < 1 || NUM_OF_CAM > MAX_NUM_OF_CAM)
        throw std::runtime_error("num_of_cam must be 1 or 2");
    MAX_CNT = fsSettings["max_cnt"];
    MIN_DIST = fsSettings["min_dist"];
    ROW = fsSettings["image_height"];
    COL = fsSettings["image_width"];
    FREQ = fsSettings["freq"];
    F_THRESHOLD = fsSettings["F_threshold"];
    SHOW_TRACK = fsSettings["show_track"];
    EQUALIZE = fsSettings["equalize"];
    FISHEYE = fsSettings["fisheye"];
    KEYFRAME_PARALLAX_PX = readOptionalDouble(fsSettings, "keyframe_parallax", 10.0);
    FEATURE_GRID_ENABLE = readOptionalInt(fsSettings, "feature_grid_enable", 0);
    FEATURE_GRID_ROWS = readOptionalInt(fsSettings, "feature_grid_rows", 6);
    FEATURE_GRID_COLS = readOptionalInt(fsSettings, "feature_grid_cols", 8);
    FEATURE_BORDER_MARGIN = readOptionalInt(fsSettings, "feature_border_margin", 10);
    FEATURE_KLT_ERROR_MAX = readOptionalDouble(fsSettings, "feature_klt_error_max", 30.0);
    FEATURE_QUALITY_PRUNING = readOptionalInt(fsSettings, "feature_quality_pruning", 0);
    FEATURE_REPROJECTION_ERROR_MAX =
        readOptionalDouble(fsSettings, "feature_reprojection_error_max", 3.0);
    FEATURE_BAD_STREAK_LIMIT = readOptionalInt(fsSettings, "feature_bad_streak_limit", 2);
    FEATURE_MIN_BACKEND_COUNT = readOptionalInt(fsSettings, "feature_min_backend_count", 30);
    STEREO_MATCH_POLICY = readOptionalString(fsSettings, "stereo_match_policy", "all");
    IMU_GUIDED_KLT = readOptionalInt(fsSettings, "imu_guided_klt", 0);
    IMU_PREDICTION_MAX_DT = readOptionalDouble(fsSettings, "imu_prediction_max_dt", 0.1);
    LEARNED_FRONTEND_ENABLE = readOptionalInt(fsSettings, "learned_frontend_enable", 0);
    LEARNED_RESULT_CACHE = resolveConfigPath(
        config_file, readOptionalString(fsSettings, "learned_result_cache", ""));
    LEARNED_MIN_DETECTION_SCORE =
        readOptionalDouble(fsSettings, "learned_min_detection_score", 0.0005);
    LEARNED_MIN_MATCH_SCORE =
        readOptionalDouble(fsSettings, "learned_min_match_score", 0.1);
    LEARNED_ASSOCIATION_RADIUS =
        readOptionalDouble(fsSettings, "learned_association_radius", 3.0);
    LEARNED_FB_THRESHOLD = readOptionalDouble(fsSettings, "learned_fb_threshold", 1.0);
    LEARNED_KLT_SURVIVAL_TRIGGER =
        readOptionalDouble(fsSettings, "learned_klt_survival_trigger", 0.72);
    LEARNED_MIN_ACTIVE_TRACKS =
        readOptionalInt(fsSettings, "learned_min_active_tracks", 75);
    LEARNED_BOOTSTRAP_FRAMES =
        readOptionalInt(fsSettings, "learned_bootstrap_frames", 320);
    LEARNED_SUPPLEMENT_TRIGGER_TRACKS =
        readOptionalInt(fsSettings, "learned_supplement_trigger_tracks", 75);
    if ((FEATURE_GRID_ENABLE != 0 && FEATURE_GRID_ENABLE != 1) ||
        (FEATURE_QUALITY_PRUNING != 0 && FEATURE_QUALITY_PRUNING != 1) ||
        (IMU_GUIDED_KLT != 0 && IMU_GUIDED_KLT != 1) ||
        (LEARNED_FRONTEND_ENABLE != 0 && LEARNED_FRONTEND_ENABLE != 1) ||
        FEATURE_GRID_ROWS <= 0 || FEATURE_GRID_COLS <= 0 || FEATURE_BORDER_MARGIN < 1 ||
        FEATURE_KLT_ERROR_MAX <= 0.0 || FEATURE_REPROJECTION_ERROR_MAX <= 0.0 ||
        FEATURE_BAD_STREAK_LIMIT <= 0 || FEATURE_MIN_BACKEND_COUNT < 0 ||
        IMU_PREDICTION_MAX_DT <= 0.0 ||
        LEARNED_MIN_DETECTION_SCORE < 0.0 || LEARNED_MIN_MATCH_SCORE < 0.0 ||
        LEARNED_MIN_MATCH_SCORE > 1.0 || LEARNED_ASSOCIATION_RADIUS <= 0.0 ||
        LEARNED_FB_THRESHOLD <= 0.0 || LEARNED_KLT_SURVIVAL_TRIGGER <= 0.0 ||
        LEARNED_KLT_SURVIVAL_TRIGGER > 1.0 || LEARNED_MIN_ACTIVE_TRACKS < 0 ||
        LEARNED_BOOTSTRAP_FRAMES < 0 || LEARNED_SUPPLEMENT_TRIGGER_TRACKS < 0 ||
        (STEREO_MATCH_POLICY != "all" && STEREO_MATCH_POLICY != "on_demand"))
        throw std::runtime_error("invalid lightweight frontend configuration");
    if (LEARNED_FRONTEND_ENABLE && LEARNED_RESULT_CACHE.empty())
        throw std::runtime_error("learned_frontend_enable=1 requires learned_result_cache");
    if (FISHEYE == 1)
        FISHEYE_MASK = VINS_FOLDER_PATH + "config/fisheye_mask.jpg";
    CAM_NAMES.clear();
    std::string cam0_calib;
    if (!fsSettings["cam0_calib"].empty())
        fsSettings["cam0_calib"] >> cam0_calib;
    CAM_NAMES.push_back(cam0_calib.empty() ? config_file : resolveConfigPath(config_file, cam0_calib));

    STEREO_USE_DEPTH_INIT = readOptionalInt(fsSettings, "stereo_use_depth_init", 0);
    STEREO_USE_METRIC_INIT = readOptionalInt(fsSettings, "stereo_use_metric_init", 0);
    STEREO_USE_RIGHT_FACTORS = readOptionalInt(fsSettings, "stereo_use_right_factors", 0);
    STEREO_TRACK = readOptionalInt(fsSettings, "stereo_track", 0);
    STEREO_FB_THRESHOLD = readOptionalDouble(fsSettings, "stereo_fb_threshold", 0.5);
    STEREO_EPIPOLAR_THRESHOLD = readOptionalDouble(fsSettings, "stereo_epipolar_threshold", 1.0);
    STEREO_MIN_DEPTH = readOptionalDouble(fsSettings, "stereo_min_depth", 0.2);
    STEREO_MAX_DEPTH = readOptionalDouble(fsSettings, "stereo_max_depth", 15.0);
    if (STEREO_TRACK != 0 && STEREO_TRACK != 1)
        throw std::runtime_error("stereo_track must be 0 or 1");
    if (STEREO_FB_THRESHOLD <= 0.0 || STEREO_EPIPOLAR_THRESHOLD <= 0.0 ||
        STEREO_MIN_DEPTH <= 0.0 || STEREO_MAX_DEPTH <= STEREO_MIN_DEPTH)
        throw std::runtime_error("invalid stereo matching thresholds or depth range");
    if (STEREO_TRACK && NUM_OF_CAM != 2)
        throw std::runtime_error("stereo_track=1 requires num_of_cam=2");
    if (STEREO_USE_DEPTH_INIT && NUM_OF_CAM != 2)
        throw std::runtime_error("stereo_use_depth_init=1 requires num_of_cam=2");
    if (STEREO_USE_METRIC_INIT && NUM_OF_CAM != 2)
        throw std::runtime_error("stereo_use_metric_init=1 requires num_of_cam=2");
    if (STEREO_USE_METRIC_INIT && !STEREO_USE_DEPTH_INIT)
        throw std::runtime_error("stereo_use_metric_init=1 requires stereo_use_depth_init=1");
    if (STEREO_USE_RIGHT_FACTORS && NUM_OF_CAM != 2)
        throw std::runtime_error("stereo_use_right_factors=1 requires num_of_cam=2");

    if (NUM_OF_CAM == 2)
    {
        IMAGE1_TOPIC = readRequiredString(fsSettings, "image1_topic");
        const std::string cam1_calib = resolveConfigPath(config_file, readRequiredString(fsSettings, "cam1_calib"));
        CAM_NAMES.push_back(cam1_calib);
        if (STEREO_USE_DEPTH_INIT && !STEREO_TRACK)
            throw std::runtime_error("stereo_use_depth_init=1 requires stereo_track=1");
        if (STEREO_USE_RIGHT_FACTORS && !STEREO_TRACK)
            throw std::runtime_error("stereo_use_right_factors=1 requires stereo_track=1");
        validateStereoIntrinsics(CAM_NAMES[0], CAM_NAMES[1]);
        if (STEREO_TRACK)
            STEREO_BASELINE_X = readAndValidateStereoBaseline(fsSettings);
    }

    cv::Mat cv_left_rotation;
    fsSettings["extrinsicRotation"] >> cv_left_rotation;
    if (!cv_left_rotation.empty())
    {
        if (cv_left_rotation.rows != 3 || cv_left_rotation.cols != 3)
            throw std::runtime_error("invalid extrinsicRotation dimensions");
        cv::cv2eigen(cv_left_rotation, LEFT_CAMERA_TO_IMU_ROTATION);
        LEFT_CAMERA_TO_IMU_ROTATION =
            Eigen::Quaterniond(LEFT_CAMERA_TO_IMU_ROTATION).normalized().toRotationMatrix();
    }

    WINDOW_SIZE = 20;
    FOCAL_LENGTH = 460;
    PUB_THIS_FRAME = false;

    if (FREQ == 0)
        FREQ = 100;

    fsSettings.release();


}

#endif

#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
