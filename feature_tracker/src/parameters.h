#pragma once
#ifndef VINS_STANDALONE
#include <ros/ros.h>
#else
#include "platform.h"
#endif
#include <opencv2/highgui/highgui.hpp>
#include <eigen3/Eigen/Dense>

#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif

extern int ROW;
extern int COL;
extern int FOCAL_LENGTH;
const int MAX_NUM_OF_CAM = 2;
extern int NUM_OF_CAM;


extern std::string IMAGE_TOPIC;
extern std::string IMAGE1_TOPIC;
extern std::string IMU_TOPIC;
extern std::string FISHEYE_MASK;
extern std::vector<std::string> CAM_NAMES;
extern int MAX_CNT;
extern int MIN_DIST;
extern int WINDOW_SIZE;
extern int FREQ;
extern double F_THRESHOLD;
extern int SHOW_TRACK;
extern int STEREO_TRACK;
extern double STEREO_BASELINE_X;
extern double STEREO_FB_THRESHOLD;
extern double STEREO_EPIPOLAR_THRESHOLD;
extern double STEREO_MIN_DEPTH;
extern double STEREO_MAX_DEPTH;
extern int EQUALIZE;
extern int FISHEYE;
extern bool PUB_THIS_FRAME;
extern int STEREO_USE_DEPTH_INIT;
extern int STEREO_USE_METRIC_INIT;
extern int STEREO_USE_RIGHT_FACTORS;
extern int FEATURE_GRID_ENABLE;
extern int FEATURE_GRID_ROWS;
extern int FEATURE_GRID_COLS;
extern int FEATURE_BORDER_MARGIN;
extern double FEATURE_KLT_ERROR_MAX;
extern int FEATURE_QUALITY_PRUNING;
extern double FEATURE_REPROJECTION_ERROR_MAX;
extern int FEATURE_BAD_STREAK_LIMIT;
extern int FEATURE_MIN_BACKEND_COUNT;
extern std::string STEREO_MATCH_POLICY;
extern int IMU_GUIDED_KLT;
extern double IMU_PREDICTION_MAX_DT;
extern double KEYFRAME_PARALLAX_PX;
extern int LEARNED_FRONTEND_ENABLE;
extern std::string LEARNED_RESULT_CACHE;
extern double LEARNED_MIN_DETECTION_SCORE;
extern double LEARNED_MIN_MATCH_SCORE;
extern double LEARNED_ASSOCIATION_RADIUS;
extern double LEARNED_FB_THRESHOLD;
extern double LEARNED_KLT_SURVIVAL_TRIGGER;
extern int LEARNED_MIN_ACTIVE_TRACKS;
extern int LEARNED_BOOTSTRAP_FRAMES;
extern int LEARNED_SUPPLEMENT_TRIGGER_TRACKS;
extern Eigen::Matrix3d LEFT_CAMERA_TO_IMU_ROTATION;

#ifndef VINS_STANDALONE
void readParameters(ros::NodeHandle &n);
#endif
#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
