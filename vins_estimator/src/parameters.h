#pragma once

#include "platform.h"
#include <vector>
#include <eigen3/Eigen/Dense>
#include "utility/utility.h"
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <fstream>

const double FOCAL_LENGTH = 460.0;
const int WINDOW_SIZE = 10;
const int MAX_NUM_OF_CAM = 2;
const int NUM_OF_F = 1000;
extern int NUM_OF_CAM;
extern int FEATURE_CAMERA_COUNT;
//#define UNIT_SPHERE_ERROR

extern double INIT_DEPTH;
extern double MIN_PARALLAX;
extern int ESTIMATE_EXTRINSIC;

extern double ACC_N, ACC_W;
extern double GYR_N, GYR_W;
extern bool IMU_NOISE_CONTINUOUS_DENSITY;

extern std::vector<Eigen::Matrix3d> RIC;
extern std::vector<Eigen::Vector3d> TIC;
extern Eigen::Vector3d G;

extern double BIAS_ACC_THRESHOLD;
extern double BIAS_GYR_THRESHOLD;
extern double SOLVER_TIME;
extern int NUM_ITERATIONS;
extern std::string EX_CALIB_RESULT_PATH;
extern std::string VINS_RESULT_PATH;
extern std::string IMU_STATE_CSV_PATH;
extern std::string IMU_TOPIC;
extern double TD;
extern double TR;
extern int ESTIMATE_TD;
extern int ROLLING_SHUTTER;
extern double ROW, COL;
extern int STEREO_USE_DEPTH_INIT;
extern int STEREO_USE_METRIC_INIT;
extern int STEREO_USE_RIGHT_FACTORS;
extern int STEREO_USE_GEOMETRY_WEIGHT;
extern double STEREO_REFERENCE_DISPARITY;
extern int STEREO_USE_DEPTH_PRIOR;
extern double STEREO_DEPTH_PRIOR_WEIGHT;
extern double STEREO_DEPTH_PRIOR_SIGMA_PX;
extern double STEREO_MIN_DEPTH;
extern double STEREO_MAX_DEPTH;
extern double STEREO_EPIPOLAR_THRESHOLD;
extern double STEREO_BACKEND_REPROJECTION_THRESHOLD;
extern int STEREO_USE_NEC_BIAS;
extern int STEREO_NEC_MAX_FRAMES;
extern int STEREO_NEC_MIN_TRACKS_PER_PAIR;
extern double STEREO_NEC_MIN_PARALLAX_PX;
extern double STEREO_NEC_MAX_BIAS_NORM;
extern int STEREO_NEC_MAX_ITERATIONS;
extern int FEATURE_QUALITY_PRUNING;
extern double FEATURE_REPROJECTION_ERROR_MAX;
extern int FEATURE_BAD_STREAK_LIMIT;
extern int FEATURE_MIN_BACKEND_COUNT;


#ifndef VINS_STANDALONE
void readParameters(ros::NodeHandle &n);
#endif

enum SIZE_PARAMETERIZATION
{
    SIZE_POSE = 7,
    SIZE_SPEEDBIAS = 9,
    SIZE_FEATURE = 1
};

enum StateOrder
{
    O_P = 0,
    O_R = 3,
    O_V = 6,
    O_BA = 9,
    O_BG = 12
};

enum NoiseOrder
{
    O_AN = 0,
    O_GN = 3,
    O_AW = 6,
    O_GW = 9
};
