#pragma once

#include <cstdio>
#include <iostream>
#include <queue>
#include <execinfo.h>
#include <csignal>

#include <opencv2/opencv.hpp>
#include <eigen3/Eigen/Dense>

#include "camodocal/camera_models/CameraFactory.h"
#include "camodocal/camera_models/CataCamera.h"
#include "camodocal/camera_models/PinholeCamera.h"

#include "parameters.h"
#include "frontend_policy.h"
#include "learned_frontend.h"
#include "tic_toc.h"

#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif

using namespace std;
using namespace camodocal;
using namespace Eigen;

bool inBorder(const cv::Point2f &pt);

void reduceVector(vector<cv::Point2f> &v, vector<uchar> status);
void reduceVector(vector<int> &v, vector<uchar> status);

class FeatureTracker
{
  public:
    FeatureTracker();

    void readImage(const cv::Mat &_img, double _cur_time,
                   const Eigen::Matrix3d *rotation_prediction = nullptr,
                   const LearnedFrameResult *learned_result = nullptr);

    void setMask();

    void addPoints();

    void detectGridPoints();

    bool updateID(unsigned int i);

    void readIntrinsicParameter(const string &calib_file);

    void showUndistortion(const string &name);

    void rejectWithF();

    void undistortedPoints();

    void recoverWithLearnedMatches(
        const LearnedFrameResult &result,
        const vector<cv::Point2f> &source_prev_pts,
        const vector<cv::Point2f> &source_cur_pts,
        const vector<cv::Point2f> &source_cur_un_pts,
        const vector<int> &source_ids,
        const vector<int> &source_track_cnt,
        const vector<float> &source_corner_scores);

    cv::Mat mask;
    cv::Mat fisheye_mask;
    cv::Mat prev_img, cur_img, forw_img;
    vector<cv::Point2f> n_pts;
    vector<cv::Point2f> prev_pts, cur_pts, forw_pts;
    vector<cv::Point2f> prev_un_pts, cur_un_pts;
    vector<cv::Point2f> pts_velocity;
    vector<int> ids;
    vector<int> track_cnt;
    vector<float> track_errors;
    vector<float> corner_scores;
    map<int, cv::Point2f> cur_un_pts_map;
    map<int, cv::Point2f> prev_un_pts_map;
    camodocal::CameraPtr m_camera;
    double cur_time;
    double prev_time;
    int grid_occupied_cells = 0;
    double grid_entropy = 0.0;
    int quality_rejected_count = 0;
    int last_ransac_input = 0;
    int last_ransac_inliers = 0;
    int last_klt_input = 0;
    int last_klt_survived = 0;
    int learned_keypoint_count = 0;
    int learned_match_count = 0;
    int learned_recovered_count = 0;
    int learned_added_count = 0;
    uint64_t processed_image_count = 0;

    static int n_id;
};

#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
