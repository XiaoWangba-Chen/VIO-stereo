#pragma once
#include <eigen3/Eigen/Dense>
#include <iostream>
#include "../factor/imu_factor.h"
#include "../utility/utility.h"
#include "platform.h"
#include <map>
#include "../feature_manager.h"

using namespace Eigen;
using namespace std;

class ImageFrame
{
    public:
        ImageFrame(){};
        ImageFrame(const FeatureFrameObservations& _points, double _t):t{_t},is_key_frame{false}
        {
            points = _points;
        };
        FeatureFrameObservations points;
        double t;
        Matrix3d R;
        Vector3d T;
        IntegrationBase *pre_integration;
        bool is_key_frame;
};

bool VisualIMUAlignment(map<double, ImageFrame> &all_image_frame, Vector3d* Bgs, Vector3d &g, VectorXd &x);

// Fixed-scale stereo alignment. x contains only one local velocity per frame
// followed by gravity; unlike VisualIMUAlignment it has no scale component.
bool MetricVisualIMUAlignment(map<double, ImageFrame> &all_image_frame,
                              const Vector3d &initial_bg,
                              Vector3d &solved_bg,
                              Vector3d &g,
                              VectorXd &x,
                              string &failure_reason);
