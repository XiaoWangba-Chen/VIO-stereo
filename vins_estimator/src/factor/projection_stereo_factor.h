#pragma once

#include <algorithm>
#include <cmath>
#include <ceres/ceres.h>
#include <Eigen/Dense>

inline double stereoGeometrySqrtWeight(double disparity_pixels,
                                       double reference_disparity_pixels)
{
    if (!std::isfinite(disparity_pixels) || disparity_pixels < 0.0 ||
        !std::isfinite(reference_disparity_pixels) || reference_disparity_pixels <= 0.0)
        return 0.0;
    return std::min(1.0, disparity_pixels / reference_disparity_pixels);
}

class ProjectionOneFrameTwoCamFactor : public ceres::SizedCostFunction<2, 7, 7, 1>
{
  public:
    ProjectionOneFrameTwoCamFactor(const Eigen::Vector3d &_pts_i,
                                   const Eigen::Vector3d &_pts_j,
                                   double _sqrt_weight = 1.0);
    virtual bool Evaluate(double const *const *parameters, double *residuals,
                          double **jacobians) const;

    Eigen::Vector3d pts_i, pts_j;
    Eigen::Matrix<double, 2, 3> tangent_base;
    double sqrt_weight;
};

class ProjectionTwoFrameTwoCamFactor : public ceres::SizedCostFunction<2, 7, 7, 7, 7, 1>
{
  public:
    ProjectionTwoFrameTwoCamFactor(const Eigen::Vector3d &_pts_i,
                                   const Eigen::Vector3d &_pts_j,
                                   double _sqrt_weight = 1.0);
    virtual bool Evaluate(double const *const *parameters, double *residuals,
                          double **jacobians) const;

    Eigen::Vector3d pts_i, pts_j;
    Eigen::Matrix<double, 2, 3> tangent_base;
    double sqrt_weight;
};
