#pragma once

#include <eigen3/Eigen/Dense>
#include <ceres/ceres.h>
#include "../utility/utility.h"

#if CERES_VERSION_MAJOR > 2 || (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 2)
class PoseLocalParameterization : public ceres::Manifold
#else
class PoseLocalParameterization : public ceres::LocalParameterization
#endif
{
  public:
#if CERES_VERSION_MAJOR > 2 || (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 2)
    int AmbientSize() const override { return 7; }
    int TangentSize() const override { return 6; }
    // Factors already supply the VINS local Jacobians in the first six columns.
    bool PlusJacobian(const double *x, double *j) const override { return ComputeJacobian(x, j); }
    bool Minus(const double *y, const double *x, double *delta) const override;
    bool MinusJacobian(const double *, double *j) const override {
        Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> result(j);
        result.setZero();
        result.leftCols<6>().setIdentity();
        return true;
    }
#endif
    virtual bool Plus(const double *x, const double *delta, double *x_plus_delta) const;
    virtual bool ComputeJacobian(const double *x, double *jacobian) const;
    virtual int GlobalSize() const { return 7; };
    virtual int LocalSize() const { return 6; };
};
