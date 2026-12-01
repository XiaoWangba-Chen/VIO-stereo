#include "pose_local_parameterization.h"

bool PoseLocalParameterization::Plus(const double *x, const double *delta, double *x_plus_delta) const
{
    Eigen::Map<const Eigen::Vector3d> _p(x);
    Eigen::Map<const Eigen::Quaterniond> _q(x + 3);

    Eigen::Map<const Eigen::Vector3d> dp(delta);

    Eigen::Quaterniond dq = Utility::deltaQ(Eigen::Map<const Eigen::Vector3d>(delta + 3));

    Eigen::Map<Eigen::Vector3d> p(x_plus_delta);
    Eigen::Map<Eigen::Quaterniond> q(x_plus_delta + 3);

    p = _p + dp;
    q = (_q * dq).normalized();

    return true;
}
bool PoseLocalParameterization::ComputeJacobian(const double *x, double *jacobian) const
{
    Eigen::Map<Eigen::Matrix<double, 7, 6, Eigen::RowMajor>> j(jacobian);
    j.topRows<6>().setIdentity();
    j.bottomRows<1>().setZero();

    return true;
}

#if CERES_VERSION_MAJOR > 2 || (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 2)
bool PoseLocalParameterization::Minus(const double *y, const double *x, double *delta) const {
    Eigen::Map<Eigen::Vector3d> dp(delta);
    dp = Eigen::Map<const Eigen::Vector3d>(y) - Eigen::Map<const Eigen::Vector3d>(x);
    Eigen::Quaterniond dq = Eigen::Map<const Eigen::Quaterniond>(x + 3).conjugate() *
                            Eigen::Map<const Eigen::Quaterniond>(y + 3);
    if (dq.w() < 0) dq.coeffs() *= -1;
    Eigen::Map<Eigen::Vector3d> dr(delta + 3);
    dr = 2.0 * dq.vec() / std::max(1e-12, dq.w());
    return true;
}
#endif
