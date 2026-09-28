#include "inverse_depth_prior_factor.h"

bool InverseDepthPriorFactor::Evaluate(double const *const *parameters,
                                       double *residuals,
                                       double **jacobians) const
{
    residuals[0] = sqrt_information_ *
                   (parameters[0][0] - measured_inverse_depth_);
    if (jacobians && jacobians[0])
        jacobians[0][0] = sqrt_information_;
    return true;
}
