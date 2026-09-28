#pragma once

#include <ceres/ceres.h>

// A soft metric observation of a landmark's inverse depth. The caller owns
// the uncertainty model and passes its square-root information explicitly.
class InverseDepthPriorFactor : public ceres::SizedCostFunction<1, 1>
{
  public:
    InverseDepthPriorFactor(double measured_inverse_depth, double sqrt_information)
        : measured_inverse_depth_(measured_inverse_depth),
          sqrt_information_(sqrt_information)
    {
    }

    bool Evaluate(double const *const *parameters, double *residuals,
                  double **jacobians) const override;

  private:
    double measured_inverse_depth_;
    double sqrt_information_;
};
