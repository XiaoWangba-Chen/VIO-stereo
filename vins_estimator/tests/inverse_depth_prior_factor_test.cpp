#include <gtest/gtest.h>

#include "../src/factor/inverse_depth_prior_factor.h"

TEST(InverseDepthPriorFactor, ResidualAndJacobianUseSquareRootInformation)
{
    InverseDepthPriorFactor factor(0.25, 4.0);
    double inverse_depth = 0.30;
    const double *parameters[] = {&inverse_depth};
    double residual = 0.0;
    double jacobian = 0.0;
    double *jacobians[] = {&jacobian};

    ASSERT_TRUE(factor.Evaluate(parameters, &residual, jacobians));
    EXPECT_NEAR(residual, 0.2, 1e-12);
    EXPECT_NEAR(jacobian, 4.0, 1e-12);
}

int main(int argc, char **argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
