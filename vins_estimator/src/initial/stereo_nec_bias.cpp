#include "stereo_nec_bias.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>

#include <ceres/ceres.h>

#include "../utility/utility.h"

namespace
{
struct NecPair
{
    struct ImuStep
    {
        Eigen::Quaterniond delta_q;
        Eigen::Matrix3d bias_jacobian;
        Eigen::Vector3d linearized_bg;
    };
    std::vector<Eigen::Vector3d> bearings_i;
    std::vector<Eigen::Vector3d> bearings_j;
    std::vector<ImuStep> imu_steps;
};

bool buildPair(const std::vector<StereoNecFrame> &frames,
               int first_index,
               int second_index,
               const StereoNecOptions &options,
               NecPair &pair)
{
    const StereoNecFrame &frame_i = frames[first_index];
    const StereoNecFrame &frame_j = frames[second_index];
    if (frame_i.left_bearings.empty() || frame_j.left_bearings.empty() ||
        second_index <= first_index)
        return false;
    for (int index = first_index + 1; index <= second_index; ++index)
    {
        const StereoNecFrame &step_frame = frames[index];
        if (step_frame.integration_dt <= 0.0 ||
            !step_frame.delta_q_from_previous.coeffs().array().isFinite().all() ||
            !step_frame.rotation_bias_jacobian.array().isFinite().all() ||
            !step_frame.linearized_bg.array().isFinite().all())
            return false;
        NecPair::ImuStep step;
        step.delta_q = step_frame.delta_q_from_previous.normalized();
        step.bias_jacobian = step_frame.rotation_bias_jacobian;
        step.linearized_bg = step_frame.linearized_bg;
        pair.imu_steps.push_back(step);
    }

    std::vector<double> parallaxes;
    for (const auto &id_bearing : frame_i.left_bearings)
    {
        const auto match = frame_j.left_bearings.find(id_bearing.first);
        if (match == frame_j.left_bearings.end() ||
            !id_bearing.second.array().isFinite().all() || id_bearing.second.z() <= 0.0 ||
            !match->second.array().isFinite().all() || match->second.z() <= 0.0)
            continue;
        const Eigen::Vector3d bearing_i = id_bearing.second.normalized();
        const Eigen::Vector3d bearing_j = match->second.normalized();
        if (!bearing_i.array().isFinite().all() || !bearing_j.array().isFinite().all())
            continue;
        pair.bearings_i.push_back(bearing_i);
        pair.bearings_j.push_back(bearing_j);
        const Eigen::Vector2d point_i = id_bearing.second.head<2>() / id_bearing.second.z();
        const Eigen::Vector2d point_j = match->second.head<2>() / match->second.z();
        parallaxes.push_back((point_i - point_j).norm() * options.focal_length);
    }
    if (static_cast<int>(pair.bearings_i.size()) < options.min_tracks_per_pair)
        return false;
    const std::size_t middle = parallaxes.size() / 2;
    std::nth_element(parallaxes.begin(), parallaxes.begin() + middle, parallaxes.end());
    if (!std::isfinite(parallaxes[middle]) || parallaxes[middle] < options.min_parallax_px)
        return false;
    return true;
}

class NecPairCost
{
  public:
    NecPairCost(const NecPair &pair, const Eigen::Matrix3d &camera_to_body_rotation)
        : pair_(pair), camera_to_body_rotation_(camera_to_body_rotation)
    {
    }

    bool operator()(const double *bg, double *residual) const
    {
        const Eigen::Vector3d candidate_bg(bg[0], bg[1], bg[2]);
        Eigen::Quaterniond body_delta = Eigen::Quaterniond::Identity();
        for (const NecPair::ImuStep &step : pair_.imu_steps)
        {
            const Eigen::Vector3d correction =
                step.bias_jacobian * (candidate_bg - step.linearized_bg);
            body_delta = (body_delta * step.delta_q * Utility::deltaQ(correction)).normalized();
        }
        const Eigen::Matrix3d body_rotation = body_delta.toRotationMatrix();
        const Eigen::Matrix3d camera_rotation =
            camera_to_body_rotation_.transpose() * body_rotation * camera_to_body_rotation_;

        Eigen::Matrix3d normal_matrix = Eigen::Matrix3d::Zero();
        for (std::size_t index = 0; index < pair_.bearings_i.size(); ++index)
        {
            const Eigen::Vector3d normal =
                pair_.bearings_i[index].cross(camera_rotation * pair_.bearings_j[index]);
            normal_matrix.noalias() += normal * normal.transpose();
        }
        normal_matrix /= static_cast<double>(pair_.bearings_i.size());
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(normal_matrix,
                                                                    Eigen::EigenvaluesOnly);
        if (solver.info() != Eigen::Success || !solver.eigenvalues().array().isFinite().all())
            return false;
        residual[0] = std::sqrt(std::max(0.0, solver.eigenvalues().minCoeff()));
        return std::isfinite(residual[0]);
    }

  private:
    const NecPair pair_;
    const Eigen::Matrix3d camera_to_body_rotation_;
};
}

bool solveStereoNecGyroscopeBias(const std::vector<StereoNecFrame> &frames,
                                 const Eigen::Matrix3d &camera_to_body_rotation,
                                 const Eigen::Vector3d &initial_bg,
                                 const StereoNecOptions &options,
                                 Eigen::Vector3d &solved_bg,
                                 StereoNecStats &stats,
                                 std::string &failure_reason)
{
    stats = StereoNecStats();
    if (frames.size() < 4 || options.max_frames < 4 ||
        options.min_tracks_per_pair < 3 || options.focal_length <= 0.0 ||
        options.min_parallax_px < 0.0 || options.max_bias_norm <= 0.0 ||
        options.max_iterations <= 0 || !initial_bg.array().isFinite().all() ||
        !camera_to_body_rotation.array().isFinite().all())
    {
        failure_reason = "invalid NEC input or options";
        return false;
    }

    const int selected_frame_count = std::min<int>(options.max_frames, frames.size());
    std::vector<int> selected_indices;
    selected_indices.reserve(selected_frame_count);
    for (int index = 0; index < selected_frame_count; ++index)
    {
        const int frame_index = index * (static_cast<int>(frames.size()) - 1) /
                                (selected_frame_count - 1);
        selected_indices.push_back(frame_index);
    }
    std::vector<NecPair> best_pairs;
    int best_tracks = 0;
    for (std::size_t index = 1; index < selected_indices.size(); ++index)
    {
        NecPair pair;
        if (!buildPair(frames, selected_indices[index - 1], selected_indices[index],
                       options, pair))
            continue;
        best_tracks += static_cast<int>(pair.bearings_i.size());
        best_pairs.push_back(pair);
    }
    if (best_pairs.size() < 2)
    {
        failure_reason = "NEC has fewer than two valid adjacent frame pairs";
        return false;
    }

    stats.selected_frames = selected_frame_count;
    stats.valid_pairs = static_cast<int>(best_pairs.size());
    stats.accepted_tracks = best_tracks;
    Eigen::MatrixXd numerical_jacobian(best_pairs.size(), 3);
    const double difference_step = 1e-5;
    for (std::size_t pair_index = 0; pair_index < best_pairs.size(); ++pair_index)
    {
        NecPairCost cost(best_pairs[pair_index], camera_to_body_rotation);
        for (int axis = 0; axis < 3; ++axis)
        {
            Eigen::Vector3d plus = initial_bg;
            Eigen::Vector3d minus = initial_bg;
            plus(axis) += difference_step;
            minus(axis) -= difference_step;
            double plus_residual = 0.0;
            double minus_residual = 0.0;
            if (!cost(plus.data(), &plus_residual) || !cost(minus.data(), &minus_residual))
            {
                failure_reason = "NEC observability evaluation failed";
                return false;
            }
            numerical_jacobian(pair_index, axis) =
                (plus_residual - minus_residual) / (2.0 * difference_step);
        }
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> observability_solver(
        numerical_jacobian.transpose() * numerical_jacobian, Eigen::EigenvaluesOnly);
    if (observability_solver.info() != Eigen::Success ||
        !observability_solver.eigenvalues().array().isFinite().all() ||
        observability_solver.eigenvalues().maxCoeff() <= 1e-12 ||
        observability_solver.eigenvalues().minCoeff() /
                observability_solver.eigenvalues().maxCoeff() < 1e-6)
    {
        failure_reason = "NEC gyroscope bias is insufficiently observable";
        return false;
    }

    double bg[3] = {initial_bg.x(), initial_bg.y(), initial_bg.z()};
    ceres::Problem problem;
    for (const NecPair &pair : best_pairs)
    {
        ceres::CostFunction *cost =
            new ceres::NumericDiffCostFunction<NecPairCost, ceres::CENTRAL, 1, 3>(
                new NecPairCost(pair, camera_to_body_rotation));
        problem.AddResidualBlock(cost, new ceres::HuberLoss(1e-3), bg);
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        problem.SetParameterLowerBound(bg, axis, -options.max_bias_norm);
        problem.SetParameterUpperBound(bg, axis, options.max_bias_norm);
    }

    ceres::Solver::Options solver_options;
    solver_options.linear_solver_type = ceres::DENSE_QR;
    solver_options.max_num_iterations = options.max_iterations;
    solver_options.minimizer_progress_to_stdout = false;
    solver_options.num_threads = 1;
    ceres::Solver::Summary summary;
    const auto start = std::chrono::steady_clock::now();
    ceres::Solve(solver_options, &problem, &summary);
    stats.solve_time_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start).count();
    stats.initial_cost = summary.initial_cost;
    stats.final_cost = summary.final_cost;
    solved_bg = Eigen::Vector3d(bg[0], bg[1], bg[2]);
    if (!summary.IsSolutionUsable() || !solved_bg.array().isFinite().all() ||
        solved_bg.norm() > options.max_bias_norm + 1e-9 ||
        !std::isfinite(stats.final_cost) || stats.final_cost > stats.initial_cost)
    {
        failure_reason = "NEC optimizer did not produce a usable bias";
        return false;
    }
    return true;
}
