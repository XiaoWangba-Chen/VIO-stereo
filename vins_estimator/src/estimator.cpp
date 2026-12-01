#include "estimator.h"

#include <cstdint>
#include <fstream>
#include <iomanip>

namespace
{
Matrix3d rotationFromParameter(const double *pose)
{
    return Quaterniond(pose[6], pose[3], pose[4], pose[5]).normalized().toRotationMatrix();
}

Vector3d translationFromParameter(const double *pose)
{
    return Vector3d(pose[0], pose[1], pose[2]);
}

bool validRightObservation(const FeaturePerFrame &observation)
{
    if (!observation.is_stereo || !observation.has_stereo_depth ||
        !std::isfinite(observation.stereo_depth) ||
        observation.stereo_depth < STEREO_MIN_DEPTH ||
        observation.stereo_depth > STEREO_MAX_DEPTH ||
        !observation.point.array().isFinite().all() ||
        !observation.right_point.array().isFinite().all() ||
        !observation.uv.array().isFinite().all() ||
        !observation.right_uv.array().isFinite().all())
        return false;
    if (observation.point.z() <= 0.0 || observation.right_point.z() <= 0.0 ||
        observation.point.x() / observation.point.z() <=
            observation.right_point.x() / observation.right_point.z())
        return false;
    if (observation.uv.x() < 0.0 || observation.uv.x() >= COL ||
        observation.uv.y() < 0.0 || observation.uv.y() >= ROW ||
        observation.right_uv.x() < 0.0 || observation.right_uv.x() >= COL ||
        observation.right_uv.y() < 0.0 || observation.right_uv.y() >= ROW)
        return false;
    return std::abs(observation.uv.y() - observation.right_uv.y()) <=
           STEREO_EPIPOLAR_THRESHOLD;
}

double stereoResidualSqrtWeight(const FeaturePerFrame &observation)
{
    if (!STEREO_USE_GEOMETRY_WEIGHT)
        return 1.0;
    const double disparity = std::abs(observation.uv.x() - observation.right_uv.x());
    return stereoGeometrySqrtWeight(disparity, STEREO_REFERENCE_DISPARITY);
}

bool reprojectionErrorPixels(const Vector3d &anchor_point,
                             const Vector3d &observation,
                             double inverse_depth,
                             const double *pose_i,
                             const double *pose_j,
                             const double *extrinsic_i,
                             const double *extrinsic_j,
                             double &error_pixels)
{
    if (!std::isfinite(inverse_depth) || inverse_depth <= 0.0)
        return false;
    const Matrix3d ric_i = rotationFromParameter(extrinsic_i);
    const Vector3d tic_i = translationFromParameter(extrinsic_i);
    const Matrix3d ric_j = rotationFromParameter(extrinsic_j);
    const Vector3d tic_j = translationFromParameter(extrinsic_j);
    const Vector3d point_camera_i = anchor_point / inverse_depth;
    const Vector3d point_imu_i = ric_i * point_camera_i + tic_i;
    Vector3d point_imu_j = point_imu_i;
    if (pose_i && pose_j)
    {
        const Matrix3d Ri = rotationFromParameter(pose_i);
        const Vector3d Pi = translationFromParameter(pose_i);
        const Matrix3d Rj = rotationFromParameter(pose_j);
        const Vector3d Pj = translationFromParameter(pose_j);
        point_imu_j = Rj.transpose() * (Ri * point_imu_i + Pi - Pj);
    }
    const Vector3d point_camera_j = ric_j.transpose() * (point_imu_j - tic_j);
    if (!point_camera_j.array().isFinite().all() || point_camera_j.z() <= 0.0 ||
        !observation.array().isFinite().all() || observation.z() <= 0.0)
        return false;
    error_pixels = FOCAL_LENGTH *
        ((point_camera_j / point_camera_j.z()).head<2>() -
         (observation / observation.z()).head<2>()).norm();
    return std::isfinite(error_pixels);
}

double medianError(vector<double> errors)
{
    if (errors.empty())
        return 0.0;
    const std::size_t middle = errors.size() / 2;
    std::nth_element(errors.begin(), errors.begin() + middle, errors.end());
    return errors[middle];
}

bool stereoDepthPrior(const FeaturePerId &feature, double &inverse_depth,
                      double &sqrt_information)
{
    if (!STEREO_USE_DEPTH_PRIOR || feature.feature_per_frame.empty() ||
        !validRightObservation(feature.feature_per_frame.front()))
        return false;

    const FeaturePerFrame &anchor = feature.feature_per_frame.front();
    const double depth = anchor.stereo_depth;
    const double epipolar_error = std::abs(anchor.uv.y() - anchor.right_uv.y());
    const double normalized_epipolar_error =
        epipolar_error / STEREO_EPIPOLAR_THRESHOLD;
    const double observation_confidence = std::max(
        0.0, 1.0 - normalized_epipolar_error * normalized_epipolar_error);
    const double baseline = (TIC[1] - TIC[0]).norm();
    if (!std::isfinite(depth) || depth <= 0.0 || !std::isfinite(baseline) ||
        baseline <= 0.0 || STEREO_DEPTH_PRIOR_WEIGHT <= 0.0 ||
        observation_confidence <= 0.0)
        return false;

    // rho = disparity / (focal_length * baseline), therefore pixel disparity
    // noise propagates to sigma_rho = sigma_px / (focal_length * baseline).
    inverse_depth = 1.0 / depth;
    sqrt_information = std::sqrt(STEREO_DEPTH_PRIOR_WEIGHT *
                                 observation_confidence) *
                       FOCAL_LENGTH * baseline / STEREO_DEPTH_PRIOR_SIGMA_PX;
    return std::isfinite(sqrt_information) && sqrt_information > 0.0;
}
}

Estimator::Estimator(): f_manager{Rs}
{
    ROS_INFO("init begins");
    clearState();
}

Estimator::~Estimator() { clearState(); }

void Estimator::setParameter()
{
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = TIC[i];
        ric[i] = RIC[i];
    }
    f_manager.setRic(ric);
    ProjectionFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
    ProjectionTdFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
    td = TD;
}

void Estimator::clearState()
{
    ++imu_state_segment;
    for (int i = 0; i < WINDOW_SIZE + 1; i++)
    {
        Rs[i].setIdentity();
        Ps[i].setZero();
        Vs[i].setZero();
        Bas[i].setZero();
        Bgs[i].setZero();
        dt_buf[i].clear();
        linear_acceleration_buf[i].clear();
        angular_velocity_buf[i].clear();

        if (pre_integrations[i] != nullptr)
            delete pre_integrations[i];
        pre_integrations[i] = nullptr;
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = Vector3d::Zero();
        ric[i] = Matrix3d::Identity();
    }

    for (auto &it : all_image_frame)
    {
        if (it.second.pre_integration != nullptr)
        {
            delete it.second.pre_integration;
            it.second.pre_integration = nullptr;
        }
    }

    solver_flag = INITIAL;
    first_imu = false,
    sum_of_back = 0;
    sum_of_front = 0;
    frame_count = 0;
    solver_flag = INITIAL;
    initial_timestamp = 0;
    all_image_frame.clear();
    td = TD;


    if (tmp_pre_integration != nullptr)
        delete tmp_pre_integration;
    if (last_marginalization_info != nullptr)
        delete last_marginalization_info;

    tmp_pre_integration = nullptr;
    last_marginalization_info = nullptr;
    last_marginalization_parameter_blocks.clear();

    f_manager.clearState();

    failure_occur = 0;
    relocalization_info = 0;

    drift_correct_r = Matrix3d::Identity();
    drift_correct_t = Vector3d::Zero();
}

void Estimator::processIMU(double dt, const Vector3d &linear_acceleration, const Vector3d &angular_velocity)
{
    if (!first_imu)
    {
        first_imu = true;
        acc_0 = linear_acceleration;
        gyr_0 = angular_velocity;
    }

    if (!pre_integrations[frame_count])
    {
        pre_integrations[frame_count] = new IntegrationBase{acc_0, gyr_0, Bas[frame_count], Bgs[frame_count]};
    }
    if (frame_count != 0)
    {
        pre_integrations[frame_count]->push_back(dt, linear_acceleration, angular_velocity);
        //if(solver_flag != NON_LINEAR)
            tmp_pre_integration->push_back(dt, linear_acceleration, angular_velocity);

        dt_buf[frame_count].push_back(dt);
        linear_acceleration_buf[frame_count].push_back(linear_acceleration);
        angular_velocity_buf[frame_count].push_back(angular_velocity);

        int j = frame_count;         
        Vector3d un_acc_0 = Rs[j] * (acc_0 - Bas[j]) - g;
        Vector3d un_gyr = 0.5 * (gyr_0 + angular_velocity) - Bgs[j];
        Rs[j] *= Utility::deltaQ(un_gyr * dt).toRotationMatrix();
        Vector3d un_acc_1 = Rs[j] * (linear_acceleration - Bas[j]) - g;
        Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        Ps[j] += dt * Vs[j] + 0.5 * dt * dt * un_acc;
        Vs[j] += dt * un_acc;
    }
    acc_0 = linear_acceleration;
    gyr_0 = angular_velocity;
}

void Estimator::processImage(const FeatureFrameObservations &image, const VinsHeader &header)
{
    // Capture the td used to integrate this image, before optimization changes it.
    imu_state_td_input = td;
    benchmark_timing = BenchmarkTiming();
    ROS_DEBUG("new image coming ------------------------------------------");
    ROS_DEBUG("Adding feature points %lu", image.size());
    if (f_manager.addFeatureCheckParallax(frame_count, image, td))
        marginalization_flag = MARGIN_OLD;
    else
        marginalization_flag = MARGIN_SECOND_NEW;
    benchmark_timing.keyframe = marginalization_flag == MARGIN_OLD;
    benchmark_timing.window_states = std::min(frame_count + 1, WINDOW_SIZE + 1);

    if (STEREO_USE_DEPTH_INIT && solver_flag == NON_LINEAR)
    {
        const int initialized = f_manager.initializeNewStereoDepths(frame_count);
        if (initialized > 0)
            ROS_DEBUG("initialized %d new landmarks from stereo depth", initialized);
    }

    ROS_DEBUG("this frame is--------------------%s", marginalization_flag ? "reject" : "accept");
    ROS_DEBUG("%s", marginalization_flag ? "Non-keyframe" : "Keyframe");
    ROS_DEBUG("Solving %d", frame_count);
    ROS_DEBUG("number of feature: %d", f_manager.getFeatureCount());
    Headers[frame_count] = header;

    ImageFrame imageframe(image, header.stamp.toSec());
    imageframe.pre_integration = tmp_pre_integration;
    all_image_frame.insert(make_pair(header.stamp.toSec(), imageframe));
    tmp_pre_integration = new IntegrationBase{acc_0, gyr_0, Bas[frame_count], Bgs[frame_count]};

    if(ESTIMATE_EXTRINSIC == 2)
    {
        ROS_INFO("calibrating extrinsic param, rotation movement is needed");
        if (frame_count != 0)
        {
            vector<pair<Vector3d, Vector3d>> corres = f_manager.getCorresponding(frame_count - 1, frame_count);
            Matrix3d calib_ric;
            if (initial_ex_rotation.CalibrationExRotation(corres, pre_integrations[frame_count]->delta_q, calib_ric))
            {
                ROS_WARN("initial extrinsic rotation calib success");
                ROS_WARN_STREAM("initial extrinsic rotation: " << endl << calib_ric);
                ric[0] = calib_ric;
                RIC[0] = calib_ric;
                ESTIMATE_EXTRINSIC = 1;
            }
        }
    }

    if (solver_flag == INITIAL)
    {
        if (frame_count == WINDOW_SIZE)
        {
            bool result = false;
            TicToc t_initialization;
            if( ESTIMATE_EXTRINSIC != 2 && (header.stamp.toSec() - initial_timestamp) > 0.1)
            {
               if (STEREO_USE_METRIC_INIT)
                   result = stereoMetricInitialStructure();
               else
                   result = initialStructure();
               initial_timestamp = header.stamp.toSec();
            }
            if(result)
            {
                solver_flag = NON_LINEAR;
                solveOdometry();
                benchmark_timing.optimization_ms = t_initialization.toc();
                benchmark_timing.optimization_ran = true;
                TicToc t_initial_slide;
                slideWindow();
                f_manager.removeFailures();
                benchmark_timing.quality_pruned = f_manager.pruneLowQuality();
                benchmark_timing.marginalization_ms = t_initial_slide.toc();
                benchmark_timing.marginalization_ran = true;
                ROS_INFO("Initialization finish!");
                last_R = Rs[WINDOW_SIZE];
                last_P = Ps[WINDOW_SIZE];
                last_R0 = Rs[0];
                last_P0 = Ps[0];
                
            }
            else
            {
                benchmark_timing.optimization_ms = t_initialization.toc();
                benchmark_timing.optimization_ran = true;
                TicToc t_initial_slide;
                slideWindow();
                benchmark_timing.marginalization_ms = t_initial_slide.toc();
                benchmark_timing.marginalization_ran = true;
            }
        }
        else
            frame_count++;
    }
    else
    {
        TicToc t_solve;
        solveOdometry();
        benchmark_timing.optimization_ms = t_solve.toc();
        benchmark_timing.optimization_ran = true;
        ROS_DEBUG("solver costs: %fms", t_solve.toc());

        if (failureDetection())
        {
            ROS_WARN("failure detection!");
            failure_occur = 1;
            clearState();
            setParameter();
            ROS_WARN("system reboot!");
            return;
        }

        TicToc t_margin;
        slideWindow();
        f_manager.removeFailures();
        benchmark_timing.quality_pruned = f_manager.pruneLowQuality();
        benchmark_timing.marginalization_ms = t_margin.toc();
        benchmark_timing.marginalization_ran = true;
        ROS_DEBUG("marginalization costs: %fms", t_margin.toc());
        // prepare output of VINS
        key_poses.clear();
        for (int i = 0; i <= WINDOW_SIZE; i++)
            key_poses.push_back(Ps[i]);

        last_R = Rs[WINDOW_SIZE];
        last_P = Ps[WINDOW_SIZE];
        last_R0 = Rs[0];
        last_P0 = Ps[0];
    }
}

bool Estimator::stereoMetricInitialStructure()
{
    if (solver_flag != INITIAL)
    {
        ROS_ERROR("stereo metric initialization was requested outside INITIAL state");
        return false;
    }
    if (FEATURE_CAMERA_COUNT != 2 || !STEREO_USE_METRIC_INIT)
    {
        ROS_ERROR("invalid stereo metric initialization configuration");
        return false;
    }
    if (frame_count != WINDOW_SIZE)
    {
        ROS_INFO("stereo metric init waiting for full window: %d/%d",
                 frame_count + 1, WINDOW_SIZE + 1);
        return false;
    }

    vector<ImageFrame *> frames;
    frames.reserve(frame_count + 1);
    map<double, ImageFrame> metric_frames;
    double previous_timestamp = -std::numeric_limits<double>::infinity();
    for (int index = 0; index <= frame_count; ++index)
    {
        const double timestamp = Headers[index].stamp.toSec();
        auto frame = all_image_frame.find(timestamp);
        if (frame == all_image_frame.end())
        {
            ROS_WARN("stereo metric init failed: image/IMU window timestamp mismatch");
            return false;
        }
        if (!std::isfinite(timestamp) || timestamp <= previous_timestamp)
        {
            ROS_WARN("stereo metric init failed: image timestamps are not strictly increasing");
            return false;
        }
        if (index > 0 && (!frame->second.pre_integration ||
                          frame->second.pre_integration->sum_dt <= 0.0))
        {
            ROS_WARN("stereo metric init failed: incomplete IMU pre-integration at frame %d", index);
            return false;
        }
        if (!pre_integrations[index])
        {
            ROS_WARN("stereo metric init failed: missing estimator pre-integration at frame %d", index);
            return false;
        }
        previous_timestamp = timestamp;
        frames.push_back(&frame->second);
        metric_frames.emplace(timestamp, frame->second);
    }

    ROS_INFO("stereo metric init window frames: %zu", frames.size());
    StereoMetricLandmarks landmarks;
    vector<Matrix3d> camera_rotations(frames.size(), Matrix3d::Identity());
    vector<Vector3d> camera_positions(frames.size(), Vector3d::Zero());
    const int first_valid_depths = countValidStereoMetricObservations(
        frames.front()->points, STEREO_MIN_DEPTH, STEREO_MAX_DEPTH);
    addStereoMetricLandmarks(
        frames.front()->points, camera_rotations.front(), camera_positions.front(),
        STEREO_MIN_DEPTH, STEREO_MAX_DEPTH, landmarks);
    ROS_INFO("stereo metric init frame 0 valid depths: %d, metric landmarks: %zu",
             first_valid_depths, landmarks.size());
    if (landmarks.size() < 20)
    {
        ROS_WARN("stereo metric init failed: first frame has fewer than 20 metric landmarks");
        return false;
    }

    for (std::size_t index = 1; index < frames.size(); ++index)
    {
        camera_rotations[index] = camera_rotations[index - 1];
        camera_positions[index] = camera_positions[index - 1];
        StereoMetricPnPStats stats;
        string failure_reason;
        if (!solveStereoMetricPnP(landmarks, frames[index]->points,
                                  camera_rotations[index], camera_positions[index],
                                  stats, failure_reason))
        {
            ROS_WARN("stereo metric init failed at frame %zu: %s (correspondences=%d, inliers=%d)",
                     index, failure_reason.c_str(), stats.correspondences, stats.inliers);
            return false;
        }
        ROS_INFO("stereo metric init PnP frame %zu: correspondences=%d, inliers=%d, median=%.3f px",
                 index, stats.correspondences, stats.inliers,
                 stats.median_reprojection_error_px);
        const int valid_depths = countValidStereoMetricObservations(
            frames[index]->points, STEREO_MIN_DEPTH, STEREO_MAX_DEPTH);
        const int added = addStereoMetricLandmarks(
            frames[index]->points, camera_rotations[index], camera_positions[index],
            STEREO_MIN_DEPTH, STEREO_MAX_DEPTH, landmarks);
        ROS_INFO("stereo metric init frame %zu valid depths: %d, new landmarks: %d, metric landmarks: %zu",
                 index, valid_depths, added, landmarks.size());
    }

    int index = 0;
    for (auto &timestamp_frame : metric_frames)
    {
        timestamp_frame.second.R = camera_rotations[index] * RIC[0].transpose();
        timestamp_frame.second.T = camera_positions[index];
        timestamp_frame.second.is_key_frame = true;
        ++index;
    }

    const Vector3d original_bg = Bgs[0];
    Vector3d solved_bg;
    Vector3d solved_g;
    VectorXd alignment;
    string failure_reason;
    if (!MetricVisualIMUAlignment(metric_frames, original_bg, solved_bg,
                                  solved_g, alignment, failure_reason))
    {
        for (auto &timestamp_frame : metric_frames)
            if (timestamp_frame.second.pre_integration)
                timestamp_frame.second.pre_integration->repropagate(Vector3d::Zero(), original_bg);
        ROS_WARN("stereo metric init failed: %s", failure_reason.c_str());
        return false;
    }
    if (alignment.size() != static_cast<int>(frames.size() * 3 + 3) ||
        !alignment.array().isFinite().all() || !solved_g.array().isFinite().all() ||
        std::abs(solved_g.norm() - G.norm()) > 1.0)
    {
        for (auto &timestamp_frame : metric_frames)
            if (timestamp_frame.second.pre_integration)
                timestamp_frame.second.pre_integration->repropagate(Vector3d::Zero(), original_bg);
        ROS_WARN("stereo metric init failed: invalid fixed-scale alignment result");
        return false;
    }
    ROS_INFO_STREAM("stereo metric init gravity " << solved_g.transpose()
                    << ", norm=" << solved_g.norm());

    const Matrix3d first_body_rotation = camera_rotations[0] * RIC[0].transpose();
    const Vector3d first_body_position = camera_positions[0] - first_body_rotation * TIC[0];
    Matrix3d world_rotation = Utility::g2R(solved_g);
    const double yaw = Utility::R2ypr(world_rotation * first_body_rotation).x();
    world_rotation = Utility::ypr2R(Vector3d(-yaw, 0.0, 0.0)) * world_rotation;
    const Vector3d candidate_g = world_rotation * solved_g;
    vector<Matrix3d> candidate_rotations(frame_count + 1);
    vector<Vector3d> candidate_positions(frame_count + 1);
    vector<Vector3d> candidate_velocities(frame_count + 1);

    for (int frame_index = 0; frame_index <= frame_count; ++frame_index)
    {
        const Matrix3d body_rotation = camera_rotations[frame_index] * RIC[0].transpose();
        const Vector3d body_position = camera_positions[frame_index] - body_rotation * TIC[0];
        candidate_rotations[frame_index] = world_rotation * body_rotation;
        candidate_positions[frame_index] = world_rotation * (body_position - first_body_position);
        candidate_velocities[frame_index] =
            world_rotation * body_rotation * alignment.segment<3>(frame_index * 3);
        if (!candidate_rotations[frame_index].array().isFinite().all() ||
            !candidate_positions[frame_index].array().isFinite().all() ||
            !candidate_velocities[frame_index].array().isFinite().all())
        {
            for (auto &timestamp_frame : metric_frames)
                if (timestamp_frame.second.pre_integration)
                    timestamp_frame.second.pre_integration->repropagate(Vector3d::Zero(), original_bg);
            ROS_WARN("stereo metric init failed: non-finite state at frame %d", frame_index);
            return false;
        }
    }

    // All checks passed. From here onward commit the candidate state together.
    g = candidate_g;
    for (int frame_index = 0; frame_index <= frame_count; ++frame_index)
    {
        Rs[frame_index] = candidate_rotations[frame_index];
        Ps[frame_index] = candidate_positions[frame_index];
        Vs[frame_index] = candidate_velocities[frame_index];
        Bgs[frame_index] = solved_bg;
        ROS_INFO_STREAM("stereo metric init velocity frame " << frame_index << ": "
                        << Vs[frame_index].transpose());
        pre_integrations[frame_index]->repropagate(Bas[frame_index], Bgs[frame_index]);

        ImageFrame &stored_frame = all_image_frame[Headers[frame_index].stamp.toSec()];
        stored_frame.R = Rs[frame_index];
        stored_frame.T = world_rotation * (camera_positions[frame_index] - first_body_position);
        stored_frame.is_key_frame = true;
    }

    // Commit metric inverse-depth state only after every pose/velocity passed
    // validation. The optimizer stores depth, and parameterizes its reciprocal.
    for (auto &feature : f_manager.feature)
    {
        const auto landmark = landmarks.find(feature.feature_id);
        if (landmark == landmarks.end() || feature.start_frame < 0 ||
            feature.start_frame > frame_count)
            continue;
        const int anchor = feature.start_frame;
        const Vector3d point_anchor = camera_rotations[anchor].transpose() *
            (landmark->second - camera_positions[anchor]);
        if (!point_anchor.array().isFinite().all() || point_anchor.z() <= 0.0)
            continue;
        feature.estimated_depth = point_anchor.z();
        feature.stereo_depth_initialized = true;
        feature.solve_flag = 1;
    }
    ROS_INFO("stereo metric initialization succeeded: landmarks=%zu, no scale state",
             landmarks.size());
    return true;
}
bool Estimator::initialStructure()
{
    TicToc t_sfm;
    //check imu observibility
    {
        map<double, ImageFrame>::iterator frame_it;
        Vector3d sum_g;
        for (frame_it = all_image_frame.begin(), frame_it++; frame_it != all_image_frame.end(); frame_it++)
        {
            double dt = frame_it->second.pre_integration->sum_dt;
            Vector3d tmp_g = frame_it->second.pre_integration->delta_v / dt;
            sum_g += tmp_g;
        }
        Vector3d aver_g;
        aver_g = sum_g * 1.0 / ((int)all_image_frame.size() - 1);
        double var = 0;
        for (frame_it = all_image_frame.begin(), frame_it++; frame_it != all_image_frame.end(); frame_it++)
        {
            double dt = frame_it->second.pre_integration->sum_dt;
            Vector3d tmp_g = frame_it->second.pre_integration->delta_v / dt;
            var += (tmp_g - aver_g).transpose() * (tmp_g - aver_g);
            //cout << "frame g " << tmp_g.transpose() << endl;
        }
        var = sqrt(var / ((int)all_image_frame.size() - 1));
        //ROS_WARN("IMU variation %f!", var);
        if(var < 0.25)
        {
            ROS_INFO("IMU excitation not enouth!");
            //return false;
        }
    }
    // global sfm
    Quaterniond Q[frame_count + 1];
    Vector3d T[frame_count + 1];
    map<int, Vector3d> sfm_tracked_points;
    vector<SFMFeature> sfm_f;
    for (auto &it_per_id : f_manager.feature)
    {
        int imu_j = it_per_id.start_frame - 1;
        SFMFeature tmp_feature;
        tmp_feature.state = false;
        tmp_feature.id = it_per_id.feature_id;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            Vector3d pts_j = it_per_frame.point;
            tmp_feature.observation.push_back(make_pair(imu_j, Eigen::Vector2d{pts_j.x(), pts_j.y()}));
        }
        sfm_f.push_back(tmp_feature);
    } 
    Matrix3d relative_R;
    Vector3d relative_T;
    int l;
    if (!relativePose(relative_R, relative_T, l))
    {
        ROS_INFO("Not enough features or parallax; Move device around");
        return false;
    }
    GlobalSFM sfm;
    if(!sfm.construct(frame_count + 1, Q, T, l,
              relative_R, relative_T,
              sfm_f, sfm_tracked_points))
    {
        ROS_DEBUG("global SFM failed!");
        marginalization_flag = MARGIN_OLD;
        return false;
    }

    //solve pnp for all frame
    map<double, ImageFrame>::iterator frame_it;
    map<int, Vector3d>::iterator it;
    frame_it = all_image_frame.begin( );
    for (int i = 0; frame_it != all_image_frame.end( ); frame_it++)
    {
        // provide initial guess
        cv::Mat r, rvec, t, D, tmp_r;
        if((frame_it->first) == Headers[i].stamp.toSec())
        {
            frame_it->second.is_key_frame = true;
            frame_it->second.R = Q[i].toRotationMatrix() * RIC[0].transpose();
            frame_it->second.T = T[i];
            i++;
            continue;
        }
        if((frame_it->first) > Headers[i].stamp.toSec())
        {
            i++;
        }
        Matrix3d R_inital = (Q[i].inverse()).toRotationMatrix();
        Vector3d P_inital = - R_inital * T[i];
        cv::eigen2cv(R_inital, tmp_r);
        cv::Rodrigues(tmp_r, rvec);
        cv::eigen2cv(P_inital, t);

        frame_it->second.is_key_frame = false;
        vector<cv::Point3f> pts_3_vector;
        vector<cv::Point2f> pts_2_vector;
        for (auto &id_pts : frame_it->second.points)
        {
            int feature_id = id_pts.first;
            const FeatureFrameObservation &observation = id_pts.second;
            if (observation.has_left)
            {
                it = sfm_tracked_points.find(feature_id);
                if(it != sfm_tracked_points.end())
                {
                    Vector3d world_pts = it->second;
                    cv::Point3f pts_3(world_pts(0), world_pts(1), world_pts(2));
                    pts_3_vector.push_back(pts_3);
                    Vector2d img_pts = observation.left.point.head<2>();
                    cv::Point2f pts_2(img_pts(0), img_pts(1));
                    pts_2_vector.push_back(pts_2);
                }
            }
        }
        cv::Mat K = (cv::Mat_<double>(3, 3) << 1, 0, 0, 0, 1, 0, 0, 0, 1);     
        if(pts_3_vector.size() < 6)
        {
            cout << "pts_3_vector size " << pts_3_vector.size() << endl;
            ROS_DEBUG("Not enough points for solve pnp !");
            return false;
        }
        if (! cv::solvePnP(pts_3_vector, pts_2_vector, K, D, rvec, t, 1))
        {
            ROS_DEBUG("solve pnp fail!");
            return false;
        }
        cv::Rodrigues(rvec, r);
        MatrixXd R_pnp,tmp_R_pnp;
        cv::cv2eigen(r, tmp_R_pnp);
        R_pnp = tmp_R_pnp.transpose();
        MatrixXd T_pnp;
        cv::cv2eigen(t, T_pnp);
        T_pnp = R_pnp * (-T_pnp);
        frame_it->second.R = R_pnp * RIC[0].transpose();
        frame_it->second.T = T_pnp;
    }
    if (visualInitialAlign())
        return true;
    else
    {
        ROS_INFO("misalign visual structure with IMU");
        return false;
    }

}

bool Estimator::visualInitialAlign()
{
    TicToc t_g;
    VectorXd x;
    //solve scale
    bool result = VisualIMUAlignment(all_image_frame, Bgs, g, x);
    if(!result)
    {
        ROS_DEBUG("solve g failed!");
        return false;
    }

    // change state
    for (int i = 0; i <= frame_count; i++)
    {
        Matrix3d Ri = all_image_frame[Headers[i].stamp.toSec()].R;
        Vector3d Pi = all_image_frame[Headers[i].stamp.toSec()].T;
        Ps[i] = Pi;
        Rs[i] = Ri;
        all_image_frame[Headers[i].stamp.toSec()].is_key_frame = true;
    }

    VectorXd dep = f_manager.getDepthVector();
    for (int i = 0; i < dep.size(); i++)
        dep[i] = -1;
    f_manager.clearDepth(dep);

    //triangulat on cam pose , no tic
    Vector3d TIC_TMP[MAX_NUM_OF_CAM];
    for(int i = 0; i < NUM_OF_CAM; i++)
        TIC_TMP[i].setZero();
    ric[0] = RIC[0];
    f_manager.setRic(ric);
    f_manager.triangulate(Ps, &(TIC_TMP[0]), &(RIC[0]));

    double s = (x.tail<1>())(0);
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        pre_integrations[i]->repropagate(Vector3d::Zero(), Bgs[i]);
    }
    for (int i = frame_count; i >= 0; i--)
        Ps[i] = s * Ps[i] - Rs[i] * TIC[0] - (s * Ps[0] - Rs[0] * TIC[0]);
    int kv = -1;
    map<double, ImageFrame>::iterator frame_i;
    for (frame_i = all_image_frame.begin(); frame_i != all_image_frame.end(); frame_i++)
    {
        if(frame_i->second.is_key_frame)
        {
            kv++;
            Vs[kv] = frame_i->second.R * x.segment<3>(kv * 3);
        }
    }
    for (auto &it_per_id : f_manager.feature)
    {
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!(it_per_id.used_num >= 2 && it_per_id.start_frame < WINDOW_SIZE - 2))
            continue;
        it_per_id.estimated_depth *= s;
    }

    if (STEREO_USE_DEPTH_INIT)
    {
        const int initialized = f_manager.initializeStereoDepths();
        ROS_INFO("initialized %d landmarks from anchor-frame stereo depth", initialized);
    }

    Matrix3d R0 = Utility::g2R(g);
    double yaw = Utility::R2ypr(R0 * Rs[0]).x();
    R0 = Utility::ypr2R(Eigen::Vector3d{-yaw, 0, 0}) * R0;
    g = R0 * g;
    //Matrix3d rot_diff = R0 * Rs[0].transpose();
    Matrix3d rot_diff = R0;
    for (int i = 0; i <= frame_count; i++)
    {
        Ps[i] = rot_diff * Ps[i];
        Rs[i] = rot_diff * Rs[i];
        Vs[i] = rot_diff * Vs[i];
    }
    ROS_DEBUG_STREAM("g0     " << g.transpose());
    ROS_DEBUG_STREAM("my R0  " << Utility::R2ypr(Rs[0]).transpose()); 

    return true;
}

bool Estimator::relativePose(Matrix3d &relative_R, Vector3d &relative_T, int &l)
{
    // find previous frame which contians enough correspondance and parallex with newest frame
    for (int i = 0; i < WINDOW_SIZE; i++)
    {
        vector<pair<Vector3d, Vector3d>> corres;
        corres = f_manager.getCorresponding(i, WINDOW_SIZE);
        if (corres.size() > 20)
        {
            double sum_parallax = 0;
            double average_parallax;
            for (int j = 0; j < int(corres.size()); j++)
            {
                Vector2d pts_0(corres[j].first(0), corres[j].first(1));
                Vector2d pts_1(corres[j].second(0), corres[j].second(1));
                double parallax = (pts_0 - pts_1).norm();
                sum_parallax = sum_parallax + parallax;

            }
            average_parallax = 1.0 * sum_parallax / int(corres.size());
            if(average_parallax * 460 > 30 && m_estimator.solveRelativeRT(corres, relative_R, relative_T))
            {
                l = i;
                ROS_DEBUG("average_parallax %f choose l %d and newest frame to triangulate the whole structure", average_parallax * 460, l);
                return true;
            }
        }
    }
    return false;
}

void Estimator::solveOdometry()
{
    if (frame_count < WINDOW_SIZE)
        return;
    if (solver_flag == NON_LINEAR)
    {
        TicToc t_tri;
        f_manager.triangulate(Ps, tic, ric);
        ROS_DEBUG("triangulation costs %f", t_tri.toc());
        optimization();
    }
}

void Estimator::vector2double()
{
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        para_Pose[i][0] = Ps[i].x();
        para_Pose[i][1] = Ps[i].y();
        para_Pose[i][2] = Ps[i].z();
        Quaterniond q{Rs[i]};
        para_Pose[i][3] = q.x();
        para_Pose[i][4] = q.y();
        para_Pose[i][5] = q.z();
        para_Pose[i][6] = q.w();

        para_SpeedBias[i][0] = Vs[i].x();
        para_SpeedBias[i][1] = Vs[i].y();
        para_SpeedBias[i][2] = Vs[i].z();

        para_SpeedBias[i][3] = Bas[i].x();
        para_SpeedBias[i][4] = Bas[i].y();
        para_SpeedBias[i][5] = Bas[i].z();

        para_SpeedBias[i][6] = Bgs[i].x();
        para_SpeedBias[i][7] = Bgs[i].y();
        para_SpeedBias[i][8] = Bgs[i].z();
    }
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        para_Ex_Pose[i][0] = tic[i].x();
        para_Ex_Pose[i][1] = tic[i].y();
        para_Ex_Pose[i][2] = tic[i].z();
        Quaterniond q{ric[i]};
        para_Ex_Pose[i][3] = q.x();
        para_Ex_Pose[i][4] = q.y();
        para_Ex_Pose[i][5] = q.z();
        para_Ex_Pose[i][6] = q.w();
    }

    VectorXd dep = f_manager.getDepthVector();
    for (int i = 0; i < f_manager.getFeatureCount(); i++)
        para_Feature[i][0] = dep(i);
    if (ESTIMATE_TD)
        para_Td[0][0] = td;
}

void Estimator::double2vector()
{
    Vector3d origin_R0 = Utility::R2ypr(Rs[0]);
    Vector3d origin_P0 = Ps[0];

    if (failure_occur)
    {
        origin_R0 = Utility::R2ypr(last_R0);
        origin_P0 = last_P0;
        failure_occur = 0;
    }
    Vector3d origin_R00 = Utility::R2ypr(Quaterniond(para_Pose[0][6],
                                                      para_Pose[0][3],
                                                      para_Pose[0][4],
                                                      para_Pose[0][5]).toRotationMatrix());
    double y_diff = origin_R0.x() - origin_R00.x();
    //TODO
    Matrix3d rot_diff = Utility::ypr2R(Vector3d(y_diff, 0, 0));
    if (abs(abs(origin_R0.y()) - 90) < 1.0 || abs(abs(origin_R00.y()) - 90) < 1.0)
    {
        ROS_DEBUG("euler singular point!");
        rot_diff = Rs[0] * Quaterniond(para_Pose[0][6],
                                       para_Pose[0][3],
                                       para_Pose[0][4],
                                       para_Pose[0][5]).toRotationMatrix().transpose();
    }

    for (int i = 0; i <= WINDOW_SIZE; i++)
    {

        Rs[i] = rot_diff * Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]).normalized().toRotationMatrix();
        
        Ps[i] = rot_diff * Vector3d(para_Pose[i][0] - para_Pose[0][0],
                                para_Pose[i][1] - para_Pose[0][1],
                                para_Pose[i][2] - para_Pose[0][2]) + origin_P0;

        Vs[i] = rot_diff * Vector3d(para_SpeedBias[i][0],
                                    para_SpeedBias[i][1],
                                    para_SpeedBias[i][2]);

        Bas[i] = Vector3d(para_SpeedBias[i][3],
                          para_SpeedBias[i][4],
                          para_SpeedBias[i][5]);

        Bgs[i] = Vector3d(para_SpeedBias[i][6],
                          para_SpeedBias[i][7],
                          para_SpeedBias[i][8]);
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = Vector3d(para_Ex_Pose[i][0],
                          para_Ex_Pose[i][1],
                          para_Ex_Pose[i][2]);
        ric[i] = Quaterniond(para_Ex_Pose[i][6],
                             para_Ex_Pose[i][3],
                             para_Ex_Pose[i][4],
                             para_Ex_Pose[i][5]).toRotationMatrix();
    }

    VectorXd dep = f_manager.getDepthVector();
    for (int i = 0; i < f_manager.getFeatureCount(); i++)
        dep(i) = para_Feature[i][0];
    f_manager.setDepth(dep);
    if (ESTIMATE_TD)
        td = para_Td[0][0];

    // relative info between two loop frame
    if(relocalization_info)
    { 
        Matrix3d relo_r;
        Vector3d relo_t;
        relo_r = rot_diff * Quaterniond(relo_Pose[6], relo_Pose[3], relo_Pose[4], relo_Pose[5]).normalized().toRotationMatrix();
        relo_t = rot_diff * Vector3d(relo_Pose[0] - para_Pose[0][0],
                                     relo_Pose[1] - para_Pose[0][1],
                                     relo_Pose[2] - para_Pose[0][2]) + origin_P0;
        double drift_correct_yaw;
        drift_correct_yaw = Utility::R2ypr(prev_relo_r).x() - Utility::R2ypr(relo_r).x();
        drift_correct_r = Utility::ypr2R(Vector3d(drift_correct_yaw, 0, 0));
        drift_correct_t = prev_relo_t - drift_correct_r * relo_t;   
        relo_relative_t = relo_r.transpose() * (Ps[relo_frame_local_index] - relo_t);
        relo_relative_q = relo_r.transpose() * Rs[relo_frame_local_index];
        relo_relative_yaw = Utility::normalizeAngle(Utility::R2ypr(Rs[relo_frame_local_index]).x() - Utility::R2ypr(relo_r).x());
        //cout << "vins relo " << endl;
        //cout << "vins relative_t " << relo_relative_t.transpose() << endl;
        //cout << "vins relative_yaw " <<relo_relative_yaw << endl;
        relocalization_info = 0;    

    }
}

bool Estimator::failureDetection()
{
    if (f_manager.last_track_num < 2)
    {
        ROS_INFO(" little feature %d", f_manager.last_track_num);
        //return true;
    }
    if (Bas[WINDOW_SIZE].norm() > 2.5)
    {
        ROS_INFO(" big IMU acc bias estimation %f", Bas[WINDOW_SIZE].norm());
        return true;
    }
    if (Bgs[WINDOW_SIZE].norm() > 1.0)
    {
        ROS_INFO(" big IMU gyr bias estimation %f", Bgs[WINDOW_SIZE].norm());
        return true;
    }
    /*
    if (tic(0) > 1)
    {
        ROS_INFO(" big extri param estimation %d", tic(0) > 1);
        return true;
    }
    */
    Vector3d tmp_P = Ps[WINDOW_SIZE];
    if ((tmp_P - last_P).norm() > 5)
    {
        ROS_INFO(" big translation");
        return true;
    }
    if (abs(tmp_P.z() - last_P.z()) > 1)
    {
        ROS_INFO(" big z translation");
        return true; 
    }
    Matrix3d tmp_R = Rs[WINDOW_SIZE];
    Matrix3d delta_R = tmp_R.transpose() * last_R;
    Quaterniond delta_Q(delta_R);
    double delta_angle;
    delta_angle = acos(delta_Q.w()) * 2.0 / 3.14 * 180.0;
    if (delta_angle > 50)
    {
        ROS_INFO(" big delta_angle ");
        //return true;
    }
    return false;
}


void Estimator::optimization()
{
    ceres::Problem problem;
    ceres::LossFunction *loss_function;
    //loss_function = new ceres::HuberLoss(1.0);
    loss_function = new ceres::CauchyLoss(1.0);
    for (int i = 0; i < WINDOW_SIZE + 1; i++)
    {
        auto *local_parameterization = new PoseLocalParameterization();
        problem.AddParameterBlock(para_Pose[i], SIZE_POSE, local_parameterization);
        problem.AddParameterBlock(para_SpeedBias[i], SIZE_SPEEDBIAS);
    }
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        auto *local_parameterization = new PoseLocalParameterization();
        problem.AddParameterBlock(para_Ex_Pose[i], SIZE_POSE, local_parameterization);
        if (!ESTIMATE_EXTRINSIC)
        {
            ROS_DEBUG("fix extinsic param");
            problem.SetParameterBlockConstant(para_Ex_Pose[i]);
        }
        else
            ROS_DEBUG("estimate extinsic param");
    }
    if (ESTIMATE_TD)
    {
        problem.AddParameterBlock(para_Td[0], 1);
        //problem.SetParameterBlockConstant(para_Td[0]);
    }

    TicToc t_whole, t_prepare;
    vector2double();

    if (last_marginalization_info)
    {
        // construct new marginlization_factor
        MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
        problem.AddResidualBlock(marginalization_factor, NULL,
                                 last_marginalization_parameter_blocks);
    }

    for (int i = 0; i < WINDOW_SIZE; i++)
    {
        int j = i + 1;
        if (pre_integrations[j]->sum_dt > 10.0)
            continue;
        IMUFactor* imu_factor = new IMUFactor(pre_integrations[j]);
        problem.AddResidualBlock(imu_factor, NULL, para_Pose[i], para_SpeedBias[i], para_Pose[j], para_SpeedBias[j]);
    }
    int f_m_cnt = 0;
    int right_f_m_cnt = 0;
    int depth_prior_count = 0;
    int rejected_right_observations = 0;
    int feature_index = -1;
    for (auto &it_per_id : f_manager.feature)
    {
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!(it_per_id.used_num >= 2 && it_per_id.start_frame < WINDOW_SIZE - 2))
            continue;
 
        ++feature_index;

        double measured_inverse_depth = 0.0;
        double prior_sqrt_information = 0.0;
        if (stereoDepthPrior(it_per_id, measured_inverse_depth,
                             prior_sqrt_information))
        {
            InverseDepthPriorFactor *f = new InverseDepthPriorFactor(
                measured_inverse_depth, prior_sqrt_information);
            problem.AddResidualBlock(f, loss_function, para_Feature[feature_index]);
            ++depth_prior_count;
        }

        int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
        
        Vector3d pts_i = it_per_id.feature_per_frame[0].point;

        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            double initial_right_error = 0.0;
            const bool right_geometry_valid = STEREO_USE_RIGHT_FACTORS &&
                validRightObservation(it_per_frame) && reprojectionErrorPixels(
                    pts_i, it_per_frame.right_point, para_Feature[feature_index][0],
                    imu_i == imu_j ? nullptr : para_Pose[imu_i],
                    imu_i == imu_j ? nullptr : para_Pose[imu_j],
                    para_Ex_Pose[0], para_Ex_Pose[1], initial_right_error);
            if (STEREO_USE_RIGHT_FACTORS && it_per_frame.is_stereo &&
                !right_geometry_valid)
            {
                it_per_frame.removeRightObservation();
                ++rejected_right_observations;
            }
            if (STEREO_USE_RIGHT_FACTORS && right_geometry_valid)
            {
                const double stereo_sqrt_weight = stereoResidualSqrtWeight(it_per_frame);
                if (imu_i == imu_j)
                {
                    ProjectionOneFrameTwoCamFactor *f =
                        new ProjectionOneFrameTwoCamFactor(
                            pts_i, it_per_frame.right_point, stereo_sqrt_weight);
                    problem.AddResidualBlock(f, loss_function, para_Ex_Pose[0], para_Ex_Pose[1],
                                             para_Feature[feature_index]);
                }
                else
                {
                    ProjectionTwoFrameTwoCamFactor *f =
                        new ProjectionTwoFrameTwoCamFactor(
                            pts_i, it_per_frame.right_point, stereo_sqrt_weight);
                    problem.AddResidualBlock(f, loss_function, para_Pose[imu_i], para_Pose[imu_j],
                                             para_Ex_Pose[0], para_Ex_Pose[1],
                                             para_Feature[feature_index]);
                }
                right_f_m_cnt++;
            }
            if (imu_i == imu_j)
            {
                continue;
            }
            Vector3d pts_j = it_per_frame.point;
            if (ESTIMATE_TD)
            {
                    ProjectionTdFactor *f_td = new ProjectionTdFactor(pts_i, pts_j, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocity,
                                                                     it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td,
                                                                     it_per_id.feature_per_frame[0].uv.y(), it_per_frame.uv.y());
                    problem.AddResidualBlock(f_td, loss_function, para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]);
            }
            else
            {
                ProjectionFactor *f = new ProjectionFactor(pts_i, pts_j);
                problem.AddResidualBlock(f, loss_function, para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index]);
            }
            f_m_cnt++;
        }
    }

    ROS_DEBUG("visual measurement count: %d", f_m_cnt);
    if (STEREO_USE_RIGHT_FACTORS)
        ROS_INFO_THROTTLE(5.0, "right visual measurement count: %d", right_f_m_cnt);
    if (STEREO_USE_DEPTH_PRIOR)
        ROS_INFO_THROTTLE(5.0, "stereo inverse-depth prior count: %d", depth_prior_count);
    ROS_DEBUG("prepare for ceres: %f", t_prepare.toc());

    if(relocalization_info)
    {
        //printf("set relocalization factor! \n");
        auto *local_parameterization = new PoseLocalParameterization();
        problem.AddParameterBlock(relo_Pose, SIZE_POSE, local_parameterization);
        int retrive_feature_index = 0;
        int feature_index = -1;
        for (auto &it_per_id : f_manager.feature)
        {
            it_per_id.used_num = it_per_id.feature_per_frame.size();
            if (!(it_per_id.used_num >= 2 && it_per_id.start_frame < WINDOW_SIZE - 2))
                continue;
            ++feature_index;
            int start = it_per_id.start_frame;
            if(start <= relo_frame_local_index)
            {   
                while((int)match_points[retrive_feature_index].z() < it_per_id.feature_id)
                {
                    retrive_feature_index++;
                }
                if((int)match_points[retrive_feature_index].z() == it_per_id.feature_id)
                {
                    Vector3d pts_j = Vector3d(match_points[retrive_feature_index].x(), match_points[retrive_feature_index].y(), 1.0);
                    Vector3d pts_i = it_per_id.feature_per_frame[0].point;
                    
                    ProjectionFactor *f = new ProjectionFactor(pts_i, pts_j);
                    problem.AddResidualBlock(f, loss_function, para_Pose[start], relo_Pose, para_Ex_Pose[0], para_Feature[feature_index]);
                    retrive_feature_index++;
                }     
            }
        }

    }

    ceres::Solver::Options options;

    options.linear_solver_type = ceres::DENSE_SCHUR;
    //options.num_threads = 2;
    options.trust_region_strategy_type = ceres::DOGLEG;
    options.max_num_iterations = NUM_ITERATIONS;
    //options.use_explicit_schur_complement = true;
    //options.minimizer_progress_to_stdout = true;
    //options.use_nonmonotonic_steps = true;
    if (marginalization_flag == MARGIN_OLD)
        options.max_solver_time_in_seconds = SOLVER_TIME * 4.0 / 5.0;
    else
        options.max_solver_time_in_seconds = SOLVER_TIME;
    TicToc t_solver;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    benchmark_timing.optimized_features = feature_index + 1;
    benchmark_timing.left_visual_residuals = f_m_cnt;
    benchmark_timing.right_visual_residuals = right_f_m_cnt;
    benchmark_timing.ceres_iterations = static_cast<int>(summary.iterations.size());
    benchmark_timing.ceres_initial_cost = summary.initial_cost;
    benchmark_timing.ceres_final_cost = summary.final_cost;
    benchmark_timing.solver_usable = summary.IsSolutionUsable();
    //cout << summary.BriefReport() << endl;
    ROS_DEBUG("Iterations : %d", static_cast<int>(summary.iterations.size()));
    ROS_DEBUG("solver costs: %f", t_solver.toc());

    int left_observation_count = 0;
    int right_observation_count = 0;
    int stereo_landmark_count = 0;
    int valid_inverse_depth_count = 0;
    vector<double> left_errors;
    vector<double> right_errors;
    feature_index = -1;
    for (auto &it_per_id : f_manager.feature)
    {
        left_observation_count += static_cast<int>(it_per_id.feature_per_frame.size());
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!(it_per_id.used_num >= 2 && it_per_id.start_frame < WINDOW_SIZE - 2))
            continue;

        ++feature_index;
        const double inverse_depth = para_Feature[feature_index][0];
        if (std::isfinite(inverse_depth) && inverse_depth > 0.0)
            ++valid_inverse_depth_count;
        const int imu_i = it_per_id.start_frame;
        int imu_j = imu_i - 1;
        const Vector3d &anchor_point = it_per_id.feature_per_frame.front().point;
        vector<double> feature_left_errors;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            ++imu_j;
            double error_pixels = 0.0;
            if (imu_j != imu_i && reprojectionErrorPixels(
                    anchor_point, it_per_frame.point, inverse_depth,
                    para_Pose[imu_i], para_Pose[imu_j],
                    para_Ex_Pose[0], para_Ex_Pose[0], error_pixels))
            {
                left_errors.push_back(error_pixels);
                feature_left_errors.push_back(error_pixels);
            }

            if (!STEREO_USE_RIGHT_FACTORS || !it_per_frame.is_stereo)
                continue;
            const bool valid_geometry = validRightObservation(it_per_frame) &&
                reprojectionErrorPixels(
                    anchor_point, it_per_frame.right_point, inverse_depth,
                    imu_i == imu_j ? nullptr : para_Pose[imu_i],
                    imu_i == imu_j ? nullptr : para_Pose[imu_j],
                    para_Ex_Pose[0], para_Ex_Pose[1], error_pixels);
            if (!valid_geometry || error_pixels > STEREO_BACKEND_REPROJECTION_THRESHOLD)
            {
                it_per_frame.removeRightObservation();
                ++rejected_right_observations;
                continue;
            }
            right_errors.push_back(error_pixels);
        }
        if (FEATURE_QUALITY_PRUNING && it_per_id.used_num >= 4)
        {
            const bool invalid_depth = !std::isfinite(inverse_depth) || inverse_depth <= 0.0;
            const double feature_median = medianError(feature_left_errors);
            it_per_id.last_median_reprojection_error = feature_median;
            if (invalid_depth || feature_left_errors.empty() ||
                feature_median > FEATURE_REPROJECTION_ERROR_MAX)
                it_per_id.quality_bad_streak++;
            else
                it_per_id.quality_bad_streak = 0;
        }
    }
    for (const auto &it_per_id : f_manager.feature)
    {
        bool has_valid_right = false;
        for (const auto &it_per_frame : it_per_id.feature_per_frame)
        {
            if (!validRightObservation(it_per_frame))
                continue;
            ++right_observation_count;
            has_valid_right = true;
        }
        if (has_valid_right)
            ++stereo_landmark_count;
    }

    double2vector();
    writeOptimizedImuState();
    if (STEREO_USE_RIGHT_FACTORS)
    {
        ROS_INFO_THROTTLE(
            5.0,
            "stereo backend: left_obs=%d right_obs=%d stereo_landmarks=%d "
            "valid_inverse_depth=%d left_median=%.3fpx right_median=%.3fpx rejected_right=%d",
            left_observation_count, right_observation_count, stereo_landmark_count,
            valid_inverse_depth_count, medianError(left_errors), medianError(right_errors),
            rejected_right_observations);
    }

    TicToc t_whole_marginalization;
    if (marginalization_flag == MARGIN_OLD)
    {
        MarginalizationInfo *marginalization_info = new MarginalizationInfo();
        vector2double();

        if (last_marginalization_info)
        {
            vector<int> drop_set;
            for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
            {
                if (last_marginalization_parameter_blocks[i] == para_Pose[0] ||
                    last_marginalization_parameter_blocks[i] == para_SpeedBias[0])
                    drop_set.push_back(i);
            }
            // construct new marginlization_factor
            MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                           last_marginalization_parameter_blocks,
                                                                           drop_set);

            marginalization_info->addResidualBlockInfo(residual_block_info);
        }

        {
            if (pre_integrations[1]->sum_dt < 10.0)
            {
                IMUFactor* imu_factor = new IMUFactor(pre_integrations[1]);
                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(imu_factor, NULL,
                                                                           vector<double *>{para_Pose[0], para_SpeedBias[0], para_Pose[1], para_SpeedBias[1]},
                                                                           vector<int>{0, 1});
                marginalization_info->addResidualBlockInfo(residual_block_info);
            }
        }

        {
            int feature_index = -1;
            int right_marginalization_count = 0;
            for (auto &it_per_id : f_manager.feature)
            {
                it_per_id.used_num = it_per_id.feature_per_frame.size();
                if (!(it_per_id.used_num >= 2 && it_per_id.start_frame < WINDOW_SIZE - 2))
                    continue;

                ++feature_index;

                int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
                if (imu_i != 0)
                    continue;

                double measured_inverse_depth = 0.0;
                double prior_sqrt_information = 0.0;
                if (stereoDepthPrior(it_per_id, measured_inverse_depth,
                                     prior_sqrt_information))
                {
                    InverseDepthPriorFactor *f = new InverseDepthPriorFactor(
                        measured_inverse_depth, prior_sqrt_information);
                    ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(
                        f, loss_function, vector<double *>{para_Feature[feature_index]},
                        vector<int>{0});
                    marginalization_info->addResidualBlockInfo(residual_block_info);
                }

                Vector3d pts_i = it_per_id.feature_per_frame[0].point;

                for (auto &it_per_frame : it_per_id.feature_per_frame)
                {
                    imu_j++;
                    if (STEREO_USE_RIGHT_FACTORS && validRightObservation(it_per_frame))
                    {
                        const double stereo_sqrt_weight = stereoResidualSqrtWeight(it_per_frame);
                        if (imu_i == imu_j)
                        {
                            ProjectionOneFrameTwoCamFactor *f =
                                new ProjectionOneFrameTwoCamFactor(
                                    pts_i, it_per_frame.right_point, stereo_sqrt_weight);
                            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(
                                f, loss_function,
                                vector<double *>{para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index]},
                                vector<int>{2});
                            marginalization_info->addResidualBlockInfo(residual_block_info);
                        }
                        else
                        {
                            ProjectionTwoFrameTwoCamFactor *f =
                                new ProjectionTwoFrameTwoCamFactor(
                                    pts_i, it_per_frame.right_point, stereo_sqrt_weight);
                            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(
                                f, loss_function,
                                vector<double *>{para_Pose[imu_i], para_Pose[imu_j],
                                                 para_Ex_Pose[0], para_Ex_Pose[1],
                                                 para_Feature[feature_index]},
                                vector<int>{0, 4});
                            marginalization_info->addResidualBlockInfo(residual_block_info);
                        }
                        ++right_marginalization_count;
                    }
                    if (imu_i == imu_j)
                        continue;

                    Vector3d pts_j = it_per_frame.point;
                    if (ESTIMATE_TD)
                    {
                        ProjectionTdFactor *f_td = new ProjectionTdFactor(pts_i, pts_j, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocity,
                                                                          it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td,
                                                                          it_per_id.feature_per_frame[0].uv.y(), it_per_frame.uv.y());
                        ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f_td, loss_function,
                                                                                        vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]},
                                                                                        vector<int>{0, 3});
                        marginalization_info->addResidualBlockInfo(residual_block_info);
                    }
                    else
                    {
                        ProjectionFactor *f = new ProjectionFactor(pts_i, pts_j);
                        ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, loss_function,
                                                                                       vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index]},
                                                                                       vector<int>{0, 3});
                        marginalization_info->addResidualBlockInfo(residual_block_info);
                    }
                }
            }
            if (STEREO_USE_RIGHT_FACTORS)
                ROS_INFO_THROTTLE(5.0, "right factors added to marginalization: %d",
                                  right_marginalization_count);
        }

        TicToc t_pre_margin;
        marginalization_info->preMarginalize();
        ROS_DEBUG("pre marginalization %f ms", t_pre_margin.toc());
        
        TicToc t_margin;
        marginalization_info->marginalize();
        ROS_DEBUG("marginalization %f ms", t_margin.toc());

        std::unordered_map<long, double *> addr_shift;
        for (int i = 1; i <= WINDOW_SIZE; i++)
        {
            addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
            addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
        }
        for (int i = 0; i < NUM_OF_CAM; i++)
            addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];
        if (ESTIMATE_TD)
        {
            addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];
        }
        vector<double *> parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);

        if (last_marginalization_info)
            delete last_marginalization_info;
        last_marginalization_info = marginalization_info;
        last_marginalization_parameter_blocks = parameter_blocks;
        
    }
    else
    {
        if (last_marginalization_info &&
            std::count(std::begin(last_marginalization_parameter_blocks), std::end(last_marginalization_parameter_blocks), para_Pose[WINDOW_SIZE - 1]))
        {

            MarginalizationInfo *marginalization_info = new MarginalizationInfo();
            vector2double();
            if (last_marginalization_info)
            {
                vector<int> drop_set;
                for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
                {
                    ROS_ASSERT(last_marginalization_parameter_blocks[i] != para_SpeedBias[WINDOW_SIZE - 1]);
                    if (last_marginalization_parameter_blocks[i] == para_Pose[WINDOW_SIZE - 1])
                        drop_set.push_back(i);
                }
                // construct new marginlization_factor
                MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                               last_marginalization_parameter_blocks,
                                                                               drop_set);

                marginalization_info->addResidualBlockInfo(residual_block_info);
            }

            TicToc t_pre_margin;
            ROS_DEBUG("begin marginalization");
            marginalization_info->preMarginalize();
            ROS_DEBUG("end pre marginalization, %f ms", t_pre_margin.toc());

            TicToc t_margin;
            ROS_DEBUG("begin marginalization");
            marginalization_info->marginalize();
            ROS_DEBUG("end marginalization, %f ms", t_margin.toc());
            
            std::unordered_map<long, double *> addr_shift;
            for (int i = 0; i <= WINDOW_SIZE; i++)
            {
                if (i == WINDOW_SIZE - 1)
                    continue;
                else if (i == WINDOW_SIZE)
                {
                    addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
                    addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
                }
                else
                {
                    addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i];
                    addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i];
                }
            }
            for (int i = 0; i < NUM_OF_CAM; i++)
                addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];
            if (ESTIMATE_TD)
            {
                addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];
            }
            
            vector<double *> parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);
            if (last_marginalization_info)
                delete last_marginalization_info;
            last_marginalization_info = marginalization_info;
            last_marginalization_parameter_blocks = parameter_blocks;
            
        }
    }
    ROS_DEBUG("whole marginalization costs: %f", t_whole_marginalization.toc());
    
    ROS_DEBUG("whole time for ceres: %f", t_whole.toc());
}

void Estimator::slideWindow()
{
    TicToc t_margin;
    if (marginalization_flag == MARGIN_OLD)
    {
        double t_0 = Headers[0].stamp.toSec();
        back_R0 = Rs[0];
        back_P0 = Ps[0];
        if (frame_count == WINDOW_SIZE)
        {
            for (int i = 0; i < WINDOW_SIZE; i++)
            {
                Rs[i].swap(Rs[i + 1]);

                std::swap(pre_integrations[i], pre_integrations[i + 1]);

                dt_buf[i].swap(dt_buf[i + 1]);
                linear_acceleration_buf[i].swap(linear_acceleration_buf[i + 1]);
                angular_velocity_buf[i].swap(angular_velocity_buf[i + 1]);

                Headers[i] = Headers[i + 1];
                Ps[i].swap(Ps[i + 1]);
                Vs[i].swap(Vs[i + 1]);
                Bas[i].swap(Bas[i + 1]);
                Bgs[i].swap(Bgs[i + 1]);
            }
            Headers[WINDOW_SIZE] = Headers[WINDOW_SIZE - 1];
            Ps[WINDOW_SIZE] = Ps[WINDOW_SIZE - 1];
            Vs[WINDOW_SIZE] = Vs[WINDOW_SIZE - 1];
            Rs[WINDOW_SIZE] = Rs[WINDOW_SIZE - 1];
            Bas[WINDOW_SIZE] = Bas[WINDOW_SIZE - 1];
            Bgs[WINDOW_SIZE] = Bgs[WINDOW_SIZE - 1];

            delete pre_integrations[WINDOW_SIZE];
            pre_integrations[WINDOW_SIZE] = new IntegrationBase{acc_0, gyr_0, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};

            dt_buf[WINDOW_SIZE].clear();
            linear_acceleration_buf[WINDOW_SIZE].clear();
            angular_velocity_buf[WINDOW_SIZE].clear();

            if (true || solver_flag == INITIAL)
            {
                map<double, ImageFrame>::iterator it_0;
                it_0 = all_image_frame.find(t_0);
                delete it_0->second.pre_integration;
                it_0->second.pre_integration = nullptr;
 
                for (map<double, ImageFrame>::iterator it = all_image_frame.begin(); it != it_0; ++it)
                {
                    if (it->second.pre_integration)
                        delete it->second.pre_integration;
                    it->second.pre_integration = NULL;
                }

                all_image_frame.erase(all_image_frame.begin(), it_0);
                all_image_frame.erase(t_0);

            }
            slideWindowOld();
        }
    }
    else
    {
        if (frame_count == WINDOW_SIZE)
        {
            for (unsigned int i = 0; i < dt_buf[frame_count].size(); i++)
            {
                double tmp_dt = dt_buf[frame_count][i];
                Vector3d tmp_linear_acceleration = linear_acceleration_buf[frame_count][i];
                Vector3d tmp_angular_velocity = angular_velocity_buf[frame_count][i];

                pre_integrations[frame_count - 1]->push_back(tmp_dt, tmp_linear_acceleration, tmp_angular_velocity);

                dt_buf[frame_count - 1].push_back(tmp_dt);
                linear_acceleration_buf[frame_count - 1].push_back(tmp_linear_acceleration);
                angular_velocity_buf[frame_count - 1].push_back(tmp_angular_velocity);
            }

            Headers[frame_count - 1] = Headers[frame_count];
            Ps[frame_count - 1] = Ps[frame_count];
            Vs[frame_count - 1] = Vs[frame_count];
            Rs[frame_count - 1] = Rs[frame_count];
            Bas[frame_count - 1] = Bas[frame_count];
            Bgs[frame_count - 1] = Bgs[frame_count];

            delete pre_integrations[WINDOW_SIZE];
            pre_integrations[WINDOW_SIZE] = new IntegrationBase{acc_0, gyr_0, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};

            dt_buf[WINDOW_SIZE].clear();
            linear_acceleration_buf[WINDOW_SIZE].clear();
            angular_velocity_buf[WINDOW_SIZE].clear();

            slideWindowNew();
        }
    }
}

// real marginalization is removed in solve_ceres()
void Estimator::slideWindowNew()
{
    sum_of_front++;
    f_manager.removeFront(frame_count);
}
// real marginalization is removed in solve_ceres()
void Estimator::slideWindowOld()
{
    sum_of_back++;

    bool shift_depth = solver_flag == NON_LINEAR ? true : false;
    if (shift_depth)
    {
        Matrix3d R0, R1;
        Vector3d P0, P1;
        R0 = back_R0 * ric[0];
        R1 = Rs[0] * ric[0];
        P0 = back_P0 + back_R0 * tic[0];
        P1 = Ps[0] + Rs[0] * tic[0];
        f_manager.removeBackShiftDepth(R0, P0, R1, P1);
    }
    else
        f_manager.removeBack();
}

void Estimator::setReloFrame(double _frame_stamp, int _frame_index, vector<Vector3d> &_match_points, Vector3d _relo_t, Matrix3d _relo_r)
{
    relo_frame_stamp = _frame_stamp;
    relo_frame_index = _frame_index;
    match_points.clear();
    match_points = _match_points;
    prev_relo_t = _relo_t;
    prev_relo_r = _relo_r;
    for(int i = 0; i < WINDOW_SIZE; i++)
    {
        if(relo_frame_stamp == Headers[i].stamp.toSec())
        {
            relo_frame_local_index = i;
            relocalization_info = 1;
            for (int j = 0; j < SIZE_POSE; j++)
                relo_Pose[j] = para_Pose[i][j];
        }
    }
}

void Estimator::writeOptimizedImuState() const
{
    if (IMU_STATE_CSV_PATH.empty())
        return;
    // Called immediately after double2vector(), before marginalization/slideWindow.
    // Rs is IMU -> VINS world; ba/bg remain in the IMU sensor frame.
    const int index = WINDOW_SIZE;
    const std::int64_t image_ns = static_cast<std::int64_t>(Headers[index].stamp.toNSec());
    const std::int64_t state_ns = image_ns + static_cast<std::int64_t>(
        std::llround(imu_state_td_input * 1e9));
    const Quaterniond q = Quaterniond(Rs[index]).normalized();
    std::ofstream csv(IMU_STATE_CSV_PATH, std::ios::app);
    csv << std::setprecision(17) << state_ns << ',' << image_ns << ','
        << imu_state_td_input << ',' << td << ',' << imu_state_segment
        << ",IMU_to_world," << q.w() << ',' << q.x() << ',' << q.y() << ',' << q.z();
    for (int axis = 0; axis < 3; ++axis)
        csv << ',' << Bas[index](axis);
    for (int axis = 0; axis < 3; ++axis)
        csv << ',' << Bgs[index](axis);
    // VINS subtracts G in world-frame acceleration: this is the positive
    // compensation vector, opposite to physical gravitational acceleration.
    for (int axis = 0; axis < 3; ++axis)
        csv << ',' << G(axis);
    csv << ',' << (benchmark_timing.solver_usable ? 1 : 0) << '\n';
    csv.flush();
    if (!csv)
        ROS_ERROR_STREAM_THROTTLE(5.0, "Cannot write IMU state CSV: " << IMU_STATE_CSV_PATH);
}
