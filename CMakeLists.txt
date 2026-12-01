cmake_minimum_required(VERSION 3.16)
project(vins_native LANGUAGES CXX)

# Optional native backend. Existing package-level catkin builds remain available.
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Ceres 2.2 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d features2d video highgui imgcodecs)
find_package(Threads REQUIRED)
set(vins_src vins_estimator/src)
add_library(vins_native_backend STATIC
    ${vins_src}/parameters.cpp
    ${vins_src}/estimator.cpp
    ${vins_src}/feature_manager.cpp
    ${vins_src}/factor/pose_local_parameterization.cpp
    ${vins_src}/factor/projection_factor.cpp
    ${vins_src}/factor/projection_stereo_factor.cpp
    ${vins_src}/factor/inverse_depth_prior_factor.cpp
    ${vins_src}/factor/projection_td_factor.cpp
    ${vins_src}/factor/marginalization_factor.cpp
    ${vins_src}/utility/utility.cpp
    ${vins_src}/initial/solve_5pts.cpp
    ${vins_src}/initial/initial_aligment.cpp
    ${vins_src}/initial/stereo_metric_init.cpp
    ${vins_src}/initial/stereo_nec_bias.cpp
    ${vins_src}/initial/initial_sfm.cpp
    ${vins_src}/initial/initial_ex_rotation.cpp)
target_compile_features(vins_native_backend PUBLIC cxx_std_17)
target_compile_definitions(vins_native_backend PUBLIC VINS_STANDALONE=1)
target_include_directories(vins_native_backend PUBLIC ${vins_src} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(vins_native_backend PUBLIC Eigen3::Eigen Ceres::ceres ${OpenCV_LIBS} Threads::Threads)
add_library(vins::backend ALIAS vins_native_backend)

# Original stereo frontend and camera models, without the ROS transport node.
add_library(vins_native_frontend STATIC
    feature_tracker/src/parameters.cpp
    feature_tracker/src/feature_tracker.cpp
    feature_tracker/src/frontend_policy.cpp
    feature_tracker/src/learned_frontend.cpp
    feature_tracker/src/stereo_matcher.cpp
    camera_model/src/camera_models/Camera.cc
    camera_model/src/camera_models/CameraFactory.cc
    camera_model/src/camera_models/PinholeCamera.cc
    camera_model/src/camera_models/CataCamera.cc
    camera_model/src/camera_models/EquidistantCamera.cc
    camera_model/src/camera_models/ScaramuzzaCamera.cc
    camera_model/src/gpl/gpl.cc)
target_compile_features(vins_native_frontend PUBLIC cxx_std_17)
target_compile_definitions(vins_native_frontend PUBLIC VINS_STANDALONE=1)
target_include_directories(vins_native_frontend PUBLIC
    feature_tracker/src camera_model/include ${vins_src} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(vins_native_frontend PUBLIC Eigen3::Eigen Ceres::ceres ${OpenCV_LIBS})
add_library(vins::frontend ALIAS vins_native_frontend)
