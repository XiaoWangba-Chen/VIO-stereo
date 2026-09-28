cmake_minimum_required(VERSION 2.8.3)
project(vins_estimator)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS "-std=c++11")
#-DEIGEN_USE_MKL_ALL")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")

find_package(catkin REQUIRED COMPONENTS
    roscpp
    std_msgs
    geometry_msgs
    nav_msgs
    tf
    cv_bridge
    visualization_msgs
    )

find_package(OpenCV REQUIRED)

# message(WARNING "OpenCV_VERSION: ${OpenCV_VERSION}")

find_package(Ceres REQUIRED)

include_directories(${catkin_INCLUDE_DIRS} ${CERES_INCLUDE_DIRS})

set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
find_package(Eigen3)
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

catkin_package()

add_executable(vins_estimator
    src/estimator_node.cpp
    src/parameters.cpp
    src/estimator.cpp
    src/feature_manager.cpp
    src/factor/pose_local_parameterization.cpp
    src/factor/projection_factor.cpp
    src/factor/projection_stereo_factor.cpp
    src/factor/inverse_depth_prior_factor.cpp
    src/factor/projection_td_factor.cpp
    src/factor/marginalization_factor.cpp
    src/utility/utility.cpp
    src/utility/visualization.cpp
    src/utility/CameraPoseVisualization.cpp
    src/initial/solve_5pts.cpp
    src/initial/initial_aligment.cpp
    src/initial/stereo_metric_init.cpp
    src/initial/stereo_nec_bias.cpp
    src/initial/initial_sfm.cpp
    src/initial/initial_ex_rotation.cpp
    )


target_link_libraries(vins_estimator ${catkin_LIBRARIES} ${OpenCV_LIBS} ${CERES_LIBRARIES}) 

if(CATKIN_ENABLE_TESTING)
  add_library(feature_manager_test_support STATIC src/feature_manager.cpp)
  catkin_add_gtest(stereo_observation_test tests/stereo_observation_test.cpp)
  if(TARGET stereo_observation_test)
    target_link_libraries(stereo_observation_test feature_manager_test_support ${catkin_LIBRARIES})
  endif()
  add_library(inverse_depth_prior_factor_test_support STATIC
    src/factor/inverse_depth_prior_factor.cpp)
  catkin_add_gtest(inverse_depth_prior_factor_test tests/inverse_depth_prior_factor_test.cpp)
  if(TARGET inverse_depth_prior_factor_test)
    target_link_libraries(inverse_depth_prior_factor_test
      inverse_depth_prior_factor_test_support ${CERES_LIBRARIES})
  endif()
  add_library(projection_stereo_factor_test_support STATIC
    src/factor/projection_stereo_factor.cpp
    src/factor/projection_factor.cpp)
  catkin_add_gtest(projection_stereo_factor_test tests/projection_stereo_factor_test.cpp)
  if(TARGET projection_stereo_factor_test)
    target_link_libraries(projection_stereo_factor_test projection_stereo_factor_test_support
      ${catkin_LIBRARIES} ${CERES_LIBRARIES})
  endif()
  add_library(stereo_metric_init_test_support STATIC
    src/initial/stereo_metric_init.cpp)
  catkin_add_gtest(stereo_metric_init_test tests/stereo_metric_init_test.cpp)
  if(TARGET stereo_metric_init_test)
    target_link_libraries(stereo_metric_init_test stereo_metric_init_test_support
      ${catkin_LIBRARIES} ${OpenCV_LIBS})
  endif()
  add_library(stereo_nec_bias_test_support STATIC
    src/initial/stereo_nec_bias.cpp)
  catkin_add_gtest(stereo_nec_bias_test tests/stereo_nec_bias_test.cpp)
  if(TARGET stereo_nec_bias_test)
    target_link_libraries(stereo_nec_bias_test stereo_nec_bias_test_support
      ${catkin_LIBRARIES} ${CERES_LIBRARIES})
  endif()
endif()
