cmake_minimum_required(VERSION 2.8.3)
project(feature_tracker)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS "-std=c++11")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")

find_package(catkin REQUIRED COMPONENTS
    roscpp
    std_msgs
    sensor_msgs
    cv_bridge
    camera_model
    )

find_package(OpenCV REQUIRED)

catkin_package()

include_directories(
    ${catkin_INCLUDE_DIRS}
    ${PROJECT_SOURCE_DIR}/src
    )

set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
find_package(Eigen3)
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

add_library(stereo_matcher src/stereo_matcher.cpp)
target_link_libraries(stereo_matcher ${catkin_LIBRARIES} ${OpenCV_LIBS})

add_library(frontend_policy src/frontend_policy.cpp)
target_link_libraries(frontend_policy ${catkin_LIBRARIES} ${OpenCV_LIBS})

add_library(learned_frontend src/learned_frontend.cpp)
target_link_libraries(learned_frontend ${catkin_LIBRARIES} ${OpenCV_LIBS})

add_executable(feature_tracker
    src/feature_tracker_node.cpp
    src/parameters.cpp
    src/feature_tracker.cpp
    )

target_link_libraries(feature_tracker stereo_matcher frontend_policy learned_frontend ${catkin_LIBRARIES} ${OpenCV_LIBS})

if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(stereo_matcher_test tests/stereo_matcher_test.cpp)
  if(TARGET stereo_matcher_test)
    target_link_libraries(stereo_matcher_test stereo_matcher ${catkin_LIBRARIES} ${OpenCV_LIBS})
  endif()
  catkin_add_gtest(frontend_policy_test tests/frontend_policy_test.cpp)
  if(TARGET frontend_policy_test)
    target_link_libraries(frontend_policy_test frontend_policy ${catkin_LIBRARIES} ${OpenCV_LIBS})
  endif()
  catkin_add_gtest(learned_frontend_test tests/learned_frontend_test.cpp)
  if(TARGET learned_frontend_test)
    target_link_libraries(learned_frontend_test learned_frontend ${catkin_LIBRARIES} ${OpenCV_LIBS})
  endif()
endif()
