cmake_minimum_required(VERSION 3.1)
project(dmvio)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wno-deprecated-declarations)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

set(EXECUTABLE_OUTPUT_PATH bin)
set(LIBRARY_OUTPUT_PATH lib)
set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)

set(CATKIN_ENABLE_TESTING OFF)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  sensor_msgs
  cv_bridge
  message_generation
)

add_service_files(
    FILES
    SendImage.srv
    SendPairsLite.srv
    MatchCrossSpectralPair.srv
)

generate_messages(
  DEPENDENCIES sensor_msgs
)

catkin_package(
  INCLUDE_DIRS src src/dso thirdparty/Sophus
  LIBRARIES dmvio
  CATKIN_DEPENDS roscpp rospy sensor_msgs cv_bridge message_runtime
)

find_package(SuiteParse REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Boost COMPONENTS system thread filesystem chrono serialization date_time timer REQUIRED)
find_package(GTSAM REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(realsense2 QUIET)
find_package(LibZip QUIET)
find_package(Pangolin 0.2 QUIET)
find_package(OpenCV QUIET)
find_package(OpenMP)

add_definitions(-DENABLE_SSE ${catkin_DEFINITIONS})
if(DEFINED SSE_FLAGS)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${SSE_FLAGS}")
endif()

if(MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /EHsc")
endif()

if(${Boost_VERSION} GREATER_EQUAL 106500)
  message("Building with stacktrace support.")
  set(STACKTRACE_LIBRARIES dl)
  add_definitions(-DSTACKTRACE -DBOOST_STACKTRACE_USE_ADDR2LINE)
endif()

set(DSO_SOURCE_DIR ${PROJECT_SOURCE_DIR}/src/dso)

set(dso_SOURCE_FILES
  ${DSO_SOURCE_DIR}/FullSystem/FullSystem.cpp
  ${DSO_SOURCE_DIR}/FullSystem/FullSystemOptimize.cpp
  ${DSO_SOURCE_DIR}/FullSystem/FullSystemOptPoint.cpp
  ${DSO_SOURCE_DIR}/FullSystem/FullSystemDebugStuff.cpp
  ${DSO_SOURCE_DIR}/FullSystem/FullSystemMarginalize.cpp
  ${DSO_SOURCE_DIR}/FullSystem/Residuals.cpp
  ${DSO_SOURCE_DIR}/FullSystem/CoarseTracker.cpp
  ${DSO_SOURCE_DIR}/FullSystem/CoarseInitializer.cpp
  ${DSO_SOURCE_DIR}/FullSystem/EWGEstimator.cpp
  ${DSO_SOURCE_DIR}/FullSystem/SpectralWeightPipeline.cpp
  ${DSO_SOURCE_DIR}/FullSystem/CrossSpectralStereoMatcher.cpp
  ${DSO_SOURCE_DIR}/FullSystem/MetricScaleGate.cpp
  ${DSO_SOURCE_DIR}/FullSystem/StereoSeedInjector.cpp
  ${DSO_SOURCE_DIR}/FullSystem/ImmaturePoint.cpp
  ${DSO_SOURCE_DIR}/FullSystem/HessianBlocks.cpp
  ${DSO_SOURCE_DIR}/FullSystem/PixelSelector2.cpp
  ${DSO_SOURCE_DIR}/FullSystem/CrossSpectralMatchSelector.cpp
  ${DSO_SOURCE_DIR}/OptimizationBackend/EnergyFunctional.cpp
  ${DSO_SOURCE_DIR}/OptimizationBackend/AccumulatedTopHessian.cpp
  ${DSO_SOURCE_DIR}/OptimizationBackend/AccumulatedSCHessian.cpp
  ${DSO_SOURCE_DIR}/OptimizationBackend/EnergyFunctionalStructs.cpp
  ${DSO_SOURCE_DIR}/util/settings.cpp
  ${DSO_SOURCE_DIR}/util/Undistort.cpp
  ${DSO_SOURCE_DIR}/util/globalCalib.cpp
)

set(dmvio_SOURCE_FILES
  src/IMU/IMUIntegration.cpp
  src/GTSAMIntegration/Sim3GTSAM.cpp
  src/IMUInitialization/GravityInitializer.cpp
  src/IMU/IMUTypes.cpp
  src/IMU/IMUSettings.cpp
  src/util/SettingsUtil.cpp
  src/GTSAMIntegration/BAGTSAMIntegration.cpp
  src/IMU/CoarseIMULogic.cpp
  src/IMU/BAIMULogic.cpp
  src/GTSAMIntegration/PoseTransformation.cpp
  src/GTSAMIntegration/Marginalization.cpp
  src/GTSAMIntegration/PoseTransformationIMU.cpp
  src/GTSAMIntegration/PoseTransformationFactor.cpp
  src/IMUInitialization/CoarseIMUInitOptimizer.cpp
  src/IMUInitialization/IMUInitializer.cpp
  src/IMU/IMUUtils.cpp
  src/IMUInitialization/IMUInitSettings.cpp
  src/GTSAMIntegration/GTSAMUtils.cpp
  src/GTSAMIntegration/DelayedMarginalization.cpp
  src/IMUInitialization/PoseGraphBundleAdjustment.cpp
  src/GTSAMIntegration/FEJValues.cpp
  src/IMUInitialization/IMUInitializerStates.cpp
  src/IMUInitialization/IMUInitializerLogic.cpp
  src/IMUInitialization/IMUInitializerTransitions.cpp
  src/GTSAMIntegration/AugmentedScatter.cpp
  src/live/FrameContainer.cpp
  src/live/IMUInterpolator.cpp
  src/util/MainSettings.cpp
  src/live/FrameSkippingStrategy.cpp
)

if(Pangolin_FOUND)
  message("--- found PANGOLIN, compiling with Pangolin viewer.")
  include_directories(${Pangolin_INCLUDE_DIRS})
  list(APPEND dso_pangolin_SOURCE_FILES
    ${DSO_SOURCE_DIR}/IOWrapper/Pangolin/KeyFrameDisplay.cpp
    ${DSO_SOURCE_DIR}/IOWrapper/Pangolin/PangolinDSOViewer.cpp
    ${DSO_SOURCE_DIR}/IOWrapper/Pangolin/FollowCamMode.cpp
  )
else()
  message("--- Pangolin not found: GUI disabled.")
endif()

if(OpenCV_FOUND)
  message("--- found OpenCV, compiling with OpenCV support.")
  include_directories(${OpenCV_INCLUDE_DIRS})
  list(APPEND dso_opencv_SOURCE_FILES
    ${DSO_SOURCE_DIR}/IOWrapper/OpenCV/ImageDisplay_OpenCV.cpp
    ${DSO_SOURCE_DIR}/IOWrapper/OpenCV/ImageRW_OpenCV.cpp
  )
else()
  message("--- OpenCV not found: image display / I/O disabled.")
  list(APPEND dso_opencv_SOURCE_FILES
    ${DSO_SOURCE_DIR}/IOWrapper/ImageDisplay_dummy.cpp
    ${DSO_SOURCE_DIR}/IOWrapper/ImageRW_dummy.cpp
  )
endif()

if(LIBZIP_LIBRARY)
  add_definitions(-DHAS_ZIPLIB=1)
  include_directories(${LIBZIP_INCLUDE_DIR_ZIP} ${LIBZIP_INCLUDE_DIR_ZIPCONF})
endif()

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/src/dso
  ${PROJECT_SOURCE_DIR}/thirdparty/Sophus
  ${PROJECT_SOURCE_DIR}/thirdparty/sse2neon
  ${EIGEN3_INCLUDE_DIR}
  ${GTSAM_INCLUDE_DIR}
  ${CSPARSE_INCLUDE_DIR}
  ${CHOLMOD_INCLUDE_DIR}
  ${YAML_CPP_INCLUDE_DIR}
)

add_library(dmvio
  ${dso_SOURCE_FILES}
  ${dmvio_SOURCE_FILES}
  ${dso_opencv_SOURCE_FILES}
  ${dso_pangolin_SOURCE_FILES}
)

add_dependencies(dmvio
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(dmvio
  ${catkin_LIBRARIES}
  ${Boost_LIBRARIES}
  ${OpenCV_LIBS}
  gtsam
  ${YAML_CPP_LIBRARIES}
  ${STACKTRACE_LIBRARIES}
)

# Optional: OpenMP parallelizes the per-point SRW/EWG weight loops.
if(OpenMP_CXX_FOUND)
  target_link_libraries(dmvio OpenMP::OpenMP_CXX)
else()
  message("--- OpenMP not found: SRW/EWG per-point weights will be computed single-threaded.")
endif()

