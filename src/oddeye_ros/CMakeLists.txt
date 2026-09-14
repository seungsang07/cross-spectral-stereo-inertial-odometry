cmake_minimum_required(VERSION 3.0.2)
project(oddeye_ros)
add_compile_options(-Wno-deprecated-declarations)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

IF(NOT CMAKE_BUILD_TYPE)
 set(CMAKE_BUILD_TYPE RelWithDebInfo)
ENDIF()
set(BUILD_TYPE RelWithDebInfo)

find_package(catkin REQUIRED COMPONENTS
  dmvio
  cv_bridge
  geometry_msgs
  roscpp
  sensor_msgs
  message_generation
  rosbag
  message_filters
)

find_package(Eigen3 REQUIRED)
find_package(Boost COMPONENTS system thread filesystem chrono serialization date_time timer regex)
find_package(GTSAM REQUIRED)
find_package(yaml-cpp REQUIRED)

find_package(Pangolin 0.2 REQUIRED)
find_package(OpenCV REQUIRED)

IF(${Boost_VERSION} GREATER_EQUAL 106500)
 message("Building with stacktrace support.")
 set(STACKTRACE_LIBRARIES dl)
 set(STACKTRACE_DEFINES "-DSTACKTRACE -DBOOST_STACKTRACE_USE_ADDR2LINE")
ENDIF()

add_definitions("-DENABLE_SSE")
set(CMAKE_CXX_FLAGS
   "${SSE_FLAGS}"
)
set(CMAKE_CXX_FLAGS_DEBUG
    "-O2 -g -fno-omit-frame-pointer -DEIGEN_INITIALIZE_MATRICES_WITH_NAN -DDEBUG ${STACKTRACE_DEFINES}"
)
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO
    "-O3 -g -fno-omit-frame-pointer ${STACKTRACE_DEFINES}"
)
set(CMAKE_CXX_FLAGS_RELEASE
    "-O3 -DNDEBUG"
)

add_message_files(
  FILES
  OddEyePoseMsg.msg
)

generate_messages(
  DEPENDENCIES
  geometry_msgs
  sensor_msgs
)

catkin_package(
  CATKIN_DEPENDS
  dmvio
  cv_bridge
  geometry_msgs
  roscpp
  sensor_msgs
  message_runtime
  message_filters
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
)

add_executable(${PROJECT_NAME}_node
  src/main.cpp
  src/OddEyeNode.cpp
  src/OddEyeSettings.cpp
  src/CameraRig.cpp
  src/ThermalNormalizer.cpp
  src/FrameIngestor.cpp
  src/NucMonitor.cpp
  src/VioBackend.cpp
  src/ROSOutputWrapper.cpp
  src/Fieldscale.cpp)

add_dependencies(${PROJECT_NAME}_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

set_target_properties(${PROJECT_NAME}_node PROPERTIES OUTPUT_NAME node PREFIX "")

set(DMVIO_LINKED_LIBRARIES boost_system cxsparse ${BOOST_THREAD_LIBRARY} ${LIBZIP_LIBRARY} ${Pangolin_LIBRARIES} ${OpenCV_LIBS} gtsam ${YAML_CPP_LIBRARIES} ${STACKTRACE_LIBRARIES})

target_link_libraries(${PROJECT_NAME}_node
  ${catkin_LIBRARIES}
  ${DMVIO_LINKED_LIBRARIES}
)
