#!/bin/bash
# Build the whole workspace (dmvio, oddeye_matcher, oddeye_ros) in one pass.
# Source the ROS environment first. PYTHON_EXECUTABLE must have empy (`import em`), which gencpp
# needs for the dmvio service headers; override it if the system python3 lives elsewhere.
# Extra arguments are forwarded to catkin_make.
set -e
if [ -z "$ROS_DISTRO" ]; then
  echo "ROS environment is not sourced." >&2
  exit 1
fi
cd "$(dirname "$(readlink -f "$0")")"
catkin_make -j8 -DPYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-/usr/bin/python3}" "$@"
