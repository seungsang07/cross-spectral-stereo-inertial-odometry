cmake_minimum_required(VERSION 3.0.2)
project(oddeye_matcher)

# Pure Python package: the matcher node (scripts/matcher.py), the launch-prefix that holds the
# odometry back until the matcher has warmed up (scripts/wait_for_matcher), and the
# `oddeye_matcher` Python module they share. The service definition it answers,
# MatchCrossSpectralPair.srv, lives in dmvio.
find_package(catkin REQUIRED)

catkin_python_setup()

catkin_package()
