/**
* ROS driver for DM-VIO written by Lukas von Stumberg (http://vision.in.tum.de/dm-vio).
* This file is in part based on the file main_dso_pangolin.cpp of the project DSO as well as the ROS driver for DSO,
* both written by Jakob Engel.
*
* Copyright 2022 Lukas von Stumberg <lukas dot stumberg at tum dot de>
* Copyright 2016 Technical University of Munich and Intel.
* Developed by Jakob Engel <engelj at in dot tum dot de>,
* for more information see <http://vision.in.tum.de/dso>.
* If you use this code, please cite the respective publications as
* listed on the above website.
*
* DM-VIO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* DM-VIO is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with DM-VIO. If not, see <http://www.gnu.org/licenses/>.
*/

#include <ros/ros.h>

#include "OddEyeNode.h"

#ifdef STACKTRACE

#include <boost/stacktrace.hpp>
#include <signal.h>

#include <iostream>
#include <stdlib.h>

void segfault_handler(int sig)
{
    std::cerr << "Caught signal " << sig << ", printing stacktrace:" << std::endl;
    std::cerr << boost::stacktrace::stacktrace() << std::endl;
    exit(1);
}

#endif

int main(int argc, char** argv)
{
#ifdef STACKTRACE
    struct sigaction sa;
    sa.sa_handler = segfault_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART | SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
#endif

    ros::init(argc, argv, "oddeye");

    // The node constructor creates the ros::NodeHandle, everything else happens in exec().
    oddeye::OddEyeNode node;

    return node.exec(argc, argv);
}
