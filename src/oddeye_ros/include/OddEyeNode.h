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

#pragma once

#include <memory>
#include <thread>

#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/Imu.h>

#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

#include "IOWrapper/Pangolin/PangolinDSOViewer.h"
#include "live/FrameContainer.h"
#include "live/IMUInterpolator.h"

#include "CameraRig.h"
#include "FrameIngestor.h"
#include "NucMonitor.h"
#include "OddEyeSettings.h"
#include "ThermalNormalizer.h"
#include "VioBackend.h"

namespace oddeye
{

// OddEye ROS node. exec() runs on the main thread, VioBackend::run() on backendThread_,
// and ROS callbacks only push data into imuInt_/frameContainer_.
class OddEyeNode
{
public:
    OddEyeNode();
    ~OddEyeNode();

    OddEyeNode(const OddEyeNode&) = delete;
    OddEyeNode& operator=(const OddEyeNode&) = delete;

    // Setup, backend thread, ros::spin() and shutdown; returns the exit code.
    int exec(int argc, char** argv);

private:
    using SyncPolicy2Img = message_filters::sync_policies::ApproximateTime<sensor_msgs::Image,
                                                                          sensor_msgs::Image>;

    void setupViewer();
    void startBackendThread();
    void setupSubscribers();
    int spinAndShutdown();

    void imuCb(const sensor_msgs::ImuConstPtr& imu);
    void thermalStampCb(const sensor_msgs::ImageConstPtr& th_msg);
    void nucCheckCb(const ros::TimerEvent&);
    void rgbNucCallback(const sensor_msgs::ImageConstPtr& rgb_msg);
    void rgbThermalCallback(const sensor_msgs::ImageConstPtr& rgb_msg,
                            const sensor_msgs::ImageConstPtr& thermal_msg);
    void monoCallback(const sensor_msgs::ImageConstPtr& rgb_msg);

    // nh_ must stay the first ROS member so it outlives the subscribers.
    ros::NodeHandle nh_;

    // frameContainer_ must be declared before imuInt_, which keeps a reference to it.
    dmvio::FrameContainer frameContainer_;
    dmvio::IMUInterpolator imuInt_{frameContainer_};

    // Declared in dependency order: each refers only to the ones above.
    OddEyeSettings settings_;
    ThermalNormalizer thermalNorm_;
    CameraRig rig_;
    FrameIngestor ingestor_{settings_, rig_, imuInt_, thermalNorm_};
    NucMonitor nucMonitor_{ingestor_, imuInt_};
    VioBackend backend_{settings_, rig_, frameContainer_, nucMonitor_};

    std::unique_ptr<dso::IOWrap::PangolinDSOViewer> viewer_;
    std::thread backendThread_;

    ros::Subscriber imuSub_;
    ros::Subscriber monoSub_;
    ros::Subscriber thermalStampSub_;
    ros::Subscriber rgbMonoWhileNucSub_;
    ros::Timer nucTimer_;

    std::unique_ptr<message_filters::Subscriber<sensor_msgs::Image>> subRGB_;
    std::unique_ptr<message_filters::Subscriber<sensor_msgs::Image>> subTherm_;
    std::unique_ptr<message_filters::Synchronizer<SyncPolicy2Img>> sync_;
};

}
