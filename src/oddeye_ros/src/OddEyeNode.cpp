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

#include "OddEyeNode.h"

#include <locale.h>

#include <iostream>

#include <boost/thread.hpp>

#include "dso/util/globalCalib.h"
#include "dso/util/settings.h"

#include "RosTime.h"

namespace oddeye
{

OddEyeNode::OddEyeNode() = default;

OddEyeNode::~OddEyeNode()
{
    // Normally joined in spinAndShutdown(); safety net for early exits.
    if(backendThread_.joinable())
    {
        backend_.stop();
        frameContainer_.stop();
        backendThread_.join();
    }
}

int OddEyeNode::exec(int argc, char** argv)
{
    setlocale(LC_ALL, "C");

#ifdef DEBUG
    std::cout << "DEBUG MODE!" << std::endl;
#endif

    settings_.parse(argc, argv);
    rig_.buildUndistorters(settings_);
    rig_.buildStereoRectifier(settings_);
    rig_.buildCameraGeometry(nucMonitor_.timeout());
    settings_.applyImuHistory(imuInt_);
    rig_.publishGlobalCalib();
    setupViewer();
    startBackendThread();
    setupSubscribers();

    return spinAndShutdown();
}

void OddEyeNode::setupViewer()
{
    if (!dso::disableAllDisplay)
    {
        // One viewer pane; pass setting_numCams for one pane per camera.
        viewer_ = std::make_unique<dso::IOWrap::PangolinDSOViewer>(
            dso::wG[0], dso::hG[0], true, settings_.settingsUtil, settings_.normalizeCamSize, 1);
    }
}

void OddEyeNode::startBackendThread()
{
    // The rosbag replay path feeds IMU messages back through the same callback as the live one.
    backend_.setImuHandler([this](const sensor_msgs::ImuConstPtr& imu) { imuCb(imu); });

    backendThread_ = std::thread(boost::bind(&VioBackend::run, &backend_, viewer_.get()));
}

void OddEyeNode::setupSubscribers()
{
    imuSub_ = nh_.subscribe("/imu", 50, &OddEyeNode::imuCb, this);

    if (dso::setting_cameraMode == dso::MODE_MONO_RGB || dso::setting_cameraMode == dso::MODE_MONO_THERMAL)
    {
        if (dso::setting_numCams < 1)
        {
            ROS_ERROR("camera_mode mono but no cameras in Camera_list");
            ros::shutdown();
        }
        else
        {
            int realIdx = parseCamIndex(settings_.cameraList[0]);
            std::cout << "[Mono] topic : " << settings_.monoTopics[realIdx] << std::endl;
            monoSub_ = nh_.subscribe(settings_.monoTopics[realIdx], 10, &OddEyeNode::monoCallback, this);
        }
    }
    else if ((dso::setting_cameraMode == dso::MODE_ODD_EYE || dso::setting_cameraMode == dso::MODE_RGB_STEREO) && dso::setting_numCams >= 2)
    {
        int realIdxLeft  = parseCamIndex(settings_.cameraList[0]);
        int realIdxRight = parseCamIndex(settings_.cameraList[1]);

        std::cout << "[Stereo] topic 1 : " << settings_.monoTopics[realIdxLeft]  << std::endl;
        std::cout << "[Stereo] topic 2 : " << settings_.monoTopics[realIdxRight] << std::endl;

        subRGB_ = std::make_unique<message_filters::Subscriber<sensor_msgs::Image>>(nh_, settings_.monoTopics[realIdxLeft], 10);
        subTherm_ = std::make_unique<message_filters::Subscriber<sensor_msgs::Image>>(nh_, settings_.monoTopics[realIdxRight], 10);
        sync_ = std::make_unique<message_filters::Synchronizer<SyncPolicy2Img>>(SyncPolicy2Img(30), *subRGB_, *subTherm_);
        sync_->registerCallback(&OddEyeNode::rgbThermalCallback, this);

        if (dso::setting_cameraMode == dso::MODE_ODD_EYE)
        {
            // NUC helpers are thermal-specific.
            thermalStampSub_    = nh_.subscribe(settings_.monoTopics[realIdxRight], 5,  &OddEyeNode::thermalStampCb, this);
            rgbMonoWhileNucSub_ = nh_.subscribe(settings_.monoTopics[realIdxLeft],  10, &OddEyeNode::rgbNucCallback, this);
            nucTimer_           = nh_.createTimer(ros::Duration(0.02), &OddEyeNode::nucCheckCb, this); // 50Hz
        }
    }
    else
    {
        ROS_WARN("Stereo mode requested but fewer than two cameras are configured or stereo is not ready; falling back to mono ingest.");
        if (dso::setting_numCams >= 1)
        {
            int realIdx = parseCamIndex(settings_.cameraList[0]);
            std::cout << "[Fallback Mono] topic : " << settings_.monoTopics[realIdx] << std::endl;
            monoSub_ = nh_.subscribe(settings_.monoTopics[realIdx], 10, &OddEyeNode::monoCallback, this);
        }
    }
}

int OddEyeNode::spinAndShutdown()
{
    ros::spin();
    backend_.stop();
    frameContainer_.stop();

    backendThread_.join();

    return 0;
}

void OddEyeNode::imuCb(const sensor_msgs::ImuConstPtr& imu)
{
    std::vector<float> accData;
    accData.push_back(imu->linear_acceleration.x);
    accData.push_back(imu->linear_acceleration.y);
    accData.push_back(imu->linear_acceleration.z);

    std::vector<float> gyrData;
    gyrData.push_back(imu->angular_velocity.x);
    gyrData.push_back(imu->angular_velocity.y);
    gyrData.push_back(imu->angular_velocity.z);

    ros::Time time = imu->header.stamp;
    double timestamp = convertStamp(time);
    imuInt_.addAccData(accData, timestamp);
    imuInt_.addGyrData(gyrData, timestamp);
}

void OddEyeNode::thermalStampCb(const sensor_msgs::ImageConstPtr& th_msg)
{
    nucMonitor_.onThermalFrame(th_msg);
}

void OddEyeNode::nucCheckCb(const ros::TimerEvent&)
{
    nucMonitor_.tick();
}

void OddEyeNode::rgbNucCallback(const sensor_msgs::ImageConstPtr& rgb_msg)
{
    nucMonitor_.onRgbFrame(rgb_msg);
}

void OddEyeNode::rgbThermalCallback(const sensor_msgs::ImageConstPtr& rgb_msg,
                                    const sensor_msgs::ImageConstPtr& thermal_msg)
{
    const bool wasNuc = nucMonitor_.active();

    // A synced pair ends the NUC; it must be newer than what the NUC path replayed, else it is dropped.
    if(!nucMonitor_.acceptSynchronizedPair(ingestor_.stampOf(rgb_msg)))
        return;

    if(!wasNuc)
        nucMonitor_.cacheThermal(thermal_msg);

    ingestor_.processImages({rgb_msg, thermal_msg});
}

void OddEyeNode::monoCallback(const sensor_msgs::ImageConstPtr& rgb_msg)
{
    ingestor_.processImages({rgb_msg});
}

}
