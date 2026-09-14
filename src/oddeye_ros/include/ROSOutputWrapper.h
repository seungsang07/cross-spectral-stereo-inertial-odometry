/**
* ROS driver for DM-VIO written by Lukas von Stumberg (http://vision.in.tum.de/dm-vio).
*
* Copyright (c) 2022 Lukas von Stumberg <lukas dot stumberg at tum dot de>.
* for more information see <http://vision.in.tum.de/dm-vio>.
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

#ifndef ODDEYE_ROS_ROSOUTPUTWRAPPER_H
#define ODDEYE_ROS_ROSOUTPUTWRAPPER_H

#include <IOWrapper/Output3DWrapper.h>
#include <ros/ros.h>
#include <mutex>

namespace oddeye
{

// Publishes oddeye/frame_tracked (OddEyePoseMsg), oddeye/system_status (Int32),
// oddeye/unscaled_pose and oddeye/metric_pose (PoseStamped).
class ROSOutputWrapper : public dso::IOWrap::Output3DWrapper
{
public:
    ROSOutputWrapper();

    // Called after each KF optimization; the transform must not be used after returning.
    virtual void publishTransformDSOToIMU(const dmvio::TransformDSOToIMU& transformDSOToIMU) override;

    virtual void publishSystemStatus(dmvio::SystemStatus systemStatus) override;

    // Called for each tracked frame with the low-delay pose.
    virtual void publishCamPose(dso::FrameShell* frame, dso::CalibHessian* HCalib) override;

private:
    ros::NodeHandle nh;
    ros::Publisher oddEyePosePublisher, systemStatePublisher, unscaledPosePublisher, metricPosePublisher;

    // Protects transformDSOToIMU.
    std::mutex mutex;

    std::unique_ptr<dmvio::TransformDSOToIMU> transformDSOToIMU;
    bool scaleAvailable = false; // True iff transformDSOToIMU contains a valid scale.
    std::atomic<dmvio::SystemStatus> lastSystemStatus;
};

}
#endif
