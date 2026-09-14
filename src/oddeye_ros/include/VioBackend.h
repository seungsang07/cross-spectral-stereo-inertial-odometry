#pragma once

#include <functional>
#include <string>

#include <sensor_msgs/Imu.h>

#include "live/FrameContainer.h"
#include "IOWrapper/Pangolin/PangolinDSOViewer.h"

#include "CameraRig.h"
#include "NucMonitor.h"
#include "OddEyeSettings.h"

namespace oddeye
{

// Runs the DM-VIO FullSystem on its own thread; the only place that touches FullSystem.
// During a NUC only the RGB image is active, so tracking falls back to monocular.
class VioBackend
{
public:
    using ImuHandler = std::function<void(const sensor_msgs::ImuConstPtr&)>;

    VioBackend(OddEyeSettings& settings, const CameraRig& rig, dmvio::FrameContainer& frameContainer,
               const NucMonitor& nucMonitor);

    // Runs until stop() is requested, the viewer is closed, tracking is lost, or the bag runs out.
    void run(dso::IOWrap::PangolinDSOViewer* viewer);

    // Request the loop to finish. The caller still has to stop the frame container and join.
    void stop() { stopSystem_ = true; }

    // Replay a rosbag; IMU messages go through `imuHandler` like live ones.
    void setImuHandler(ImuHandler handler) { imuHandler_ = std::move(handler); }

private:
    void loadFromRosbag();

    OddEyeSettings& settings_;
    const CameraRig& rig_;
    dmvio::FrameContainer& frameContainer_;
    const NucMonitor& nucMonitor_;

    ImuHandler imuHandler_;

    std::string imageTopic_;
    std::string imuTopic_;

    bool stopSystem_ = false;
    bool finishedLoading_ = false;
};

}
