#pragma once

#include <memory>
#include <string>
#include <vector>

#include "util/MainSettings.h"
#include "util/SettingsUtil.h"
#include "live/FrameSkippingStrategy.h"
#include "live/IMUInterpolator.h"
#include "IMU/IMUSettings.h"

namespace oddeye
{

// Settings object; SettingsUtil keeps pointers into it, so it must outlive the backend and viewer.
class OddEyeSettings
{
public:
    // Register every argument, parse the command line and the yaml, and load the IMU calibration.
    void parse(int argc, char** argv);

    // Register and apply the IMU history length to the interpolator.
    void applyImuHistory(dmvio::IMUInterpolator& imuInt);

    dmvio::MainSettings mainSettings;
    dmvio::IMUCalibration imuCalibration;
    dmvio::IMUSettings imuSettings;
    dmvio::FrameSkippingSettings frameSkippingSettings;

    std::shared_ptr<dmvio::SettingsUtil> settingsUtil;
    std::shared_ptr<double> normalizeCamSize;

    // "cam_0,cam_1" as configured, and the split form used to order the cameras.
    std::string cameraListStr;
    std::vector<std::string> cameraList;

    // Image topic per camera index, indexed by the number in the "cam_<n>" name.
    std::vector<std::string> monoTopics;
    std::vector<std::string> thermalTopics;

    // Number of frames to drop before feeding the estimator.
    int start = 2;

    // timestamp_imu = timestamp_cam + timeshift.
    double timeshift = 0.0;

    // If set, images are replayed from this rosbag instead of subscribed live.
    std::string rosbagFile = "";
    bool loadRosbagThread = false;

    double imuHistorySec = 5.0;
};

}
