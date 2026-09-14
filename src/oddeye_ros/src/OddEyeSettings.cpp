#include "OddEyeSettings.h"

#include "dso/util/settings.h"

#include <iostream>
#include <sstream>

namespace oddeye
{

void OddEyeSettings::parse(int argc, char** argv)
{
    settingsUtil = std::make_shared<dmvio::SettingsUtil>();

    imuSettings.registerArgs(*settingsUtil);
    imuCalibration.registerArgs(*settingsUtil);
    mainSettings.registerArgs(*settingsUtil); // parsing calib0 / calib1
    frameSkippingSettings.registerArgs(*settingsUtil);

    settingsUtil->registerArg("start", start);

    normalizeCamSize = std::make_shared<double>(0.0);
    settingsUtil->registerArg("normalizeCamSize", *normalizeCamSize, 0.0, 5.0);

    // timestamp_imu = timestamp_cam + timeshift
    settingsUtil->registerArg("timeshift", timeshift);

    settingsUtil->registerArg("rosbag", rosbagFile);

    // Load the rosbag in a separate thread (only if rosbagFile is set).
    settingsUtil->registerArg("loadRosbagThread", loadRosbagThread);

    settingsUtil->registerArg("Camera_list", cameraListStr);

    settingsUtil->registerArg("camera_mode", dso::setting_cameraMode, 0, 3);

    monoTopics.assign(MAX_CAM_NUM, std::string());
    thermalTopics.assign(MAX_CAM_NUM, std::string());
    for (int i = 0; i < MAX_CAM_NUM; i++)
    {
        std::string topic_img   = "Topic_img"   + std::to_string(i);
        std::string topic_depth = "Topic_depth" + std::to_string(i);
        settingsUtil->registerArg(topic_img,   monoTopics[i]);
        settingsUtil->registerArg(topic_depth, thermalTopics[i]);
    }

    mainSettings.parseArguments(argc, argv, *settingsUtil);

    cameraList.clear();
    {
        std::stringstream ss(cameraListStr);
        while (ss.good())
        {
            std::string substr;
            std::getline(ss, substr, ',');
            if (!substr.empty()) cameraList.push_back(substr);
        }
    }

    dso::setting_numCams = (int)cameraList.size();
    for (const auto& c : cameraList) std::cout << c << std::endl;

    // Load IMU with the order defined by cameraList
    imuCalibration.loadFromFileReordered(mainSettings.imuCalibFile, cameraList);

    std::cout << "Settings:\n";
    settingsUtil->printAllSettings(std::cout);
}

void OddEyeSettings::applyImuHistory(dmvio::IMUInterpolator& imuInt)
{
    settingsUtil->registerArg("imu_history_sec", imuHistorySec, 1.0, 30.0);
    imuInt.setImuHistorySec(imuHistorySec);
}

}
