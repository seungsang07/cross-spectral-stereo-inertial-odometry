#include "VioBackend.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <thread>

#include <ros/ros.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>

#include "FullSystem/FullSystem.h"
#include "IOWrapper/Output3DWrapper.h"
#include "live/FrameSkippingStrategy.h"

#include "ROSOutputWrapper.h"

namespace oddeye
{

VioBackend::VioBackend(OddEyeSettings& settings, const CameraRig& rig,
                       dmvio::FrameContainer& frameContainer, const NucMonitor& nucMonitor)
    : settings_(settings), rig_(rig), frameContainer_(frameContainer), nucMonitor_(nucMonitor)
{
}

void VioBackend::run(dso::IOWrap::PangolinDSOViewer* viewer)
{
    bool linearizeOperation = settings_.rosbagFile != ""; // Non-realtime operation when replaying a rosbag.
    if(linearizeOperation && dso::setting_minFramesBetweenKeyframes < 0)
    {
        dso::setting_minFramesBetweenKeyframes = -dso::setting_minFramesBetweenKeyframes;
        std::cout << "Using setting_minFramesBetweenKeyframes=" << dso::setting_minFramesBetweenKeyframes
                  << " because of non-realtime mode." << std::endl;
    }

    std::thread rosbagLoadThread;
    if(settings_.rosbagFile != "")
    {
        std::cout << "Loading images from ROSBAG instead of subscribing to the topics." << std::endl;
        if(settings_.loadRosbagThread)
        {
            rosbagLoadThread = std::thread(&VioBackend::loadFromRosbag, this);
        }
        else
        {
            std::cout << "Loading all ROS messages..." << std::endl;
            loadFromRosbag();
            std::cout << "Finished loading." << std::endl;
        }
    }

    auto fullSystem = std::make_unique<dso::FullSystem>(linearizeOperation, settings_.imuCalibration, settings_.imuSettings, dso::setting_numCams);

    if(dso::setting_photometricCalibration > 0 && rig_.undistorter(dso::RGB)->photometricUndist == nullptr)
    {
        printf("ERROR: no photometric calibration. Need to use commandline options mode=1 or mode=2 ");
        exit(1);
    }

    if(rig_.undistorter(dso::RGB)->photometricUndist != nullptr)
    {
        fullSystem->setGammaFunction(rig_.undistorter(dso::RGB)->photometricUndist->getG());
    }

    if(viewer)
    {
        fullSystem->outputWrapper.push_back(viewer);
    }

    dmvio::FrameSkippingStrategy frameSkipping(settings_.frameSkippingSettings);
    // frameSkipping registers as an outputWrapper to get notified of changes of the system status.
    fullSystem->outputWrapper.push_back(&frameSkipping);

    ROSOutputWrapper rosOutput;
    fullSystem->outputWrapper.push_back(&rosOutput);

    int ii = 0;
    int lastResetIndex = 0;

    while(!stopSystem_)
    {
        // Skip the first few frames if the start variable is set.
        if(settings_.start > 0 && ii < settings_.start)
        {
            auto pair = frameContainer_.getImageAndIMUData(0);
            ++ii;
            continue;
        }

        int numSkipFrames = frameSkipping.getMaxSkipFrames(frameContainer_.getQueueSize());
        if(settings_.rosbagFile != "")
        {
            numSkipFrames = 0; // never skip frames when loading from rosbag.
        }
        auto pair = frameContainer_.getImageAndIMUData(numSkipFrames);

        if(std::get<0>(pair).empty()) continue;

        auto& images_unique_ptrs = std::get<0>(pair);
        auto& thermals_unique_ptrs = std::get<1>(pair);
        auto& cv_imgs = std::get<2>(pair);

        std::vector<dso::ImageAndExposure*> images;
        images.reserve(images_unique_ptrs.size() + thermals_unique_ptrs.size());
        for (auto& img_uptr : images_unique_ptrs) images.push_back(img_uptr.get());
        for (auto& img_uptr : thermals_unique_ptrs) images.push_back(img_uptr.get());

        static dso::SE3 relativePose;

        {
            // Timestamp order check
            static double last_frame_ts = -1.0;

            double cur_frame_ts = images.empty() ? -1.0 : images[0]->timestamp;

            if (last_frame_ts >= 0.0)
            {
                double dt = cur_frame_ts - last_frame_ts;
                if (dt < -1e-6)
                {
                    ROS_ERROR_STREAM("[TS-CHK] * time reversed  cur=" << std::fixed << std::setprecision(6) << cur_frame_ts << "  prev=" << last_frame_ts << "  delta=" << dt << " s");
                }
            }
            last_frame_ts = cur_frame_ts;

            for (size_t cam = 0; cam < images.size(); ++cam)
            {
                double t_cam = images[cam]->timestamp;
                double diff  = std::abs(t_cam - cur_frame_ts);
                if (diff > 5e-4)
                {
                    ROS_WARN_STREAM("[TS-CHK] cam #" << cam << " off by " << diff*1e3 << " ms");
                }
            }
        }

        const int numActiveCams = nucMonitor_.active()
            ? 1
            : std::min(dso::setting_numCams, static_cast<int>(images.size()));
        fullSystem->addActiveFrame(images, cv_imgs, ii, &(std::get<3>(pair)), nullptr, relativePose,
                                   numActiveCams, nucMonitor_.active());

        if(fullSystem->initFailed || dso::setting_fullResetRequested)
        {
            if(ii - lastResetIndex < 250 || dso::setting_fullResetRequested)
            {
                printf("RESETTING!\n");
                std::vector<dso::IOWrap::Output3DWrapper*> wraps = fullSystem->outputWrapper;
                fullSystem.reset();
                for(dso::IOWrap::Output3DWrapper* ow : wraps) ow->reset();

                fullSystem = std::make_unique<dso::FullSystem>(linearizeOperation, settings_.imuCalibration, settings_.imuSettings, dso::setting_numCams);
                if(rig_.undistorter(dso::RGB)->photometricUndist != nullptr)
                {
                    fullSystem->setGammaFunction(rig_.undistorter(dso::RGB)->photometricUndist->getG());
                }
                fullSystem->outputWrapper = wraps;

                dso::setting_fullResetRequested = false;
                lastResetIndex = ii;
            }
        }

        if(viewer != nullptr && viewer->shouldQuit())
        {
            std::cout << "User closed window -> Quit!" << std::endl;
            break;
        }

        if(fullSystem->isLost)
        {
            printf("LOST!!\n");
            break;
        }

        ++ii;

        // If running from ROSBAG exit automatically when finished.
        if(settings_.rosbagFile != "" && finishedLoading_ && frameContainer_.getQueueSize() == 0)
        {
            break;
        }
    }

    fullSystem->blockUntilMappingIsFinished();

    fullSystem->printResult(settings_.imuSettings.resultsPrefix + "result.txt", false, false, true);

    for(dso::IOWrap::Output3DWrapper* ow : fullSystem->outputWrapper)
    {
        ow->join();
    }

    if(rosbagLoadThread.joinable()) rosbagLoadThread.join();

    printf("DELETE FULLSYSTEM!\n");
    fullSystem.reset();

    ros::shutdown();

    printf("EXIT NOW!\n");
}

void VioBackend::loadFromRosbag()
{
    rosbag::Bag bag;
    bag.open(settings_.rosbagFile, rosbag::bagmode::Read);

    std::vector<std::string> topics;
    topics.push_back(imageTopic_);
    topics.push_back(imuTopic_);
    for(auto&& m : rosbag::View(bag, rosbag::TopicQuery(topics)))
    {
        if(m.getTopic() == imageTopic_ || ("/" + m.getTopic() == imageTopic_))
        {
            sensor_msgs::Image::ConstPtr img = m.instantiate<sensor_msgs::Image>();
            if(img != nullptr)
            {
            }
        }
        else if(m.getTopic() == imuTopic_ || ("/" + m.getTopic() == imuTopic_))
        {
            sensor_msgs::ImuConstPtr imuData = m.instantiate<sensor_msgs::Imu>();
            if(imuData != nullptr)
                imuHandler_(imuData);
        }
    }
    bag.close();
    finishedLoading_ = true;
}

}
