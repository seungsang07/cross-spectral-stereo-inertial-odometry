#pragma once

#include <atomic>
#include <limits>
#include <mutex>
#include <vector>

#include <sensor_msgs/Image.h>

#include "live/IMUInterpolator.h"

#include "CameraRig.h"
#include "OddEyeSettings.h"
#include "RosTime.h"
#include "ThermalNormalizer.h"

namespace oddeye
{

// Turns ROS images into undistorted frames for the frontend.
// Timestamps are strictly increasing; hold ingestMutex() across read-then-ingest.
class FrameIngestor
{
public:
    FrameIngestor(const OddEyeSettings& settings, const CameraRig& rig, dmvio::IMUInterpolator& imuInt,
                  ThermalNormalizer& thermalNorm);

    // Ingest one frame from the configured camera mode (one message in mono, two in stereo).
    void processImages(const std::vector<sensor_msgs::ImageConstPtr>& msgs);

    // Ingest an RGB frame on its own, leaving the system momentarily monocular.
    void ingestRgbMono(const sensor_msgs::ImageConstPtr& rgb_msg, double stamp);

    // Ingest RGB with the last thermal frame (both get the RGB stamp) to keep two cameras during a NUC.
    void ingestRgbWithFrozenThermal(const sensor_msgs::ImageConstPtr& rgb_msg,
                                    const sensor_msgs::ImageConstPtr& frozen_thermal,
                                    double stamp);

    // Message timestamp in DM-VIO's seconds, with the camera-to-IMU timeshift applied.
    double stampOf(const sensor_msgs::ImageConstPtr& msg) const;

    // True (and records the stamp) if `ts` is newer than everything enqueued so far.
    bool isMonotonicAndUpdate(double ts);

    double lastEnqueuedStamp() const { return lastEnqueuedTs_.load(std::memory_order_relaxed); }

    // Held by callers that decide whether to ingest based on lastEnqueuedStamp().
    std::mutex& ingestMutex() { return ingestMtx_; }

    // Smallest timestamp separation two frames must have to count as distinct.
    static constexpr double TS_EPS = 1e-6;

private:
    const OddEyeSettings& settings_;
    const CameraRig& rig_;
    dmvio::IMUInterpolator& imuInt_;
    ThermalNormalizer& thermalNorm_;

    std::mutex ingestMtx_;
    std::atomic<double> lastEnqueuedTs_{-std::numeric_limits<double>::infinity()};
};

}
