#pragma once

#include <deque>
#include <mutex>

#include <ros/ros.h>
#include <sensor_msgs/Image.h>

#include "live/IMUInterpolator.h"

#include "FrameIngestor.h"

namespace oddeye
{

// Keeps tracking through thermal NUC gaps by replaying buffered RGB with the last thermal frame.
// Detection starts after a warm-up, as the thermal stream is irregular at startup.
class NucMonitor
{
public:
    NucMonitor(FrameIngestor& ingestor, dmvio::IMUInterpolator& imuInt);

    // A thermal frame arrived: refresh the liveness timestamp and cache the frame.
    void onThermalFrame(const sensor_msgs::ImageConstPtr& th_msg);

    // Unsynchronized RGB frame: buffer it, or replay it during a NUC.
    void onRgbFrame(const sensor_msgs::ImageConstPtr& rgb_msg);

    // Periodic check for a gap in the thermal stream; enters and leaves the NUC state.
    void tick();

    // From the synced stereo callback: ends a NUC; returns false if the pair is not newer and must be dropped.
    bool acceptSynchronizedPair(double stamp);

    // Remember the thermal frame of a synchronized pair as the one to freeze during the next NUC.
    void cacheThermal(const sensor_msgs::ImageConstPtr& thermal_msg) { lastThermalMsgRaw_ = thermal_msg; }

    bool active() const { return nucActive_; }

    // Thermal frame rate, and how many frame periods of silence count as a NUC.
    static constexpr double THERMAL_FPS = 25.0;
    static constexpr double MISSED_FRAME_THR = 1.5;
    static constexpr double NUC_WARMUP_SEC = 3.0;
    static constexpr size_t MAX_RGB_BUFFER = 10;

    // Silence longer than this means the thermal camera is shuttering.
    const ros::Duration& timeout() const { return nucTimeout_; }

private:
    FrameIngestor& ingestor_;
    dmvio::IMUInterpolator& imuInt_;

    const ros::Duration nucTimeout_{MISSED_FRAME_THR / THERMAL_FPS};

    ros::Time lastThermalArrTime_;
    ros::Time firstThermalArrTime_;

    bool warmupDone_ = false;
    bool nucActive_ = false;

    // Last valid thermal frame, replayed as the frozen second camera during a NUC.
    sensor_msgs::ImageConstPtr lastThermalMsgRaw_;

    std::deque<sensor_msgs::ImageConstPtr> rgbBuffer_;
    std::mutex rgbBufMtx_;
};

}
