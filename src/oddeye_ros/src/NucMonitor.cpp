#include "NucMonitor.h"

#include <algorithm>
#include <iomanip>

namespace oddeye
{

constexpr double NucMonitor::THERMAL_FPS;
constexpr double NucMonitor::MISSED_FRAME_THR;
constexpr double NucMonitor::NUC_WARMUP_SEC;
constexpr size_t NucMonitor::MAX_RGB_BUFFER;

NucMonitor::NucMonitor(FrameIngestor& ingestor, dmvio::IMUInterpolator& imuInt)
    : ingestor_(ingestor), imuInt_(imuInt)
{
}

bool NucMonitor::acceptSynchronizedPair(double stamp)
{
    if(!nucActive_) return true;

    if (stamp <= ingestor_.lastEnqueuedStamp() + FrameIngestor::TS_EPS)
        return false;

    nucActive_ = false;
    imuInt_.clearProtection();
    ROS_WARN_STREAM("[NUC CLEARED] by stereo ts=" << std::setprecision(18) << stamp);
    return true;
}

void NucMonitor::onThermalFrame(const sensor_msgs::ImageConstPtr& th_msg)
{
    ros::Time arr = ros::Time::now();
    lastThermalArrTime_ = arr;

    if (firstThermalArrTime_.isZero())
        firstThermalArrTime_ = arr;

    lastThermalMsgRaw_ = th_msg;

    // NUC state is left only in tick() or acceptSynchronizedPair().
}

void NucMonitor::tick()
{
    if (lastThermalArrTime_.isZero()) return;
    ros::Time now = ros::Time::now();

    if (!warmupDone_)
    {
        if ((now - firstThermalArrTime_) < ros::Duration(NUC_WARMUP_SEC)) return;
        warmupDone_ = true;
        ROS_INFO_STREAM("[NUC] warm-up " << NUC_WARMUP_SEC << " s passed - detection ON");
    }

    const ros::Duration dt = now - lastThermalArrTime_;
    const bool nowNuc = (dt >= nucTimeout_);

    if (nowNuc && !nucActive_)
    {
        nucActive_ = true;
        ROS_WARN_STREAM("[NUC DETECTED] gap " << dt.toSec()*1e3
                        << " ms (thr=" << nucTimeout_.toSec()*1e3 << " ms)");

        std::deque<sensor_msgs::ImageConstPtr> tmp;
        {
            std::lock_guard<std::mutex> lg(rgbBufMtx_);
            tmp.swap(rgbBuffer_);
        }

        if (!tmp.empty())
        {
            std::sort(tmp.begin(), tmp.end(),
                      [this](const auto& a, const auto& b){ return ingestor_.stampOf(a) < ingestor_.stampOf(b); });

            std::lock_guard<std::mutex> ig(ingestor_.ingestMutex());
            double last = ingestor_.lastEnqueuedStamp();

            for (size_t i = 0; i < tmp.size(); ++i)
            {
                const double ts = ingestor_.stampOf(tmp[i]);
                if (ts <= last + FrameIngestor::TS_EPS) continue;

                if (i == 0) imuInt_.protectHistoryUntil(ts);

                if (lastThermalMsgRaw_)
                    ingestor_.ingestRgbWithFrozenThermal(tmp[i], lastThermalMsgRaw_, ts);
                else
                    ingestor_.ingestRgbMono(tmp[i], ts);
                last = ts;
            }
        }
    }
    else if (!nowNuc && nucActive_)
    {
        nucActive_ = false;
        ROS_WARN_STREAM("[NUC CLEARED] thermal stream resumed");
        imuInt_.clearProtection();
    }
}

void NucMonitor::onRgbFrame(const sensor_msgs::ImageConstPtr& rgb_msg)
{
    if (!nucActive_)
    {
        std::lock_guard<std::mutex> lg(rgbBufMtx_);
        rgbBuffer_.push_back(rgb_msg);
        if (rgbBuffer_.size() > MAX_RGB_BUFFER) rgbBuffer_.pop_front();
        return;
    }
    const double stamp = ingestor_.stampOf(rgb_msg);
    std::lock_guard<std::mutex> ig(ingestor_.ingestMutex());
    const double last = ingestor_.lastEnqueuedStamp();
    if (stamp <= last + FrameIngestor::TS_EPS)
        return; // duplicate

    if (lastThermalMsgRaw_)
    {
        ROS_INFO_STREAM_THROTTLE(1.0, "[NUC RGB] ingest with last thermal frame ts=" << std::setprecision(18) << stamp);
        ingestor_.ingestRgbWithFrozenThermal(rgb_msg, lastThermalMsgRaw_, stamp);
    }
    else
    {
        ROS_INFO_STREAM_THROTTLE(1.0, "[NUC RGB] mono fallback (no cached thermal) ts=" << std::setprecision(18) << stamp);
        ingestor_.ingestRgbMono(rgb_msg, stamp);
    }
}

}
