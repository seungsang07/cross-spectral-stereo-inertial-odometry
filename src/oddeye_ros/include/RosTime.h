#pragma once

#include <ros/time.h>

namespace oddeye
{

// All ROS stamp to DM-VIO double-seconds conversions go through here.
inline double convertStamp(const ros::Time& time)
{
    return time.sec * 1.0 + time.nsec / 1000000000.0;
}

}
