#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <ros/duration.h>

#include "dso/util/settings.h"
#include "util/Undistort.h"
#include "util/NumType.h"
#include "dso/util/globalCalib.h"

#include "OddEyeSettings.h"
#include "StereoRectifier.h"

namespace oddeye
{

// Index of a "cam_<n>" entry of Camera_list, i.e. which calibration/topic slot it refers to.
int parseCamIndex(const std::string& camName);

// RGB/thermal rig: undistorters, rectification and the geometry published to the dso globals.
// Build order must match the calls in OddEyeNode::exec().
class CameraRig
{
public:
    // One undistorter per Camera_list entry, in list order.
    void buildUndistorters(const OddEyeSettings& settings);

    // RGB/thermal rectification; no-op unless camera_mode == 2.
    void buildStereoRectifier(const OddEyeSettings& settings);

    // Derive the rectified intrinsics and the baseline, and publish the extrinsics to dso.
    void buildCameraGeometry(const ros::Duration& nucTimeout);

    // Push the image sizes, intrinsics and baseline into the dso global calibration.
    void publishGlobalCalib() const;

    dso::Undistort* undistorter(int cam_id) const { return undistorters_[cam_id].get(); }
    const StereoRectifier& stereoRectifier() const { return stereoRect_; }
    StereoRectifier& stereoRectifier() { return stereoRect_; }
    bool stereoReady() const { return stereoReady_; }

private:
    std::unique_ptr<dso::Undistort> undistorters_[MAX_CAM_NUM];

    StereoRectifier stereoRect_;
    bool stereoReady_ = false;

    // Intrinsics per camera, rectified in odd-eye mode and straight from the undistorters otherwise.
    std::vector<dso::Mat33f> K_cam_;

    float fx_rect_ = 0.0f;   // Focal length of the rectified pair.
    float Tx_ = 0.0f;        // P2(0,3) = -fx * baseline.
    float B_m_ = 0.0f;       // Stereo baseline in metres.
    float bf0_ = 0.0f;       // fx * baseline, the disparity-to-depth constant.
};

}
