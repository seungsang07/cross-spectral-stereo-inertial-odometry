#pragma once
#include <opencv2/opencv.hpp>

namespace oddeye
{

// Rectifies the RGB/thermal pair onto a common epipolar geometry.
struct StereoRectifier
{
    cv::Mat K1, D1, K2, D2;
    cv::Mat R,  T;                 // cam0 -> cam1
    cv::Mat R1, R2, P1, P2, Q;
    cv::Mat map1x, map1y, map2x, map2y;
    cv::Size imgSize;

    void init()
    {
        cv::stereoRectify(K1, D1, K2, D2,
                          imgSize, R, T,
                          R1, R2, P1, P2, Q,
                          cv::CALIB_ZERO_DISPARITY, 0);
        cv::initUndistortRectifyMap(K1, D1, R1, P1,
                                    imgSize, CV_32FC1, map1x, map1y);
        cv::initUndistortRectifyMap(K2, D2, R2, P2,
                                    imgSize, CV_32FC1, map2x, map2y);
    }

    void rectify(const cv::Mat& rawL, const cv::Mat& rawR,
                 cv::Mat& rectL,  cv::Mat& rectR) const
    {
        cv::remap(rawL, rectL, map1x, map1y, cv::INTER_LINEAR);
        cv::remap(rawR, rectR, map2x, map2y, cv::INTER_LINEAR);
    }
};

}
