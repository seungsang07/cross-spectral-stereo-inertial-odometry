#pragma once

#include <opencv2/opencv.hpp>

#include <string>

#include "Fieldscale.h"

namespace oddeye
{

// Maps raw 16bit thermal frames to 8bit; Fieldscale is the default, other modes are for debugging.
class ThermalNormalizer
{
public:
    enum class Mode
    {
        Fieldscale = 0,   // Fieldscale local-range normalization (default).
        MinMax     = 1,   // Per-frame 16bit min-max stretch.
        Fixed      = 2    // Fixed [min, max] window, clamped.
    };

    // Normalize one raw thermal frame (CV_16UC1, CV_32FC1 or CV_64FC1) into CV_8UC1.
    cv::Mat toU8(const cv::Mat& thm16);

private:
    Fieldscale fieldscale_{400.0, 400.0, 7, 1.5, true, false};

    Mode mode_ = Mode::Fieldscale;
    double fixedMin_ = 3000.0;
    double fixedMax_ = 3300.0;
};

}
