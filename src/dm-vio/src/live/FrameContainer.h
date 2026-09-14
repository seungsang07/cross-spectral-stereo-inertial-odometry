/**
* This file is part of DM-VIO.
*
* Copyright (c) 2022 Lukas von Stumberg <lukas dot stumberg at tum dot de>.
* for more information see <http://vision.in.tum.de/dm-vio>.
* If you use this code, please cite the respective publications as
* listed on the above website.
*
* DM-VIO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* DM-VIO is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with DM-VIO. If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef DMVIO_FRAMECONTAINER_H
#define DMVIO_FRAMECONTAINER_H

#include <Eigen/Dense>
#include "util/ImageAndExposure.h"
#include "IMU/IMUTypes.h"
#include <Eigen/StdVector>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
namespace dmvio
{
// IMU data during interpolation (see IMUInterpolator.h).
class IMUDataDuringInterpolation
{
public:
    IMUDataDuringInterpolation(double timestamp);

    bool operator<(const IMUDataDuringInterpolation& other) const;

    std::vector<float> accData;
    std::vector<float> gyrData;
    double timestamp;
    bool gyrSet;
    bool accSet;
};

class Frame
{
public:
    Frame() = default;
    Frame(std::vector<std::unique_ptr<dso::ImageAndExposure>>&& img,
          std::vector<std::unique_ptr<dso::ImageAndExposure>>&& depthImg,
          std::vector<cv::Mat> cv_color_imgs,
          double imgTimestamp);

    std::vector<std::unique_ptr<dso::ImageAndExposure>> img;
    std::vector<std::unique_ptr<dso::ImageAndExposure>> depthImg;
    std::vector<cv::Mat> cv_color_imgs;
    std::vector<IMUDataDuringInterpolation> imuData;
    double imgTimestamp = 0.0;
};

// Thread-safe queue of images and IMU data, with frame skipping.
class FrameContainer
{
public:
    FrameContainer() = default;

    // Waits for a new image; skips up to maxSkipFrames queued images (-1 always skips to the newest).

    std::tuple<std::vector<std::unique_ptr<dso::ImageAndExposure>>, std::vector<std::unique_ptr<dso::ImageAndExposure>>, std::vector<cv::Mat>, dmvio::IMUData> getImageAndIMUData(int maxSkipFrames);

    int getQueueSize();

    // Can be called from a different thread than getImageAndIMUData.
    void addFrame(Frame frame);

    // Stops a pending getImageAndIMUData, which then returns an empty image.
    void stop();

private:
    std::mutex framesMutex;
    std::condition_variable frameArrivedCond;

    std::deque<Frame> frames;

    double prevTimestamp = -1.0; // timestamp of last measurement.

    bool stopSystem = false;
};
}

#endif
