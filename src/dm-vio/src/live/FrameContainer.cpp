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

#include <iomanip>
#include <dso/util/settings.h>
#include "FrameContainer.h"
#include "IMUInterpolator.h"
#include "IMU/IMUTypes.h"

std::tuple<std::vector<std::unique_ptr<dso::ImageAndExposure>>,
           std::vector<std::unique_ptr<dso::ImageAndExposure>>,
           std::vector<cv::Mat>,
           dmvio::IMUData>
dmvio::FrameContainer::getImageAndIMUData(int maxSkipFrames)
{
    std::unique_lock<std::mutex> lock(framesMutex);
    while (frames.empty() && !stopSystem)
    {
        frameArrivedCond.wait(lock);
    }

    if (stopSystem)
        return std::make_tuple(std::vector<std::unique_ptr<dso::ImageAndExposure>>(),
                               std::vector<std::unique_ptr<dso::ImageAndExposure>>(),
                               std::vector<cv::Mat>(),
                               IMUData{});

    size_t useFrame = frames.size() - 1;
    if (maxSkipFrames >= 0 && frames.size() > 1)
    {
        useFrame = std::min<size_t>(maxSkipFrames, frames.size() - 1);
    }

    auto returnImg = std::move(frames[useFrame].img);
    auto returnDepthImg = std::move(frames[useFrame].depthImg);
    auto returnCvColorImgs = std::move(frames[useFrame].cv_color_imgs);

    IMUData imuData;
    for (size_t j = 0; j <= useFrame; ++j)
    {
        auto& data = frames[j].imuData;
        for (auto& imuDatum : data)
        {
            Eigen::Vector3d acc, gyr;
            for (int x = 0; x < 3; ++x)
            {
                acc(x) = imuDatum.accData[x];
                gyr(x) = imuDatum.gyrData[x];
            }

            double integrationTime = imuDatum.timestamp - prevTimestamp;
            assert(integrationTime >= 0);

            imuData.emplace_back(acc, gyr, integrationTime);
            prevTimestamp = imuDatum.timestamp;
        }
    }

    if (prevTimestamp < 0.0)
        prevTimestamp = frames[useFrame].imgTimestamp;

    frames.erase(frames.begin(), frames.begin() + useFrame + 1);

    return std::make_tuple(std::move(returnImg),
                           std::move(returnDepthImg),
                            std::move(returnCvColorImgs),
                           imuData);
}

void dmvio::FrameContainer::addFrame(Frame frame)
{
    {
        std::unique_lock<std::mutex> lock(framesMutex);
        frames.push_back(std::move(frame));
    }
    frameArrivedCond.notify_all();
}

int dmvio::FrameContainer::getQueueSize()
{
    std::unique_lock<std::mutex> lock(framesMutex);
    return frames.size();
}

void dmvio::FrameContainer::stop()
{
    stopSystem = true;
    frameArrivedCond.notify_all();
}

dmvio::Frame::Frame(std::vector<std::unique_ptr<dso::ImageAndExposure>>&& img,
                    std::vector<std::unique_ptr<dso::ImageAndExposure>>&& depthImg,
                    std::vector<cv::Mat> cv_color_imgs,
                    double imgTimestamp)
    : img(std::move(img)),
      depthImg(std::move(depthImg)),
      cv_color_imgs(std::move(cv_color_imgs)),
      imgTimestamp(imgTimestamp)
{}