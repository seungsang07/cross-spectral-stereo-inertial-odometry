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

#ifndef DMVIO_IMUINTERPOLATOR_H
#define DMVIO_IMUINTERPOLATOR_H

#include <vector>
#include <deque>
#include <fstream>
#include <map>
#include "FrameContainer.h"
#include <mutex>

namespace dmvio
{

// Accelerometer or gyroscope data at a timestamp.
class PartialIMUData
{
public:
    PartialIMUData(const std::vector<float>& data, double timestamp);

    bool operator<(const PartialIMUData& other) const;

public:
    std::vector<float> data;
    double timestamp;
};

std::vector<float> interpolateData(const PartialIMUData& data1, const PartialIMUData& data2, double timestamp);

enum class IMUInterpolationResult
{
    FOUND,
    TIMESTAMP_TOO_EARLY,    // timestamp is before all data and must be skipped.
    NOT_AVAILABLE_YET       // IMU data for this timestamp will arrive later.
};
// Interpolates from a *sorted* array using the nearest two data points.
std::pair<std::vector<float>, IMUInterpolationResult>
interpolateDataFromArray(const std::vector<PartialIMUData>& array, double timestamp);

// Live interpolation of unsynchronized acc/gyr data to image timestamps; IMU data may arrive after the image.
class IMUInterpolator
{
public:
    // Keeps a reference to frameContainer, where IMU data and images are sent.
    IMUInterpolator(FrameContainer& frameContainer);

    void addAccData(std::vector<float> data, double timestamp);
    void addGyrData(std::vector<float> data, double timestamp);
    
    void pruneByTime(std::vector<PartialIMUData>& arr,
                               double nowTs,
                               double keepSec,
                               double protectedUntilTs);

    // Forwarded to frameContainer once its IMU data has arrived.
    void addImage(std::unique_ptr<dso::ImageAndExposure> image,
              std::unique_ptr<dso::ImageAndExposure> depthImage,
              double timestamp);

    void addImagePerCam(
        std::vector<std::unique_ptr<dso::ImageAndExposure>> images,
        std::vector<std::unique_ptr<dso::ImageAndExposure>> depthImages,
        std::vector<cv::Mat> cv_color_imgs,
        double timestamp);

    void setImuHistorySec(double s) { imuHistorySec = std::max(1.0, s); }
    void protectHistoryUntil(double minTs) 
    {
        std::lock_guard<std::mutex> lk(mutex);
        protectedUntilTs = std::min(protectedUntilTs, minTs);
    }

    void clearProtection() 
    {
        std::lock_guard<std::mutex> lk(mutex);
        protectedUntilTs =  std::numeric_limits<double>::infinity();
    }

private:

    FrameContainer& frameContainer;

    // Protects all methods.
    std::mutex mutex;

    std::vector<PartialIMUData> accData;
    std::vector<PartialIMUData> gyrData;

    // One entry per gyr sample and image; missing acc/gyr values are filled by interpolation.
    std::deque<IMUDataDuringInterpolation> output;

    double lastAccTimestamp = 0.0;
    double lastGyrTimestamp = 0.0;

    double imuHistorySec = 5.0; // seconds
    double protectedUntilTs = -std::numeric_limits<double>::infinity();

    // Requires mutex to be held.
    void insertAccDataIfNecessary();
    // Requires mutex to be held.
    void insertGyrDataIfNecessary();

    // Requires mutex to be held.
    void trySendingImages();

    // Images waiting for their IMU data.
    std::deque<Frame> imagesInProcess;

    static constexpr int maxIMUQueueSize = 30;

};
}

#endif
