#include "FrameIngestor.h"

#include <ros/ros.h>
#include <sensor_msgs/image_encodings.h>
#include "cv_bridge/cv_bridge.h"

#include <iomanip>

namespace oddeye
{

constexpr double FrameIngestor::TS_EPS;

FrameIngestor::FrameIngestor(const OddEyeSettings& settings, const CameraRig& rig,
                             dmvio::IMUInterpolator& imuInt, ThermalNormalizer& thermalNorm)
    : settings_(settings), rig_(rig), imuInt_(imuInt), thermalNorm_(thermalNorm)
{
}

double FrameIngestor::stampOf(const sensor_msgs::ImageConstPtr& msg) const
{
    return convertStamp(msg->header.stamp) + settings_.timeshift;
}

bool FrameIngestor::isMonotonicAndUpdate(double ts)
{
    double last = lastEnqueuedTs_.load(std::memory_order_relaxed);
    const double eps = 1e-6;
    if (ts <= last + eps) return false;
    lastEnqueuedTs_.store(ts, std::memory_order_relaxed);
    return true;
}

void FrameIngestor::ingestRgbMono(const sensor_msgs::ImageConstPtr& rgb_msg, double stamp)
{
    cv_bridge::CvImageConstPtr cv_ptr =
        cv_bridge::toCvCopy(rgb_msg, sensor_msgs::image_encodings::MONO8);

    const cv::Mat& gray = cv_ptr->image;

    dso::MinimalImageB minImg(gray.cols, gray.rows, gray.data);
    std::vector<std::unique_ptr<dso::ImageAndExposure>> undistMono;
    undistMono.emplace_back(
        rig_.undistorter(dso::RGB)->undistort<unsigned char>(&minImg, 1.0, stamp, 1.0f));

    std::vector<std::unique_ptr<dso::ImageAndExposure>> undistStereo;
    std::vector<cv::Mat> cv_imgs;
    cv_imgs.push_back(gray.clone());

    imuInt_.addImagePerCam(std::move(undistMono),
                              std::move(undistStereo),
                              std::move(cv_imgs),
                              stamp);

    lastEnqueuedTs_.store(stamp, std::memory_order_relaxed);
}

// RGB with the last thermal frame keeps numCameras=2 during a NUC; both use the RGB stamp.
void FrameIngestor::ingestRgbWithFrozenThermal(const sensor_msgs::ImageConstPtr& rgb_msg,
                                              const sensor_msgs::ImageConstPtr& frozen_thermal,
                                              double stamp)
{
    if(!rig_.stereoReady() || !frozen_thermal)
    {
        // Fallback: treat as mono if no thermal cached or not ready.
        ingestRgbMono(rgb_msg, stamp);
        return;
    }
    cv_bridge::CvImageConstPtr cv_ptr_rgb = cv_bridge::toCvCopy(rgb_msg, sensor_msgs::image_encodings::MONO8);
    cv::Mat rawRGB = cv_ptr_rgb->image;

    cv_bridge::CvImageConstPtr cv_ptr_thm = cv_bridge::toCvCopy(frozen_thermal, sensor_msgs::image_encodings::MONO16);
    cv::Mat rawThm16 = cv_ptr_thm->image;
    if(rawRGB.empty() || rawThm16.empty()) { ingestRgbMono(rgb_msg, stamp); return; }

    // Rectify with the existing stereo calibration.
    cv::Mat rectRGB, rectThm16;
    rig_.stereoRectifier().rectify(rawRGB, rawThm16, rectRGB, rectThm16);

    cv::Mat rectThm16_scaled;
    rectThm16.convertTo(rectThm16_scaled, CV_16U, 1.0);

    std::vector<std::unique_ptr<dso::ImageAndExposure>> undistMono;
    std::vector<std::unique_ptr<dso::ImageAndExposure>> undistStereo;
    std::vector<cv::Mat> cv_imgs;

    cv_imgs.push_back(rectRGB.clone());
    dso::MinimalImageB rgbMin(rectRGB.cols, rectRGB.rows, rectRGB.data);
    undistMono.emplace_back(rig_.undistorter(dso::RGB)->undistort<unsigned char>(&rgbMin, 1.0, stamp, 1.0f));

    cv::Mat thmU8 = thermalNorm_.toU8(rectThm16);
    cv_imgs.push_back(thmU8.clone());

    dso::MinimalImageB16 thmMin(rectThm16_scaled.cols, rectThm16_scaled.rows, reinterpret_cast<unsigned short*>(rectThm16_scaled.data));
    undistStereo.emplace_back(rig_.undistorter(dso::THERMAL)->undistort<unsigned short>(&thmMin, 1.0, stamp, 1.0f));

    imuInt_.addImagePerCam(std::move(undistMono), std::move(undistStereo), std::move(cv_imgs), stamp);
    lastEnqueuedTs_.store(stamp, std::memory_order_relaxed);
}

void FrameIngestor::processImages(const std::vector<sensor_msgs::ImageConstPtr>& msgs)
{
    if (msgs.empty()) return;

    double stamp = stampOf(msgs[0]);

    if (!isMonotonicAndUpdate(stamp)) {
        ROS_ERROR_STREAM("[DROP-OLD] stereo/mono ts=" << std::setprecision(18)
                          << stamp << " <= last " << lastEnqueuedTs_.load());
        return;
    }

    std::vector<std::unique_ptr<dso::ImageAndExposure>> undistMono;
    std::vector<std::unique_ptr<dso::ImageAndExposure>> undistStereo;
    std::vector<cv::Mat> cv_imgs;

    // RGB mono
    if (dso::setting_cameraMode == dso::MODE_MONO_RGB)
    {
        const auto& msg = msgs[0];
        const std::string& enc = msg->encoding;

        if (enc == sensor_msgs::image_encodings::MONO8 ||
            enc == sensor_msgs::image_encodings::BGR8 ||
            enc == sensor_msgs::image_encodings::RGB8)
        {
            cv_bridge::CvImageConstPtr cv_ptr =
                cv_bridge::toCvCopy(msg,
                    (enc == sensor_msgs::image_encodings::BGR8) ?
                        sensor_msgs::image_encodings::BGR8 :
                        sensor_msgs::image_encodings::MONO8);

            cv::Mat gray;
            if (enc == sensor_msgs::image_encodings::BGR8)
            {
                cv::cvtColor(cv_ptr->image, gray, cv::COLOR_BGR2GRAY);
                cv_imgs.push_back(cv_ptr->image.clone());
            }
            else
                gray = cv_ptr->image;

            dso::MinimalImageB minImg(gray.cols, gray.rows, gray.data);
            std::unique_ptr<dso::ImageAndExposure> uImg(rig_.undistorter(0)->undistort<unsigned char>(&minImg, 1.0, stamp, 1.0f));
            undistMono.push_back(std::move(uImg));
        }
    }

    // Thermal mono (14bit)
    else if (dso::setting_cameraMode == dso::MODE_MONO_THERMAL)
    {
        const auto& msg = msgs[0];
        const std::string& enc = msg->encoding;

        if (enc == sensor_msgs::image_encodings::MONO16 ||
            enc == sensor_msgs::image_encodings::TYPE_16UC1)
        {
            cv_bridge::CvImageConstPtr cv_ptr =
                cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO16);

            const cv::Mat raw_u16 = cv_ptr->image;

            dso::MinimalImageB16 minThermal( raw_u16.cols, raw_u16.rows, reinterpret_cast<unsigned short*>(raw_u16.data));

            std::unique_ptr<dso::ImageAndExposure> uTherm(rig_.undistorter(0)->undistort<unsigned short>(&minThermal, 1.0, stamp, 1.0f));
            undistMono.push_back(std::move(uTherm));

            double minVal, maxVal;
            cv::minMaxLoc(raw_u16, &minVal, &maxVal);
            if (maxVal - minVal < 1e-3) maxVal = minVal + 1.0;

            cv::Mat raw_u8;
            raw_u16.convertTo(raw_u8, CV_8U, 255.0 / (maxVal - minVal), -minVal * 255.0 / (maxVal - minVal));

            dso::MinimalImageB minThermal8( raw_u8.cols, raw_u8.rows, raw_u8.data);

            cv_imgs.push_back(raw_u8.clone());
        }
    }

    // RGB + thermal stereo
    else if (dso::setting_cameraMode == dso::MODE_ODD_EYE)
    {
        cv::Mat rawRGB, rawThm16;

        for(const auto& msg : msgs)
        {
            if(msg->encoding == sensor_msgs::image_encodings::MONO8 ||
               msg->encoding == sensor_msgs::image_encodings::BGR8 ||
               msg->encoding == sensor_msgs::image_encodings::RGB8)
            {
                cv_bridge::CvImageConstPtr cv_ptr =
                    cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO8);
                rawRGB = cv_ptr->image;
            }
            else if(msg->encoding == sensor_msgs::image_encodings::MONO16)
            {
                cv_bridge::CvImageConstPtr cv_ptr =
                    cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO16);
                rawThm16 = cv_ptr->image;
            }
        }

        if(rawRGB.empty() || rawThm16.empty() || !rig_.stereoReady()) return;

        cv::Mat rectRGB, rectThm16;
        rig_.stereoRectifier().rectify(rawRGB, rawThm16, rectRGB, rectThm16);

        cv::Mat rectThm16_scaled;
        rectThm16.convertTo(rectThm16_scaled, CV_16U, 1.0);

        cv_imgs.push_back(rectRGB.clone());
        dso::MinimalImageB rgbMin(rectRGB.cols, rectRGB.rows, rectRGB.data);
        undistMono.emplace_back( rig_.undistorter(dso::RGB)->undistort<unsigned char>(&rgbMin, 1.0, stamp, 1.0f));

        cv::Mat thmU8 = thermalNorm_.toU8(rectThm16);
        cv_imgs.push_back(thmU8.clone());

        dso::MinimalImageB16 thmMin(rectThm16.cols, rectThm16.rows, reinterpret_cast<unsigned short*>(rectThm16.data));
        undistStereo.emplace_back(rig_.undistorter(dso::THERMAL)->undistort<unsigned short>(&thmMin, 1.0, stamp, 1.0f));
    }
    // RGB + RGB stereo
    else if (dso::setting_cameraMode == dso::MODE_RGB_STEREO)
    {
        if (msgs.size() < 2) return;

        auto toGray8 = [](const sensor_msgs::ImageConstPtr& msg, cv::Mat& gray) -> bool
        {
            const std::string& enc = msg->encoding;
            if (enc != sensor_msgs::image_encodings::MONO8 &&
                enc != sensor_msgs::image_encodings::BGR8 &&
                enc != sensor_msgs::image_encodings::RGB8)
            {
                ROS_WARN_STREAM_THROTTLE(1.0, "[Stereo RGB] unsupported image encoding: " << enc);
                return false;
            }

            cv_bridge::CvImageConstPtr cv_ptr =
                cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO8);
            gray = cv_ptr->image;
            return !gray.empty();
        };

        cv::Mat leftGray, rightGray;
        if (!toGray8(msgs[0], leftGray) || !toGray8(msgs[1], rightGray)) return;

        dso::MinimalImageB leftMin(leftGray.cols, leftGray.rows, leftGray.data);
        std::unique_ptr<dso::ImageAndExposure> leftUndist(
            rig_.undistorter(dso::RGB)->undistort<unsigned char>(&leftMin, 1.0, stamp, 1.0f));

        dso::MinimalImageB rightMin(rightGray.cols, rightGray.rows, rightGray.data);
        std::unique_ptr<dso::ImageAndExposure> rightUndist(
            rig_.undistorter(dso::THERMAL)->undistort<unsigned char>(&rightMin, 1.0, stamp, 1.0f));

        auto undistToGray8 = [](const dso::ImageAndExposure& img) -> cv::Mat
        {
            cv::Mat f(img.h, img.w, CV_32F, const_cast<float*>(img.image));
            cv::Mat u8;
            f.convertTo(u8, CV_8U);
            return u8;
        };

        // RoMa matches must use the undistorted/cropped HCalib coordinates, otherwise stereo depth is biased.
        cv_imgs.push_back(undistToGray8(*leftUndist));
        cv_imgs.push_back(undistToGray8(*rightUndist));

        undistMono.emplace_back(std::move(leftUndist));
        undistStereo.emplace_back(std::move(rightUndist));
    }

    imuInt_.addImagePerCam(std::move(undistMono),std::move(undistStereo),std::move(cv_imgs),stamp);
}

}
