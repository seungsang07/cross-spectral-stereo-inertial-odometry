#include "CameraRig.h"

#include <cctype>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace oddeye
{

namespace
{

// Distortion model name on the first line of a dso calib file, or empty for the unnamed format.
std::string readCalibModel(const std::string& calibFile)
{
    std::ifstream f(calibFile);
    std::string line;
    if(!f.good() || !std::getline(f, line))
        throw std::runtime_error("Cannot read camera calibration file: " + calibFile);

    std::string first;
    std::istringstream(line) >> first;
    if(!first.empty() && std::isalpha(static_cast<unsigned char>(first[0])))
        return first;
    return "";
}

// OpenCV intrinsics from the undistorter's original calibration file (before rectification).
void cvIntrinsicsOf(const dso::Undistort& undist, const std::string& calibFile,
                    cv::Mat& K, cv::Mat& D)
{
    const dso::VecX pars = undist.getOriginalParameter();
    const std::string model = readCalibModel(calibFile);

    // dso reads eight unnamed numbers as RadTan; five with a zero last one as a pinhole.
    const bool radTan  = pars.size() == 8 && (model.empty() || model == "RadTan");
    const bool pinhole = pars.size() == 5 && (model.empty() || model == "Pinhole") && pars[4] == 0.0;
    if(!radTan && !pinhole)
        throw std::runtime_error(
            "Odd-eye stereo rectification needs a RadTan or distortion-free pinhole calibration, but "
            + calibFile + " uses the '" + (model.empty() ? std::string("legacy") : model) + "' model.");

    K = (cv::Mat_<double>(3, 3) << pars[0], 0.0, pars[2],
                                   0.0, pars[1], pars[3],
                                   0.0, 0.0, 1.0);
    D = cv::Mat::zeros(1, 4, CV_64F);
    if(radTan)
        D = (cv::Mat_<double>(1, 4) << pars[4], pars[5], pars[6], pars[7]);
}

}

int parseCamIndex(const std::string& camName)
{
    size_t pos = camName.find("cam_");
    if(pos != 0)
        throw std::runtime_error("Invalid camera name (must start with 'cam_'): " + camName);

    std::string numStr = camName.substr(4);
    if(numStr.empty())
        throw std::runtime_error("No index number after 'cam_': " + camName);

    return std::stoi(numStr);
}

void CameraRig::buildUndistorters(const OddEyeSettings& settings)
{
    for (int i = 0; i < dso::setting_numCams; i++)
    {
        std::cout << "cameraList[i]: " << settings.cameraList[i] << std::endl;
        int realIndex = parseCamIndex(settings.cameraList[i]);

        undistorters_[i].reset(
            dso::Undistort::getUndistorterForFile(
                settings.mainSettings.calib_cam[realIndex],
                settings.mainSettings.gammaCalib,
                settings.mainSettings.vignette
            )
        );
    }
}

void CameraRig::buildStereoRectifier(const OddEyeSettings& settings)
{
    if (dso::setting_cameraMode != dso::MODE_ODD_EYE)
        return;

    if (dso::setting_numCams < 2)
        throw std::runtime_error("Odd-eye mode (camera_mode 2) needs two entries in Camera_list.");

    // Intrinsics and image size come from the per-camera calibration files.
    const auto calibFileOf = [&settings](int i) {
        return settings.mainSettings.calib_cam[parseCamIndex(settings.cameraList[i])];
    };

    cvIntrinsicsOf(*undistorters_[dso::RGB],     calibFileOf(dso::RGB),
                   stereoRect_.K1, stereoRect_.D1);
    cvIntrinsicsOf(*undistorters_[dso::THERMAL], calibFileOf(dso::THERMAL),
                   stereoRect_.K2, stereoRect_.D2);

    // Maps apply to raw images, so both cameras must share the calibration resolution.
    const Eigen::Vector2i sizeRGB = undistorters_[dso::RGB]->getOriginalSize();
    const Eigen::Vector2i sizeThm = undistorters_[dso::THERMAL]->getOriginalSize();
    if (sizeRGB != sizeThm)
        throw std::runtime_error("Odd-eye stereo rectification needs both cameras at the same input "
                                 "resolution, but the calibration files disagree.");
    stereoRect_.imgSize = cv::Size(sizeRGB[0], sizeRGB[1]);

    // cam0 -> cam1 = T_cam1_imu * T_imu_cam0, taken before buildCameraGeometry() overwrites it.
    const auto& T_cam_imu_perCam = settings.imuCalibration.T_cam_imu_perCam;
    if ((int) T_cam_imu_perCam.size() < 2)
        throw std::runtime_error("Odd-eye mode needs the camchain (imuCalib=...) for the RGB/thermal "
                                 "extrinsics, but no per-camera T_cam_imu was loaded.");

    const Sophus::SE3d T_thm_rgb = T_cam_imu_perCam[dso::THERMAL] * T_cam_imu_perCam[dso::RGB].inverse();
    const Eigen::Matrix3d R = T_thm_rgb.rotationMatrix();
    const Eigen::Vector3d t = T_thm_rgb.translation();

    stereoRect_.R = (cv::Mat_<double>(3, 3) << R(0,0), R(0,1), R(0,2),
                                               R(1,0), R(1,1), R(1,2),
                                               R(2,0), R(2,1), R(2,2));
    stereoRect_.T = (cv::Mat_<double>(3, 1) << t[0], t[1], t[2]);

    std::cout << "[RECT] K1=" << stereoRect_.K1.reshape(1, 1) << " D1=" << stereoRect_.D1 << "\n"
              << "[RECT] K2=" << stereoRect_.K2.reshape(1, 1) << " D2=" << stereoRect_.D2 << "\n"
              << "[RECT] size=" << stereoRect_.imgSize
              << ", T_thm_rgb.t=" << t.transpose() << std::endl;

    stereoRect_.init();
    stereoReady_ = true;
}

void CameraRig::buildCameraGeometry(const ros::Duration& nucTimeout)
{
    K_cam_.clear();
    fx_rect_ = 0.0f;
    Tx_ = 0.0f;
    B_m_ = 0.0f;
    bf0_ = 0.0f;

    if (dso::setting_cameraMode == dso::MODE_ODD_EYE && stereoReady_ && dso::setting_numCams >= 2)
    {
        cv::Mat P1 = stereoRect_.P1;
        cv::Mat P2 = stereoRect_.P2;

        dso::Mat33f KrectRGB, KrectThm;
        KrectRGB <<
            (float)P1.at<double>(0,0), 0.f, (float)P1.at<double>(0,2),
            0.f, (float)P1.at<double>(1,1), (float)P1.at<double>(1,2),
            0.f, 0.f, 1.f;
        KrectThm <<
            (float)P2.at<double>(0,0), 0.f, (float)P2.at<double>(0,2),
            0.f, (float)P2.at<double>(1,1), (float)P2.at<double>(1,2),
            0.f, 0.f, 1.f;

        K_cam_.push_back(KrectRGB);
        K_cam_.push_back(KrectThm);

        fx_rect_ = static_cast<float>(P1.at<double>(0,0));
        Tx_ = static_cast<float>(P2.at<double>(0,3)); // P2(0,3) = -fx * baseline
        B_m_ = (std::abs(fx_rect_) > 1e-9f) ? -Tx_ / fx_rect_ : 0.0f;  // [m]
        bf0_ = fx_rect_ * B_m_;
    }
    else
    {
        // Mono or stereo not ready: use undistorters' K
        for (int i = 0; i < dso::setting_numCams; i++)
            K_cam_.push_back(undistorters_[i]->getK().cast<float>());
    }

    std::cout << "NUC timeout: " << nucTimeout.toSec() * 1e3 << " ms" << std::endl;

    // Stereo RGB uses camchain extrinsics; odd-eye overrides the second camera as images are rectified.
    if ((int)dso::T_cam_ref.size() != dso::setting_numCams || (int)dso::T_ref_cam.size() != dso::setting_numCams)
    {
        dso::T_cam_ref.assign(dso::setting_numCams, dso::SE3(dso::Mat33::Identity(), dso::Vec3::Zero()));
        dso::T_ref_cam.assign(dso::setting_numCams, dso::SE3(dso::Mat33::Identity(), dso::Vec3::Zero()));
    }

    dso::T_cam_ref[dso::RGB] = dso::SE3(dso::Mat33::Identity(), dso::Vec3::Zero());
    dso::T_ref_cam[dso::RGB] = dso::SE3(dso::Mat33::Identity(), dso::Vec3::Zero());

    if (dso::setting_cameraMode == dso::MODE_ODD_EYE && stereoReady_ && dso::setting_numCams >= 2)
    {
        double tx_rect = 0.0;
        if (std::abs(fx_rect_) > 1e-9f) tx_rect = static_cast<double>(Tx_) / static_cast<double>(fx_rect_);

        dso::T_cam_ref[dso::THERMAL] = dso::SE3(dso::Mat33::Identity(), dso::Vec3(tx_rect, 0.0, 0.0));
        dso::T_ref_cam[dso::THERMAL] = dso::T_cam_ref[dso::THERMAL].inverse();

        const double tx_rect_dbg = (std::abs(fx_rect_) > 1e-9f) ? static_cast<double>(Tx_)/static_cast<double>(fx_rect_) : 0.0;
        std::cout << std::fixed
                  << "[RECT] fx=" << fx_rect_
                  << ", B=" << B_m_
                  << " m, tx_rect=" << tx_rect_dbg
                  << " m, T_cam_ref[THERMAL].t = " << dso::T_cam_ref[dso::THERMAL].translation().transpose()
                  << std::endl;
    }

    // Precompute the adjoints the optimizer reads per residual.
    dso::T_cam_ref_Adj_T.clear();
    dso::T_ref_cam_Adj.clear();
    for (int cam_id = 0; cam_id < dso::setting_numCams; ++cam_id)
    {
        dso::T_cam_ref_Adj_T.push_back(dso::T_cam_ref[cam_id].Adj().cast<float>().transpose());
        dso::T_ref_cam_Adj.push_back(dso::T_ref_cam[cam_id].Adj().cast<float>());
    }
}

void CameraRig::publishGlobalCalib() const
{
    std::vector<int> ws, hs;
    for (int i = 0; i < dso::setting_numCams; i++)
    {
        ws.push_back((int)undistorters_[i]->getSize()[0]);
        hs.push_back((int)undistorters_[i]->getSize()[1]);
    }
    dso::setGlobalCalib(ws, hs, K_cam_, B_m_, dso::setting_numCams);
}

}
