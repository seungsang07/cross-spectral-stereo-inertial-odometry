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

#ifndef DMVIO_IMUSETTINGS_H
#define DMVIO_IMUSETTINGS_H

#include <Eigen/Core>
#include <sophus/se3.hpp>
#include <util/SettingsUtil.h>
#include <gtsam/inference/Ordering.h>
#include <GTSAMIntegration/PoseTransformation.h>
#include "IMUInitialization/IMUInitSettings.h"

namespace dmvio
{

// IMU settings; precedence: code defaults < settings.yaml < commandline.
class IMUSettings
{
public:
    void registerArgs(dmvio::SettingsUtil& set);

    std::string resultsPrefix = "";

    IMUInitSettings initSettings;
    double maxTimeBetweenInitFrames = 100000.0; // Maximum time between the first 2 frames for DSO.

    // Should not be set when the IMU initializer is active (unless disableVIOUntilFirstInit=false).
    bool skipFirstKeyframe = false;

    // Weights wrt DSO.
    double setting_weightDSOCoarse = 1.0 / 1000;
    double setting_weightDSOToGTSAM = 1.0 / 60000;
    float maxFrameEnergyThreshold = 5000;

    double dynamicWeightRMSEThresh = 8.0;
    bool updateDynamicWeightDuringOptimization = true;

    // Fix the scale when it changes less than this over generalScaleIntervalSize optimizations (0 disables).
    double setting_scaleFixTH = 0;
    int generalScaleIntervalSize = 60;

    int numMeasurementsGravityInit = 40;
    
    bool setting_optScaleBA = true;
    bool setting_optGravity = true;
    bool setting_optIMUExtrinsics = false;

    bool setting_prior_bias = false; // Only relevant if disableVIOUntilFirstInit=false
    bool setting_prior_velocity = false; // Only relevant if disableVIOUntilFirstInit=false
    IMUTransformPriorSettings transformPriors;
    bool gravityDirectionFixZ = true; // yaw is not observable

    bool alwaysCanBreakIMU = false;

    bool useScaleDiagonalHack = false; // Helps when the initial scale is very far from optimum.

    bool fixKeyframeDuringCoarseTracking = true;
    bool addVisualToCoarseGraphIfTrackingBad = false;

    double baToCoarseRotVariance = 1.0;
    double baToCoarsePoseVariance = 1e-1;
    double baToCoarseVelVariance = 1e-1;
    double baToCoarseAccBiasVariance = 1000.0;
    double baToCoarseGyrBiasVariance = 5e-2;

    bool setting_transferCovToCoarse = true; // Transfer covariance from BA to tracking.
    double transferCovToCoarseMultiplier = 1.0;

    // Debug: visual-only after the scale is fixed; 1 also drops gtsamIntegration, 2 only removes the IMU extension.
    int setting_visualOnlyAfterScaleFixing = 0;
};

// IMU calibration; defaults are for EuRoC.
class IMUCalibration
{
public:
    IMUCalibration();

    IMUCalibration(std::string settingsFilename);
    IMUCalibration(const Sophus::SE3d& tCamImu);
    void loadFromFile(const std::string& settingsFilename);
    void loadFromFileReordered(const std::string &settingsFilename,
                                           const std::vector<std::string> cameraList);

    void registerArgs(dmvio::SettingsUtil& set);

    Sophus::SE3d T_cam_imu;
    
    std::vector<Sophus::SE3d> T_cam_imu_perCam;

    double sigma_between_b_a = 0.00447213;
    double sigma_between_b_g = 0.0014142;
    double accel_sigma = 0.316227;
    double gyro_sigma = 0.1;
    double integration_sigma = 0.316227;

    // Currently not read from settings.
    gtsam::Vector3 gravity = (gtsam::Vector(3) << 0, 0, -9.8082).finished();;

private:
    void initDefault();
};

}

#endif
