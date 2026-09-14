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

#include "IMUSettings.h"
#include "util/settings.h"
#include "yaml-cpp/yaml.h"
#include <iostream>
#include <fstream>

using namespace dmvio;

IMUCalibration::IMUCalibration()
{
    initDefault();
}

// Directly pass the camchain.yaml (EuRoC format).
IMUCalibration::IMUCalibration(std::string settingsFilename)
{
    initDefault();

    loadFromFile(settingsFilename);
}

void IMUCalibration::initDefault()
{
    // Defaults are for EuRoC.
    Eigen::Matrix3d m;
    Eigen::Vector3d p;
    m << 0.0148655429818, -0.999880929698, 0.00414029679422,
            0.999557249008, 0.0149672133247, 0.025715529948,
            -0.0257744366974, 0.00375618835797, 0.999660727178;
    p << -0.0216401454975, -0.064676986768, 0.00981073058949;

    Sophus::SE3d imu_cam(m, p);
    T_cam_imu = imu_cam.inverse();
}

void IMUCalibration::registerArgs(dmvio::SettingsUtil& set)
{
    set.registerArg("accelerometer_random_walk", sigma_between_b_a);
    set.registerArg("gyroscope_random_walk", sigma_between_b_g);
    set.registerArg("accelerometer_noise_density", accel_sigma);
    set.registerArg("gyroscope_noise_density", gyro_sigma);
    set.registerArg("integration_sigma", integration_sigma);
}

int parseIMUIndex(const std::string &camName)
{
    size_t pos = camName.find("cam_");

    if(pos != 0)
    {
        throw std::runtime_error("Invalid camera name (must start with 'cam_'): " + camName);
    }

    std::string numStr = camName.substr(4);

    if(numStr.empty())
    {
        throw std::runtime_error("No index number after 'cam_': " + camName);
    }

    return std::stoi(numStr);
}

void IMUCalibration::loadFromFileReordered(const std::string &settingsFilename,
                                           const std::vector<std::string> cameraList)
{
    if (settingsFilename.empty())
        return;

    std::cout << "Loading IMU parameter file (reordered) at: " << settingsFilename << std::endl;

    YAML::Node file = YAML::LoadFile(settingsFilename);
    if(!file)
    {
        throw std::runtime_error("Could not open or parse YAML file: " + settingsFilename);
    }

    int numCams = (int)cameraList.size();

    T_cam_imu_perCam.clear();
    T_cam_imu_perCam.resize(numCams);

    dso::T_cam_ref.clear();
    dso::T_cam_ref.resize(numCams);

    dso::T_ref_cam.clear();
    dso::T_ref_cam.resize(numCams);

    for(int i = 0; i < numCams; i++)
    {
        int realIndex = parseIMUIndex(cameraList[i]); 

        YAML::Node camNode = file["cam" + std::to_string(realIndex)];
        if(!camNode)
        {
            throw std::runtime_error("YAML: cannot find 'cam" 
                                     + std::to_string(realIndex)
                                     + "' in file " + settingsFilename);
        }

        if(!camNode["T_cam_imu"])
        {
            throw std::runtime_error("No 'T_cam_imu' field in 'cam" 
                                     + std::to_string(realIndex) + "'");
        }

        auto tvec = camNode["T_cam_imu"].as<std::vector<std::vector<double>>>();
        if(tvec.size() != 4 || tvec[0].size() != 4)
        {
            throw std::runtime_error("T_cam_imu must be a 4x4 array in 'cam" 
                                     + std::to_string(realIndex) + "'");
        }

        Eigen::Matrix4d matrix = Eigen::Matrix4d::Zero();
        for(int r=0; r<4; r++)
        {
            for(int c=0; c<4; c++)
            {
                matrix(r,c) = tvec[r][c];
            }
        }
        Sophus::SE3d T_cam_imu_single(matrix);

        T_cam_imu_perCam[i] = T_cam_imu_single;
        std::cout << "T_cam_imu_perCam[" << i << "]:\n" << T_cam_imu_perCam[i].matrix() << std::endl;

        if (i == 0)
            T_cam_imu = T_cam_imu_single;

        dso::T_cam_ref[i] = T_cam_imu_single * T_cam_imu_perCam[0].inverse();
        dso::T_ref_cam[i] = dso::T_cam_ref[i].inverse();
    }

    dso::T_cam_ref_Adj_T.clear();
    dso::T_ref_cam_Adj.clear();

    for (int cam_id = 0; cam_id < numCams; cam_id++)
    {
        if(cam_id == dso::RGB)
        {
            dso::T_cam_ref_Adj_T.push_back(dso::Mat66f::Identity());
            dso::T_ref_cam_Adj.push_back(dso::Mat66f::Identity());
        }
        else
        {
            dso::T_cam_ref_Adj_T.push_back(dso::T_cam_ref[cam_id].Adj().cast<float>().transpose());
            dso::T_ref_cam_Adj.push_back(dso::T_ref_cam[cam_id].Adj().cast<float>());
        }
    }

    std::cout << "Finished loadFromFileReordered with " << numCams << " cameras.\n";
}

void IMUCalibration::loadFromFile(const std::string& settingsFilename)
{
    if (settingsFilename.empty())
        return;

    std::cout << "Loading IMU parameter file at: " << settingsFilename << std::endl;

    for (int cam_id = 0; cam_id < dso::setting_numCams; cam_id++)
    {
        YAML::Node config = YAML::LoadFile(settingsFilename)["cam" + std::to_string(cam_id)];
        auto theVector = config["T_cam_imu"].as<std::vector<std::vector<double>>>();

        Eigen::Matrix4d matrix = Eigen::Matrix4d::Zero();
        for (int x = 0; x < 4; ++x)
            for (int y = 0; y < 4; ++y)
                matrix(x, y) = theVector[x][y];

        Sophus::SE3d T_cam_imu_single(matrix);
        T_cam_imu_perCam.push_back(T_cam_imu_single);

        // Relative to the reference camera (cam0 = RGB).
        dso::T_cam_ref.push_back(T_cam_imu_single * T_cam_imu_perCam[dso::RGB].inverse());
        dso::T_ref_cam.push_back(dso::T_cam_ref[cam_id].inverse());

        if (cam_id == 0)
            T_cam_imu = T_cam_imu_single;

        if (config["accelerometer_random_walk"] || config["gyroscope_random_walk"] ||
            config["accelerometer_noise_density"] || config["gyroscope_noise_density"])
        {
            std::cerr << "WARNING: Passing IMU noise values via camchain.yaml is deprecated. "
                         "Use the settings file or command-line parameters." << std::endl;
        }
    }

    for (int cam_id = 0; cam_id < dso::setting_numCams; cam_id++)
    {
        if(cam_id==dso::RGB)
        {
            dso::T_cam_ref_Adj_T.push_back(dso::Mat66f::Identity());
            dso::T_ref_cam_Adj.push_back(dso::Mat66f::Identity());
        }
        else
        {
            dso::T_cam_ref_Adj_T.push_back(dso::T_cam_ref[cam_id].Adj().cast<float>().transpose());
            dso::T_ref_cam_Adj.push_back(dso::T_ref_cam[cam_id].Adj().cast<float>());
        }
    }
}

IMUCalibration::IMUCalibration(const Sophus::SE3d& tCamImu) : T_cam_imu(tCamImu)
{}

void IMUSettings::registerArgs(dmvio::SettingsUtil& set)
{
    set.registerArg("resultsPrefix", resultsPrefix);

    set.registerArg("maxTimeBetweenInitFrames", maxTimeBetweenInitFrames);

    set.registerArg("skipFirstKeyframe", skipFirstKeyframe);

    set.registerArg("setting_weightDSOCoarse", setting_weightDSOCoarse);
    set.registerArg("setting_weightDSOToGTSAM", setting_weightDSOToGTSAM);
    set.registerArg("maxFrameEnergyThreshold", maxFrameEnergyThreshold);

    set.registerArg("dynamicWeightRMSEThresh", dynamicWeightRMSEThresh);
    set.registerArg("updateDynamicWeightDuringOptimization", updateDynamicWeightDuringOptimization);

    set.registerArg("setting_scaleFixTH", setting_scaleFixTH);
    set.registerArg("generalScaleIntervalSize", generalScaleIntervalSize);

    set.registerArg("numMeasurementsGravityInit", numMeasurementsGravityInit);

    set.registerArg("setting_optScaleBA", setting_optScaleBA);
    set.registerArg("setting_imuMetricFrame", dso::setting_imuMetricFrame);

    set.registerArg("setting_optGravity", setting_optGravity);
    set.registerArg("setting_optIMUExtrinsics", setting_optIMUExtrinsics);

    set.registerArg("setting_prior_bias", setting_prior_bias);
    set.registerArg("setting_prior_velocity", setting_prior_velocity);
    transformPriors.registerArgs(set, "");
    set.registerArg("gravityDirectionFixZ", gravityDirectionFixZ);

    set.registerArg("alwaysCanBreakIMU", alwaysCanBreakIMU);

    set.registerArg("useScaleDiagonalHack", useScaleDiagonalHack);

    set.registerArg("fixKeyframeDuringCoarseTracking", fixKeyframeDuringCoarseTracking);
    set.registerArg("addVisualToCoarseGraphIfTrackingBad", addVisualToCoarseGraphIfTrackingBad);

    set.registerArg("baToCoarseRotVariance", baToCoarseRotVariance);
    set.registerArg("baToCoarsePoseVariance", baToCoarsePoseVariance);
    set.registerArg("baToCoarseVelVariance", baToCoarseVelVariance);
    set.registerArg("baToCoarseAccBiasVariance", baToCoarseAccBiasVariance);
    set.registerArg("baToCoarseGyrBiasVariance", baToCoarseGyrBiasVariance);

    set.registerArg("setting_transferCovToCoarse", setting_transferCovToCoarse);
    set.registerArg("transferCovToCoarseMultiplier", transferCovToCoarseMultiplier);

    set.registerArg("setting_visualOnlyAfterScaleFixing", setting_visualOnlyAfterScaleFixing);

    initSettings.registerArgs(set);
}
