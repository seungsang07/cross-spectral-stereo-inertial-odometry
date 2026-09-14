/**
* This file is part of DM-VIO.
* The code in this file is in part based on code written by Vladyslav Usenko for the paper "Direct Visual-Inertial Odometry with Stereo Cameras".
*
* Copyright (c) 2022 Lukas von Stumberg <lukas dot stumberg at tum dot de>, Vladyslav Usenko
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

#ifndef DMVIO_COARSEIMULOGIC_H
#define DMVIO_COARSEIMULOGIC_H

#include "IMUTypes.h"
#include "IMUSettings.h"
#include "BAIMULogic.h"

#include <sophus/sophus.hpp>
#include <sophus/se3.hpp>
#include <gtsam/nonlinear/LinearContainerFactor.h>
#include <dso/util/NumType.h>

namespace dmvio
{
// Integrates IMU data into the coarse tracking by optimizing absolute IMU-frame poses with IMU factors.
class CoarseIMULogic
{
public:
    // Keeps references to imuCalibration and imuSettings; call initCoarseGraph before use.
    CoarseIMULogic(std::unique_ptr<PoseTransformation> transformBAToIMU,
                   boost::shared_ptr<gtsam::PreintegrationParams> preintegrationParams,
                   const IMUCalibration& imuCalibration,
                   IMUSettings& imuSettings);

    Sophus::SE3d initCoarseGraph(int keyframeId, std::unique_ptr<InformationBAToCoarse> informationBAToCoarse);

    // Returns the relative pose estimate; dontMargFrame (usually a prepared KF) is not marginalized.
    Sophus::SE3d addIMUData(const IMUData& imuData,
                            int frameId, double frameTimestamp,
                            int lastFrameId,
                            boost::shared_ptr<gtsam::PreintegratedImuMeasurements> additionalMeasurements = nullptr,
                            int dontMargFrame = -1);

    // b: 3 rotation, 3 translation (ref_to_frame), 2 affine; returns refToFrame and outputs incA, incB, incNorm.
    Sophus::SE3d computeCoarseUpdate(const dso::Mat88& H, const dso::Vec8& b, float extrapFac, float lambda,
                                     double& incA, double& incB, double& incNorm);

    void acceptCoarseUpdate();

    void addVisualToCoarseGraph(const dso::Mat88& H, const dso::Vec8& b, bool trackingIsGood);

    gtsam::imuBias::ConstantBias getBias(int frameId);
    gtsam::Vector3 getVelocity(int frameId);
    double getScale() const;

private:
    // Shared with parent IMUIntegration.
    IMUSettings& imuSettings;
    const IMUCalibration& imuCalibration;

    std::shared_ptr<PoseTransformation> transformBAToIMU;
    std::unique_ptr<PoseTransformation> transformIMUToDSOForCoarse;
    double scale = 1.0;

    boost::shared_ptr<gtsam::PreintegrationParams> preintegrationParams;

    boost::shared_ptr<gtsam::NonlinearFactorGraph> coarseGraph;
    boost::shared_ptr<gtsam::Values> coarseValues;

    gtsam::Key currentPoseKey, refPoseKey;

    gtsam::Ordering coarseOrdering;
    gtsam::Values::shared_ptr newCoarseValues;

    int currentKeyframeId = -1;
    bool firstCoarseInit = true;
};

}
#endif
