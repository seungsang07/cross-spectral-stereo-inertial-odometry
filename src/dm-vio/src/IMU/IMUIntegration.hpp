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

#ifndef IMUIntegration_hpp
#define IMUIntegration_hpp

#include <stdio.h>
#include <vector>
#include <Eigen/Eigenvalues>

#include "IMUTypes.h"
#include "IMUSettings.h"

#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/nonlinear/LinearContainerFactor.h>

#include <sophus/sophus.hpp>
#include <sophus/se3.hpp>

#include "dso/util/NumType.h"

#include "OptimizationBackend/EnergyFunctional.h"
#include "util/GTData.hpp"
#include "BAIMULogic.h"
#include <fstream>
#include <dso/util/FrameShell.h>

#include "CoarseIMULogic.h"
#include "IMUInitialization/IMUInitializer.h"

namespace dmvio
{

// Facade for IMU in DSO; keeps CoarseIMULogic and BAIMULogic consistent across threads in realtime mode.
class IMUIntegration : public PreintegrationProviderBA
{
public:
    // linearizeOperation is true in non-realtime mode; keeps a reference to imuSettings.
    IMUIntegration(dso::CalibHessian* HCalib, const IMUCalibration& imuCalibrationPassed,
                   IMUSettings& imuSettingsPassed, bool linearizeOperationPassed);

    ~IMUIntegration();

    bool isCoarseInitialized();

    // Returns the transformation from last keyframe to new keyframe.
    Sophus::SE3d initCoarseGraph();

    Sophus::SE3 addIMUData(const IMUData& imuData,
                           int frameId, double frameTimestamp, bool firstFrameAfterKFChange,
                           int lastFrameId, bool onlyForHint = false);

    void addIMUDataToBA(const IMUData& imuData);

    // b: 3 rotation, 3 translation (ref_to_frame), 2 affine; returns refToFrame and outputs incA, incB, incNorm.
    Sophus::SE3 computeCoarseUpdate(const dso::Mat88& H, const dso::Vec8& b, float extrapFac, float lambda,
                                    double& incA, double& incB, double& incNorm);

    void acceptCoarseUpdate();

    void addVisualToCoarseGraph(const dso::Mat88& H, const dso::Vec8& b, bool trackingIsGood);

    void finishCoarseTracking(const dso::FrameShell& frameShell, bool willBecomeKeyframe);

    // Frame will probably become a KF (do not marginalize it); also resets the BA preintegration.
    void prepareKeyframe(int frameId);

    virtual const gtsam::PreintegratedImuMeasurements& getPreintegratedMeasurements(int keyframeId) override;

    bool isPreparedKFCreated() const;

    int getPreparedKeyframe() const;

    void keyframeCreated(int frameId);

    void skipPreparedKeyframe();

    // Called right after BA, the former outside and the latter inside the coarse tracking ref mutex.
    void postOptimization(int keyframeId);
    // Returns true if this BA used IMU data (iff the next coarse tracking will).
    bool finishKeyframeOptimization(int keyframeId);

    // May be called after the tracking reference has already changed.
    void finishKeyframeOperations(int keyframeId);

    Sophus::SE3 TS_cam_imu;

    // Non-RT mode only (not thread safe).
    void setGTData(dmvio::GTData* gtData, int frameId);

    IMUSettings& getImuSettings() const;

    // Caps the energy threshold so extremely bad points cannot enter the optimization.
    void newFrameEnergyTH(float& energyThreshold);

    const std::unique_ptr<BAGTSAMIntegration>& getBAGTSAMIntegration() const;

    // Only call from the BA thread.
    TransformDSOToIMU& getTransformDSOToIMU();
    // Can be called from any thread.
    double getCoarseScale();

private:
    IMUCalibration imuCalibration;
    IMUSettings& imuSettings;

    bool linearizeOperation;

    boost::shared_ptr<gtsam::PreintegrationParams> preintegrationParams;

    boost::shared_ptr<gtsam::PreintegratedImuMeasurements> preintegratedBA, preintegratedBACurr, preintegratedForNextCoarse;

    int preparedKeyframe;
    gtsam::Vector3 preparedCoarseVel;
    bool preparedKFCreated;

    // Changed only in the coarse tracker's thread.
    bool imuDataPreintegrated = false;

    IMUData lastIMUData;

    std::shared_ptr<BAIMULogic> baLogic;
    std::unique_ptr<CoarseIMULogic> coarseLogic;
    std::unique_ptr<BAGTSAMIntegration> baGTSAMIntegration;
    gtsam::imuBias::ConstantBias latestBias;

    std::unique_ptr<IMUInitializer> imuInitializer;

    std::unique_ptr<InformationBAToCoarse> informationBAToCoarse;

    bool baInitialized = false;
    bool coarseInitialized = false;
    bool initializedBeforePostOptimization = false;

    float lastDSOEnergyTH;
};

}

#endif

