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

#ifndef DMVIO_BAIMULOGIC_H
#define DMVIO_BAIMULOGIC_H

#include <util/GTData.hpp>
#include <GTSAMIntegration/PoseTransformationIMU.h>
#include "GTSAMIntegration/BAGTSAMIntegration.h"
#include "IMUTypes.h"
#include "IMUSettings.h"
#include "GTSAMIntegration/DelayedMarginalization.h"

namespace dmvio
{

// Information the coarse tracking needs from the previous BA when the KF changes.
struct InformationBAToCoarse
{
    double latestBAScale;
    gtsam::Vector3 latestBAVel;
    gtsam::imuBias::ConstantBias latestBABias;
    gtsam::Pose3 latestBAPose, latestBAPosePrevKeyframe;

    // Transforms poses from BA to IMU frame.
    std::shared_ptr<PoseTransformation> transformBAToIMU;
    // Transforms poses from IMU to coarse DSO poses.
    std::unique_ptr<PoseTransformation> transformIMUToDSOForCoarse;

    gtsam::LinearContainerFactor::shared_ptr priorFactor;
};

// Provides preintegrated BA data; handles DSO changing its mind about which frame becomes a KF.
class PreintegrationProviderBA
{
public:
    virtual const gtsam::PreintegratedImuMeasurements& getPreintegratedMeasurements(int keyframeId) = 0;
};

class IMUInitializer;

// Adds IMU factors, bias random walk and scale/gravity variables to the DSO BA.
class BAIMULogic : public BAExtension
{
public:
    // NO_IMU_GROUP: DSO factors, BIAS_AND_PRIOR_GROUP: bias random walk and priors, METRIC_GROUP: IMU factors.
    enum FactorGroups
    {
        NO_IMU_GROUP = 0, BIAS_AND_PRIOR_GROUP, METRIC_GROUP
    };

    // Keeps references to preintegrationProvider, imuCalibration, imuSettings and baIntegration.
    BAIMULogic(PreintegrationProviderBA* preintegrationProvider, BAGTSAMIntegration* baIntegration,
               const IMUCalibration& imuCalibration, IMUSettings& imuSettings);

    virtual void addFirstBAFrame(int keyframeId, BAGraphs* baGraphs, gtsam::Values::shared_ptr baValues) override;

    virtual void addKeyframe(BAGraphs* baGraphs, gtsam::Values::shared_ptr baValues, int keyframeId,
                             const Sophus::SE3d& keyframePose, std::vector<dso::EFFrame*>& frames) override;

    virtual void
    updateBAOrdering(std::vector<dso::EFFrame*>& frames, gtsam::Ordering* ordering, KeyDimMap& baDimMap) override;

    virtual void addKeysToMarginalize(int fullId, gtsam::FastVector<gtsam::Key>& keysToMarginalize) override;

    virtual void preSolve(gtsam::Matrix& HFull, gtsam::Vector& bFull, int dimensionDSOH) override;

    virtual bool
    postSolve(gtsam::Values::shared_ptr values, gtsam::Values::shared_ptr newValues, const gtsam::Vector& inc,
              const gtsam::Ordering& ordering, const KeyDimMap& baDimMap) override;

    virtual void acceptUpdate(gtsam::Values::shared_ptr values, gtsam::Values::shared_ptr newValues) override;

    // Take over the IMU initializer result; DSO variables in values are not replaced.
    void initFromIMUInit(const gtsam::Values& values, bool reinit, bool willReplaceGraph);

    // Called when all KF operations incl. marginalization finished; may be after the tracking ref changed.
    void finishKeyframeOperations(int keyframeId);

    // Called before finishKeyframeOptimization and a possible IMU init.
    void postOptimization(int keyframeId);

    // Called from the BA thread with coarseTrackerSwapMutex held, before the new KF becomes tracking ref.
    std::unique_ptr<InformationBAToCoarse> finishKeyframeOptimization(int keyframeId);

    void setNextBAVel(const gtsam::Vector3& velocity, int frameId);

    // Non-RT mode only: keeps a reference to the groundtruth data.
    void setCurrGtData(dmvio::GTData* currGtData, int frameId);

    // Only use inside the BA thread (race condition otherwise).
    std::shared_ptr<TransformDSOToIMU> getTransformDSOToIMU() const;

    double computeDynamicDSOWeight(double lastDSOEnergy, double lastRMSE, bool coarseTrackingWasGood);

private:
    bool addIMUVarsForKey(int keyframeId);

    BAGTSAMIntegration* baIntegration;
    PreintegrationProviderBA* preintegrationProvider;

    IMUSettings& imuSettings;
    const IMUCalibration& imuCalibration;

    // Transforms from DSO frame to metric IMU frame.
    std::shared_ptr<TransformDSOToIMU> transformDSOToIMU;

    // If positive, IMU integration is disabled starting from this KF id (debug).
    int disableFromKF = -1;
    int noIMUInOrderingUntilKFId = -1;

    bool optimizeTransform;
    // Pointers are shared with transformDSOToIMU.
    std::shared_ptr<bool> optimizeScalePtr, optimizeGravityPtr, optimizedIMUExtrinsicsPtr;
    bool& optimizeScale;
    bool& optimizeGravity;
    bool& optimizeIMUExtrinsics;

    int previousKeyframeId{-1};
    int currKeyframeId{-1};
    double firstBATimestamp{-1};

    int firstFrameId{-1};

    bool scaleFixed = false;
    double maxScaleInterval = 0.0, minScaleInterval = 1000;
    std::deque<std::pair<double, double> > scaleQueue;

    dmvio::GTData* currGTData = nullptr;
    int gtFrameId = -1;

    // Prior for CoarseIMULogic: BA graph marginalized down to the newest bias and velocity.
    gtsam::LinearContainerFactor::shared_ptr factorForCoarseGraph;
    // Computes factorForCoarseGraph by marginalizing the BA graph.
    gtsam::LinearContainerFactor::shared_ptr computeFactorForCoarseGraphAndMarginalCovariances();

    gtsam::Vector3 nextVelocity;
    int nextVelocityFrameId = -1;
};

}

#endif
