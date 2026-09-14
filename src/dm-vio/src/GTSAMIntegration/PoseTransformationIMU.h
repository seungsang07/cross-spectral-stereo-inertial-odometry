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

#ifndef DMVIO_POSETRANSFORMATIONIMU_H
#define DMVIO_POSETRANSFORMATIONIMU_H

#include <IMU/IMUUtils.h>
#include "PoseTransformation.h"

namespace dmvio
{

template<typename T> class TransformIMUToDSOForCoarse;

template<typename T>
gtsam::Matrix66 getCoarsePoseDerivative(const PoseTransformation::PoseType& pose,
                                        const DerivativeDirection& direction, T& transform,
                                        TransformIMUToDSOForCoarse<T>& transformForCoarse);
template<typename T> gtsam::Matrix getCoarseReferenceDerivative(const PoseTransformation::PoseType& pose,
                                                                DerivativeDirection direction, T& transform,
                                                                TransformIMUToDSOForCoarse<T>& transformForCoarse);

// Transforms DSO frame (world to cam, DSO scale) to metric IMU frame (imu to world); also converts Hessians the other way.
class TransformDSOToIMU : public PoseTransformation
{
public:
    // Pointers so optimization can be disabled for all instances at once; fixZ fixes gravity yaw (unobservable).
    // symbolInd: GTSAM symbol index of the extra variables (usually 0).
    TransformDSOToIMU(const gtsam::Pose3& T_cam_imu, std::shared_ptr<bool> optScale,
                      std::shared_ptr<bool> optGravity, std::shared_ptr<bool> optT_cam_imu, bool fixZ,
                      int symbolInd = 0);

    TransformDSOToIMU(const TransformDSOToIMU& other, std::shared_ptr<bool> optScale, std::shared_ptr<bool> optGravity,
                      std::shared_ptr<bool> optT_cam_imu);

    // worldToCam to imuToWorld
    PoseType transformPose(const PoseType& pose) const override;
    PoseType transformPoseInverse(const PoseType& pose) const override;

    void precomputeForDerivatives() override;

    gtsam::Matrix66 getPoseDerivative(const PoseType& pose, DerivativeDirection direction) override;
    std::vector<gtsam::Matrix> getAllDerivatives(const PoseType& pose, DerivativeDirection direction) override;
    std::vector<gtsam::Key> getAllOptimizedSymbols() const override;
    void updateWithValues(const gtsam::Values& values) override;

    void setScale(double variable);
    double getScale() const;

    const Sophus::SE3d& getT_cam_imu() const;

    std::unique_ptr<PoseTransformation> clone() const override;

    bool optimizeScale() const
    { return *optScale; }

    bool optimizeGravity() const
    { return *optGravity; }

    bool optimizeExtrinsics() const
    { return *optT_cam_imu; }

    int getSymbolInd() const;

    const Sophus::SO3d& getR_dsoW_metricW() const;

private:
    std::shared_ptr<bool> optScale, optGravity, optT_cam_imu;

    void fillKeyDimMap();

    Sophus::Sim3d T_S_DSO; // Scale: Sim(3) from DSO scale to metric scale.

    Sophus::SO3d R_dsoW_metricW; // dsoW is a rotated metricW; stored this way so the right-sided increment can fix the z axis.

    Sophus::SE3d T_cam_imu;

    bool precomputedValid{false};
    Sophus::Sim3d precomputed;
    gtsam::Matrix77 precomputedAdj;

    int symbolInd = 0;

    bool fixZ;

    friend gtsam::Matrix66 dmvio::getCoarsePoseDerivative<>(const PoseTransformation::PoseType& pose,
                                                            const DerivativeDirection& direction,
                                                            TransformDSOToIMU& transform,
                                                            TransformIMUToDSOForCoarse<TransformDSOToIMU>& transformForCoarse);

    friend gtsam::Matrix dmvio::getCoarseReferenceDerivative<>(const PoseTransformation::PoseType& pose,
                                                               DerivativeDirection direction,
                                                               TransformDSOToIMU& transform,
                                                               TransformIMUToDSOForCoarse<TransformDSOToIMU>& transformForCoarse);
};

// Converts T_w_f (IMU frame, using T_w_r) to T_f_r in DSO frame, for coarse tracking Hessians.
template<typename T> class TransformIMUToDSOForCoarse : public PoseTransformation
{
public:
    // Keeps a pointer to transformDSOToIMU, so changes to it affect this object.
    TransformIMUToDSOForCoarse(std::shared_ptr<T> transformDSOToIMU, int keyframeId);

    PoseType transformPose(const PoseType& pose) const override;
    PoseType transformPoseInverse(const PoseType& pose) const override;

    gtsam::Matrix66 getPoseDerivative(const PoseType& pose, DerivativeDirection direction) override;

    // Derivative w.r.t. T_w_f and T_w_r.
    std::vector<gtsam::Matrix> getAllDerivatives(const PoseType& pose, DerivativeDirection direction) override;
    std::vector<gtsam::Key> getAllOptimizedSymbols() const override;
    void updateWithValues(const gtsam::Values& values) override;

    std::unique_ptr<PoseTransformation> clone() const override;
private:
    std::shared_ptr<T> transformToIMU;
    Sophus::SE3d referenceToWorld;
    int keyframeId = -1;

    friend gtsam::Matrix66 dmvio::getCoarsePoseDerivative<>(const PoseTransformation::PoseType& pose,
                                                            const DerivativeDirection& direction, T& transform,
                                                            TransformIMUToDSOForCoarse<T>& transformForCoarse);

    friend gtsam::Matrix dmvio::getCoarseReferenceDerivative<>(const PoseTransformation::PoseType& pose,
                                                               DerivativeDirection direction, T& transform,
                                                               TransformIMUToDSOForCoarse<T>& transformForCoarse);
};

}

#endif
