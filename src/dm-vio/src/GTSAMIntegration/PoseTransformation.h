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

#ifndef DMVIO_POSETRANSFORMATION_H
#define DMVIO_POSETRANSFORMATION_H

#include <dso/util/NumType.h>
#include <gtsam/geometry/Pose3.h>
#include <OptimizationBackend/EnergyFunctionalStructs.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/inference/Ordering.h>
#include <gtsam/inference/Symbol.h>

namespace dmvio
{

// Increment side of input/output: DSO is left (exp(inc) * pose), GTSAM right (pose * exp(inc)).
// Relative Jacobians work in the inverse direction: DSO to GTSAM style needs RIGHT_TO_LEFT.
enum class DerivativeDirection
{
    LEFT_TO_LEFT,
    LEFT_TO_RIGHT,
    RIGHT_TO_LEFT,
    RIGHT_TO_RIGHT
};

// Base class for pose transformations between coordinate systems, with relative derivatives.
// Children optimizing additional symbols must reimplement getAllDerivatives.
class PoseTransformation
{
public:
    typedef dso::Mat44 PoseType;

    virtual ~PoseTransformation() = default;

    virtual PoseType transformPose(const PoseType& pose) const = 0;
    virtual PoseType transformPoseInverse(const PoseType& pose) const = 0;

    // Call once before getPoseDerivative for a batch of variables.
    virtual void precomputeForDerivatives()
    {}

    virtual gtsam::Matrix66 getPoseDerivative(const PoseType& pose, DerivativeDirection direction);
    // Derivatives for the pose first, then all optimized symbols.
    virtual std::vector<gtsam::Matrix> getAllDerivatives(const PoseType& pose, DerivativeDirection direction);
    virtual std::vector<gtsam::Key> getAllOptimizedSymbols() const;

    virtual void updateWithValues(const gtsam::Values& values)
    {}

    int getOptimizedDim(gtsam::Key key) const
    { return keyDimMap.at(key); }

    virtual std::unique_ptr<PoseTransformation> clone() const = 0;

protected:
    std::map<gtsam::Key, int> keyDimMap; // only for optimized symbols, often empty
};

// Identity; converts Jacobians from left (DSO) to right (GTSAM) increments.
class TransformIdentity : public PoseTransformation
{
public:
    virtual PoseType transformPose(const PoseType& pose) const override
    {
        return pose;
    }

    virtual PoseType transformPoseInverse(const PoseType& pose) const override
    {
        return pose;
    }

    std::unique_ptr<PoseTransformation> clone() const override
    {
        return std::unique_ptr<PoseTransformation>(new TransformIdentity(*this));
    }

    virtual gtsam::Matrix66 getPoseDerivative(const PoseType& pose, DerivativeDirection direction) override;
};

// ordering and keyDimMap map Hessian rows/cols to variables.
std::pair<gtsam::Matrix, gtsam::Vector> convertHAndBFromDSO(const dso::MatXX& H, const dso::VecX& b,
                                                            PoseTransformation& poseTransformation,
                                                            double weightDSOToGTSAM,
                                                            const gtsam::Ordering& ordering,
                                                            const gtsam::Values& values,
                                                            const std::map<gtsam::Key, size_t>& keyDimMap);

// The transformation is defined inversely: IMU to DSO Hessians need TransformDSOToIMU.
std::pair<gtsam::Matrix, gtsam::Vector>
convertHAndBWithPoseTransformation(const std::pair<gtsam::Matrix, gtsam::Vector>& input,
                                   const gtsam::Ordering& ordering, const std::map<gtsam::Key, size_t>& keyDimMap,
                                   const gtsam::Values& values, PoseTransformation& poseTransformation,
                                   DerivativeDirection derivativeDirection);

gtsam::Matrix
buildRelativeJacobian(int n, const gtsam::FastVector<gtsam::Key>& ordering, const std::vector<int>& dimensions,
                      const gtsam::Values& values, PoseTransformation& poseTransformation,
                      const DerivativeDirection& derivativeDirection, int numOpt,
                      const std::vector<int>& optPositions);

// transformIMUToCoarse must provide derivatives for frameToWorld and referenceToWorld.
std::pair<gtsam::Matrix, gtsam::Vector>
convertCoarseHToGTSAM(PoseTransformation& transformIMUToCoarse, const dso::Mat88& HInput, const dso::Vec8& bInput,
                      const gtsam::Pose3& currentPose);

// Swaps rotation and translation, as Sophus and GTSAM differ here.
Eigen::MatrixXd convertJacobianToGTSAM(const Eigen::MatrixXd& jacobian);

void convertAllPosesWithTransform(const gtsam::Values& values, const PoseTransformation& transformation,
                                  const gtsam::KeyVector& keysToInclude, gtsam::Values& insertInto);

inline gtsam::Values convertAllPosesWithTransform(const gtsam::Values& values, const PoseTransformation& transformation,
                                                  const gtsam::KeyVector& keysToInclude)
{
    gtsam::Values returning;
    convertAllPosesWithTransform(values, transformation, keysToInclude, returning);
    return returning;
}

inline gtsam::Values
convertAllPosesWithTransform(gtsam::Values::shared_ptr values, const PoseTransformation& transformation)
{
    return convertAllPosesWithTransform(*values, transformation, values->keys());
}

template<typename T> inline void assertNumericJac(const gtsam::Matrix& numericJac, const T& analyticJac)
{
    if(!(analyticJac - numericJac).isZero(0.0001))
    {
        std::cout << "AnalyticJ:\n" << analyticJac << "\nNumJ: \n" << numericJac << std::endl;
        std::cout << "Diff:\n" << (analyticJac - numericJac) << std::endl;
        assert(0);
    }
}

// Modifies variableToChange, which may be a member of the transformation: not thread-safe.
template<typename T> gtsam::Matrix
computeNumericJacobian(PoseTransformation& transformation, const Sophus::SE3d& pose, T* variableToChange,
                       DerivativeDirection direction)
{
#ifndef DEBUG
    std::cout << "Using Numeric Jacobian!" << std::endl;
#endif
    double epsilon = 0.00001;

    gtsam::Matrix fullDerivative = gtsam::Matrix::Zero(6, T::DoF);

    dso::Mat44 transformedPose = transformation.transformPose(pose.matrix());
    Sophus::SE3d transformedPoseInv = Sophus::SE3d(transformedPose).inverse();
    for(int i = 0; i < T::DoF; ++i)
    {
        gtsam::Vector incVec = gtsam::Vector::Zero(T::DoF);
        incVec(i) = epsilon;

        T variableBackup = *variableToChange;
        if(direction == dmvio::DerivativeDirection::RIGHT_TO_RIGHT ||
           direction == dmvio::DerivativeDirection::RIGHT_TO_LEFT)
        {
            *variableToChange = *variableToChange * T::exp(incVec);
        }else
        {
            *variableToChange = T::exp(incVec) * *variableToChange;
        }

        Sophus::SE3d transformedPoseNew(transformation.transformPose(pose.matrix()));
        *variableToChange = variableBackup;
        Sophus::SE3d relPose;
        if(direction == dmvio::DerivativeDirection::LEFT_TO_LEFT ||
           direction == dmvio::DerivativeDirection::RIGHT_TO_LEFT)
        {
            relPose = transformedPoseNew * transformedPoseInv;
        }else
        {
            relPose = transformedPoseInv * transformedPoseNew;
        }

        dso::Vec6 derivative = Sophus::SE3d::log(relPose);
        fullDerivative.col(i) = derivative / epsilon;
    }

    return convertJacobianToGTSAM(fullDerivative);
}
}

#endif
