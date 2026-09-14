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

#ifndef DMVIO_BAGTSAMINTEGRATION_H
#define DMVIO_BAGTSAMINTEGRATION_H

#include <vector>
#include <OptimizationBackend/EnergyFunctionalStructs.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/inference/Ordering.h>
#include <gtsam/geometry/Pose3.h>
#include <fstream>

#include "PoseTransformation.h"
#include "AugmentedScatter.hpp"

// Integrates the DSO BA into GTSAM; added factors must not depend on point depths.
namespace dmvio
{

typedef std::map<gtsam::Key, size_t> KeyDimMap;

class BAGraphs;

// Extension adding keys and factors to the DSO BA.
class BAExtension
{
public:

    virtual ~BAExtension() = default;

    // Called when the first keyframe is added.
    virtual void addFirstBAFrame(int keyframeId, BAGraphs* baGraphs, gtsam::Values::shared_ptr baValues) = 0;
    // Called for later keyframes; add factors to baGraphs and variables to baValues.
    virtual void addKeyframe(BAGraphs* baGraphs, gtsam::Values::shared_ptr baValues, int keyframeId,
                             const Sophus::SE3d& keyframePose, std::vector<dso::EFFrame*>& frames) = 0;

    // May add variables to the ordering.
    virtual void
    updateBAOrdering(std::vector<dso::EFFrame*>& frames, gtsam::Ordering* ordering, KeyDimMap& baDimMap) = 0;

    // Called when a KF gets marginalized. The method is supposed to add keys which shall be marginalized.
    virtual void addKeysToMarginalize(int fullId, gtsam::FastVector<gtsam::Key>& keysToMarginalize) = 0;

    // Called before and after solving the linear system in computeBAUpdate.
    virtual void preSolve(gtsam::Matrix& HFull, gtsam::Vector& bFull, int dimensionDSOH) = 0;
    // Return true if the optimization can stop.
    virtual bool
    postSolve(gtsam::Values::shared_ptr values, gtsam::Values::shared_ptr newValues, const gtsam::Vector& inc,
              const gtsam::Ordering& ordering, const KeyDimMap& baDimMap) = 0;

    // Called when the update is accepted, before values are replaced by newValues.
    virtual void acceptUpdate(gtsam::Values::shared_ptr values, gtsam::Values::shared_ptr newValues) = 0;

};

// Abstracts delayed or dynamic marginalization from the BAExtension.
class BAGraphs
{
public:
    virtual ~BAGraphs() = default;

    // Factor groups allow operating on subsets of factors.
    virtual void addFactor(gtsam::NonlinearFactor::shared_ptr factor, int group) = 0;

    virtual std::pair<gtsam::Matrix, gtsam::Vector>
    getHAndB(const gtsam::Values& values, const gtsam::Ordering& ordering,
             const std::map<gtsam::Key, size_t>& keyDimMap, gtsam::Ordering* fillAdditionalKeys) = 0;

    virtual void
    marginalizeFrame(const gtsam::FastVector<gtsam::Key>& keysToMarginalize, gtsam::Values::shared_ptr values,
                     std::map<gtsam::Key, size_t>& keyDimMap, double currBATimestamp,
                     gtsam::Values::shared_ptr currValues) = 0;

    virtual double getError(const gtsam::Values& values) = 0;

    // Called when the evalValues (given by DSO) are updated.
    virtual void updateEvalValues(const gtsam::Values& evalValues)
    {}

private:
    gtsam::NonlinearFactorGraph::shared_ptr graph;
};

class GTSAMIntegrationSettings
{
public:
    // Usually overwritten by IMUSettings, hence not registered as args.
    double weightDSOToGTSAM = 1.0;
};

// Adds GTSAM H,b to the DSO BA system; equals joint optimization if no factor depends on point depths.
class BAGTSAMIntegration
{
public:
    // Will take ownership of passed unique_ptrs.
    BAGTSAMIntegration(std::unique_ptr<BAGraphs> baGraphs, std::unique_ptr<PoseTransformation> transformationDSOToBA,
                       const GTSAMIntegrationSettings& integrationSettings, dso::CalibHessian* HCalib);

    void addExtension(std::shared_ptr<BAExtension> extension);

    // Optional callback returning the dynamic weight of the DSO part.
    using DynamicWeightCallback = std::function<double(double lastDSOEnergy, double lastRMSE,
                                                       bool coarseTrackingWasGood)>;
    void setDynamicDSOWeightCallback(DynamicWeightCallback callback);

    // Valid only between an optimization iteration and the next marginalization.
    gtsam::NonlinearFactor::shared_ptr getActiveDSOFactor();

    double getCurrBaTimestamp() const;

    // baValues: current values; baEvalValues: FEJ values for DSO variables only (others are in FEJValues).
    const gtsam::Values* getBaValues() const;
    gtsam::Values* getMutableValues();
    BAGraphs& getBaGraphs();
    const std::map<gtsam::Key, size_t>& getBaDimMap() const;

    // Called by DSO code; extensions should only use the getters.

    void addFirstBAFrame(int keyframeId);

    void addKeyframeToBA(int keyframeId, const Sophus::SE3d& keyframePose, std::vector<dso::EFFrame*>& frames);

    void updateBAOrdering(std::vector<dso::EFFrame*>& frames);

    void updateBAValues(std::vector<dso::EFFrame*>& frames);

    void computeEvaluationPointValues(const std::vector<dso::EFFrame*>& frames, gtsam::Values::shared_ptr values);

    // Main hook: takes the DSO H and b and outputs the update.
    dso::VecX computeBAUpdate(const dso::MatXX& inputH, const dso::VecX& inputB, double lambda,
                              std::vector<dso::EFFrame*>& frames, const dso::MatXX& HNoLambda);

    void acceptBAUpdate(double energy);
    double updateDynamicWeight(double energy, double rmse, bool coarseTrackingWasGood);

    // Returns true if the step is small enough to stop.
    bool canBreak() const;

    void postOptimization(std::vector<dso::EFFrame*>& frames);

    void marginalizeBAFrame(dso::EFFrame* fh);

    void addMarginalizedPointsBA(const dso::MatXX& H, const dso::VecX& b, std::vector<dso::EFFrame*>& frames);

    void addPriorBA(dso::EFFrame* h, const dso::Vec8& H_diag, const dso::Vec8& b_in);

    double getBAEnergy(bool useNewValues);

protected:
    std::vector<std::shared_ptr<BAExtension>> extensions;

private:

    std::unique_ptr<BAGraphs> baGraphs;

    // Will be the identity transformation for now, but convert epsilon from right to left.
    std::unique_ptr<PoseTransformation> transformationDSOToBA;

    GTSAMIntegrationSettings settings;

    boost::shared_ptr<gtsam::Values> baValues, baEvalValues, newBAValues, baValuesAfterBAUpdate;
    gtsam::Ordering baOrdering, baOrderingSmall; // baOrderingSmall holds only DSO keys (poses).
    std::map<gtsam::Key, size_t> baDimMap;

    bool canBreakOptimization = false;

    dso::CalibHessian* HCalib;

    double currBATimestamp{-1};

    dso::MatXX lastDSOH;
    dso::VecX lastDSOB;
    double lastDSOEnergy = 0.0;

    gtsam::LinearContainerFactor::shared_ptr
    convertedDSOHAndBToFactor(const gtsam::Matrix& H, const gtsam::Vector& b,
                              const gtsam::Values& values, double energy = 0.0);

    DynamicWeightCallback dynamicWeightCallback;
    double computeDSOWeight() const;
    double dynamicDSOWeight = 1.0;
};

void fillAdditionalKeysFromScatter(const gtsam::Ordering& originalOrdering, gtsam::Ordering& orderingToFill,
                                   const AugmentedScatter& scatter);

}

#endif
