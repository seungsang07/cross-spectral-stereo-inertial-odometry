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

#ifndef DMVIO_IMUINITIALIZERSTATES_H
#define DMVIO_IMUINITIALIZERSTATES_H

#include "dso/util/FrameShell.h"
#include <gtsam/nonlinear/NonlinearFactor.h>
#include "IMU/IMUTypes.h"
#include "IMUInitializerLogic.h"
#include <thread>
#include <tuple>
#include "IMUInitStateChanger.h"

namespace dmvio
{

// Abstract base class for the states of the state machine.
// A state switches by returning the new state, or via IMUInitStateChanger from a separate thread.
// Never use IMUInitStateChanger inside these methods: they already hold the lock (deadlock).
// Initialization is either performed in addPose (for the CoarseIMUInit) or in postBAInit (for the PGBA).
class IMUInitializerState
{
public:
    virtual ~IMUInitializerState() = default;

    // Add coarse pose for initialization; may run the coarse IMU init.
    virtual std::unique_ptr<IMUInitializerState> addPose(const dso::FrameShell& shell, bool willBecomeKeyframe,
                                                         const IMUData* imuData) = 0;

    // Called after the Bundle Adjustment (BA), used by some states to run PGBA.
    virtual std::unique_ptr<IMUInitializerState>
    postBAInit(int keyframeId, gtsam::NonlinearFactor::shared_ptr activeHBFactor, const gtsam::Values& baValues,
               double timestamp, const gtsam::PreintegratedImuMeasurements& imuMeasurements) = 0;

    // Called after all keyframe operations; returns true if the main system IMU was initialized.
    virtual std::pair<std::unique_ptr<IMUInitializerState>, bool> initializeIfReady() = 0;

    friend std::ostream& operator<<(std::ostream& str, IMUInitializerState const& data)
    {
        data.print(str);
        return str;
    }

    using unique_ptr = std::unique_ptr<IMUInitializerState>;

protected:
    virtual void print(std::ostream& str) const = 0;
};

// State for doing no initialization anymore.
class InactiveIMUInitializerState : public IMUInitializerState
{
public:
    std::unique_ptr<IMUInitializerState> addPose(const dso::FrameShell& shell, bool willBecomeKeyframe,
                                                 const IMUData* imuData) override
    { return nullptr; }

    std::unique_ptr<IMUInitializerState>
    postBAInit(int keyframeId, gtsam::NonlinearFactor::shared_ptr activeHBFactor, const gtsam::Values& baValues,
               double timestamp, const gtsam::PreintegratedImuMeasurements& imuMeasurements) override
    { return nullptr; }

    std::pair<std::unique_ptr<IMUInitializerState>, bool> initializeIfReady() override
    {
        return std::make_pair(nullptr, false);
    }

    void print(std::ostream& str) const override
    {
        str << "InactiveIMUInitializerState";
    }
};

// Default state: forwards poses to CoarseIMUInitOptimizer and keyframes to PGBA.
class DefaultActiveIMUInitializerState : public IMUInitializerState
{
public:
    // Non-owning references; the parent IMUInitializer manages memory.
    DefaultActiveIMUInitializerState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel);

    std::unique_ptr<IMUInitializerState> addPose(const dso::FrameShell& shell, bool willBecomeKeyframe,
                                                 const IMUData* imuData) override;

    std::unique_ptr<IMUInitializerState>
    postBAInit(int keyframeId, gtsam::NonlinearFactor::shared_ptr activeHBFactor, const gtsam::Values& baValues,
               double timestamp, const gtsam::PreintegratedImuMeasurements& imuMeasurements) override;

    std::pair<std::unique_ptr<IMUInitializerState>, bool> initializeIfReady() override;

protected:
    IMUInitializerLogic& logic;
    StateTransitionModel& transitionModel;
};

// State when the CoarseIMUInitOptimizer is the next step.
class CoarseIMUInitState : public DefaultActiveIMUInitializerState
{
public:
    CoarseIMUInitState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel);

    std::unique_ptr<IMUInitializerState> addPose(const dso::FrameShell& shell, bool willBecomeKeyframe,
                                                 const IMUData* imuData) override;

    void print(std::ostream& str) const override;
};

// Realtime version of the CoarseIMUInitState: Performs optimization in a separate thread.
class RealtimeCoarseIMUInitState : public DefaultActiveIMUInitializerState
{
public:
    RealtimeCoarseIMUInitState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel);

    std::unique_ptr<IMUInitializerState> addPose(const dso::FrameShell& shell, bool willBecomeKeyframe,
                                                 const IMUData* imuData) override;

    void print(std::ostream& str) const override;
private:
    void threadRun();

    enum ThreadStatus
    {
        NOT_RUNNING, RUNNING
    };
    ThreadStatus status = NOT_RUNNING;
    std::thread runthread;

    double optimizingTimestamp;
    using AddPoseData = std::tuple<const dso::FrameShell*, bool, IMUData>; // Pointers kept: CoarseIMUInitOptimizer uses them to get updated poses later.
    std::vector<AddPoseData> cachedData;
};

// Creates a CoarseIMUInitState or RealtimeCoarseIMUInitState depending on realtimeCoarseIMUInit.
std::unique_ptr<IMUInitializerState>
createCoarseIMUInitState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel);
// same as last method, but for PGBA.
std::unique_ptr<IMUInitializerState>
createPGBAState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel,
                std::unique_ptr<gtsam::Values>&& initValues);

class PGBAState : public DefaultActiveIMUInitializerState
{
public:
    PGBAState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel,
              std::unique_ptr<gtsam::Values>&& initValues);
    std::unique_ptr<IMUInitializerState>
    postBAInit(int keyframeId, gtsam::NonlinearFactor::shared_ptr activeHBFactor, const gtsam::Values& baValues,
               double timestamp, const gtsam::PreintegratedImuMeasurements& imuMeasurements) override;

    void print(std::ostream& str) const override;
private:
    std::unique_ptr<gtsam::Values> initValues;
};

class RealtimePGBAState : public DefaultActiveIMUInitializerState
{
public:
    RealtimePGBAState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel,
                      std::unique_ptr<gtsam::Values>&& initValues);

    std::unique_ptr<IMUInitializerState>
    postBAInit(int keyframeId, gtsam::NonlinearFactor::shared_ptr activeHBFactor, const gtsam::Values& baValues,
               double timestamp, const gtsam::PreintegratedImuMeasurements& imuMeasurements) override;

    void print(std::ostream& str) const override;

    void threadRun();

private:
    std::unique_ptr<gtsam::Values> initValues;
    std::unique_ptr<gtsam::Values> initValuesNew; // this one is deleted after every optimization.
    gtsam::Values* initValuesUsed = nullptr; // points to one of the above vars.
    gtsam::NonlinearFactor::shared_ptr activeHBFactor;
    gtsam::Values baValues;

    bool running = false;
    double optimizingTimestamp;
    PoseGraphBundleAdjustment::KeyframeDataContainer cachedData;
};

class InitializedFromPGBAState : public DefaultActiveIMUInitializerState
{
public:
    InitializedFromPGBAState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel,
                             std::unique_ptr<gtsam::Values>&& optimizedValues);

    std::pair<std::unique_ptr<IMUInitializerState>, bool> initializeIfReady() override;

    void print(std::ostream& str) const override;
private:
    std::unique_ptr<gtsam::Values> optimizedValues;
};

class InitializedFromRealtimePGBAState : public DefaultActiveIMUInitializerState
{
public:
    InitializedFromRealtimePGBAState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel,
                                     std::unique_ptr<gtsam::Values>&& optimizedValues,
                                     PoseGraphBundleAdjustment::KeyframeDataContainer&& cachedData);

    std::unique_ptr<IMUInitializerState>
    postBAInit(int keyframeId, gtsam::NonlinearFactor::shared_ptr activeHBFactor, const gtsam::Values& baValues,
               double timestamp, const gtsam::PreintegratedImuMeasurements& imuMeasurements) override;

    std::pair<std::unique_ptr<IMUInitializerState>, bool> initializeIfReady() override;

    void print(std::ostream& str) const override;
private:
    std::unique_ptr<gtsam::Values> optimizedValues;
    PoseGraphBundleAdjustment::KeyframeDataContainer cachedData;
    bool prepared = false;
};

// For ablations: do not perform the initial marginalization replacement.
class NoMarginalizationReplacementInitializedFromPGBAState : public DefaultActiveIMUInitializerState
{
public:
    NoMarginalizationReplacementInitializedFromPGBAState(IMUInitializerLogic& imuInitLogic,
                                                         StateTransitionModel& transitionModel,
                                                         std::unique_ptr<gtsam::Values>&& optimizedValues);

    std::pair<std::unique_ptr<IMUInitializerState>, bool> initializeIfReady() override;

    void print(std::ostream& str) const override;
private:
    std::unique_ptr<gtsam::Values> optimizedValues;
};

class InitializedFromCoarseIMUInitState : public DefaultActiveIMUInitializerState
{
public:
    InitializedFromCoarseIMUInitState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel);

    std::pair<std::unique_ptr<IMUInitializerState>, bool> initializeIfReady() override;

    void print(std::ostream& str) const override;
};

// State where the marginalization factor is replaced if the (scale) diff is larger than a threshold.
class PotentialMarginalizationReplacementState : public DefaultActiveIMUInitializerState
{
public:
    PotentialMarginalizationReplacementState(IMUInitializerLogic& imuInitLogic, StateTransitionModel& transitionModel,
                                             int startIdForSecondTh);

    std::unique_ptr<IMUInitializerState>
    postBAInit(int keyframeId, gtsam::NonlinearFactor::shared_ptr activeHBFactor, const gtsam::Values& baValues,
               double timestamp, const gtsam::PreintegratedImuMeasurements& imuMeasurements) override;

    void print(std::ostream& str) const override;

protected:
    int startIdForSecondTH;
    bool useSecondTH = false;
};

// Replaces the main graph marginalization prior without calling callOnInit, as values are not replaced.
class MarginalizationReplacementReadyState : public DefaultActiveIMUInitializerState
{
public:
    MarginalizationReplacementReadyState(IMUInitializerLogic& imuInitLogic,
                                         StateTransitionModel& transitionModel,
                                         std::unique_ptr<gtsam::Values>&& optimizedValues);

    std::pair<std::unique_ptr<IMUInitializerState>, bool> initializeIfReady() override;

    void print(std::ostream& str) const override;

private:
    std::unique_ptr<gtsam::Values> optimizedValues;
};

}

#endif
