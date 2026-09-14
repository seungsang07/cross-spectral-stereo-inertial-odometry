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

#ifndef DMVIO_IMUINITIALIZERTRANSITIONS_H
#define DMVIO_IMUINITIALIZERTRANSITIONS_H

#include "IMUInitializerStates.h"

namespace dmvio
{

// Defines how to transition between states; multiple models exist for the main method and ablations.
class StateTransitionModel
{
public:
    virtual ~StateTransitionModel() = default;

    virtual IMUInitializerState::unique_ptr getInitialState() = 0;

    // Called when the coarse IMU init optimization has finished and returns the new state.
    virtual IMUInitializerState::unique_ptr coarseIMUInitOptimized(const gtsam::Values& optimizedValues,
                                                                   dmvio::IMUInitVariances initVariances) = 0;

    // Called after a PGBA. If return.first, take over the result; if also return.second is nullptr the caller creates the new state.
    // If return.first is true the returned state must be used.
    // Note that the passed optimizedValues can be moved away, if pair.second != nullptr.
    virtual std::pair<bool, IMUInitializerState::unique_ptr>
    pgbaOptimized(std::unique_ptr<gtsam::Values>& optimizedValues, IMUInitVariances initVariances) = 0;

    virtual IMUInitializerState::unique_ptr initialized() = 0;

    virtual IMUInitializerState::unique_ptr
    marginalizationReplacementReady(std::unique_ptr<gtsam::Values>&& optimizedValues)
    {};

    virtual IMUInitializerState::unique_ptr marginalizationReplaced()
    {};
};

// Transition models: 2 default, 1 no marg. replacement, 4 no initial readvancing, 5 no PGBA; 0 and 3 are unused.
enum class InitTransitionMode
{
    LEGACY_UNUSED, COMBINED_MODEL, COMBINED_REPLACEMENT_MODEL, LEGACY_UNUSED2, COMBINED_NO_INITIAL_REPLACEMENT,
    ONLY_COARSE_IMU_INIT
};

std::unique_ptr<StateTransitionModel>
createTransitionModel(InitTransitionMode mode, IMUInitializerLogic& logic);

// Paper model without marginalization replacement; reinit while scale uncertainty exceeds a second threshold.
class CombinedTransitionModel : public StateTransitionModel
{
public:
    // A reference to logic is kept and must be alive together with this object.
    CombinedTransitionModel(IMUInitializerLogic& logic);

    IMUInitializerState::unique_ptr getInitialState() override;

    IMUInitializerState::unique_ptr
    coarseIMUInitOptimized(const gtsam::Values& optimizedValues, dmvio::IMUInitVariances initVariances) override;

    std::pair<bool, IMUInitializerState::unique_ptr> pgbaOptimized(
            std::unique_ptr<gtsam::Values>& optimizedValues,
            IMUInitVariances initVariances) override;

    IMUInitializerState::unique_ptr initialized() override;

protected:
    IMUInitializerLogic& logic;
    IMUInitVariances lastInitUncert;

    virtual std::pair<bool, IMUInitializerState::unique_ptr>
    takeOverLargeBAOptim(std::unique_ptr<gtsam::Values>& optimizedValues,
                         IMUInitVariances&& initVariances);
};

// Full transition model from the paper.
class CombinedWithMarginalizationReplacementModel : public CombinedTransitionModel
{
public:
    CombinedWithMarginalizationReplacementModel(IMUInitializerLogic& logic);

    IMUInitializerState::unique_ptr initialized() override;

    virtual IMUInitializerState::unique_ptr
    marginalizationReplacementReady(std::unique_ptr<gtsam::Values>&& optimizedValues) override;

    virtual IMUInitializerState::unique_ptr marginalizationReplaced() override;

protected:
    std::pair<bool, IMUInitializerState::unique_ptr>
    takeOverLargeBAOptim(std::unique_ptr<gtsam::Values>& optimizedValues,
                         IMUInitVariances&& initVariances) override;

    int startIdSecondTh = -1;
};

// Ablation: no marginalization replacement after init (despite using PGBA).
class CombinedTransitionModelNoInitialMarginalizationReplacement : public CombinedTransitionModel
{
public:
    CombinedTransitionModelNoInitialMarginalizationReplacement(IMUInitializerLogic& logic);

protected:
    std::pair<bool, IMUInitializerState::unique_ptr>
    takeOverLargeBAOptim(std::unique_ptr<gtsam::Values>& optimizedValues,
                         IMUInitVariances&& initVariances) override;
};

// This transition model only uses the CoarseIMUInit.
class OnlyCoarseIMUInitTransitionModel : public StateTransitionModel
{
public:
    // A reference to logic is kept and must be alive together with this object.
    OnlyCoarseIMUInitTransitionModel(IMUInitializerLogic& logic);

    IMUInitializerState::unique_ptr getInitialState() override;

    IMUInitializerState::unique_ptr
    coarseIMUInitOptimized(const gtsam::Values& optimizedValues, dmvio::IMUInitVariances initVariances) override;

    std::pair<bool, IMUInitializerState::unique_ptr> pgbaOptimized(
            std::unique_ptr<gtsam::Values>& optimizedValues,
            IMUInitVariances initVariances) override;

    IMUInitializerState::unique_ptr initialized() override;

protected:
    IMUInitializerLogic& logic;
    IMUInitVariances lastInitUncert;
};

}

#endif
