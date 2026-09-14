/**
* This file is part of DSO.
*
* Copyright 2016 Technical University of Munich and Intel.
* Developed by Jakob Engel <engelj at in dot tum dot de>,
* for more information see <http://vision.in.tum.de/dso>.
* If you use this code, please cite the respective publications as
* listed on the above website.
*
* DSO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* DSO is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with DSO. If not, see <http://www.gnu.org/licenses/>.
*/

#include "FullSystem/FullSystem.h"

#include "stdio.h"
#include "util/globalFuncs.h"
#include <Eigen/LU>
#include <algorithm>
#include "IOWrapper/ImageDisplay.h"
#include "util/globalCalib.h"

#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include "FullSystem/ImmaturePoint.h"
#include "math.h"

namespace dso
{
PointHessian* FullSystem::optimizeImmaturePoint(
        ImmaturePoint* point, int minObs,
        ImmaturePointTemporaryResidual* residuals)
{
    int nres = 0;

    for(FrameHessian* fh : frameHessians)
    {
        if(fh != point->host)
        {
            residuals[nres].state_NewEnergy = residuals[nres].state_energy = 0;
            residuals[nres].state_NewState = ResState::OUTLIER;
            residuals[nres].state_state = ResState::IN;
            residuals[nres].target = fh;
            nres++;
        }
    }

    assert(nres == ((int)frameHessians.size())-1);

    // Stereo seed vs anchor-prior handling during boot.
    const float id_st = point->idepth_matched;
    const bool hasStereoSeed = setting_isTwoCameraMode() && std::isfinite(id_st) && (std::fabs(id_st) > 0.f);
    const bool hasStereoPrior = setting_isTwoCameraMode() && std::isfinite(id_st) && (id_st > 0.f); // anchor-only
    const bool hasMotionHint = std::isfinite(point->idepth_hint) && (point->idepth_hint > 0.f);

    const int hostKfId = (point && point->host && point->host->shell) ? point->host->shell->keyframeId : -1;

    const bool depthOnlyBoot =
        setting_isTwoCameraMode() &&
        (!metricGate_.ready()) && (hostKfId >= 0 && hostKfId < setting_nInitKFs);

    const float wStereo = (depthOnlyBoot && hasStereoPrior) ? (setting_idepthFixPrior * 100.0f) : 0.0f;

    auto addStereoPrior1D = [&](float idepth, float& Hdd, float& bd, float& E)
    {
        if(!(hasStereoPrior && wStereo > 0.f)) return;
        const float d0 = point->idepth_matched; // > 0 for anchor-prior points
        const float r  = idepth - d0;
        Hdd += wStereo;
        bd  += wStereo * r;
        E   += 0.5f * wStereo * r * r;                // energy term (for accept/reject)
    };

    bool print = false;

    float lastEnergy = 0;
    float lastHdd = 0;
    float lastbd = 0;
    float currentIdepth = 0;

    if(hasStereoSeed) currentIdepth = std::fabs(point->idepth_matched);
    else if(hasMotionHint) currentIdepth = point->idepth_hint;
    else currentIdepth = (point->idepth_max + point->idepth_min) * 0.5f;

    for(int i = 0; i < nres; i++)
    {
        lastEnergy += point->linearizeResidual(&Hcalib, 1000, residuals+i, lastHdd, lastbd, currentIdepth);
        residuals[i].state_state = residuals[i].state_NewState;
        residuals[i].state_energy = residuals[i].state_NewEnergy;
    }
    
    addStereoPrior1D(currentIdepth, lastHdd, lastbd, lastEnergy);

    if(!std::isfinite(lastEnergy) || lastHdd < setting_minIdepthH_act)
    {
        if(print)
            printf("OptPoint: Not well-constrained (%d res, H=%.1f). E=%f. SKIP!\n", nres, lastHdd, lastEnergy);
        return 0;
    }

    if(print)
        printf("Activate point. %d residuals. H=%f. Initial Energy: %f. Initial Id=%f\n", nres, lastHdd, lastEnergy, currentIdepth);

    float lambda = 0.1;
    for(int iteration = 0; iteration < setting_GNItsOnPointActivation; iteration++)
    {
        float H = lastHdd * (1 + lambda);
        float step = (1.0 / H) * lastbd;
        float newIdepth = currentIdepth - step;

        // During boot, clamp depth close to the anchor prior.
        if(setting_isTwoCameraMode() && !setting_useIMU && hasStereoPrior)
        {
            const int hostKfId = (point && point->host && point->host->shell) ? point->host->shell->keyframeId : 999999;
            if(hostKfId >= 0 && hostKfId < setting_nInitKFs)
            {
                const float id0 = point->idepth_matched;
                const float lo = id0 * 0.95f;
                const float hi = id0 * 1.05f;
                if(newIdepth < lo) newIdepth = lo;
                if(newIdepth > hi) newIdepth = hi;
            }
        }

        float newHdd = 0, newbd = 0, newEnergy = 0;
        for(int i = 0; i < nres; i++)
            newEnergy += point->linearizeResidual(&Hcalib, 1, residuals+i, newHdd, newbd, newIdepth);

        if(!std::isfinite(newEnergy) || newHdd < setting_minIdepthH_act)
        {
            if(print)
                printf("OptPoint: Not well-constrained (%d res, H=%.1f). E=%f. SKIP!\n", nres, newHdd, lastEnergy);
            return 0;
        }

        if(newEnergy < lastEnergy)
        {
            currentIdepth = newIdepth;
            lastHdd = newHdd;
            lastbd = newbd;
            lastEnergy = newEnergy;
            for(int i = 0; i < nres; i++)
            {
                residuals[i].state_state = residuals[i].state_NewState;
                residuals[i].state_energy = residuals[i].state_NewEnergy;
            }
            lambda *= 0.5;
        }
        else
        {
            lambda *= 5;
        }

        if(fabsf(step) < 0.0001 * currentIdepth)
            break;
    }

    if(!std::isfinite(currentIdepth))
    {
        printf("MAJOR ERROR! point idepth is nan after initialization (%f).\n", currentIdepth);
        return (PointHessian*)((long)(-1));
    }

    int numGoodRes = 0;
    for(int i = 0; i < nres; i++)
        if(residuals[i].state_state == ResState::IN)
            numGoodRes++;

    if(numGoodRes < minObs)
    {
        if(print)
            printf("OptPoint: OUTLIER!\n");
        return (PointHessian*)((long)(-1));
    }

    PointHessian* p = new PointHessian(point, &Hcalib);
	
    if(!std::isfinite(p->energyTH))
    {
        delete p;
        return (PointHessian*)((long)(-1));
    }

    p->lastResiduals[0].first = 0;
    p->lastResiduals[0].second = ResState::OOB;
    p->lastResiduals[1].first = 0;
    p->lastResiduals[1].second = ResState::OOB;
    p->setIdepthZero(currentIdepth);
    p->setIdepth(currentIdepth);
    p->setPointStatus(PointHessian::ACTIVE);

    for(int i = 0; i < nres; i++)
        if(residuals[i].state_state == ResState::IN)
        {
            PointFrameResidual* r = new PointFrameResidual(p, p->host, residuals[i].target);
            r->state_NewEnergy = r->state_energy = 0;
            r->state_NewState = ResState::OUTLIER;
            r->setState(ResState::IN);
            p->residuals.push_back(r);

            if(r->target == frameHessians.back())
            {
                p->lastResiduals[0].first = r;
                p->lastResiduals[0].second = ResState::IN;
            }
            else if(r->target == (frameHessians.size() < 2 ? 0 : frameHessians[frameHessians.size() - 2]))
            {
                p->lastResiduals[1].first = r;
                p->lastResiduals[1].second = ResState::IN;
            }
        }

    if(print)
        printf("point activated!\n");

    statistics_numActivatedPoints++;
    return p;
}


}
