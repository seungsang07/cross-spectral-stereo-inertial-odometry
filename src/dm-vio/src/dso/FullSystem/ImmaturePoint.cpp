/**
* This file is part of DSO, written by Jakob Engel.
* It has been modified by Lukas von Stumberg for the inclusion in DM-VIO (http://vision.in.tum.de/dm-vio).
*
* Copyright 2022 Lukas von Stumberg <lukas dot stumberg at tum dot de>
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

#include "FullSystem/ImmaturePoint.h"
#include "util/FrameShell.h"
#include "FullSystem/ResidualProjections.h"

namespace dso
{
ImmaturePoint::ImmaturePoint(int u_, int v_, FrameHessian* host_, float type, CalibHessian* HCalib, int cam_id)
: u(u_), v(v_), host(host_), my_type(type), idepth_min(0), idepth_max(NAN), lastTraceStatus(IPS_UNINITIALIZED), cam_id(cam_id)
{
	gradH.setZero();
	bool returnFlag = false, returnFlagDepth = false;
	for(int idx=0;idx<patternNum;idx++)
	{
		int dx = patternP[idx][0];
		int dy = patternP[idx][1];
		
        Vec3f ptc = getInterpolatedElement33BiLin(host->dI[cam_id], u+dx, v+dy,wG[0]);

		color[idx] = ptc[0];
		if(!std::isfinite(color[idx])) {energyTH=NAN; returnFlag=true; break;}

		gradH += ptc.tail<2>()  * ptc.tail<2>().transpose();

		weights[idx] = sqrtf(setting_outlierTHSumComponent / (setting_outlierTHSumComponent + ptc.tail<2>().squaredNorm()));
	}

	if(returnFlag || returnFlagDepth) return;

	energyTH = patternNum*setting_outlierTH;
	energyTH *= setting_overallEnergyTHWeight*setting_overallEnergyTHWeight;

	energyTHDepth = patternNum*setting_outlierTH;
	energyTHDepth *= setting_overallEnergyTHWeight*setting_overallEnergyTHWeight;
	
	idepth_GT=0;
	quality=10000;

	idepth_matched=0.0f;
	idepth_hint=0.0f;
}

ImmaturePoint::~ImmaturePoint()
{
}

template <typename T>
inline T clamp(const T& v, const T& lo, const T& hi)
{
    return std::min(hi, std::max(lo, v));
}

// Epipolar search plus GN refinement that narrows [idepth_min, idepth_max].
ImmaturePointStatus ImmaturePoint::traceOnPerCam(
    FrameHessian* frame,
    const Mat33f &hostToFrame_KRKi, 
    const Vec3f &hostToFrame_Kt, 
    const Vec2f &hostToFrame_affine, 
    CalibHessian* HCalib, 
    bool debugPrint,
    int cam_id)
{
    if (lastTraceStatus == ImmaturePointStatus::IPS_OOB)
        return lastTraceStatus;

    debugPrint = false;

    float maxPixSearch = (wG[0] + hG[0]) * setting_maxPixSearch;

    Vec3f pr = hostToFrame_KRKi * Vec3f(u, v, 1);
	
    Vec3f ptpMin = pr + hostToFrame_Kt * idepth_min;
    float uMin = ptpMin[0] / ptpMin[2];
    float vMin = ptpMin[1] / ptpMin[2];

    if (!(uMin > 4 && vMin > 4 && uMin < wG[0] - 5 && vMin < hG[0] - 5))
    {
        lastTraceUV = Vec2f(-1,-1);
        lastTracePixelInterval = 0;
        return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
    }
	
    float dist;
    float uMax, vMax;
    Vec3f ptpMax;

    if (std::isfinite(idepth_max))
    {
        ptpMax = pr + hostToFrame_Kt*idepth_max;
        uMax = ptpMax[0] / ptpMax[2];
        vMax = ptpMax[1] / ptpMax[2];

        if (!(uMax > 4 && vMax > 4 && uMax < wG[0]-5 && vMax < hG[0]-5))
        {
            lastTraceUV = Vec2f(-1,-1);
            lastTracePixelInterval = 0;
            return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
        }

        dist = sqrtf((uMin - uMax)*(uMin - uMax) + (vMin - vMax)*(vMin - vMax));
        
        if (dist < setting_trace_slackInterval)
        {
            lastTraceUV = Vec2f((uMax + uMin)*0.5f, (vMax + vMin)*0.5f);
            lastTracePixelInterval = dist;
            return lastTraceStatus = ImmaturePointStatus::IPS_SKIPPED;
        }
        assert(dist > 0);
    }
    else
    {
        // No finite idepth_max: search a fixed pixel radius along the epipolar direction.
		{
        	ptpMax = pr + hostToFrame_Kt * 0.01f;
       		dist = maxPixSearch;

			float tempU = ptpMax[0] / ptpMax[2];
			float tempV = ptpMax[1] / ptpMax[2];
			
			float dx_ = tempU - uMin;
			float dy_ = tempV - vMin;
			float d = 1.0f / sqrtf(dx_*dx_ + dy_*dy_);

			uMax = uMin + dist * dx_ * d;
			vMax = vMin + dist * dy_ * d;
		}

        if (!(uMax > 4 && vMax > 4 && uMax < wG[0]-5 && vMax < hG[0]-5))
        {
            lastTraceUV = Vec2f(-1,-1);
            lastTracePixelInterval = 0;
            return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
        }

        assert(dist > 0);
    }

    if (idepth_min >= 0 && (ptpMin[2] <= 0.75f || ptpMin[2] >= 1.5f))
    {
        lastTraceUV = Vec2f(-1,-1);
        lastTracePixelInterval = 0;
        return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
    }

    float dx = setting_trace_stepsize * (uMax - uMin);
    float dy = setting_trace_stepsize * (vMax - vMin);

    float a = (Vec2f(dx, dy).transpose() * gradH * Vec2f(dx, dy));
    float b = (Vec2f(dy, -dx).transpose() * gradH * Vec2f(dy, -dx));
    float errorInPixel = 0.2f + 0.2f * (a+b)/a;

    if (errorInPixel*setting_trace_minImprovementFactor > dist && std::isfinite(idepth_max))
    {
        lastTraceUV = Vec2f((uMax+uMin)*0.5f, (vMax+vMin)*0.5f);
        lastTracePixelInterval = dist;
        return lastTraceStatus = ImmaturePointStatus::IPS_BADCONDITION;
    }

    if (errorInPixel > 10) errorInPixel = 10;

    dx /= dist;
    dy /= dist;

    int numSteps = 1.9999f + dist / setting_trace_stepsize;
    Mat22f Rplane = hostToFrame_KRKi.topLeftCorner<2,2>();

    float randShift = uMin*1000 - floorf(uMin*1000);
    float ptx = uMin - randShift*dx;
    float pty = vMin - randShift*dy;

    Vec2f rotatetPattern[MAX_RES_PER_POINT];
    for (int idx=0; idx<patternNum; idx++)
        rotatetPattern[idx] = Rplane * Vec2f(patternP[idx][0], patternP[idx][1]);

    if(!std::isfinite(dx) || !std::isfinite(dy))
    {
        lastTracePixelInterval = 0;
        lastTraceUV = Vec2f(-1,-1);
        return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
    }

    float errors[100];
    float bestU=0, bestV=0, bestEnergy=1e10;
    int bestIdx=-1;
	
    if (numSteps >= 100) numSteps = 99;
	
    for (int i=0; i<numSteps; i++)
    {
        float energy=0;
		float energy_depth=0;
        for (int idx=0; idx<patternNum; idx++)
        {
            float hitColor = getInterpolatedElement31(frame->dI[cam_id],
                                    (float)(ptx+rotatetPattern[idx][0]),
                                    (float)(pty+rotatetPattern[idx][1]),
                                    wG[0]);
            if (!std::isfinite(hitColor))
            {
                energy += 1e5;
                continue;
            }
			
            float residual = hitColor - (float)(hostToFrame_affine[0] * color[idx] + hostToFrame_affine[1]);
            
            float hw = fabs(residual) < setting_huberTH ? 1 : setting_huberTH / fabs(residual);
            energy += hw * residual * residual * (2 - hw);
        }

        errors[i] = energy;

        if (energy < bestEnergy)
        {
            bestU = ptx;
            bestV = pty;
            bestEnergy = energy;
            bestIdx = i;
        }
		
        ptx += dx;
        pty += dy;
    }

    float secondBest=1e10;
    for (int i=0; i<numSteps; i++)
    {
        if ((i < bestIdx - setting_minTraceTestRadius || i > bestIdx + setting_minTraceTestRadius) && errors[i] < secondBest)
            secondBest = errors[i];
    }

    float newQuality = secondBest / bestEnergy;
    if (newQuality < quality || numSteps > 10)
        quality = newQuality;

    float uBak=bestU, vBak=bestV, gnstepsize=1, stepBack=0;
    if (setting_trace_GNIterations > 0) bestEnergy = 1e5;
    int gnStepsGood=0, gnStepsBad=0;

    for (int it=0; it<setting_trace_GNIterations; it++)
    {
        float H = 1, b = 0, energy=0;
        float H_depth = 1, b_depth = 0, energy_depth=0;
        for (int idx=0; idx<patternNum; idx++)
        {
            Vec3f hitColor = getInterpolatedElement33(frame->dI[cam_id],
                    (float)(bestU+rotatetPattern[idx][0]),
                    (float)(bestV+rotatetPattern[idx][1]),wG[0]);

            if(!std::isfinite((float)hitColor[0])) {energy += 1e5; continue;}

            float residual = hitColor[0] - (hostToFrame_affine[0] * color[idx] + hostToFrame_affine[1]);

            float dResdDist = dx*hitColor[1] + dy*hitColor[2];
            float hw = fabs(residual) < setting_huberTH ? 1 : setting_huberTH / fabs(residual);
			
            H += hw * dResdDist * dResdDist;
            b += hw * residual * dResdDist;
            energy += weights[idx]*weights[idx]*hw * residual * residual * (2 - hw);
        }

        if (energy > bestEnergy)
        {
            gnStepsBad++;
            stepBack *= 0.5f;
            bestU = uBak + stepBack*dx;
            bestV = vBak + stepBack*dy;
        }
        else
        {
            gnStepsGood++;
            float step = -gnstepsize * b/H;
            if (step < -0.5) step = -0.5;
            else if (step > 0.5) step = 0.5;
            if (!std::isfinite(step)) step = 0;
			
            uBak = bestU;
            vBak = bestV;
            stepBack = step;

            bestU += step*dx;
            bestV += step*dy;
            bestEnergy = energy;
        }

        if (fabsf(stepBack) < setting_trace_GNThreshold) break;
    }

    if (!(bestEnergy < energyTH*setting_trace_extraSlackOnTH))
    {
        lastTracePixelInterval=0;
        lastTraceUV = Vec2f(-1,-1);
        if (lastTraceStatus == ImmaturePointStatus::IPS_OUTLIER)
            return lastTraceStatus = ImmaturePointStatus::IPS_OOB;
        else
            return lastTraceStatus = ImmaturePointStatus::IPS_OUTLIER;
    }

    if (dx*dx > dy*dy)
    {
        idepth_min = (pr[2]*(bestU - errorInPixel*dx) - pr[0]) / (hostToFrame_Kt[0] - hostToFrame_Kt[2]*(bestU - errorInPixel*dx));
        idepth_max = (pr[2]*(bestU + errorInPixel*dx) - pr[0]) / (hostToFrame_Kt[0] - hostToFrame_Kt[2]*(bestU + errorInPixel*dx));
    }
    else
    {
        idepth_min = (pr[2]*(bestV - errorInPixel*dy) - pr[1]) / (hostToFrame_Kt[1] - hostToFrame_Kt[2]*(bestV - errorInPixel*dy));
        idepth_max = (pr[2]*(bestV + errorInPixel*dy) - pr[1]) / (hostToFrame_Kt[1] - hostToFrame_Kt[2]*(bestV + errorInPixel*dy));
    }

    if (idepth_min > idepth_max) std::swap<float>(idepth_min, idepth_max);

    if (!std::isfinite(idepth_min) || !std::isfinite(idepth_max) || (idepth_max < 0))
    {
        lastTracePixelInterval=0;
        lastTraceUV = Vec2f(-1,-1);
        return lastTraceStatus = ImmaturePointStatus::IPS_OUTLIER;
    }

    lastTracePixelInterval = 2 * errorInPixel;
    lastTraceUV = Vec2f(bestU, bestV);
    return lastTraceStatus = ImmaturePointStatus::IPS_GOOD;
}

// Linearizes the photometric residual of an immature point w.r.t. its inverse depth.
double ImmaturePoint::linearizeResidual(
        CalibHessian *  HCalib,
        const float outlierTHSlack,
        ImmaturePointTemporaryResidual* tmpRes,
        float &Hdd, float &bd,
        float idepth)
{
    if(tmpRes->state_state == ResState::OOB)
    {
        tmpRes->state_NewState = ResState::OOB;
        return tmpRes->state_energy;
    }

    FrameFramePrecalc* precalc = &(host->targetPrecalc[tmpRes->target->idx]);

    float energyLeft = 0;

    const Eigen::Vector3f* dIl = tmpRes->target->dI[this->cam_id];

	if (dIl == nullptr)
	{
		return 0.0f;
	}

    const Mat33f &PRE_RTll = precalc->PRE_RTll[this->cam_id];
    const Vec3f &PRE_tTll = precalc->PRE_tTll[this->cam_id];

    Vec2f affLL = precalc->PRE_aff_mode;

    for(int idx = 0; idx < patternNum; idx++)
    {
        int dx = patternP[idx][0];
        int dy = patternP[idx][1];

        float drescale, u, v, new_idepth;
        float Ku, Kv;
        Vec3f KliP;

        if(!projectPoint(this->u, this->v, idepth, dx, dy, HCalib,
                PRE_RTll, PRE_tTll, drescale, u, v, Ku, Kv, KliP, new_idepth, this->cam_id))
        {
            tmpRes->state_NewState = ResState::OOB;
            return tmpRes->state_energy;
        }

        Vec3f hitColor = getInterpolatedElement33(dIl, Ku, Kv, wG[0]);

        if(!std::isfinite((float)hitColor[0]))
        {
            tmpRes->state_NewState = ResState::OOB;
            return tmpRes->state_energy;
        }

        float residual = hitColor[0] - (affLL[0] * color[idx] + affLL[1]);

        float hw = fabsf(residual) < setting_huberTH ? 1 : setting_huberTH / fabsf(residual);

        energyLeft += weights[idx] * weights[idx] * hw * residual * residual * (2 - hw);

        float dxInterp = hitColor[1] * HCalib->fxl_cam(this->cam_id);
        float dyInterp = hitColor[2] * HCalib->fyl_cam(this->cam_id);
        
        float d_idepth = derive_idepth(PRE_tTll, u, v, dx, dy, dxInterp, dyInterp, drescale);
        
        hw *= weights[idx] * weights[idx];
        
        Hdd += (hw * d_idepth) * d_idepth;

        bd += (hw * residual) * d_idepth;
    }

    if(energyLeft > energyTH * outlierTHSlack)
    {
        energyLeft = energyTH * outlierTHSlack;
        tmpRes->state_NewState = ResState::OUTLIER;
    }
    else
    {
        tmpRes->state_NewState = ResState::IN;
    }

    tmpRes->state_NewEnergy = energyLeft;

    return energyLeft;
}

}
