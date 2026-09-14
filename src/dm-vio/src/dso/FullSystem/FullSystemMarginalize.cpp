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

#include "FullSystem/FullSystem.h"

#include "stdio.h"
#include "util/globalFuncs.h"
#include <Eigen/LU>
#include <algorithm>
#include "IOWrapper/ImageDisplay.h"
#include "util/globalCalib.h"

#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include "FullSystem/ResidualProjections.h"
#include "FullSystem/ImmaturePoint.h"

#include "OptimizationBackend/EnergyFunctional.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"

#include "IOWrapper/Output3DWrapper.h"

#include "FullSystem/CoarseTracker.h"

namespace dso
{
void FullSystem::flagFramesForMarginalization(FrameHessian* newFH)
{
	// Early-out: keep only the newest setting_maxFrames frames.
	if(setting_minFrameAge > setting_maxFrames)
	{
		for(int i=setting_maxFrames;i<(int)frameHessians.size();i++)
		{
			FrameHessian* fh = frameHessians[i-setting_maxFrames];
			fh->flaggedForMarginalization = true;
		}
		return;
	}

    // Pass 1: flag frames with too few points or large affine drift.
	int flagged = 0;
  const bool protectAnchors = (setting_isTwoCameraMode());


  const float kAnchorRichAlpha = 1.5f;
  const int   kAnchorRichMinAbs = 100;  // min abs prevents median=0 from making everything rich
  std::vector<int> anchorsVec;
  anchorsVec.reserve(frameHessians.size());

  for (FrameHessian* f : frameHessians)
  {
    int a = 0;
    if (f)
    {
      for (PointHessian* ph : f->pointHessians)
        if (ph != 0 && ph->hasDepthPrior) a++;
    }
    anchorsVec.push_back(a);
  }
  int medianAnchors = 0;
  if (!anchorsVec.empty())
  {
    const size_t mid = anchorsVec.size() / 2;
    std::nth_element(anchorsVec.begin(), anchorsVec.begin() + mid, anchorsVec.end());
    medianAnchors = anchorsVec[mid];
  }

  const int kAnchorRichDyn = std::max(kAnchorRichMinAbs, (int)std::lround(kAnchorRichAlpha * (float)medianAnchors));
  const float kRelaxMinRemain  = 0.3f;
  const float kRelaxMaxLogAff  = 1.7f;
  const float kHardBadInRatio  = 0.08f;
  const float kHardBadAffMul   = 2.0f;

  int nRichFrames = 0;
  int nRelaxedFrames = 0;
  int nHardBadFrames = 0;
  int nWantedFlag = 0;

	for(int i=0;i<(int)frameHessians.size();i++)
  {
    FrameHessian* fh = frameHessians[i];
    int in  = fh->pointHessians.size() + fh->immaturePoints.size();
    int out = fh->pointHessiansMarginalized.size() + fh->pointHessiansOut.size();

    Vec2 refToFh = AffLight::fromToVecExposure( frameHessians.back()->ab_exposure, fh->ab_exposure, frameHessians.back()->aff_g2l(), fh->aff_g2l());

    int anchorsHere = 0;
    for (PointHessian* ph : fh->pointHessians)
      if (ph != 0 && ph->hasDepthPrior) anchorsHere++;

    float minRemainEff = setting_minPointsRemaining;
    float maxLogAffEff = setting_maxLogAffFacInWindow;

    const float denom  = (float)(in + out);
    const float inRatio = (denom > 0.f) ? ((float)in / denom) : 0.f;
    const float logAff  = fabs(logf((float)refToFh[0]));

    const bool hardBad = (inRatio < kHardBadInRatio) || (logAff > kHardBadAffMul * setting_maxLogAffFacInWindow);
    if (hardBad) nHardBadFrames++;

    const bool isRich = (anchorsHere >= kAnchorRichDyn);
    if (isRich) nRichFrames++;

    const bool relaxedApplied = (protectAnchors && isRich && !hardBad);
    if (relaxedApplied)
    {
      minRemainEff *= kRelaxMinRemain;
      maxLogAffEff *= kRelaxMaxLogAff;
      nRelaxedFrames++;
    }

    const bool wantsFlag = (in < minRemainEff * (in + out)) || (logAff > maxLogAffEff);
    if (wantsFlag) nWantedFlag++;

    if (wantsFlag && ((int)frameHessians.size()) - flagged > setting_minFrames)
    {
      fh->flaggedForMarginalization = true;
      flagged++;
    }
  }

    // Pass 2: if still too many, flag the frame with the smallest baseline.
	
	if((int)frameHessians.size()-flagged >= setting_maxFrames)
	{
		double smallestScore = 1;
		FrameHessian* toMarginalize=0;
		FrameHessian* latest = frameHessians.back();

		for(FrameHessian* fh : frameHessians)
		{
			if(fh->frameID > latest->frameID-setting_minFrameAge || fh->frameID == 0) continue;

			double distScore = 0;
			for(FrameFramePrecalc &ffh : fh->targetPrecalc)
			{
				if(ffh.target->frameID > latest->frameID-setting_minFrameAge+1 || ffh.target == ffh.host) continue;
				distScore += 1/(1e-5+ffh.distanceLL[0]);
			}
			distScore *= -sqrtf(fh->targetPrecalc.back().distanceLL[0]);

			if(distScore < smallestScore)
			{
				smallestScore = distScore;
				toMarginalize = fh;
			}
		}

		toMarginalize->flaggedForMarginalization = true;
		flagged++;
	}
}




void FullSystem::marginalizeFrame(FrameHessian* frame)
{

	assert((int)frame->pointHessians.size()==0);


	ef->marginalizeFrame(frame->efFrame);

	// Drop all observations of existing points in that frame.

	for(FrameHessian* fh : frameHessians)
	{
		if(fh==frame) continue;

		for(PointHessian* ph : fh->pointHessians)
		{
			for(unsigned int i=0;i<ph->residuals.size();i++)
			{
				PointFrameResidual* r = ph->residuals[i];
				if(r->target == frame)
				{
					if(ph->lastResiduals[0].first == r)
						ph->lastResiduals[0].first=0;
					else if(ph->lastResiduals[1].first == r)
						ph->lastResiduals[1].first=0;


					if(r->host->frameID < r->target->frameID)
						statistics_numForceDroppedResFwd++;
					else
						statistics_numForceDroppedResBwd++;

					ef->dropResidual(r->efResidual);
					deleteOut<PointFrameResidual>(ph->residuals,i);
					break;
				}
			}
		}
	}

    // efFrame is deleted here because dropResidual needed its frameID.
    delete frame->efFrame;
	frame->efFrame = nullptr;

	{
		std::vector<FrameHessian*> v;
		v.push_back(frame);

		// Match the global layout the viewer currently uses.
		int numCams = lastActiveCams_;
		if (numCams <= 0) numCams = 1;

		bool stereoStatus = (numCams > THERMAL);

		for (IOWrap::Output3DWrapper* ow : outputWrapper)
			ow->publishKeyframes(v, stereoStatus, &Hcalib, numCams);
	}



	frame->shell->marginalizedAt = frameHessians.back()->shell->id;
	frame->shell->movedByOpt = frame->w2c_leftEps().norm();

	auto frameID = frame->frameID;

	deleteOutOrder<FrameHessian>(frameHessians, frame);
	for(unsigned int i=0;i<frameHessians.size();i++)
		frameHessians[i]->idx = i;


    int numDel = 0;
    for(auto it = ef->connectivityMap.begin(); it != ef->connectivityMap.end();)
    {
        int host = (int)(it->first >> 32);
        int target = (int)(it->first & (uint64_t)0xFFFFFFFF);
        if(host == frameID || target == frameID)
        {
            numDel++;
            it = ef->connectivityMap.erase(it);
        }else
        {
            it++;
        }
    }

    setPrecalcValues();
	ef->setAdjointsF(&Hcalib);
}




}
