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

#include "FullSystem/CoarseInitializer.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/Residuals.h"
#include "FullSystem/PixelSelector.h"
#include "FullSystem/PixelSelector2.h"
#include "util/nanoflann.h"

#include <opencv2/highgui/highgui.hpp>

#if !defined(__SSE3__) && !defined(__SSE2__) && !defined(__SSE1__)
#include "SSE2NEON.h"
#endif

namespace dso
{

CoarseInitializer::CoarseInitializer(int ww, int hh, int numCameras)
        : thisToNext_aff(0, 0), thisToNext(SE3()), numCameras(numCameras)
{
	for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
	{
		points[lvl] = 0;
		numPoints[lvl] = 0;
	}

	for(int cam_id=0; cam_id<MAX_CAM_NUM; cam_id++)
	{
		for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
		{
			points_cam[cam_id][lvl] = 0;
			numPoints_cam[cam_id][lvl] = 0;
		}
	}

	JbBuffer.resize(ww * hh * setting_numCams);
	JbBuffer_new.resize(ww * hh * setting_numCams);

	frameID=-1;
	fixAffine=true;
	printDebug=false;

	wM.diagonal()[0] = wM.diagonal()[1] = wM.diagonal()[2] = SCALE_XI_ROT;
	wM.diagonal()[3] = wM.diagonal()[4] = wM.diagonal()[5] = SCALE_XI_TRANS;
	wM.diagonal()[6] = SCALE_A;
	wM.diagonal()[7] = SCALE_B;
}

CoarseInitializer::~CoarseInitializer()
{
	for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
	{
		if(points[lvl] != 0) delete[] points[lvl];
	}

	for(int cam_id=0; cam_id<MAX_CAM_NUM; cam_id++)
	{
		for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
		{
			if(points_cam[cam_id][lvl] != 0) delete[] points_cam[cam_id][lvl];
		}
	}

}

bool CoarseInitializer::trackMutliCamFrame(FrameHessian* newFrameHessian, std::vector<IOWrap::Output3DWrapper*> &wraps)
{
	newFrame = newFrameHessian;

    for(IOWrap::Output3DWrapper* ow : wraps)
        ow->pushLiveFrame(newFrameHessian);

	int maxIterations[] = {5,5,10,30,50};

	alphaK = 2.5*2.5;
	alphaW = 150*150;
	regWeight = 0.8;
	setting_isTwoCameraMode() ? couplingWeight= 1.0 : couplingWeight = 0.0;

    if(setting_isTwoCameraMode())
    {
        // frameID starts at -1. snappedAt is set when snapping happens.
        const bool freezeDepth = (!snapped) || (frameID <= snappedAt + 2);
        couplingWeight = freezeDepth ? 0.0f : 0.5f;
    }
    else
    {
        couplingWeight = 0.0f;
    }

	int numPointsTotal[PYR_LEVELS]={0};
	if(!snapped)
	{
		thisToNext.translation().setZero();

		for(int cam_id=0; cam_id<setting_numCams; cam_id++)
		{
			for(int lvl=0;lvl<pyrLevelsUsed;lvl++)
			{
				int npts = numPoints_cam[cam_id][lvl];
				Pnt* ptsl = points_cam[cam_id][lvl];
				numPointsTotal[lvl] += npts;

				if(setting_isTwoCameraMode())
				{
					for(int i=0;i<npts;i++)
					{
						if(lvl != 0)
						{
							ptsl[i].lastHessian = 0;
							continue;
						}

						const float id_st = ptsl[i].idepth_matched;
						if(!std::isfinite(id_st) || std::fabs(id_st) <= 0.0f)
						{
							// Invalid depth anchor: exclude, otherwise coupling pulls it to 0.
							ptsl[i].isGood = false;
							ptsl[i].iR = 0.f;
							ptsl[i].idepth_new = 0.f;
							ptsl[i].lastHessian = 0;
							continue;
						}

						const float idepth_abs = std::fabs(id_st);
						const float depth_from_stereo = 1.0f / idepth_abs; // [m]

						if(std::isfinite(depth_from_stereo) &&
							depth_from_stereo > setting_matchDepthMin &&
							depth_from_stereo < setting_matchDepthMax)
						{
							ptsl[i].isGood = true;
							ptsl[i].iR = idepth_abs;
							ptsl[i].idepth_new = idepth_abs;
							ptsl[i].lastHessian = 0;
						}
						else
						{
							// Out of range: exclude (critical with couplingWeight).
							ptsl[i].isGood = false;
							ptsl[i].iR = 0.f;
							ptsl[i].idepth_new = 0.f;
							ptsl[i].lastHessian = 0;
						}
					}
				}
				else
				{
					for(int i=0;i<npts;i++)
					{
						ptsl[i].iR = 1;
						ptsl[i].idepth_new = 1;
						ptsl[i].lastHessian = 0;
					}
				}
			}
		}
	}

	SE3 refToNew_current = thisToNext;
	AffLight refToNew_aff_current = thisToNext_aff;

	if(firstFrame->ab_exposure>0 && newFrame->ab_exposure>0)
		refToNew_aff_current = AffLight(logf(newFrame->ab_exposure /  firstFrame->ab_exposure),0);

	Vec3f latestRes = Vec3f::Zero();
	for(int lvl=pyrLevelsUsed-1; lvl>=0; lvl--)
	{
		// An empty level makes the pose update unstable (wrong initial scale).
		int nptsLevel = 0;
		for(int cam_id=0; cam_id<setting_numCams; cam_id++)
			nptsLevel += numPoints_cam[cam_id][lvl];
		if(nptsLevel <= 0)
			continue;

            if(lvl<pyrLevelsUsed-1)
            {
                // Parent level may have no points during initialization.
                if(numPoints_cam[0][lvl+1] > 0)
                {
                    propagateDownPerCam(lvl+1);
                }
            }

		Mat88f H, Hsc; Vec8f b,bsc;

		resetPointsPerCam(lvl);

		Vec3f resOld = calcResAndGSPerCam(lvl, H, b, Hsc, bsc, refToNew_current, refToNew_aff_current, false);

		applyStepPerCam(lvl);

		float lambda = 0.1;
		float eps = 1e-4;
		int fails=0;

		if(printDebug)
		{
			printf("lvl %d, it %d (l=%f) %s: %.3f+%.5f -> %.3f+%.5f (%.3f->%.3f) (|inc| = %f)! \t",
					lvl, 0, lambda,
					"INITIA",
					sqrtf((float)(resOld[0] / resOld[2])),
					sqrtf((float)(resOld[1] / resOld[2])),
					sqrtf((float)(resOld[0] / resOld[2])),
					sqrtf((float)(resOld[1] / resOld[2])),
					(resOld[0]+resOld[1]) / resOld[2],
					(resOld[0]+resOld[1]) / resOld[2],
					0.0f);
			std::cout << refToNew_current.log().transpose() << " AFF " << refToNew_aff_current.vec().transpose() <<"\n";
		}

		int iteration=0;
		while(true)
		{

			Mat88f Hl = H;
			for(int i=0;i<8;i++) Hl(i,i) *= (1+lambda);
			Vec8f bl = b - bsc*(1/(1+lambda));

			Hl = wM * Hl * wM * (0.01f/(w[lvl]*h[lvl]*setting_numCams));
			bl = wM * bl * (0.01f/(w[lvl]*h[lvl]*setting_numCams));

			Vec8f inc;

			if(fixAffine)
			{
				inc.head<6>() = - (wM.toDenseMatrix().topLeftCorner<6,6>() * (Hl.topLeftCorner<6,6>().ldlt().solve(bl.head<6>())));
				inc.tail<2>().setZero();
			}
			else
				inc = - (wM * (Hl.ldlt().solve(bl)));

			SE3 refToNew_new = SE3::exp(inc.head<6>().cast<double>()) * refToNew_current;
			AffLight refToNew_aff_new = refToNew_aff_current;
			refToNew_aff_new.a += inc[6];
			refToNew_aff_new.b += inc[7];

			doStepPerCam(lvl, lambda, inc);

			Mat88f H_new, Hsc_new; Vec8f b_new, bsc_new;
			Vec3f resNew = calcResAndGSPerCam(lvl, H_new, b_new, Hsc_new, bsc_new, refToNew_new, refToNew_aff_new, false);

			Vec3f regEnergy = calcEC(lvl);
			
			float eTotalNew = (resNew[0]+resNew[1]+regEnergy[1]);
			float eTotalOld = (resOld[0]+resOld[1]+regEnergy[0]);

			bool accept = eTotalOld > eTotalNew;

			if(printDebug)
			{
				printf("lvl %d, it %d (l=%f) %s: %.5f + %.5f + %.5f -> %.5f + %.5f + %.5f (%.2f->%.2f) (|inc| = %f)! \t",
						lvl, iteration, lambda,
						(accept ? "ACCEPT" : "REJECT"),
						sqrtf((float)(resOld[0] / resOld[2])),
						sqrtf((float)(regEnergy[0] / regEnergy[2])),
						sqrtf((float)(resOld[1] / resOld[2])),
						sqrtf((float)(resNew[0] / resNew[2])),
						sqrtf((float)(regEnergy[1] / regEnergy[2])),
						sqrtf((float)(resNew[1] / resNew[2])),
						eTotalOld / resNew[2],
						eTotalNew / resNew[2],
						inc.norm());
				std::cout << refToNew_new.log().transpose() << " AFF " << refToNew_aff_new.vec().transpose() <<"\n";
			}
			
			if(accept)
			{
				const float epsilon = 1e-3;
				// Only allow snapping if we actually optimized on points.
				if(nptsLevel > 0 && resNew[1] <= alphaK * nptsLevel + epsilon)
					snapped = true;

				H = H_new;
				b = b_new;
				Hsc = Hsc_new;
				bsc = bsc_new;
				resOld = resNew;
				refToNew_aff_current = refToNew_aff_new;
				refToNew_current = refToNew_new;

				applyStepPerCam(lvl);

				optReg(lvl);

				lambda *= 0.5;
				fails=0;
				if(lambda < 0.0001) lambda = 0.0001;
			}
			else
			{
				fails++;
				lambda *= 4;
				if(lambda > 10000) lambda = 10000;
			}

			bool quitOpt = false;

			if(!(inc.norm() > eps) || iteration >= maxIterations[lvl] || fails >= 2)
			{
				Mat88f H,Hsc; Vec8f b,bsc;

				quitOpt = true;
			}

			if(quitOpt) break;
			iteration++;
		}
		latestRes = resOld;
	}

	thisToNext = refToNew_current;
	thisToNext_aff = refToNew_aff_current;

	for(int i=0;i<pyrLevelsUsed-1;i++)
	{

        if (numPoints_cam[0][i] <= 0) continue;
        if (numPoints_cam[0][i+1] <= 0) continue;
        if (points_cam[0][i] == nullptr) continue;
        if (points_cam[0][i+1] == nullptr) continue;
        propagateUpPerCam(i);
	}
	
	frameID++;
	if(!snapped) snappedAt=0; 

	if(snapped && snappedAt==0)
		snappedAt = frameID;

    debugPlotPerCam(0,wraps);

	return snapped && frameID > snappedAt+5;
}

void CoarseInitializer::debugPlotPerCam(int lvl, std::vector<IOWrap::Output3DWrapper*> &wraps)
{
    bool needCall = false;
    for(IOWrap::Output3DWrapper* ow : wraps)
        needCall = needCall || ow->needPushDepthImage();
    if(!needCall) return;

	int wl = w[lvl], hl = h[lvl];
	std::vector<Eigen::Vector3f*> colorRef(setting_numCams);
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
		colorRef[cam_id] = firstFrame->dIp[cam_id][lvl];

	std::vector<MinimalImageB3*> iRImgs(setting_numCams, nullptr);
	for (int cam_id=0; cam_id < setting_numCams; cam_id++)
	{
		iRImgs[cam_id] = new MinimalImageB3(wl, hl);
		iRImgs[cam_id]->setBlack();
	}

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		for(int i=0;i<wl*hl;i++)
		{
			iRImgs[cam_id]->at(i) = Vec3b(colorRef[cam_id][i][0],colorRef[cam_id][i][0],colorRef[cam_id][i][0]);
		}
	}

	int npts[setting_numCams];
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		npts[cam_id] = numPoints_cam[cam_id][lvl];
		
		float nid = 0, sid=0;
		for(int i=0;i<npts[cam_id];i++)
		{
			Pnt* point = points_cam[cam_id][lvl]+i;
			if(point->isGood)
			{
				nid++;
				sid += point->iR;
			}
		}
		float fac = nid / sid;

		for(int i=0;i<npts[cam_id];i++)
		{
			Pnt* point = points_cam[cam_id][lvl]+i;

			if(!point->isGood)
				iRImgs[cam_id]->setPixel9(point->u+0.5f,point->v+0.5f,Vec3b(0,0,0));
			else
				iRImgs[cam_id]->setPixel9(point->u+0.5f,point->v+0.5f,makeRainbow3B(point->iR*fac));
		}
	}

    for(IOWrap::Output3DWrapper* ow : wraps)
	{
        ow->pushDepthImagePerCam(iRImgs);
	}

	for (MinimalImageB3* img : iRImgs)
	{
		if (img) delete img;
	}
}

Vec3f CoarseInitializer::calcResAndGSPerCam(
		int lvl, Mat88f &H_out, Vec8f &b_out,
		Mat88f &H_out_sc, Vec8f &b_out_sc,
		const SE3 &refToNew, AffLight refToNew_aff,
		bool plot)
{
	int wl = w[lvl], hl = h[lvl];

    double totalEnergy = 0;
    int totalPoints = 0;

	Eigen::Vector2f r2new_aff = Eigen::Vector2f(exp(refToNew_aff.a), refToNew_aff.b);

	std::vector<Eigen::Vector3f*> colorRef_cam(setting_numCams);
	std::vector<Eigen::Vector3f*> colorNew_cam(setting_numCams);
	
	std::vector<Mat33f> RKi_cam(setting_numCams);
	std::vector<Vec3f> t_cam(setting_numCams);

	std::vector<float> fxl_cam(setting_numCams);
	std::vector<float> fyl_cam(setting_numCams);
	std::vector<float> cxl_cam(setting_numCams);
	std::vector<float> cyl_cam(setting_numCams);

	std::vector<SE3> refToNew_cam(setting_numCams);
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		colorRef_cam[cam_id] = firstFrame->dIp[cam_id][lvl];
		colorNew_cam[cam_id] = newFrame->dIp[cam_id][lvl];
		
		refToNew_cam[cam_id] = T_cam_ref[cam_id]*refToNew*T_ref_cam[cam_id];

		RKi_cam[cam_id] = (refToNew_cam[cam_id].rotationMatrix() * Ki_cam[cam_id][lvl]).cast<float>();
		t_cam[cam_id] = refToNew_cam[cam_id].translation().cast<float>();

		fxl_cam[cam_id] = fx_cam[cam_id][lvl];
		fyl_cam[cam_id] = fy_cam[cam_id][lvl];
		cxl_cam[cam_id] = cx_cam[cam_id][lvl];
		cyl_cam[cam_id] = cy_cam[cam_id][lvl];
	}

    for(auto&& acc9 : acc9s)
    {
        acc9.initialize();
    }
    for(auto&& E : accE)
    {
        E.initialize();
    }
	
	std::vector<int> cumulativeCounts(setting_numCams + 1, 0);
	for(int cam_id=0; cam_id < setting_numCams; cam_id++)
	{
		cumulativeCounts[cam_id + 1] = cumulativeCounts[cam_id] + numPoints_cam[cam_id][lvl];
	}
	int npts_total = cumulativeCounts[setting_numCams];

	// Empty level: return zeros, solving an empty system gives NaNs.
	if(npts_total <= 0)
	{
		H_out.setZero();
		b_out.setZero();
		H_out_sc.setZero();
		b_out_sc.setZero();
		return Vec3f(0, 0, 0);
	}

	JbBuffer.resize(npts_total);
	JbBuffer_new.resize(npts_total);

    auto processPointsForReduce = [&](int min=0, int max=1, double* stats=0, int tid=0)
	{
		auto& acc9 = acc9s[tid];
		auto& E = accE[tid];

		for(int i = min; i < max; i++)
		{
			int cam_id = std::upper_bound(cumulativeCounts.begin(), cumulativeCounts.end(), i) - cumulativeCounts.begin() - 1;
			int idx_in_cam = i - cumulativeCounts[cam_id];

			Pnt* ptsl = points_cam[cam_id][lvl];
			Pnt* point = ptsl + idx_in_cam;

			JbBuffer_new[i].setZero();

			point->maxstep = 1e10;
			if(!point->isGood)
			{
				E.updateSingle((float) (point->energy[0]));
				point->energy_new = point->energy;
				point->isGood_new = false;
				continue;
			}

			VecNRf dp0, dp1, dp2, dp3, dp4, dp5, dp6, dp7, dd, r;

			bool isGood = true;
			float energy = 0;
			for(int idx = 0; idx < patternNum; idx++)
			{
				int dx = patternP[idx][0];
				int dy = patternP[idx][1];

				Vec3f pt = RKi_cam[cam_id] * Vec3f(point->u + dx, point->v + dy, 1) + t_cam[cam_id] * point->idepth_new;

				float u = pt[0] / pt[2];
				float v = pt[1] / pt[2];

				float Ku = fxl_cam[cam_id] * u + cxl_cam[cam_id];
				float Kv = fyl_cam[cam_id] * v + cyl_cam[cam_id];

				float new_idepth = point->idepth_new / pt[2];

				if(!(Ku > 1 && Kv > 1 && Ku < wl - 2 && Kv < hl - 2 && new_idepth > 0))
				{
					isGood = false;
					break;
				}

				Vec3f hitColor = getInterpolatedElement33BiCub(colorNew_cam[cam_id], Ku, Kv, wl);

				float rlR = getInterpolatedElement31(colorRef_cam[cam_id], point->u + dx, point->v + dy, wl);

				if(!std::isfinite(rlR) || !std::isfinite((float) hitColor[0]))
				{
					isGood = false;
					break;
				}

				float residual = hitColor[0] - r2new_aff[0] * rlR - r2new_aff[1];

				float hw = fabs(residual) < setting_huberTH ? 1 : setting_huberTH / fabs(residual);
				energy += hw * residual * residual * (2 - hw);
				
				float dxdd = (t_cam[cam_id][0] - t_cam[cam_id][2] * u) / pt[2];
				float dydd = (t_cam[cam_id][1] - t_cam[cam_id][2] * v) / pt[2];

				if(hw < 1) hw = sqrtf(hw);
				float dxInterp = hw * hitColor[1] * fxl_cam[cam_id];
				float dyInterp = hw * hitColor[2] * fyl_cam[cam_id];

				Vec6f dp_pose;
				dp_pose << new_idepth * dxInterp,
						new_idepth * dyInterp,
						-new_idepth * (u * dxInterp + v * dyInterp),
						-u * v * dxInterp - (1 + v * v) * dyInterp,
						(1 + u * u) * dxInterp + u * v * dyInterp,
						-v * dxInterp + u * dyInterp;

				dp_pose = T_ref_cam_Adj[cam_id] * dp_pose;

				dp0[idx] = dp_pose[0];
				dp1[idx] = dp_pose[1];
				dp2[idx] = dp_pose[2];
				dp3[idx] = dp_pose[3];
				dp4[idx] = dp_pose[4];
				dp5[idx] = dp_pose[5];

				dp6[idx] = -hw * r2new_aff[0] * rlR;
				dp7[idx] = -hw * 1;

				Vec6f dd_pose;
				dd_pose << dxInterp*dxdd, dyInterp*dydd, 0,0,0,0;
				dd_pose = T_ref_cam_Adj[cam_id] * dd_pose;

				dd[idx]   = dd_pose[0];

				r[idx] = hw * residual;

				float maxstep = 1.0f / Vec2f(dxdd * fxl_cam[cam_id], dydd * fyl_cam[cam_id]).norm();
				
				if(maxstep < point->maxstep) point->maxstep = maxstep;

				JbBuffer_new[i][0] += dp0[idx] * dd[idx];
				JbBuffer_new[i][1] += dp1[idx] * dd[idx];
				JbBuffer_new[i][2] += dp2[idx] * dd[idx];
				JbBuffer_new[i][3] += dp3[idx] * dd[idx];
				JbBuffer_new[i][4] += dp4[idx] * dd[idx];
				JbBuffer_new[i][5] += dp5[idx] * dd[idx];
				JbBuffer_new[i][6] += dp6[idx] * dd[idx];
				JbBuffer_new[i][7] += dp7[idx] * dd[idx];
				JbBuffer_new[i][8] += r[idx] * dd[idx];
				JbBuffer_new[i][9] += dd[idx] * dd[idx];
			}

			if(!isGood || energy > point->outlierTH * 20)
			{
				E.updateSingle((float) (point->energy[0]));
				point->isGood_new = false;
				point->energy_new = point->energy;
				continue;
			}

			E.updateSingle(energy);
			point->isGood_new = true;
			point->energy_new[0] = energy;

			for(int k = 0; k + 3 < patternNum; k += 4)
				acc9.updateSSE(
						_mm_load_ps(((float*) (&dp0)) + k),
						_mm_load_ps(((float*) (&dp1)) + k),
						_mm_load_ps(((float*) (&dp2)) + k),
						_mm_load_ps(((float*) (&dp3)) + k),
						_mm_load_ps(((float*) (&dp4)) + k),
						_mm_load_ps(((float*) (&dp5)) + k),
						_mm_load_ps(((float*) (&dp6)) + k),
						_mm_load_ps(((float*) (&dp7)) + k),
						_mm_load_ps(((float*) (&r)) + k));

			for(int k = ((patternNum >> 2) << 2); k < patternNum; k++)
				acc9.updateSingle(
						(float) dp0[k], (float) dp1[k], (float) dp2[k], (float) dp3[k],
						(float) dp4[k], (float) dp5[k], (float) dp6[k], (float) dp7[k],
						(float) r[k]);
		}
	};

    reduce.reduce(processPointsForReduce, 0, npts_total, 50);
	
    for(auto&& acc9 : acc9s)
    {
        acc9.finish();
    }
    for(auto&& E : accE)
    {
        E.finish();
    }

	Accumulator11 EAlpha;
	EAlpha.initialize();

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		Pnt* ptsl = points_cam[cam_id][lvl];
		int npts = numPoints_cam[cam_id][lvl];

		for(int i=0;i<npts;i++)
		{
			Pnt* point = ptsl+i;
			if(!point->isGood_new)
			{
				// Should be EAlpha; kept as is to not change tuned parameters (dso issue 52).
				accE[0].updateSingle((float)(point->energy[1]));
			}
			else
			{
				point->energy_new[1] = (point->idepth_new-1)*(point->idepth_new-1);
				accE[0].updateSingle((float)(point->energy_new[1]));
			}
		}
	}

	EAlpha.finish();

	float alphaEnergy=0;

	{
		alphaEnergy = alphaW * (EAlpha.A + refToNew.translation().squaredNorm() * npts_total);
	}

	float alphaOpt;
	if(alphaEnergy > alphaK*npts_total)
	{
		alphaOpt = 0;
		alphaEnergy = alphaK*npts_total;
	}
	else
	{
		alphaOpt = alphaW;
	}
	
	if(setting_isTwoCameraMode())
	{
		alphaOpt=0.0f;
	}
	else if(alphaEnergy > alphaK*npts_total)
	{
		alphaOpt = 0;
		alphaEnergy = alphaK*npts_total;
	}
	else
	{
		alphaOpt = alphaW;
	}

	acc9SC.initialize();
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		int npts = numPoints_cam[cam_id][lvl];
		Pnt* ptsl = points_cam[cam_id][lvl];
		for(int i=0;i<npts;i++)
		{
			Pnt* point = ptsl+i;
			if(!point->isGood_new)
				continue;

			point->lastHessian_new = JbBuffer_new[i][9];

			JbBuffer_new[i][8] += alphaOpt*(point->idepth_new - 1);
			JbBuffer_new[i][9] += alphaOpt;

			if(alphaOpt==0)
			{
				JbBuffer_new[i][8] += couplingWeight*(point->idepth_new - point->iR);
				JbBuffer_new[i][9] += couplingWeight;
			}

			JbBuffer_new[i][9] = 1/(1+JbBuffer_new[i][9]);
			acc9SC.updateSingleWeighted(
					(float)JbBuffer_new[i][0],(float)JbBuffer_new[i][1],(float)JbBuffer_new[i][2],(float)JbBuffer_new[i][3],
					(float)JbBuffer_new[i][4],(float)JbBuffer_new[i][5],(float)JbBuffer_new[i][6],(float)JbBuffer_new[i][7],
					(float)JbBuffer_new[i][8],(float)JbBuffer_new[i][9]);
		}
	}

	acc9SC.finish();

    H_out.setZero();
    b_out.setZero();
    // This needs to sum up the acc9s from all the workers!
    for(auto&& acc9 : acc9s)
    {
        H_out += acc9.H.topLeftCorner<8,8>();
        b_out += acc9.H.topRightCorner<8,1>();
    }
	H_out_sc = acc9SC.H.topLeftCorner<8,8>();
	b_out_sc = acc9SC.H.topRightCorner<8,1>();

	H_out(0,0) += alphaOpt*npts_total;
	H_out(1,1) += alphaOpt*npts_total;
	H_out(2,2) += alphaOpt*npts_total;

	Vec3f tlog = refToNew.log().head<3>().cast<float>();
	b_out[0] += tlog[0]*alphaOpt*npts_total;
	b_out[1] += tlog[1]*alphaOpt*npts_total;
	b_out[2] += tlog[2]*alphaOpt*npts_total;

	// Zero prior on translation; setting_weightZeroPriorDSOInitY is the squared weight.
    H_out(1, 1) += setting_weightZeroPriorDSOInitY;
    b_out(1) += setting_weightZeroPriorDSOInitY * refToNew.translation().y();

    H_out(0, 0) += setting_weightZeroPriorDSOInitX;
    b_out(0) += setting_weightZeroPriorDSOInitX * refToNew.translation().x();

    double A = 0;
    int num = 0;
    for(auto&& E : accE)
    {
        A += E.A;
        num += E.num;
    }

	return Vec3f(A, alphaEnergy, num);
}

Vec3f CoarseInitializer::calcEC(int lvl)
{
	int numPts=0;
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		numPts += numPoints_cam[cam_id][lvl];
	}

	if(!snapped) return Vec3f(0,0,numPts);

	AccumulatorX<2> E;
	E.initialize();
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		int npts = numPoints_cam[cam_id][lvl];
		for(int i=0;i<npts;i++)
		{
			Pnt* point = points_cam[cam_id][lvl]+i;
			if(!point->isGood_new) continue;
			float rOld = (point->idepth-point->iR);
			float rNew = (point->idepth_new-point->iR);
			E.updateNoWeight(Vec2f(rOld*rOld,rNew*rNew));

		}
	}
	E.finish();

	return Vec3f(couplingWeight*E.A1m[0], couplingWeight*E.A1m[1], E.num);
}

void CoarseInitializer::optReg(int lvl)
{
	assert(false);
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		int npts = numPoints_cam[cam_id][lvl];
		Pnt* ptsl = points_cam[cam_id][lvl];

		if(!snapped)
			return;

		for(int i=0;i<npts;i++)
		{
			Pnt* point = ptsl+i;
			if(!point->isGood) continue;

			float idnn[10];
			int nnn=0;
			for(int j=0;j<10;j++)
			{
				if(point->neighbours[j] == -1) continue;
				Pnt* other = ptsl+point->neighbours[j];
				if(!other->isGood) continue;
				idnn[nnn] = other->iR;
				nnn++;
			}

			if(nnn > 2)
			{
				std::nth_element(idnn,idnn+nnn/2,idnn+nnn);
				point->iR = (1-regWeight)*point->idepth + regWeight*idnn[nnn/2];
			}
		}
	}
}

void CoarseInitializer::propagateUpPerCam(int srcLvl)
{
	assert(srcLvl+1<pyrLevelsUsed);
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		int nptss = numPoints_cam[cam_id][srcLvl];

		int nptst = numPoints_cam[cam_id][srcLvl+1];
		
		Pnt* ptss = points_cam[cam_id][srcLvl];
		Pnt* ptst = points_cam[cam_id][srcLvl+1];

		for(int i=0;i<nptst;i++)
		{
			Pnt* parent = ptst+i;
			parent->iR=0;
			parent->iRSumNum=0;
		}

		for(int i=0;i<nptss;i++)
		{
			Pnt* point = ptss+i;
			if(!point->isGood) continue;

			Pnt* parent = ptst + point->parent;
			parent->iR += point->iR * point->lastHessian;
			parent->iRSumNum += point->lastHessian;
		}

		for(int i=0;i<nptst;i++)
		{
			Pnt* parent = ptst+i;
			if(parent->iRSumNum > 0)
			{
				parent->idepth = parent->iR = (parent->iR / parent->iRSumNum);
				parent->isGood = true;
			}
		}
	}

	optReg(srcLvl+1);
}

void CoarseInitializer::propagateDownPerCam(int srcLvl)
{
	assert(srcLvl>0);

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		int nptst = numPoints_cam[cam_id][srcLvl-1];

		Pnt* ptss = points_cam[cam_id][srcLvl];

		Pnt* ptst = points_cam[cam_id][srcLvl-1];

		for(int i=0;i<nptst;i++)
		{
			Pnt* point = ptst+i;
			Pnt* parent = ptss+point->parent;

			if(!parent->isGood || parent->lastHessian < 0.1) continue;
			if(!point->isGood)
			{
				point->iR = point->idepth = point->idepth_new = parent->iR;
				point->isGood=true;
				point->lastHessian=0;
			}
			else
			{
				float newiR = (point->iR*point->lastHessian*2 + parent->iR*parent->lastHessian) / (point->lastHessian*2+parent->lastHessian);
				point->iR = point->idepth = point->idepth_new = newiR;
				
			}
		}
	}

	optReg(srcLvl-1);
}

void CoarseInitializer::setL0CandsFromMatches(const std::vector<std::vector<cv::Point2f>>& matchPtsPerCam, CalibHessian* HCalib, FrameHessian* newFrameHessian)
{
	makeK(HCalib);
	firstFrame = newFrameHessian;
    for (int cam_id = 0; cam_id < setting_numCams; ++cam_id)
        for (int lvl=0; lvl<pyrLevelsUsed; ++lvl)
            candPixels_cam[cam_id][lvl].clear();

    const int w0 = w[0];
    const int h0 = h[0];

    for (int cam_id=0; cam_id<setting_numCams; ++cam_id)
    {
        if (cam_id >= (int)matchPtsPerCam.size()) continue;
        const auto& pts = matchPtsPerCam[cam_id];
        if (pts.empty()) continue;
				
        // L0: rounded RoMa keypoints are the candidates.
        auto& cand0 = candPixels_cam[cam_id][0];
        cand0.reserve(pts.size());

        std::vector<uint8_t> used(w0*h0, 0);

        for (const auto& p : pts)
        {
            int x = (int)std::lround(p.x);
            int y = (int)std::lround(p.y);
            if (x <= patternPadding+1 || y <= patternPadding+1 ||
                x >= w0 - patternPadding - 2 ||
                y >= h0 - patternPadding - 2)
                continue;
            int idx = x + y*w0;
            if (used[idx]) continue;
            used[idx] = 1;
            cand0.emplace_back(x, y);
        }

        // Upper levels are downsampled from L0.
        for (int lvl=1; lvl<pyrLevelsUsed; ++lvl)
        {
            const int wl = w[lvl];
            const int hl = h[lvl];
            auto& candL = candPixels_cam[cam_id][lvl];
            candL.clear();
            candL.reserve(cand0.size());

            std::vector<uint8_t> usedL(wl*hl, 0);
            for (const auto& p0 : cand0)
            {
                int xl = p0.x >> lvl;
                int yl = p0.y >> lvl;
                if (xl <= patternPadding+1 || yl <= patternPadding+1 ||
                    xl >= wl - patternPadding - 2 ||
                    yl >= hl - patternPadding - 2)
                    continue;
                int idxL = xl + yl*wl;
                if (usedL[idxL]) continue;
                usedL[idxL] = 1;
                candL.emplace_back(xl, yl);
            }
        }
    }
}

void CoarseInitializer::initializeFirstFramePointsPerCam(const std::vector<std::vector<float>>& depthPerCamL0)
{
    const int w0 = w[0];
    const int h0 = h[0];

    for (int cam_id = 0; cam_id < setting_numCams; ++cam_id)
    {
        const bool hasDepth = (cam_id < (int)depthPerCamL0.size()) && ((int)depthPerCamL0[cam_id].size() == w0 * h0);
		
        for (int lvl = 0; lvl < pyrLevelsUsed; ++lvl)
        {
            const auto& cand = candPixels_cam[cam_id][lvl];

            int validCnt = 0;
            if (lvl == 0)
            {
                if (hasDepth)
                {
                    for (const auto& pt : cand)
                    {
                        const float d = depthPerCamL0[cam_id][pt.x + pt.y * w0]; // may be signed (seed vs prior)
                        const float dAbs = std::fabs(d);
                        if (std::isfinite(dAbs) && dAbs > setting_matchDepthMin && dAbs < setting_matchDepthMax) ++validCnt;
                    }
                }
                else
                {
                    validCnt = 0;
                }
            }
            else
            {
				validCnt=0;
            }

            delete[] points_cam[cam_id][lvl];
            points_cam[cam_id][lvl] = (validCnt > 0) ? new Pnt[validCnt] : nullptr;
            numPoints_cam[cam_id][lvl] = validCnt;

            int idx = 0;
            for (const auto& pt : cand)
            {
				if (lvl != 0) break;

				if (!hasDepth) continue;
				const float dSigned = depthPerCamL0[cam_id][pt.x + pt.y * w0]; // may be signed (seed vs prior)
				const float dAbs = std::fabs(dSigned);
				if (!std::isfinite(dAbs)) continue;
				if (dAbs <= setting_matchDepthMin || dAbs >= setting_matchDepthMax) continue;

                Pnt& p = points_cam[cam_id][lvl][idx++];

                p.my_type = (lvl != 0) ? 1 : 0;
                p.u = pt.x + 0.1f;
                p.v = pt.y + 0.1f;
                p.cam_id = cam_id;
                p.isGood = true;
                p.energy.setZero();
                p.lastHessian = p.lastHessian_new = 0;
                p.outlierTH = patternNum * setting_outlierTH;

				// Sign of idepth_matched: + anchor prior, - stereo seed only.
				const float id = 1.0f / dAbs;
				p.idepth_matched = (dSigned >= 0.f) ? id : -id;

				// Geometry depth is always positive.
				p.idepth = p.iR = id;
            }
        }
    }
}

std::vector<cv::Point2i> CoarseInitializer::getL0SelectedPointsForCam(int cam_id) const
{
    std::vector<cv::Point2i> out;
    if (cam_id < 0 || cam_id >= setting_numCams) return out;
    const int lvl = 0;
    out.reserve(candPixels_cam[cam_id][lvl].size());
    for (const auto& p : candPixels_cam[cam_id][lvl])
        out.emplace_back(p.x, p.y);
    return out;
}

void CoarseInitializer::finalizeFirstFrameInit()
{
    makeNN();

    thisToNext = SE3();
    snapped = false;
    frameID = snappedAt = 0;

    for (int i = 0; i < pyrLevelsUsed; ++i)
        dGrads[i].setZero();
}

void CoarseInitializer::setFirstMultiRGBThermal(CalibHessian* HCalib, FrameHessian* newFrameHessian)
{
	assert(false);
	makeK(HCalib);
	firstFrame = newFrameHessian;

	PixelSelector sel(w[0],h[0], *HCalib, setting_numCams);	

	std::vector<float*> statusMaps(setting_numCams);
	std::vector<bool*> statusMapsB(setting_numCams);

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		statusMaps[cam_id] = new float[w[0]*h[0]];
		statusMapsB[cam_id] = new bool[w[0]*h[0]];
	}
	
	float densities[] = {0.03,0.05,0.15,0.5,1};
	int num=0;
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
		{
			sel.currentPotential = 3;
			int npts=0;
			cv::Mat tmp;
			if(lvl == 0)
			{
				npts = sel.makePerCamMaps(firstFrame, statusMaps[cam_id], densities[lvl]*w[0]*h[0], cam_id, false, tmp, Sophus::SE3d(), 1, false, 2.0f, "filename");
			}
			else
				npts = makePixelStatus(firstFrame->dIp[cam_id][lvl], statusMapsB[cam_id], w[lvl], h[lvl], densities[lvl]*w[0]*h[0]);

			if (points_cam[cam_id][lvl] != 0)
				delete[] points_cam[cam_id][lvl];

			points_cam[cam_id][lvl] = new Pnt[npts];

			int wl = w[lvl], hl = h[lvl];
			Pnt* pl = points_cam[cam_id][lvl];
			
			int nl = 0;
			for(int y=patternPadding+1;y<hl-patternPadding-2;y++)
			for(int x=patternPadding+1;x<wl-patternPadding-2;x++)
			{
				if((lvl!=0 && statusMapsB[cam_id][x+y*wl]) || (lvl==0 && statusMaps[cam_id][x+y*wl] != 0))
				{
					pl[nl].u = x+0.1;
					pl[nl].v = y+0.1;
					pl[nl].idepth = 1;
					pl[nl].iR = 1;

					pl[nl].isGood=true;
					pl[nl].energy.setZero();
					pl[nl].lastHessian=0;
					pl[nl].lastHessian_new=0;
					pl[nl].my_type= (lvl!=0) ? 1 : statusMaps[cam_id][x+y*wl];

					pl[nl].cam_id = cam_id;

					Eigen::Vector3f* cpt = firstFrame->dIp[cam_id][lvl] + x + y*w[lvl];
					float sumGrad2=0;
					for(int idx=0;idx<patternNum;idx++)
					{
						int dx = patternP[idx][0];
						int dy = patternP[idx][1];
						float absgrad = cpt[dx + dy*w[lvl]].tail<2>().squaredNorm();
						sumGrad2 += absgrad;
					}
					
					pl[nl].outlierTH = patternNum*setting_outlierTH;
					nl++;
					assert(nl <= npts);
				}
			}
			
			numPoints_cam[cam_id][lvl] = nl;
		}
	}

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		delete[] statusMaps[cam_id];
		delete[] statusMapsB[cam_id];
	}
	
	makeNN();

	thisToNext=SE3();
	snapped = false;
	frameID = snappedAt = 0;

	for(int i=0;i<pyrLevelsUsed;i++)
		dGrads[i].setZero();
}

void CoarseInitializer::resetPointsPerCam(int lvl)
{
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		Pnt* pts = points_cam[cam_id][lvl];
		int npts = numPoints_cam[cam_id][lvl];

		for(int i=0;i<npts;i++)
		{
			pts[i].energy.setZero();
			pts[i].idepth_new = pts[i].idepth;

			if(lvl==pyrLevelsUsed-1 && !pts[i].isGood)
			{
				float snd=0, sn=0;
				for(int n = 0;n<10;n++)
				{
					if(pts[i].neighbours[n] == -1 || !pts[pts[i].neighbours[n]].isGood) continue;
					snd += pts[pts[i].neighbours[n]].iR;
					sn += 1;
				}

				if(sn > 0)
				{
					pts[i].isGood=true;
					pts[i].iR = pts[i].idepth = pts[i].idepth_new = snd/sn;
				}
			}
		}
	}
}

void CoarseInitializer::doStepPerCam(int lvl, float lambda, Vec8f inc) {
    const float maxPixelStep = 0.25;
    const float idMaxStep = 1e10;

	const bool freezeDepth = setting_isTwoCameraMode() && ((!snapped) || (frameID <= snappedAt + 2));

    std::vector<int> cumulativeCounts(setting_numCams + 1, 0);
    for (int cam_id = 0; cam_id < setting_numCams; cam_id++) 
	{
        cumulativeCounts[cam_id + 1] = cumulativeCounts[cam_id] + numPoints_cam[cam_id][lvl];
    }

    int npts_total = cumulativeCounts[setting_numCams];
    for (int i = 0; i < npts_total; i++) 
	{
        int cam_id = std::upper_bound(cumulativeCounts.begin(), cumulativeCounts.end(), i) - cumulativeCounts.begin() - 1;
        int idx_in_cam = i - cumulativeCounts[cam_id];

        Pnt* pts = points_cam[cam_id][lvl];
        Pnt* point = pts + idx_in_cam;

        if (!point->isGood) continue;

        if(freezeDepth)
        {
            // Anchor depth: idepth_new stays fixed to iR during early init.
            point->idepth_new = point->iR;
            continue;
        }

        float b = JbBuffer[i][8] + JbBuffer[i].head<8>().dot(inc);
        float step = -b * JbBuffer[i][9] / (1 + lambda);

        float maxstep = maxPixelStep * point->maxstep;
        if (maxstep > idMaxStep) maxstep = idMaxStep;

        if (step > maxstep) step = maxstep;
        if (step < -maxstep) step = -maxstep;

        float newIdepth = point->idepth + step;
        if (newIdepth < 1e-3) newIdepth = 1e-3;
        if (newIdepth > 50) newIdepth = 50;
        point->idepth_new = newIdepth;
    }
}

void CoarseInitializer::applyStepPerCam(int lvl) {
    std::vector<int> cumulativeCounts(setting_numCams + 1, 0);
    for (int cam_id = 0; cam_id < setting_numCams; cam_id++) {
        cumulativeCounts[cam_id + 1] = cumulativeCounts[cam_id] + numPoints_cam[cam_id][lvl];
    }
    int npts_total = cumulativeCounts[setting_numCams];

    for (int i = 0; i < npts_total; i++) {
        int cam_id = std::upper_bound(cumulativeCounts.begin(), cumulativeCounts.end(), i) - cumulativeCounts.begin() - 1;
        int idx_in_cam = i - cumulativeCounts[cam_id];

        Pnt* pts = points_cam[cam_id][lvl];
        Pnt* point = pts + idx_in_cam;

        if (!point->isGood) {
            point->idepth = point->idepth_new = point->iR;
            continue;
        }
        point->energy = point->energy_new;
        point->isGood = point->isGood_new;
        point->idepth = point->idepth_new;
        point->lastHessian = point->lastHessian_new;
    }

    std::swap(JbBuffer, JbBuffer_new);
}

void CoarseInitializer::makeK(CalibHessian* HCalib)
{
	w[0] = wG[0];
	h[0] = hG[0];

	fx[0] = HCalib->fxl();
	fy[0] = HCalib->fyl();
	cx[0] = HCalib->cxl();
	cy[0] = HCalib->cyl();

	for (int level = 1; level < pyrLevelsUsed; ++ level)
	{
		w[level] = w[0] >> level;
		h[level] = h[0] >> level;
		fx[level] = fx[level-1] * 0.5;
		fy[level] = fy[level-1] * 0.5;
		cx[level] = (cx[0] + 0.5) / ((int)1<<level) - 0.5;
		cy[level] = (cy[0] + 0.5) / ((int)1<<level) - 0.5;
	}

	for (int level = 0; level < pyrLevelsUsed; ++ level)
	{
		K[level]  << fx[level], 0.0, cx[level], 0.0, fy[level], cy[level], 0.0, 0.0, 1.0;
		Ki[level] = K[level].inverse();
		fxi[level] = Ki[level](0,0);
		fyi[level] = Ki[level](1,1);
		cxi[level] = Ki[level](0,2);
		cyi[level] = Ki[level](1,2);
	}

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		fx_cam[cam_id][0] = HCalib->fxl_cam(cam_id);
		fy_cam[cam_id][0] = HCalib->fyl_cam(cam_id);
		cx_cam[cam_id][0] = HCalib->cxl_cam(cam_id);
		cy_cam[cam_id][0] = HCalib->cyl_cam(cam_id);
	}
	
	for (int level = 1; level < pyrLevelsUsed; ++ level)
	{
		w[level] = w[0] >> level;
		h[level] = h[0] >> level;
	}

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
		for (int level = 1; level < pyrLevelsUsed; ++level)
		{
			fx_cam[cam_id][level] = fx_cam[cam_id][level-1] * 0.5;
			fy_cam[cam_id][level] = fy_cam[cam_id][level-1] * 0.5;
			cx_cam[cam_id][level] = (cx_cam[cam_id][0] + 0.5) / ((int)1<<level) - 0.5;
			cy_cam[cam_id][level] = (cy_cam[cam_id][0] + 0.5) / ((int)1<<level) - 0.5;
		}

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
		for (int level = 0; level < pyrLevelsUsed; ++ level)
		{
			K_cam[cam_id][level]  << fx_cam[cam_id][level], 0.0, cx_cam[cam_id][level], 0.0, fy_cam[cam_id][level], cy_cam[cam_id][level], 0.0, 0.0, 1.0;
			Ki_cam[cam_id][level] = K_cam[cam_id][level].inverse();
			fxi_cam[cam_id][level] = Ki_cam[cam_id][level](0,0);
			fyi_cam[cam_id][level] = Ki_cam[cam_id][level](1,1);
			cxi_cam[cam_id][level] = Ki_cam[cam_id][level](0,2);
			cyi_cam[cam_id][level] = Ki_cam[cam_id][level](1,2);
		}
}

void CoarseInitializer::makeNN()
{
	const float NNDistFactor=0.05;
	typedef nanoflann::KDTreeSingleIndexAdaptor<
			nanoflann::L2_Simple_Adaptor<float, FLANNPointcloud> ,
			FLANNPointcloud,2> KDTree;

    FLANNPointcloud pcs[setting_numCams][PYR_LEVELS];
    KDTree* indexes[setting_numCams][PYR_LEVELS];

    for (int cam_id=0; cam_id < setting_numCams; cam_id++) {
        for (int lvl = 0; lvl < pyrLevelsUsed; lvl++) {
			const int npts = numPoints_cam[cam_id][lvl];
            if (npts <= 0 || points_cam[cam_id][lvl] == nullptr)
			{
                indexes[cam_id][lvl] = nullptr;
                continue;
            }
            pcs[cam_id][lvl] = FLANNPointcloud(npts, points_cam[cam_id][lvl]);
            indexes[cam_id][lvl] = new KDTree(2, pcs[cam_id][lvl], nanoflann::KDTreeSingleIndexAdaptorParams(5));
            indexes[cam_id][lvl]->buildIndex();
        }
    }

	const int nn=10;

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		for(int lvl=0;lvl<pyrLevelsUsed;lvl++)
		{
			Pnt* pts = points_cam[cam_id][lvl];
            int npts = numPoints_cam[cam_id][lvl];
			
            if(npts <= 0 || pts == nullptr || indexes[cam_id][lvl] == nullptr)
                continue;

			int ret_index[nn];
			float ret_dist[nn];
			nanoflann::KNNResultSet<float, int, int> resultSet(nn);
			nanoflann::KNNResultSet<float, int, int> resultSet1(1);
			
			for(int i=0;i<npts;i++)
			{
				resultSet.init(ret_index, ret_dist);
				Vec2f pt = Vec2f(pts[i].u,pts[i].v);
				indexes[cam_id][lvl]->findNeighbors(resultSet, (float*)&pt, nanoflann::SearchParams());
				int myidx=0;

				float sumDF = 0;
				for(int k=0;k<nn;k++)
				{
					pts[i].neighbours[myidx]=ret_index[k];
					float df = expf(-ret_dist[k]*NNDistFactor);
					sumDF += df;
					pts[i].neighboursDist[myidx]=df;
					assert(ret_index[k]>=0 && ret_index[k] < npts);
					myidx++;
				}

				for(int k=0;k<nn;k++)
					pts[i].neighboursDist[k] *= 10/sumDF;

				if(lvl < pyrLevelsUsed-1 )
				{
                    if (numPoints_cam[cam_id][lvl+1] <= 0 || points_cam[cam_id][lvl+1] == nullptr || indexes[cam_id][lvl+1] == nullptr)
                    {
                        pts[i].parent = -1;
                        pts[i].parentDist = -1;
                        continue;
                    }

					resultSet1.init(ret_index, ret_dist);
					pt = pt*0.5f-Vec2f(0.25f,0.25f);
					indexes[cam_id][lvl+1]->findNeighbors(resultSet1, (float*)&pt, nanoflann::SearchParams());

					pts[i].parent = ret_index[0];
					pts[i].parentDist = expf(-ret_dist[0]*NNDistFactor);

					assert(ret_index[0]>=0 && ret_index[0] < numPoints_cam[cam_id][lvl+1]);
				}
				else
				{
					pts[i].parent = -1;
					pts[i].parentDist = -1;
				}
			}
		}
	}
	
	for (int cam_id=0; cam_id < setting_numCams; cam_id++) 
		for (int lvl = 0; lvl < pyrLevelsUsed; lvl++)
		{
			if(indexes[cam_id][lvl]) delete indexes[cam_id][lvl];
		}
}
}
