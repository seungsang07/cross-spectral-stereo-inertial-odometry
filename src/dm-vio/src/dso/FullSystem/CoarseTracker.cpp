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

#include "FullSystem/CoarseTracker.h"
#include "FullSystem/PointCohort.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/Residuals.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"
#include <algorithm>

#if !defined(__SSE3__) && !defined(__SSE2__) && !defined(__SSE1__)
#include "SSE2NEON.h"
#endif

namespace dso
{

template<int b, typename T>
T* allocAligned(int size, std::vector<T*> &rawPtrVec)
{
    const int padT = 1 + ((1 << b)/sizeof(T));
    T* ptr = new T[size + padT];
    rawPtrVec.push_back(ptr);
    T* alignedPtr = (T*)(( ((uintptr_t)(ptr+padT)) >> b) << b);
    return alignedPtr;
}

CoarseTracker::CoarseTracker(int ww, int hh, dmvio::IMUIntegration &imuIntegration) : lastRef_aff_g2l(0, 0), imuIntegration(imuIntegration)
{
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
		{
			int wl = ww>>lvl;
			int hl = hh>>lvl;

			idepth_cam[cam_id][lvl] = allocAligned<4,float>(wl*hl, ptrToDelete);
			weightSums_cam[cam_id][lvl] = allocAligned<4,float>(wl*hl, ptrToDelete);
			weightSums_bak_cam[cam_id][lvl] = allocAligned<4,float>(wl*hl, ptrToDelete);

			pc_u_cam[cam_id][lvl] = allocAligned<4,float>(wl*hl, ptrToDelete);
			pc_v_cam[cam_id][lvl] = allocAligned<4,float>(wl*hl, ptrToDelete);
			pc_idepth_cam[cam_id][lvl] = allocAligned<4,float>(wl*hl, ptrToDelete);
			pc_color_cam[cam_id][lvl] = allocAligned<4,float>(wl*hl, ptrToDelete);
		}
	}

    buf_warped_idepth = allocAligned<4,float>(ww*hh, ptrToDelete);
    buf_warped_u = allocAligned<4,float>(ww*hh, ptrToDelete);
    buf_warped_v = allocAligned<4,float>(ww*hh, ptrToDelete);
    buf_warped_dx = allocAligned<4,float>(ww*hh, ptrToDelete);
    buf_warped_dy = allocAligned<4,float>(ww*hh, ptrToDelete);
    buf_warped_residual = allocAligned<4,float>(ww*hh, ptrToDelete);
    buf_warped_weight = allocAligned<4,float>(ww*hh, ptrToDelete);
    buf_warped_refColor = allocAligned<4,float>(ww*hh, ptrToDelete);

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		buf_warped_idepth_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_u_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_v_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_dx_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_dy_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_residual_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_weight_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_refColor_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);

		buf_warped_depth_residual_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_depth_weight_cam[cam_id] = allocAligned<4,float>(ww*hh, ptrToDelete);
		buf_warped_depth_n_cam[cam_id] = 0;
	}

	newFrame = 0;
	lastRef = 0;
	debugPlot = debugPrint = true;
	w[0]=h[0]=0;
	refFrameID=-1;
}

CoarseTracker::~CoarseTracker()
{
    for(float* ptr : ptrToDelete)
        delete[] ptr;
    ptrToDelete.clear();
}

void CoarseTracker::makeK(CalibHessian* HCalib)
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
	
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		for (int level = 1; level < pyrLevelsUsed; ++ level)
		{
			fx_cam[cam_id][level] = fx_cam[cam_id][level-1] * 0.5;
			fy_cam[cam_id][level] = fy_cam[cam_id][level-1] * 0.5;
			cx_cam[cam_id][level] = (cx_cam[cam_id][0] + 0.5) / ((int)1<<level) - 0.5;
			cy_cam[cam_id][level] = (cy_cam[cam_id][0] + 0.5) / ((int)1<<level) - 0.5;
		}
	}

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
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
}

void CoarseTracker::makeCoarseDepthForFirstFrame(FrameHessian* fh)
{
	const int numActiveCams = fh->numCameras;
	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
	{
		memset(idepth_cam[cam_id][0], 0, sizeof(float)*w[0]*h[0]);
		memset(weightSums_cam[cam_id][0], 0, sizeof(float)*w[0]*h[0]);
	}

    for(PointHessian* ph : fh->pointHessians)
    {
		if(!ph->hasMetricScale && !setting_depthMapAllCohorts)
			continue;
		
        int u = ph->u + 0.5f;
        int v = ph->v + 0.5f;
        float new_idepth = ph->idepth;
        float weight = sqrtf(1e-3 / (ph->efPoint->HdiF+1e-12));
		
		idepth_cam[ph->cam_id][0][u+w[0]*v] += new_idepth*weight;
		weightSums_cam[ph->cam_id][0][u+w[0]*v] += weight;
    }

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
		for(int lvl=1; lvl<pyrLevelsUsed; lvl++)
		{
			int lvlm1 = lvl-1;
			int wl = w[lvl], hl = h[lvl], wlm1 = w[lvlm1];

			float* idepth_l = idepth_cam[cam_id][lvl];
			float* weightSums_l = weightSums_cam[cam_id][lvl];
			float* idepth_lm = idepth_cam[cam_id][lvlm1];
			float* weightSums_lm = weightSums_cam[cam_id][lvlm1];
			
			for(int y=0;y<hl;y++)
				for(int x=0;x<wl;x++)
				{
					int bidx = 2*x + 2*y*wlm1;
					idepth_l[x + y*wl] = 	idepth_lm[bidx] +
											idepth_lm[bidx+1] +
											idepth_lm[bidx+wlm1] +
											idepth_lm[bidx+wlm1+1];

					weightSums_l[x + y*wl] = 	weightSums_lm[bidx] +
											weightSums_lm[bidx+1] +
											weightSums_lm[bidx+wlm1] +
											weightSums_lm[bidx+wlm1+1];
				}
		}
	
	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
		for(int lvl=0; lvl<2; lvl++)
		{
			int numIts = 1;

			for(int it=0;it<numIts;it++)
			{
				int wh = w[lvl]*h[lvl]-w[lvl];
				int wl = w[lvl];
				
				float* weightSumsl = weightSums_cam[cam_id][lvl];

				float* weightSumsl_bak = weightSums_bak_cam[cam_id][lvl];

				memcpy(weightSumsl_bak, weightSumsl, w[lvl]*h[lvl]*sizeof(float));

				float* idepthl = idepth_cam[cam_id][lvl]; // In place is safe: reads weightSumsl>0, writes weightSumsl<=0.

				for(int i=w[lvl];i<wh;i++)
				{
					if(weightSumsl_bak[i] <= 0)
					{
						float sum=0, num=0, numn=0;
						if(weightSumsl_bak[i+1+wl] > 0) { sum += idepthl[i+1+wl]; num+=weightSumsl_bak[i+1+wl]; numn++;}
						if(weightSumsl_bak[i-1-wl] > 0) { sum += idepthl[i-1-wl]; num+=weightSumsl_bak[i-1-wl]; numn++;}
						if(weightSumsl_bak[i+wl-1] > 0) { sum += idepthl[i+wl-1]; num+=weightSumsl_bak[i+wl-1]; numn++;}
						if(weightSumsl_bak[i-wl+1] > 0) { sum += idepthl[i-wl+1]; num+=weightSumsl_bak[i-wl+1]; numn++;}
						if(numn>0) {idepthl[i] = sum/numn; weightSumsl[i] = num/numn;}
					}
				}
			}
		}

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
		for(int lvl=2; lvl<pyrLevelsUsed; lvl++)
		{
			int wh = w[lvl]*h[lvl]-w[lvl];
			int wl = w[lvl];
			float* weightSumsl = weightSums_cam[cam_id][lvl];
			float* weightSumsl_bak = weightSums_bak_cam[cam_id][lvl];
			memcpy(weightSumsl_bak, weightSumsl, w[lvl]*h[lvl]*sizeof(float));
			float* idepthl = idepth_cam[cam_id][lvl]; // In place is safe: reads weightSumsl>0, writes weightSumsl<=0.
			for(int i=w[lvl];i<wh;i++)
			{
				if(weightSumsl_bak[i] <= 0)
				{
					float sum=0, num=0, numn=0;
					if(weightSumsl_bak[i+1] > 0) { sum += idepthl[i+1]; num+=weightSumsl_bak[i+1]; numn++;}
					if(weightSumsl_bak[i-1] > 0) { sum += idepthl[i-1]; num+=weightSumsl_bak[i-1]; numn++;}
					if(weightSumsl_bak[i+wl] > 0) { sum += idepthl[i+wl]; num+=weightSumsl_bak[i+wl]; numn++;}
					if(weightSumsl_bak[i-wl] > 0) { sum += idepthl[i-wl]; num+=weightSumsl_bak[i-wl]; numn++;}
					if(numn>0) {idepthl[i] = sum/numn; weightSumsl[i] = num/numn;}
				}
			}
		}

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
		for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
		{
			float* weightSumsl = weightSums_cam[cam_id][lvl];
			float* idepthl = idepth_cam[cam_id][lvl];

			Eigen::Vector3f* dIRefl = lastRef->dIp[cam_id][lvl];
			if (dIRefl == nullptr) { pc_n_cam[cam_id][lvl] = 0; continue; }

			int wl = w[lvl], hl = h[lvl];
			int lpc_n=0;
			float* lpc_u = pc_u_cam[cam_id][lvl];
			float* lpc_v = pc_v_cam[cam_id][lvl];
			float* lpc_idepth = pc_idepth_cam[cam_id][lvl];
			float* lpc_color = pc_color_cam[cam_id][lvl];
			for(int y=2;y<hl-2;y++)
				for(int x=2;x<wl-2;x++)
				{
					int i = x+y*wl;
					if(weightSumsl[i] > 0)
					{
						idepthl[i] /= weightSumsl[i];
						lpc_u[lpc_n] = x;
						lpc_v[lpc_n] = y;
						lpc_idepth[lpc_n] = idepthl[i];
						lpc_color[lpc_n] = dIRefl[i][0];
						if(!std::isfinite(lpc_color[lpc_n]) || !(idepthl[i]>0))
						{
							idepthl[i] = -1;
							continue;
						}
						lpc_n++;
					}
					else
						idepthl[i] = -1;
					weightSumsl[i] = 1;
				}
			pc_n_cam[cam_id][lvl] = lpc_n;
		}
}

void CoarseTracker::makeCoarseDepthL0(std::vector<FrameHessian*> frameHessians)
{
	if (frameHessians.empty() || lastRef == nullptr) return;
    const int numActiveCams = std::min(
        (int)setting_numCams,
        std::min((int)frameHessians.back()->numCameras, (int)lastRef->numCameras)
    );

    if (numActiveCams <= 0) return;

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
	{
		memset(idepth_cam[cam_id][0], 0, sizeof(float)*w[0]*h[0]);
		memset(weightSums_cam[cam_id][0], 0, sizeof(float)*w[0]*h[0]);
	}
	
	FrameHessian* fh_target = frameHessians.back();

	for(FrameHessian* fh : frameHessians)
	{
		for(PointHessian* ph : fh->pointHessians)
		{
			if (!ph) continue;

			// hasMetricScale marks anchor priors only; other points need setting_depthMapAllCohorts.
			if(!ph->hasMetricScale && !setting_depthMapAllCohorts)
			{
				continue;
			}

			// Non-prior depth is much less certain; require a minimum idepth Hessian.
			if(!ph->hasMetricScale && setting_depthMapAllCohorts && setting_depthMapMinIdepthH > 0.f
			   && !(ph->idepth_hessian >= setting_depthMapMinIdepthH))
			{
				continue;
			}

			if (ph->cam_id < 0 || ph->cam_id >= numActiveCams)
			{
				continue;
			}

			if(ph->lastResiduals[0].first != 0 && ph->lastResiduals[0].second == ResState::IN)
			{
				PointFrameResidual* r = ph->lastResiduals[0].first;
				if (r->target != lastRef) continue;

                const float uf = r->centerProjectedTo[0];
                const float vf = r->centerProjectedTo[1];
                const float new_idepth = r->centerProjectedTo[2];
				if (!std::isfinite(uf) || !std::isfinite(vf) || !std::isfinite(new_idepth) || new_idepth <= 0.f)
                    continue;
                const int u = (int)(uf + 0.5f);
                const int v = (int)(vf + 0.5f);
                if (u < 0 || v < 0 || u >= w[0] || v >= h[0])
                    continue;

				const float HdiF = (ph->efPoint) ? ph->efPoint->HdiF : 0.f;
                float weight = sqrtf(1e-3f / (HdiF + 1e-12f));
                if (!std::isfinite(weight) || weight <= 0.f) continue;
                if (weight > 1e3f) weight = 1e3f;

                if (!std::isfinite(weight) || weight <= 0.f)
                    continue;
				
				idepth_cam[ph->cam_id][0][u+w[0]*v] += new_idepth*weight;
				weightSums_cam[ph->cam_id][0][u+w[0]*v] += weight;
			}
		}
	}

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
		for(int lvl=1; lvl<pyrLevelsUsed; lvl++)
		{
			int lvlm1 = lvl-1;
			int wl = w[lvl], hl = h[lvl], wlm1 = w[lvlm1];

			float* idepth_l = idepth_cam[cam_id][lvl];
			float* weightSums_l = weightSums_cam[cam_id][lvl];
			float* idepth_lm = idepth_cam[cam_id][lvlm1];
			float* weightSums_lm = weightSums_cam[cam_id][lvlm1];
			
			for(int y=0;y<hl;y++)
			for(int x=0;x<wl;x++)
			{
				int bidx = 2*x + 2*y*wlm1;
				idepth_l[x + y*wl] = idepth_lm[bidx] +
										idepth_lm[bidx+1] +
										idepth_lm[bidx+wlm1] +
										idepth_lm[bidx+wlm1+1];

				weightSums_l[x + y*wl] = weightSums_lm[bidx] +
										weightSums_lm[bidx+1] +
										weightSums_lm[bidx+wlm1] +
										weightSums_lm[bidx+wlm1+1];
			}
		}
	
	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
		for(int lvl=0; lvl<2; lvl++)
		{
			int numIts = 1;
			for(int it=0;it<numIts;it++)
			{
				int wh = w[lvl]*h[lvl]-w[lvl];
				int wl = w[lvl];
				float* weightSumsl = weightSums_cam[cam_id][lvl];
				
				float* weightSumsl_bak = weightSums_bak_cam[cam_id][lvl];
				
				memcpy(weightSumsl_bak, weightSumsl, w[lvl]*h[lvl]*sizeof(float));
				
				float* idepthl = idepth_cam[cam_id][lvl]; // In place is safe: reads weightSumsl>0, writes weightSumsl<=0.

				for(int i=w[lvl];i<wh;i++)
				{
					if(weightSumsl_bak[i] <= 0)
					{
						float sum=0, num=0, numn=0;
						if(weightSumsl_bak[i+1+wl] > 0) { sum += idepthl[i+1+wl]; num+=weightSumsl_bak[i+1+wl]; numn++;}
						if(weightSumsl_bak[i-1-wl] > 0) { sum += idepthl[i-1-wl]; num+=weightSumsl_bak[i-1-wl]; numn++;}
						if(weightSumsl_bak[i+wl-1] > 0) { sum += idepthl[i+wl-1]; num+=weightSumsl_bak[i+wl-1]; numn++;}
						if(weightSumsl_bak[i-wl+1] > 0) { sum += idepthl[i-wl+1]; num+=weightSumsl_bak[i-wl+1]; numn++;}
						if(numn>0) {idepthl[i] = sum/numn; weightSumsl[i] = num/numn;}
					}
				}
			}
		}

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
		for(int lvl=2; lvl<pyrLevelsUsed; lvl++)
		{
			int wh = w[lvl]*h[lvl]-w[lvl];
			int wl = w[lvl];
			float* weightSumsl = weightSums_cam[cam_id][lvl];
			float* weightSumsl_bak = weightSums_bak_cam[cam_id][lvl];
			memcpy(weightSumsl_bak, weightSumsl, w[lvl]*h[lvl]*sizeof(float));
			float* idepthl = idepth_cam[cam_id][lvl];
			for(int i=w[lvl];i<wh;i++)
			{
				if(weightSumsl_bak[i] <= 0)
				{
					float sum=0, num=0, numn=0;
					if(weightSumsl_bak[i+1] > 0) { sum += idepthl[i+1]; num+=weightSumsl_bak[i+1]; numn++;}
					if(weightSumsl_bak[i-1] > 0) { sum += idepthl[i-1]; num+=weightSumsl_bak[i-1]; numn++;}
					if(weightSumsl_bak[i+wl] > 0) { sum += idepthl[i+wl]; num+=weightSumsl_bak[i+wl]; numn++;}
					if(weightSumsl_bak[i-wl] > 0) { sum += idepthl[i-wl]; num+=weightSumsl_bak[i-wl]; numn++;}
					if(numn>0) {idepthl[i] = sum/numn; weightSumsl[i] = num/numn;}
				}
			}
		}

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
		for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
		{
			float* weightSumsl = weightSums_cam[cam_id][lvl];
			float* idepthl = idepth_cam[cam_id][lvl];
			Eigen::Vector3f* dIRefl = lastRef->dIp[cam_id][lvl];
			if (dIRefl == nullptr) { pc_n_cam[cam_id][lvl] = 0; continue; }

			if (dIRefl == nullptr) 
			{
                const int wl_ = w[lvl], hl_ = h[lvl];
                for (int i=0; i<wl_*hl_; ++i) 
				{
                    idepthl[i] = -1.f;
                    weightSumsl[i] = 1.f;
                }

                pc_n_cam[cam_id][lvl] = 0;
                continue;
            }

			int wl = w[lvl], hl = h[lvl];
			int lpc_n=0;
			float* lpc_u = pc_u_cam[cam_id][lvl];
			float* lpc_v = pc_v_cam[cam_id][lvl];
			float* lpc_idepth = pc_idepth_cam[cam_id][lvl];
			float* lpc_color = pc_color_cam[cam_id][lvl];
			for(int y=2;y<hl-2;y++)
				for(int x=2;x<wl-2;x++)
				{
					int i = x+y*wl;
					if(weightSumsl[i] > 0)
					{
						idepthl[i] /= weightSumsl[i];
						lpc_u[lpc_n] = x;
						lpc_v[lpc_n] = y;
						lpc_idepth[lpc_n] = idepthl[i];
						lpc_color[lpc_n] = dIRefl[i][0];
						if(!std::isfinite(lpc_color[lpc_n]) || !(idepthl[i]>0))
						{
							idepthl[i] = -1;
							continue;
						}
						lpc_n++;
					}
					else
						idepthl[i] = -1;
					weightSumsl[i] = 1;
				}
			pc_n_cam[cam_id][lvl] = lpc_n;
		}
}

void CoarseTracker::calcGSSSEPerCam(
    int lvl, Mat88 &H_out, Vec8 &b_out,
    const SE3 &refToNew, AffLight aff_g2l, int numActiveCams)
{
    acc.initialize();

    __m128 b0 = _mm_set1_ps(lastRef_aff_g2l.b);
    __m128 a  = _mm_set1_ps((float)(AffLight::fromToVecExposure(
                        lastRef->ab_exposure, newFrame->ab_exposure,
                        lastRef_aff_g2l, aff_g2l)[0]));

    __m128 one = _mm_set1_ps(1);
    __m128 minusOne = _mm_set1_ps(-1);
    __m128 zero = _mm_set1_ps(0);

    int n_sum = 0;

    for (int cam_id=0; cam_id<numActiveCams; ++cam_id)
    {
        if (cam_id >= newFrame->numCameras || cam_id >= lastRef->numCameras)
            continue;

        const int n = buf_warped_n_cam[cam_id];
        if (n <= 0) continue;
        n_sum += n;
        assert((n % 4) == 0);

        __m128 fxl = _mm_set1_ps(fx_cam[cam_id][lvl]);
        __m128 fyl = _mm_set1_ps(fy_cam[cam_id][lvl]);

        Eigen::Matrix<float,6,6> Adj_ref_cam = T_ref_cam[cam_id].Adj().cast<float>();
        float Adj_ref_cam_flat[36];
        for (int j=0;j<6;++j)
            for (int k=0;k<6;++k)
                Adj_ref_cam_flat[j*6 + k] = Adj_ref_cam(j,k);

        for (int i=0; i<n; i+=4)
        {
            __m128 u  = _mm_load_ps(buf_warped_u_cam[cam_id] + i);
            __m128 v  = _mm_load_ps(buf_warped_v_cam[cam_id] + i);
            __m128 id = _mm_load_ps(buf_warped_idepth_cam[cam_id] + i);

            __m128 dx = _mm_mul_ps(_mm_load_ps(buf_warped_dx_cam[cam_id] + i), fxl);
            __m128 dy = _mm_mul_ps(_mm_load_ps(buf_warped_dy_cam[cam_id] + i), fyl);

            __m128 d_xi_x[6];
            d_xi_x[0] = _mm_mul_ps(id, dx);
            d_xi_x[1] = _mm_mul_ps(id, dy);
            d_xi_x[2] = _mm_sub_ps(zero, _mm_mul_ps(id, _mm_add_ps(_mm_mul_ps(u, dx), _mm_mul_ps(v, dy))));
            d_xi_x[3] = _mm_sub_ps(zero, _mm_add_ps(_mm_mul_ps(_mm_mul_ps(u, v), dx),
                                                    _mm_mul_ps(dy, _mm_add_ps(one, _mm_mul_ps(v, v)))));
            d_xi_x[4] = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(u, v), dy),
                                   _mm_mul_ps(dx, _mm_add_ps(one, _mm_mul_ps(u, u))));
            d_xi_x[5] = _mm_sub_ps(_mm_mul_ps(u, dy), _mm_mul_ps(v, dx));

            // J_rig(:,k) = sum_j J_cam(:,j) * Adj_ref_cam(j,k)
            __m128 J[6] = {
                _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
                _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()
            };
            for (int k=0; k<6; ++k)
            {
                __m128 acc_k = _mm_setzero_ps();
                acc_k = _mm_add_ps(acc_k, _mm_mul_ps(_mm_set1_ps(Adj_ref_cam_flat[0*6 + k]), d_xi_x[0]));
                acc_k = _mm_add_ps(acc_k, _mm_mul_ps(_mm_set1_ps(Adj_ref_cam_flat[1*6 + k]), d_xi_x[1]));
                acc_k = _mm_add_ps(acc_k, _mm_mul_ps(_mm_set1_ps(Adj_ref_cam_flat[2*6 + k]), d_xi_x[2]));
                acc_k = _mm_add_ps(acc_k, _mm_mul_ps(_mm_set1_ps(Adj_ref_cam_flat[3*6 + k]), d_xi_x[3]));
                acc_k = _mm_add_ps(acc_k, _mm_mul_ps(_mm_set1_ps(Adj_ref_cam_flat[4*6 + k]), d_xi_x[4]));
                acc_k = _mm_add_ps(acc_k, _mm_mul_ps(_mm_set1_ps(Adj_ref_cam_flat[5*6 + k]), d_xi_x[5]));
                J[k] = acc_k;
            }

            acc.updateSSE_eighted(
                J[0], J[1], J[2], J[3], J[4], J[5],
                _mm_mul_ps(a, _mm_sub_ps(b0, _mm_load_ps(buf_warped_refColor_cam[cam_id] + i))), // a*(b0 - Iref)
                minusOne,
                _mm_load_ps(buf_warped_residual_cam[cam_id] + i),
                _mm_load_ps(buf_warped_weight_cam[cam_id] + i)
            );
        }
    }

    if (n_sum == 0)
    {
        H_out.setZero(); b_out.setZero();
        return;
    }

    acc.finish();
    H_out = acc.H.topLeftCorner<8,8>().cast<double>() * (1.0 / (double)n_sum);
    b_out = acc.H.topRightCorner<8,1>().cast<double>() * (1.0 / (double)n_sum);

    H_out.block<8,3>(0,0) *= SCALE_XI_ROT;
    H_out.block<8,3>(0,3) *= SCALE_XI_TRANS;
    H_out.block<8,1>(0,6) *= SCALE_A;
    H_out.block<8,1>(0,7) *= SCALE_B;
    H_out.block<3,8>(0,0) *= SCALE_XI_ROT;
    H_out.block<3,8>(3,0) *= SCALE_XI_TRANS;
    H_out.block<1,8>(6,0) *= SCALE_A;
    H_out.block<1,8>(7,0) *= SCALE_B;

    b_out.segment<3>(0) *= SCALE_XI_ROT;
    b_out.segment<3>(3) *= SCALE_XI_TRANS;
    b_out.segment<1>(6) *= SCALE_A;
    b_out.segment<1>(7) *= SCALE_B;
}

Vec6 CoarseTracker::calcResPerCam(int lvl, const SE3 &refToNew, AffLight aff_g2l, float cutoffTH, int numActiveCams)
{
	float E=0;
	int numTermsInE=0;
	int numTermsInWarped=0;
	int numSaturated=0;

	int numTermsInWarped_cam[numActiveCams]={0};
	
	int wl = w[lvl];
	int hl = h[lvl];

	Vec2f affLL = AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l).cast<float>();

	float sumSquaredShiftT=0;
	float sumSquaredShiftRT=0;
	float sumSquaredShiftNum=0;
	
	float maxEnergy = 2*setting_huberTH*cutoffTH-setting_huberTH*setting_huberTH;	// energy for r=setting_coarseCutoffTH.
	
    MinimalImageB3* resImage = 0;
	if(debugPlot)
	{
		resImage = new MinimalImageB3(wl,hl);
		resImage->setConst(Vec3b(255,255,255));
	}

	std::vector<float> fxl_cam(numActiveCams), fyl_cam(numActiveCams), cxl_cam(numActiveCams), cyl_cam(numActiveCams);
	std::vector<float*> lpc_cam_u(numActiveCams), lpc_cam_v(numActiveCams), lpc_cam_idepth(numActiveCams), lpc_cam_color(numActiveCams);
	std::vector<int> nl_cam(numActiveCams, 0);
	std::vector<SE3> refToNew_cam(numActiveCams);
	std::vector<Mat33f> RKi_cam(numActiveCams);
	std::vector<Vec3f> t_cam(numActiveCams);
	
	std::vector<Eigen::Vector3f*> dINewl_cam(numActiveCams, nullptr);
	// One weights snapshot per pass; the mapping thread may publish new weights meanwhile.
	const FrameHessian::EwgWeightPyramid* const ewgWeights =
			(setting_useEwgWeight && lastRef) ? lastRef->ewgWeightPyramid() : nullptr;
	auto pointwiseEWGWeight = [&](int cam_id, int lvl, float refU, float refV) -> float
	{
		if (!ewgWeights)
			return 1.0f;
		if (cam_id < 0 || cam_id >= (int)ewgWeights->size())
			return 1.0f;
		const std::vector<cv::Mat>& camWeights = (*ewgWeights)[cam_id];
		if (lvl < 0 || lvl >= (int)camWeights.size())
			return 1.0f;

		const cv::Mat& weightMap = camWeights[lvl];
		if (weightMap.empty() || weightMap.type() != CV_32F)
			return 1.0f;

		const int x = (int)(refU + 0.5f);
		const int y = (int)(refV + 0.5f);
		if (x < 0 || y < 0 || x >= weightMap.cols || y >= weightMap.rows)
			return 1.0f;

		const float w = weightMap.at<float>(y, x);
		return (std::isfinite(w) && w >= 0.0f) ? w : 1.0f;
	};
	
	for (int c = 0; c < setting_numCams; ++c)
    	buf_warped_n_cam[c] = 0;

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
	{
        if (cam_id >= newFrame->numCameras || cam_id >= lastRef->numCameras) {
            buf_warped_n_cam[cam_id] = 0;
            continue;
        }

		numTermsInWarped_cam[cam_id]=0;

		fxl_cam[cam_id] = fx_cam[cam_id][lvl];
		fyl_cam[cam_id] = fy_cam[cam_id][lvl];
		cxl_cam[cam_id] = cx_cam[cam_id][lvl];
		cyl_cam[cam_id] = cy_cam[cam_id][lvl];

		refToNew_cam[cam_id] = T_cam_ref[cam_id]*refToNew*T_ref_cam[cam_id];
		RKi_cam[cam_id] = (refToNew_cam[cam_id].rotationMatrix().cast<float>() * Ki_cam[cam_id][lvl]);
		t_cam[cam_id] = (refToNew_cam[cam_id].translation()).cast<float>();

		nl_cam[cam_id] = pc_n_cam[cam_id][lvl];
		
		lpc_cam_u[cam_id] = pc_u_cam[cam_id][lvl];
		lpc_cam_v[cam_id] = pc_v_cam[cam_id][lvl];
		lpc_cam_idepth[cam_id] = pc_idepth_cam[cam_id][lvl];
		lpc_cam_color[cam_id] = pc_color_cam[cam_id][lvl];

		for(int i=0; i<nl_cam[cam_id]; i++)
		{
			float id = lpc_cam_idepth[cam_id][i];
			float x = lpc_cam_u[cam_id][i];
			float y = lpc_cam_v[cam_id][i];
			
			Vec3f pt = RKi_cam[cam_id] * Vec3f(x, y, 1) + t_cam[cam_id]*id;
			
			float u = pt[0] / pt[2];
			float v = pt[1] / pt[2];
			float Ku = fxl_cam[cam_id] * u + cxl_cam[cam_id];
			float Kv = fyl_cam[cam_id] * v + cyl_cam[cam_id];
			float new_idepth = id/pt[2];
			
			if(lvl==0 && i%32==0)
			{
				Vec3f ptT = Ki_cam[cam_id][lvl] * Vec3f(x, y, 1) + t_cam[cam_id]*id;
				float uT = ptT[0] / ptT[2];
				float vT = ptT[1] / ptT[2];
				float KuT = fxl_cam[cam_id] * uT + cxl_cam[cam_id];
				float KvT = fyl_cam[cam_id] * vT + cyl_cam[cam_id];
				
				Vec3f ptT2 = Ki_cam[cam_id][lvl] * Vec3f(x, y, 1) - t_cam[cam_id]*id;
				float uT2 = ptT2[0] / ptT2[2];
				float vT2 = ptT2[1] / ptT2[2];
				float KuT2 = fxl_cam[cam_id] * uT2 + cxl_cam[cam_id];
				float KvT2 = fyl_cam[cam_id] * vT2 + cyl_cam[cam_id];
				
				Vec3f pt3 = RKi_cam[cam_id] * Vec3f(x, y, 1) - t_cam[cam_id]*id;
				float u3 = pt3[0] / pt3[2];
				float v3 = pt3[1] / pt3[2];

				float Ku3 = fxl_cam[cam_id] * u3 + cxl_cam[cam_id];
				float Kv3 = fyl_cam[cam_id] * v3 + cyl_cam[cam_id];
				
				sumSquaredShiftT += (KuT-x)*(KuT-x) + (KvT-y)*(KvT-y);
				sumSquaredShiftT += (KuT2-x)*(KuT2-x) + (KvT2-y)*(KvT2-y);
				sumSquaredShiftRT += (Ku-x)*(Ku-x) + (Kv-y)*(Kv-y);
				sumSquaredShiftRT += (Ku3-x)*(Ku3-x) + (Kv3-y)*(Kv3-y);
				sumSquaredShiftNum+=2;
			}

			if(!(Ku > 2 && Kv > 2 && Ku < wl-3 && Kv < hl-3 && new_idepth > 0)) continue;
			
			float refColor = lpc_cam_color[cam_id][i];

			dINewl_cam[cam_id] = newFrame->dIp[cam_id][lvl];
			if (!dINewl_cam[cam_id])
			{
				numTermsInWarped_cam[cam_id] = 0;
				buf_warped_n_cam[cam_id] = 0;
				continue;
			}

			Vec3f hitColor = getInterpolatedElement33(dINewl_cam[cam_id], Ku, Kv, wl);

			if(!std::isfinite((float)hitColor[0])) continue;
			float residual = hitColor[0] - (float)(affLL[0] * refColor + affLL[1]);

			float pointW = pointwiseEWGWeight(cam_id, lvl, x, y);
			float sqrtPointW = sqrtf(std::max(0.0f, pointW));

			residual = residual * sqrtPointW;
			hitColor[1] *= sqrtPointW;
   			hitColor[2] *= sqrtPointW;

			float hw = fabs(residual) < setting_huberTH ? 1 : setting_huberTH / fabs(residual);

			if(fabs(residual) > cutoffTH)
			{
				E += maxEnergy;
				numTermsInE++;
				numSaturated++;
			}
			else
			{
				E += hw *residual*residual*(2-hw);
				numTermsInE++;

				buf_warped_idepth_cam[cam_id][numTermsInWarped_cam[cam_id]] = new_idepth;
				buf_warped_u_cam[cam_id][numTermsInWarped_cam[cam_id]] = u;
				buf_warped_v_cam[cam_id][numTermsInWarped_cam[cam_id]] = v;
				buf_warped_dx_cam[cam_id][numTermsInWarped_cam[cam_id]] = hitColor[1];
				buf_warped_dy_cam[cam_id][numTermsInWarped_cam[cam_id]] = hitColor[2];
				buf_warped_residual_cam[cam_id][numTermsInWarped_cam[cam_id]] = residual;
				buf_warped_weight_cam[cam_id][numTermsInWarped_cam[cam_id]] = hw;
				buf_warped_refColor_cam[cam_id][numTermsInWarped_cam[cam_id]] = lpc_cam_color[cam_id][i];
				numTermsInWarped_cam[cam_id]++;
			}
		}
	}

	for(int cam_id=0; cam_id<numActiveCams; cam_id++)
	{

		for (int c=numActiveCams; c<setting_numCams; ++c)
        	buf_warped_n_cam[c] = 0;

		while(numTermsInWarped_cam[cam_id]%4!=0)
		{
			buf_warped_idepth_cam[cam_id][numTermsInWarped_cam[cam_id]] = 0;
			buf_warped_u_cam[cam_id][numTermsInWarped_cam[cam_id]] = 0;
			buf_warped_v_cam[cam_id][numTermsInWarped_cam[cam_id]] = 0;
			buf_warped_dx_cam[cam_id][numTermsInWarped_cam[cam_id]] = 0;
			buf_warped_dy_cam[cam_id][numTermsInWarped_cam[cam_id]] = 0;
			buf_warped_residual_cam[cam_id][numTermsInWarped_cam[cam_id]] = 0;
			buf_warped_weight_cam[cam_id][numTermsInWarped_cam[cam_id]] = 0;
			buf_warped_refColor_cam[cam_id][numTermsInWarped_cam[cam_id]] = 0;
			numTermsInWarped_cam[cam_id]++;
		}
		buf_warped_n_cam[cam_id] = numTermsInWarped_cam[cam_id];
	}

	for (int c=numActiveCams; c<setting_numCams; ++c)
    	buf_warped_n_cam[c] = 0;

	int nsum = 0; for(int c=0; c<numActiveCams; ++c) nsum += buf_warped_n_cam[c];
		
	if(debugPlot)
	{
		IOWrap::displayImage("RES", resImage, false);
		IOWrap::waitKey(0);
		delete resImage;
	}

	Vec6 rs;
	rs[0] = E;
	rs[1] = numTermsInE;
	rs[2] = sumSquaredShiftT/(sumSquaredShiftNum+0.1);
	rs[3] = 0;
	rs[4] = sumSquaredShiftRT/(sumSquaredShiftNum+0.1);
	rs[5] = (numTermsInE > 0) ? numSaturated / (float)numTermsInE : 1.0f;
	
	return rs;
}

void CoarseTracker::setCTRefForFirstFrame(std::vector<FrameHessian *> frameHessians)
{
    assert(frameHessians.size()>0);
    lastRef = frameHessians.back();

    makeCoarseDepthForFirstFrame(lastRef);

    refFrameID = lastRef->shell->id;
    lastRef_aff_g2l = lastRef->aff_g2l();

    firstCoarseRMSE=-1;
}

void CoarseTracker::setCoarseTrackingRef( std::vector<FrameHessian*> frameHessians)
{
	assert(frameHessians.size()>0);
	lastRef = frameHessians.back();
	makeCoarseDepthL0(frameHessians);

	refFrameID = lastRef->shell->id;
	lastRef_aff_g2l = lastRef->aff_g2l();

	firstCoarseRMSE=-1;
}

bool CoarseTracker::trackNewestCoarse(
		FrameHessian* newFrameHessian,
		SE3 &lastToNew_out, AffLight &aff_g2l_out,
		int coarsestLvl,
		Vec5 minResForAbort,
		IOWrap::Output3DWrapper* wrap)
{
	debugPlot = setting_render_displayCoarseTrackingFull;
	debugPrint = !setting_debugout_runquiet;

	assert(coarsestLvl < 5 && coarsestLvl < pyrLevelsUsed);

	lastResiduals.setConstant(NAN);
	lastFlowIndicators.setConstant(1000);

	newFrame = newFrameHessian;

    // Use the lastRef camera layout to avoid dimension jumps when newFrame has fewer cameras.
    const int numActiveCams = std::min(
        (int)setting_numCams,
        (int)(lastRef ? lastRef->numCameras : newFrame->numCameras)
    );

	int maxIterations[] = {10,20,50,50,50};
	float lambdaExtrapolationLimit = 0.001;

	SE3 refToNew_current = lastToNew_out;
	AffLight aff_g2l_current = aff_g2l_out;

	bool haveRepeated = false;

    Mat88 H; Vec8 b;
    int lastLvl = -1;
	
	for(int lvl=coarsestLvl; lvl>=0; lvl--)
	{
		float levelCutoffRepeat=1;
		Vec6 resOld = calcResPerCam(lvl, refToNew_current, aff_g2l_current, setting_coarseCutoffTH*levelCutoffRepeat, numActiveCams);
		if(!(resOld[1] > 0) || !std::isfinite((double)resOld[0]) || !std::isfinite((double)resOld[1]))
			return false;
		while(resOld[5] > 0.6 && (levelCutoffRepeat < 50 || resOld[5] > 0.99) )
		{
			levelCutoffRepeat*=2;
			resOld = calcResPerCam(lvl, refToNew_current, aff_g2l_current, setting_coarseCutoffTH*levelCutoffRepeat, numActiveCams);
			if(!(resOld[1] > 0) || !std::isfinite((double)resOld[0]) || !std::isfinite((double)resOld[1]))
				return false;

            if(!setting_debugout_runquiet)
                printf("INCREASING cutoff to %f (ratio is %f)!\n", setting_coarseCutoffTH*levelCutoffRepeat, resOld[5]);
		}

		calcGSSSEPerCam(lvl, H, b, refToNew_current, aff_g2l_current, numActiveCams);

		float lambda = 0.01;

		if(debugPrint)
		{
			Vec2f relAff = AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l_current).cast<float>();
			printf("lvl%d, it %d (l=%f / %f) %s: %.3f->%.3f (%d -> %d) (|inc| = %f)! \t",
					lvl, -1, lambda, 1.0f,
					"INITIA",
					0.0f,
					resOld[0] / resOld[1],
					 0,(int)resOld[1],
					0.0f);
			std::cout << refToNew_current.log().transpose() << " AFF " << aff_g2l_current.vec().transpose() <<" (rel " << relAff.transpose() << ")\n";
		}

		for(int iteration=0; iteration < maxIterations[lvl]; iteration++)
		{
			Mat88 Hl = H;
			for(int i=0;i<8;i++) Hl(i,i) *= (1+lambda);

            float extrapFac = 1;
            if(lambda < lambdaExtrapolationLimit) extrapFac = sqrt(sqrt(lambdaExtrapolationLimit / lambda));

            SE3 refToNew_new;
            AffLight aff_g2l_new = aff_g2l_current;
            double incNorm;
            if(dso::setting_useIMU && imuIntegration.isCoarseInitialized())
            {
                // Instead of Hl.ldlt().solve(-b), computeCoarseUpdate adds the IMU factors first.

                double incA, incB;
                // Pass H, not Hl: lambda is applied inside.
                refToNew_new = imuIntegration.computeCoarseUpdate(H, b, extrapFac, lambda, incA, incB, incNorm);

				SE3 oldVal = refToNew_current;
				SE3 newVal = refToNew_new;
				dso::Vec6 increment = (newVal * oldVal.inverse()).log();

				dso::Vec8 totalIncrement;
				totalIncrement.segment(0, 6) = increment;

                totalIncrement(6) = incA;
                totalIncrement(7) = incB;

                incA *= SCALE_A;
                incB *= SCALE_B;

				aff_g2l_new.a += incA;
                aff_g2l_new.b += incB;
            }
			else
            {
                Vec8 inc = Hl.ldlt().solve(-b);

                if(setting_affineOptModeA < 0 && setting_affineOptModeB < 0)	// fix a, b
                {
                    inc.head<6>() = Hl.topLeftCorner<6,6>().ldlt().solve(-b.head<6>());
                    inc.tail<2>().setZero();
                }
                if(!(setting_affineOptModeA < 0) && setting_affineOptModeB < 0)	// fix b
                {
                    inc.head<7>() = Hl.topLeftCorner<7,7>().ldlt().solve(-b.head<7>());
                    inc.tail<1>().setZero();
                }
                if(setting_affineOptModeA < 0 && !(setting_affineOptModeB < 0))	// fix a
                {
                    Mat88 HlStitch = Hl;
                    Vec8 bStitch = b;
                    HlStitch.col(6) = HlStitch.col(7);
                    HlStitch.row(6) = HlStitch.row(7);
                    bStitch[6] = bStitch[7];
                    Vec7 incStitch = HlStitch.topLeftCorner<7,7>().ldlt().solve(-bStitch.head<7>());
                    inc.setZero();
                    inc.head<6>() = incStitch.head<6>();
                    inc[6] = 0;
                    inc[7] = incStitch[6];
                }

                inc *= extrapFac;

                Vec8 incScaled = inc;
                incScaled.segment<3>(0) *= SCALE_XI_ROT;
                incScaled.segment<3>(3) *= SCALE_XI_TRANS;
                incScaled.segment<1>(6) *= SCALE_A;
                incScaled.segment<1>(7) *= SCALE_B;

                if(!std::isfinite(incScaled.sum())) incScaled.setZero();

                // exp: translation first; gtsam::Pose3 is rotation first.
                refToNew_new = SE3::exp((Vec6) (incScaled.head<6>())) * refToNew_current;
                aff_g2l_new = aff_g2l_current;
                aff_g2l_new.a += incScaled[6];
                aff_g2l_new.b += incScaled[7];

                incNorm = inc.norm();
            }

			Vec6 resNew = calcResPerCam(lvl, refToNew_new, aff_g2l_new, setting_coarseCutoffTH*levelCutoffRepeat, numActiveCams);
			if(!(resNew[1] > 0) || !std::isfinite((double)resNew[0]) || !std::isfinite((double)resNew[1]))
			{
				lambda *= 4;
				continue;
			}

			bool accept = (resNew[0] / resNew[1]) < (resOld[0] / resOld[1]);

			if(debugPrint)
			{
				Vec2f relAff = AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l_new).cast<float>();
				printf("lvl %d, it %d (l=%f / %f) %s: %.3f->%.3f (%d -> %d) (|inc| = %f)! \t",
						lvl, iteration, lambda,
						extrapFac,
						(accept ? "ACCEPT" : "REJECT"),
						resOld[0] / resOld[1],
						resNew[0] / resNew[1],
						(int)resOld[1], (int)resNew[1],
						incNorm);
				std::cout << refToNew_new.log().transpose() << " AFF " << aff_g2l_new.vec().transpose() <<" (rel " << relAff.transpose() << ")\n";
			}
			if(accept)
			{
				calcGSSSEPerCam(lvl, H, b, refToNew_new, aff_g2l_new, numActiveCams);
				resOld = resNew;
				aff_g2l_current = aff_g2l_new;
				refToNew_current = refToNew_new;
                if(dso::setting_useIMU)
                    imuIntegration.acceptCoarseUpdate();
				lambda *= 0.5;
			}
			else
			{
				lambda *= 4;
				if(lambda < lambdaExtrapolationLimit) lambda = lambdaExtrapolationLimit;
			}
			
			lastLvl = lvl;

			if(!(incNorm > 1e-3))
			{
				if(debugPrint)
					printf("inc too small, break!\n");
				break;
			}
		}

		float denom = (float)resOld[1];
		lastResiduals[lvl] = (denom > 0.f && std::isfinite(denom))
						? sqrtf((float)(resOld[0] / denom))
						: std::numeric_limits<float>::infinity();
		lastFlowIndicators = resOld.segment<3>(2);
		if(!std::isfinite(lastResiduals[lvl])) return false;
		if(lastResiduals[lvl] > 1.5*minResForAbort[lvl]) return false;

		if(levelCutoffRepeat > 1 && !haveRepeated)
		{
			lvl++;
			haveRepeated=true;
			printf("REPEAT LEVEL!\n");
		}

	}

	lastToNew_out = refToNew_current;
	aff_g2l_out = aff_g2l_current;

	bool trackingGood = true;

	if((setting_affineOptModeA != 0 && (fabsf(aff_g2l_out.a) > 1.2))
	|| (setting_affineOptModeB != 0 && (fabsf(aff_g2l_out.b) > 200)))
		trackingGood = false;

	Vec2f relAff = AffLight::fromToVecExposure(lastRef->ab_exposure, newFrame->ab_exposure, lastRef_aff_g2l, aff_g2l_out).cast<float>();

	if((setting_affineOptModeA == 0 && (fabsf(logf((float)relAff[0])) > 1.5))
	|| (setting_affineOptModeB == 0 && (fabsf((float)relAff[1]) > 200)))
		trackingGood = false;

    if(setting_affineOptModeA < 0) aff_g2l_out.a=0;
	if(setting_affineOptModeB < 0) aff_g2l_out.b=0;

    if(lastLvl == 0)
    {
        if(dso::setting_useIMU)
            imuIntegration.addVisualToCoarseGraph(H, b, trackingGood);
    }

    return trackingGood;
}

void CoarseTracker::debugPlotIDepthMapPerCam(
        float* minID_pt, float* maxID_pt,
        std::vector<IOWrap::Output3DWrapper*>& wraps,
		int numActiveCams	
	)
{
    if (wraps.empty() || w[1] == 0) return;

    constexpr int lvl = 0;
    const int wl = w[lvl];
    const int hl = h[lvl];

    std::vector<MinimalImageB3*> mfs(numActiveCams, nullptr);

    for (int cam_id = 0; cam_id < numActiveCams; ++cam_id)
    {
        // The background is painted even without points, so build it first.
        if (cam_id >= lastRef->numCameras || lastRef->dIp[cam_id][lvl] == nullptr) continue;

        std::vector<float> allID;
        allID.reserve(wl * hl);

        float* idepthPtr = idepth_cam[cam_id][lvl];
        // Prefer the cohort-selected map; the tracker map is only a fallback.
        if ((int)vizIdepth_cam[cam_id].size() == wl * hl)
            idepthPtr = vizIdepth_cam[cam_id].data();
        for (int i = 0; i < wl * hl; ++i)
            if (idepthPtr[i] > 0.f) allID.push_back(idepthPtr[i]);

        // Empty selection still pushes the image so the view does not look frozen.
        const bool haveDepth = !allID.empty();
        float minID = 0.f, maxID = 1.f;

        if (haveDepth)
        {
            std::sort(allID.begin(), allID.end());
            const int n = (int)allID.size() - 1;
            minID = allID[(int)(n * 0.05f)];
            maxID = allID[(int)(n * 0.95f)];

            if (minID_pt && maxID_pt)
            {
                if (*minID_pt<0 || *maxID_pt<0)
                {
                    *minID_pt = minID;  *maxID_pt = maxID;
                }
                else
                {
                    float maxCh = 0.3f * (*maxID_pt - *minID_pt);
                    minID = std::max(minID, *minID_pt - maxCh);
                    minID = std::min(minID, *minID_pt + maxCh);
                    maxID = std::max(maxID, *maxID_pt - maxCh);
                    maxID = std::min(maxID, *maxID_pt + maxCh);
                    *minID_pt = minID;  *maxID_pt = maxID;
                }
            }
        }

        const bool isThermal = (setting_cameraMode == MODE_ODD_EYE && cam_id == THERMAL || setting_cameraMode == MODE_MONO_THERMAL);

        float minGrad = 1e10f, maxGrad = -1e10f;
        if (isThermal)
        {
            for (int i = 0; i < wl * hl; ++i)
            {
                float g = lastRef->dIp[cam_id][lvl][i].x();
                if (!std::isfinite(g)) continue;
                minGrad = std::min(minGrad, g);
                maxGrad = std::max(maxGrad, g);
            }
            if (maxGrad - minGrad < 1e-6f) { minGrad = 0.f; maxGrad = 1.f; }
        }

        mfs[cam_id] = new MinimalImageB3(wl, hl);
        mfs[cam_id]->setBlack();

        for (int i=0; i<wl*hl; ++i)
        {
            float val = lastRef->dIp[cam_id][lvl][i].x();
            int c;
            if (isThermal)
            {
                c = (int)std::round((val - minGrad) * 255.f / (maxGrad - minGrad));
            }
            else
            {
                c = (int)std::round(val * 0.9f);
            }
            c = std::min(255, std::max(0, c));
            mfs[cam_id]->at(i) = Vec3b(c, c, c);
        }
		
        if (haveDepth)
        {
        for (int y = 3; y < hl - 3; ++y)
            for (int x = 3; x < wl - 3; ++x)
            {
                const int idx = x + y * wl;
                float sid = 0.f, nid = 0.f;
                float* bp = idepthPtr + idx;

                if (bp[ 0] > 0) { sid += bp[ 0]; ++nid; }
                if (bp[ 1] > 0) { sid += bp[ 1]; ++nid; }
                if (bp[-1] > 0) { sid += bp[-1]; ++nid; }
                if (bp[ wl] > 0){ sid += bp[ wl]; ++nid; }
                if (bp[-wl] > 0){ sid += bp[-wl]; ++nid; }

                if (bp[0] > 0 || nid >= 3)
                {
                    float id = ((sid / nid) - minID) / (maxID - minID);
                    mfs[cam_id]->setPixelCirc(x, y, makeJet3B(id));
                }
            }
        }
    }

    for (IOWrap::Output3DWrapper* ow : wraps)
        ow->pushDepthImagePerCam(mfs);

    for (MinimalImageB3* img : mfs)
        if (img) delete img;
}

// Separate from idepth_cam, so it changes nothing the estimator reads.
void CoarseTracker::buildVizDepthMap(std::vector<FrameHessian*> frameHessians, int numActiveCams)
{
	if (lastRef == nullptr || frameHessians.empty()) return;
	if (w[0] * h[0] <= 0) return;

	for (int cam_id = 0; cam_id < numActiveCams && cam_id < MAX_CAM_NUM; ++cam_id)
		fillVizDepthMap(frameHessians, cam_id, setting_depthImageShowGradient, setting_depthImageShowSeed,
		                setting_depthImageShowPrior, vizIdepth_cam[cam_id], nullptr);
}

void CoarseTracker::fillVizDepthMap(const std::vector<FrameHessian*>& frameHessians, int cam_id,
                                    bool showGradient, bool showSeed, bool showPrior,
                                    std::vector<float>& id, int* counts) const
{
	const int wl = w[0], hl = h[0];
	const int n = wl * hl;

	std::vector<float> ws(n, 0.f), wsBak(n);
	id.assign(n, 0.f);
	if (counts) counts[0] = counts[1] = counts[2] = 0;

	for (FrameHessian* fh : frameHessians)
		for (PointHessian* ph : fh->pointHessians)
		{
			if (!ph || ph->cam_id != cam_id) continue;

			// gradient: PixelSelector point; prior: hasDepthPrior, hasMetricScale, priorF > 0; else stereo seed.
			const bool phMatched = (std::isfinite(ph->idepth_matched) &&
			                        ph->idepth_matched != 0.f);
			const bool phPrior = phMatched && ph->hasDepthPrior && ph->hasMetricScale &&
			                     ph->efPoint && ph->efPoint->priorF > 0.f;
			const int phCohort = !phMatched ? 0 : (phPrior ? 2 : 1);
			if (!(phCohort == 0 ? showGradient : (phCohort == 1 ? showSeed : showPrior)))
				continue;

			// Non-prior depth is meaningless until observed over a baseline; priors are exempt.
			if (!ph->hasMetricScale && setting_depthImageMinIdepthH > 0.f
			    && !(ph->idepth_hessian >= setting_depthImageMinIdepthH)) continue;
			if (!(ph->lastResiduals[0].first != 0 && ph->lastResiduals[0].second == ResState::IN))
				continue;
			PointFrameResidual* r = ph->lastResiduals[0].first;
			if (r->target != lastRef) continue;
			const float uf = r->centerProjectedTo[0], vf = r->centerProjectedTo[1];
			const float nid = r->centerProjectedTo[2];
			if (!std::isfinite(uf) || !std::isfinite(vf) || !std::isfinite(nid) || nid <= 0.f) continue;
			const int u = (int)(uf + 0.5f), v = (int)(vf + 0.5f);
			if (u < 0 || v < 0 || u >= wl || v >= hl) continue;
			const float HdiF = (ph->efPoint) ? ph->efPoint->HdiF : 0.f;
			float weight = sqrtf(1e-3f / (HdiF + 1e-12f));
			if (!std::isfinite(weight) || weight <= 0.f) continue;
			if (weight > 1e3f) weight = 1e3f;
			id[u + wl * v] += nid * weight;
			ws[u + wl * v] += weight;
			if (counts) ++counts[phCohort];
		}

	// The same one-pass diagonal hole fill makeCoarseDepthL0 runs at level 0.
	wsBak = ws;
	for (int i = wl; i < n - wl; ++i)
		if (wsBak[i] <= 0)
		{
			float sum = 0, num = 0, numn = 0;
			if (wsBak[i + 1 + wl] > 0) { sum += id[i + 1 + wl]; num += wsBak[i + 1 + wl]; numn++; }
			if (wsBak[i - 1 - wl] > 0) { sum += id[i - 1 - wl]; num += wsBak[i - 1 - wl]; numn++; }
			if (wsBak[i + wl - 1] > 0) { sum += id[i + wl - 1]; num += wsBak[i + wl - 1]; numn++; }
			if (wsBak[i - wl + 1] > 0) { sum += id[i - wl + 1]; num += wsBak[i - wl + 1]; numn++; }
			if (numn > 0) { id[i] = sum / numn; ws[i] = num / numn; }
		}
	for (int i = 0; i < n; ++i) id[i] = (ws[i] > 0) ? id[i] / ws[i] : -1.f;
}

CoarseDistanceMap::CoarseDistanceMap(int ww, int hh)
{
	fwdWarpedIDDistFinal = new float[ww*hh/4];
	
	bfsList1 = new Eigen::Vector2i[ww*hh/4];
	bfsList2 = new Eigen::Vector2i[ww*hh/4];

	int fac = 1 << (pyrLevelsUsed-1);

	coarseProjectionGrid = new PointFrameResidual*[2048*(ww*hh/(fac*fac))];
	coarseProjectionGridNum = new int[ww*hh/(fac*fac)];

	w[0]=h[0]=0;
}

CoarseDistanceMap::~CoarseDistanceMap()
{

    if (bfsList1) {
        delete[] bfsList1;
        bfsList1 = nullptr;
    }
    if (bfsList2) {
        delete[] bfsList2;
        bfsList2 = nullptr;
    }
    if (coarseProjectionGrid) {
        delete[] coarseProjectionGrid;
        coarseProjectionGrid = nullptr;
    }
    if (coarseProjectionGridNum) {
        delete[] coarseProjectionGridNum;
        coarseProjectionGridNum = nullptr;
    }
		
	if (fwdWarpedIDDistFinal) {
        delete[] fwdWarpedIDDistFinal;
        fwdWarpedIDDistFinal = nullptr;
    }
}

void CoarseDistanceMap::makeDistanceMapPerCam(
		std::vector<FrameHessian*> frameHessians,
		FrameHessian* frame, 
		int cam_id)
{
	int w1 = w[1];
	int h1 = h[1];
	int wh1 = w1*h1;
	for(int i=0;i<wh1;i++)
		fwdWarpedIDDistFinal[i] = 1000;

	int numItems = 0;
	for(FrameHessian* fh : frameHessians)
	{
		if(frame == fh) continue;

		SE3 fhCamToNewCam = T_cam_ref[cam_id]*frame->PRE_worldToCam * fh->PRE_camToWorld*T_ref_cam[cam_id];
		Mat33f KRKi = K_cam[cam_id][1] * fhCamToNewCam.rotationMatrix().cast<float>() * Ki_cam[cam_id][0];
		Vec3f Kt = K_cam[cam_id][1] * fhCamToNewCam.translation().cast<float>();

		for(PointHessian* ph : fh->pointHessians)
		{
			assert(ph->status == PointHessian::ACTIVE);
			
			if(ph->cam_id != cam_id) continue;

			// Cohorts allowed to claim space against new activations; default is all.
			const int phCoh = cohortOf(ph->idepth_matched);
			if(!(setting_distMapCohortMask & (1 << phCoh))) continue;

			Vec3f ptp=KRKi*Vec3f(ph->u, ph->v, 1)+Kt*ph->idepth_scaled;
			
			int u = ptp[0] / ptp[2] + 0.5f;
			int v = ptp[1] / ptp[2] + 0.5f;
			
			if(!(u > 0 && v > 0 && u < w[1] && v < h[1])) continue;
			fwdWarpedIDDistFinal[u+w1*v]=0;
			bfsList1[numItems] = Eigen::Vector2i(u,v);
			numItems++;
		}
	}

	growDistBFS(numItems);
}

void CoarseDistanceMap::makeDistanceMapPerCam(
		std::vector<FrameHessian*> frameHessians,
		FrameHessian* frame)
{
	int w1 = w[1];
	int h1 = h[1];
	int wh1 = w1*h1;
	for(int i=0;i<wh1;i++)
		fwdWarpedIDDistFinal[i] = 1000;

	int numItems = 0;

	for(FrameHessian* fh : frameHessians)
	{
		if(frame == fh) continue;

		SE3 fhToNew = frame->PRE_worldToCam * fh->PRE_camToWorld;
		Mat33f KRKi = (K[1] * fhToNew.rotationMatrix().cast<float>() * Ki[0]);
		Vec3f Kt = (K[1] * fhToNew.translation().cast<float>());

		for(PointHessian* ph : fh->pointHessians)
		{
			assert(ph->status == PointHessian::ACTIVE);
			Vec3f ptp = KRKi * Vec3f(ph->u, ph->v, 1) + Kt*ph->idepth_scaled;
			int u = ptp[0] / ptp[2] + 0.5f;
			int v = ptp[1] / ptp[2] + 0.5f;
			if(!(u > 0 && v > 0 && u < w[1] && v < h[1])) continue;
			fwdWarpedIDDistFinal[u+w1*v]=0;
			bfsList1[numItems] = Eigen::Vector2i(u,v);
			numItems++;
		}
	}

	growDistBFS(numItems);
}

void CoarseDistanceMap::growDistBFS(int bfsNum)
{
	assert(w[0] != 0);
	int w1 = w[1], h1 = h[1];
	for(int k=1;k<40;k++)
	{
		int bfsNum2 = bfsNum;
		std::swap<Eigen::Vector2i*>(bfsList1,bfsList2);
		bfsNum=0;

		if(k%2==0)
		{
			for(int i=0;i<bfsNum2;i++)
			{
				int x = bfsList2[i][0];
				int y = bfsList2[i][1];
				if(x==0 || y== 0 || x==w1-1 || y==h1-1) continue;
				int idx = x + y * w1;

				if(fwdWarpedIDDistFinal[idx+1] > k)
				{
					fwdWarpedIDDistFinal[idx+1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x+1,y); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-1] > k)
				{
					fwdWarpedIDDistFinal[idx-1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x-1,y); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx+w1] > k)
				{
					fwdWarpedIDDistFinal[idx+w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x,y+1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-w1] > k)
				{
					fwdWarpedIDDistFinal[idx-w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x,y-1); bfsNum++;
				}
			}
		}
		else
		{
			for(int i=0;i<bfsNum2;i++)
			{
				int x = bfsList2[i][0];
				int y = bfsList2[i][1];
				if(x==0 || y== 0 || x==w1-1 || y==h1-1) continue;
				int idx = x + y * w1;

				if(fwdWarpedIDDistFinal[idx+1] > k)
				{
					fwdWarpedIDDistFinal[idx+1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x+1,y); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-1] > k)
				{
					fwdWarpedIDDistFinal[idx-1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x-1,y); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx+w1] > k)
				{
					fwdWarpedIDDistFinal[idx+w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x,y+1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-w1] > k)
				{
					fwdWarpedIDDistFinal[idx-w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x,y-1); bfsNum++;
				}

				if(fwdWarpedIDDistFinal[idx+1+w1] > k)
				{
					fwdWarpedIDDistFinal[idx+1+w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x+1,y+1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-1+w1] > k)
				{
					fwdWarpedIDDistFinal[idx-1+w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x-1,y+1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx-1-w1] > k)
				{
					fwdWarpedIDDistFinal[idx-1-w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x-1,y-1); bfsNum++;
				}
				if(fwdWarpedIDDistFinal[idx+1-w1] > k)
				{
					fwdWarpedIDDistFinal[idx+1-w1] = k;
					bfsList1[bfsNum] = Eigen::Vector2i(x+1,y-1); bfsNum++;
				}
			}
		}
	}
}

void CoarseDistanceMap::addIntoDistFinal(int u, int v)
{
	if(w[0] == 0) return;
	bfsList1[0] = Eigen::Vector2i(u,v);
	fwdWarpedIDDistFinal[u+w[1]*v] = 0;
	growDistBFS(1);
}

void CoarseDistanceMap::makeK(CalibHessian* HCalib)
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

}
