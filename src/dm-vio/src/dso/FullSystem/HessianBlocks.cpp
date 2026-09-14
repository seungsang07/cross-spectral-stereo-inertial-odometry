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

#include "FullSystem/HessianBlocks.h"
#include "util/FrameShell.h"
#include "FullSystem/ImmaturePoint.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"

namespace dso
{

PointHessian::PointHessian(const ImmaturePoint* const rawPoint, CalibHessian* Hcalib)
{
	instanceCounter++;
	host = rawPoint->host;
	hasDepthPrior=false;
	hasMetricScale=false;

	idepth_hessian=0;
	maxRelBaseline=0;
	numGoodResiduals=0;

	// set static values & initialization.
	u = rawPoint->u;
	v = rawPoint->v;
	assert(std::isfinite(rawPoint->idepth_max));

	my_type = rawPoint->my_type;

	idepth_matched=0.f;
	idepth_hint = rawPoint->idepth_hint;
	cam_id=rawPoint->cam_id;

	setIdepthScaled((rawPoint->idepth_max + rawPoint->idepth_min)*0.5);  // origin
	setPointStatus(PointHessian::INACTIVE);

	int n = patternNum;
	memcpy(color, rawPoint->color, sizeof(float)*n);
	memcpy(weights, rawPoint->weights, sizeof(float)*n);
	energyTH = rawPoint->energyTH;

	efPoint=0;
}

void PointHessian::release()
{
	for(unsigned int i=0;i<residuals.size();i++) delete residuals[i];
	residuals.clear();
}

void FrameHessian::setStateZero(const Vec10 &state_zero)
{
	assert(state_zero.head<6>().squaredNorm() < 1e-20);

	this->state_zero = state_zero;

	for(int i=0;i<6;i++)
	{
		Vec6 eps; eps.setZero(); eps[i] = 1e-3;
		SE3 EepsP = Sophus::SE3::exp(eps);
		SE3 EepsM = Sophus::SE3::exp(-eps);
		SE3 w2c_leftEps_P_x0 = (get_worldToCam_evalPT() * EepsP) * get_worldToCam_evalPT().inverse();
		SE3 w2c_leftEps_M_x0 = (get_worldToCam_evalPT() * EepsM) * get_worldToCam_evalPT().inverse();
		nullspaces_pose.col(i) = (w2c_leftEps_P_x0.log() - w2c_leftEps_M_x0.log())/(2e-3);
	}

	// scale change
	SE3 w2c_leftEps_P_x0 = (get_worldToCam_evalPT());
	w2c_leftEps_P_x0.translation() *= 1.00001;
	w2c_leftEps_P_x0 = w2c_leftEps_P_x0 * get_worldToCam_evalPT().inverse();
	SE3 w2c_leftEps_M_x0 = (get_worldToCam_evalPT());
	w2c_leftEps_M_x0.translation() /= 1.00001;
	w2c_leftEps_M_x0 = w2c_leftEps_M_x0 * get_worldToCam_evalPT().inverse();
	nullspaces_scale = (w2c_leftEps_P_x0.log() - w2c_leftEps_M_x0.log())/(2e-3);

	nullspaces_affine.setZero();
	nullspaces_affine.topLeftCorner<2,1>()  = Vec2(1,0);
	assert(ab_exposure > 0);
	nullspaces_affine.topRightCorner<2,1>() = Vec2(0, expf(aff_g2l_0().a)*ab_exposure);
};

void FrameHessian::release()
{
	for(unsigned int i=0;i<pointHessians.size();i++) delete pointHessians[i];
	for(unsigned int i=0;i<pointHessiansMarginalized.size();i++) delete pointHessiansMarginalized[i];
	for(unsigned int i=0;i<pointHessiansOut.size();i++) delete pointHessiansOut[i];
	for(unsigned int i=0;i<immaturePoints.size();i++) delete immaturePoints[i];

	pointHessians.clear();
	pointHessiansMarginalized.clear();
	pointHessiansOut.clear();
	immaturePoints.clear();
}

void FrameHessian::makeMultiImages(const std::vector<ImageAndExposure*>& images, CalibHessian* HCalib)
{
	int activeCam = this->numCameras;
	for(int cam_id=0; cam_id<activeCam; cam_id++)
	{

		float* color = images[cam_id]->image;
		
		if(setting_cameraMode == MODE_MONO_THERMAL || (setting_cameraMode == MODE_ODD_EYE && cam_id==1))
		{
			const int w  = wG_cam[cam_id][0];
			const int h  = hG_cam[cam_id][0];
			const int N  = w * h;

			thermal8bit.create(h, w, CV_8UC1);

			float minVal =  std::numeric_limits<float>::max();
			float maxVal = -std::numeric_limits<float>::max();
			for(int i = 0; i < N; ++i)
			{
				float v = color[i];
				if(v < minVal) minVal = v;
				if(v > maxVal) maxVal = v;
			}

			const float range  = (maxVal > minVal) ? (maxVal - minVal) : 1.f;
			const float factor = 255.f / range;
			
			uint8_t* dst = thermal8bit.ptr<uint8_t>();
			for(int i = 0; i < N; ++i)
				dst[i] = static_cast<uint8_t>((color[i] - minVal) * factor + 0.5f);
		}

		for(int i=0;i<pyrLevelsUsed;i++)
		{
			dIp[cam_id][i] = new Eigen::Vector3f[wG_cam[cam_id][i]*hG_cam[cam_id][i]];
			absSquaredGrad[cam_id][i] = new float[wG_cam[cam_id][i]*hG_cam[cam_id][i]];
		}

		dI[cam_id] = dIp[cam_id][0];

		// make d0
		int w=wG_cam[cam_id][0];
		int h=hG_cam[cam_id][0];
			for(int i=0;i<w*h;i++)
				dI[cam_id][i][0] = color[i];

		for(int lvl=0; lvl<pyrLevelsUsed; lvl++)
		{
			int wl = wG_cam[cam_id][lvl], hl = hG_cam[cam_id][lvl];
			Eigen::Vector3f* dI_l = dIp[cam_id][lvl];

			float* dabs_l = absSquaredGrad[cam_id][lvl];
			if(lvl>0)
			{
				int lvlm1 = lvl-1;
				int wlm1 = wG_cam[cam_id][lvlm1];
				Eigen::Vector3f* dI_lm = dIp[cam_id][lvlm1];

				for(int y=0;y<hl;y++)
					for(int x=0;x<wl;x++)
					{
						dI_l[x + y*wl][0] = 0.25f * (dI_lm[2*x   + 2*y*wlm1][0] +
													dI_lm[2*x+1 + 2*y*wlm1][0] +
													dI_lm[2*x   + 2*y*wlm1+wlm1][0] +
													dI_lm[2*x+1 + 2*y*wlm1+wlm1][0]);
					}
			}

			for(int idx=wl;idx < wl*(hl-1);idx++)
			{
				float dx = 0.5f*(dI_l[idx+1][0] - dI_l[idx-1][0]);
				float dy = 0.5f*(dI_l[idx+wl][0] - dI_l[idx-wl][0]);

				if(!std::isfinite(dx)) dx=0;
				if(!std::isfinite(dy)) dy=0;

				dI_l[idx][1] = dx;
				dI_l[idx][2] = dy;

				dabs_l[idx] = dx*dx+dy*dy;

				if(setting_gammaWeightsPixelSelect==1 && HCalib!=0)
				{
					float gw = HCalib->getBGradOnly((float)(dI_l[idx][0]));
					dabs_l[idx] *= gw*gw;	// convert to gradient of original color space (before removing response).
				}
			}
		}
	}
}

void FrameFramePrecalc::set(FrameHessian* host, FrameHessian* target, CalibHessian* HCalib )
{

	this->host = host;
	this->target = target;

	SE3 frontToFront_0 = target->get_worldToCam_evalPT() * host->get_worldToCam_evalPT().inverse(); // host to target
	SE3 frontToFront = target->PRE_worldToCam * host->PRE_camToWorld; // host to target

	SE3 hostCamToTargetCam_0[setting_numCams];
	SE3 hostCamToTargetCam[setting_numCams];
	Mat33f K[setting_numCams];

	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		hostCamToTargetCam_0[cam_id] = T_cam_ref[cam_id]*frontToFront_0*T_ref_cam[cam_id];
		hostCamToTargetCam[cam_id] = T_cam_ref[cam_id]*frontToFront*T_ref_cam[cam_id];

		PRE_RTll_0[cam_id] = (hostCamToTargetCam_0[cam_id].rotationMatrix()).cast<float>();
		PRE_RTll[cam_id] = (hostCamToTargetCam[cam_id].rotationMatrix()).cast<float>();
		PRE_tTll_0[cam_id] = (hostCamToTargetCam_0[cam_id].translation()).cast<float>();
		PRE_tTll[cam_id] = (hostCamToTargetCam[cam_id].translation()).cast<float>();
		distanceLL[cam_id] = hostCamToTargetCam[cam_id].translation().norm();

		K[cam_id] = Mat33f::Zero();
		K[cam_id](0,0) = HCalib->fxl_cam(cam_id);
		K[cam_id](1,1) = HCalib->fyl_cam(cam_id);
		K[cam_id](0,2) = HCalib->cxl_cam(cam_id);
		K[cam_id](1,2) = HCalib->cyl_cam(cam_id);
		K[cam_id](2,2) = 1;
		
		PRE_KRKiTll[cam_id] = K[cam_id] * PRE_RTll[cam_id] * K[cam_id].inverse();
		PRE_RKiTll[cam_id] = PRE_RTll[cam_id] * K[cam_id].inverse();
		PRE_KtTll[cam_id] = K[cam_id] * PRE_tTll[cam_id];
	}
	
	PRE_aff_mode = AffLight::fromToVecExposure(host->ab_exposure, target->ab_exposure, host->aff_g2l(), target->aff_g2l()).cast<float>();
	PRE_b0_mode = host->aff_g2l_0().b;

}

}

