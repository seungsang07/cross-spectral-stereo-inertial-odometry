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

#pragma once
 
#include "util/NumType.h"
#include "FullSystem/HessianBlocks.h"

namespace dso
{

enum PixelSelectorStatus {PIXSEL_VOID=0, PIXSEL_1, PIXSEL_2, PIXSEL_3};

class FrameHessian;

class PixelSelector
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
	int makeMaps(
			const FrameHessian* const fh,
			float* map_out, float density, int recursionsLeft=1, bool plot=false, float thFactor=1);

	int makePerCamMaps(
		const FrameHessian* const fh,
		float* map_out,
		float density,
		int cam_id,
		bool motionGuidedSelect,
		cv::Mat& imageOut,
		Sophus::SE3d relativePose,
		int recursionsLeft=1,
		bool plot=false,
		float thFactor=1,
		const std::string& baseName=""
	);

	PixelSelector(int w, int h, CalibHessian& HCalib_, int used_cam_num);
	~PixelSelector();
	int currentPotential;

	bool allowFast;
	void makePerCamHists(const FrameHessian* const fh, const int cam_id);
	CalibHessian& HCalib;

private:
	Eigen::Vector3i selectPerCam(const FrameHessian* const fh,
		float* map_out, int pot, int cam_id, float thFactor=1);

	const float* boost_ = nullptr;
    float boost_scale_ = 0.f;

	unsigned char* randomPattern;

	int* gradHist;
	float* ths;
	float* thsSmoothed;
	int thsStep;
	const FrameHessian* gradHistFrame;
	int  gradHistCamId;
	int used_cam_num;
	std::vector<float*> motionFieldX_cam;
    std::vector<float*> motionFieldY_cam;

	// block width, and block height.
	int bW, bH;
	// number of blocks in x and y dimension.
	int nbW, nbH;

};

}

