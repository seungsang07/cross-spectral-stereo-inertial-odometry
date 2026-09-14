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

#undef Success
#include <Eigen/Core>
#include "util/NumType.h"
#include <pangolin/pangolin.h>

#include <sstream>
#include <fstream>

#include <opencv2/opencv.hpp>
#include <vector>
#include <cstdint>
#include <cstring>

#ifndef MAX_CAM_NUM
#define MAX_CAM_NUM 2
#endif
namespace dso
{
class CalibHessian;
class FrameHessian;
class FrameShell;

namespace IOWrap
{

template<int ppp>
struct InputPointSparse
{
	float u;
	float v;
	float idpeth;
	float idepth_hessian;
	float relObsBaseline;
	int numGoodRes;
	unsigned char color[ppp];
	unsigned char status;
    // 0: no stereo info, nonzero: RGB-THERMAL association; negative = seed-only.
    float idepth_matched = 0.0f;
};

struct MyVertex
{
	float point[3];
	unsigned char color[4];
};

struct PointWithColor
{
	Eigen::Vector3f position;
	unsigned char r, g, b;
};

struct PointWithInfo
{
    Eigen::Vector3f position;
    float intensity = 0.0f;   // thermal raw value; 0 for RGB-only points
    unsigned int cam_id;
};

// cam0 RGB, cam1 thermal; also used as the modality legend.
extern unsigned char pointCloudColorPerCam[MAX_CAM_NUM][3];

class KeyFrameDisplay
{

public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
	KeyFrameDisplay();
	~KeyFrameDisplay();

	void setFromKF(FrameHessian* fh, CalibHessian* HCalib, bool stereoStatus, int numCams);

	void setFromF(FrameShell* fs, CalibHessian* HCalib);

	// Copies and filters internal data to GL buffer; no-op if nothing to do.
	// imgColor: true colors by sampled intensity, false by pointCloudColorPerCam.
	bool refreshPC(bool canRefresh, float scaledTH, float absTH, float minBS, int sparsity,
			bool imgColor, int cam_id);

	bool savePointCloudToPCD(const std::string &filename, int cam_id);

	void drawCam(float lineWidth, float* color, float sizeFactor, int cam_id);

	void drawPC(float pointSize, int cam_id);

	int id;
	bool active;
	SE3 camToWorld;
	std::vector<cv::Mat> cv_color_imgs;

    inline bool operator < (const KeyFrameDisplay& other) const
    {
        return (id < other.id);
    }

	std::vector<PointWithInfo> extractCurrentPointCloud(
        float scaledTH,
        float absTH,
        float minBS,
        int sparsity,
        int cam_id);

private:
    // Per-camera lvl0 rectified intrinsics.
    float fx_[MAX_CAM_NUM]{}, fy_[MAX_CAM_NUM]{}, cx_[MAX_CAM_NUM]{}, cy_[MAX_CAM_NUM]{};
    float fxi_[MAX_CAM_NUM]{}, fyi_[MAX_CAM_NUM]{}, cxi_[MAX_CAM_NUM]{}, cyi_[MAX_CAM_NUM]{};
    int width_[MAX_CAM_NUM]{}, height_[MAX_CAM_NUM]{};

    // Cached lvl0 thermal raw image for this keyframe.
    std::vector<float> thermalRaw_;
    int thermalW_ = 0;
    int thermalH_ = 0;
    bool hasThermalRaw_ = false;

	float my_scaledTH, my_absTH, my_scale;
	int my_sparsifyFactor;
	float my_minRelBS;
	bool my_imgColor;
	bool needRefresh;

	int numSparsePoints;
	int numSparseBufferSize;
	InputPointSparse<MAX_RES_PER_POINT>* originalInputSparse[MAX_CAM_NUM];

	int numSparsePoints_cam[MAX_CAM_NUM];

	bool bufferValid;

	int numGLBufferPoints[MAX_CAM_NUM];
	int numGLBufferGoodPoints[MAX_CAM_NUM];
	pangolin::GlBuffer vertexBuffer[MAX_CAM_NUM];
	pangolin::GlBuffer colorBuffer[MAX_CAM_NUM];
};

}
}

