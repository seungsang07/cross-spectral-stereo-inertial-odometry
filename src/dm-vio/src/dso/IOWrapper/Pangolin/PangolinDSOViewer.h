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
#include <pangolin/pangolin.h>
#include "boost/thread.hpp"
#include "util/MinimalImage.h"
#include "IOWrapper/Output3DWrapper.h"
#include <map>
#include <deque>
#include "util/SettingsUtil.h"
#include "FollowCamMode.h"

namespace dmvio
{
class TransformDSOToIMU;
}

namespace dso
{

class FrameHessian;
class CalibHessian;
class FrameShell;

namespace IOWrap
{

class KeyFrameDisplay;

struct GraphConnection
{
	KeyFrameDisplay* from;
	KeyFrameDisplay* to;
	int fwdMarg, bwdMarg, fwdAct, bwdAct;
};

class PangolinDSOViewer : public Output3DWrapper
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    PangolinDSOViewer(int w, int h, bool startRunThread=true, std::shared_ptr<dmvio::SettingsUtil> settingsUtil =
            nullptr, std::shared_ptr<double> normalizeCamSize = nullptr, int numCameras = 2);

	double trackTotalTime = 0.0;
	int trackTotalFrames = 0;

	struct timeval lastTrackTimeTotal;

	bool trackTotalStarted = false;

	virtual ~PangolinDSOViewer();

	void run();
	void close();

	void addImageToDisplay(std::string name, MinimalImageB3* image);
	void clearAllImagesToDisplay();

	void savePointCloudPCD(const std::string& filename);

	void setActiveCamCount(int n);
    int getActiveCamCount() const;

    virtual void publishTransformDSOToIMU(const dmvio::TransformDSOToIMU& transformDSOToIMU) override;
    virtual void publishGraph(const std::map<uint64_t, Eigen::Vector2i, std::less<uint64_t>, Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i>>> &connectivity) override;
    virtual void publishKeyframes( std::vector<FrameHessian*> &frames, bool final, CalibHessian* HCalib, int numCams) override;
    virtual void publishCamPose(FrameShell* frame, CalibHessian* HCalib) override;
    virtual void publishSystemStatus(dmvio::SystemStatus systemStatus) override;

    virtual void pushLiveFrame(FrameHessian* image) override;
    virtual void pushDepthImage(MinimalImageB3* image) override;
	virtual void pushDepthImagePerCam(std::vector<MinimalImageB3*> images) override;

    virtual bool needPushDepthImage() override;

    bool shouldQuit();

    virtual void join() override;

    virtual void reset() override;

private:

	bool needReset;
	void reset_internalPerCam();

	void drawConstraints();

	boost::thread runThread;
	bool running;
	bool shouldQuitVar{false};
	int w,h;

	int numCameras;

	int activeCamCount=2;
    boost::mutex activeCamMutex;

	boost::mutex openImagesMutex;
	MinimalImageB3* internalVideoImg;

	MinimalImageB3* internalKFImg;
	MinimalImageB3* internalResImg;

	std::vector<MinimalImageB3*> internalVideoImgs;
	std::vector<MinimalImageB3*> internalKFImgs;
	std::vector<MinimalImageB3*> internalResImgs;
	int activeCamCount_ = 2;
    bool needsLayoutUpdate_ = false;
    boost::mutex activeCamMutex_;

	bool videoImgChanged, kfImgChanged, resImgChanged;

    CalibHessian *HCalib;

	boost::mutex model3DMutex;
	KeyFrameDisplay* currentCam, *currentGTCam;
	std::vector<KeyFrameDisplay*> keyframes;
	std::vector<Vec3f,Eigen::aligned_allocator<Vec3f>> allFramePoses;
	std::map<int, KeyFrameDisplay*> keyframesByKFID;
	std::vector<GraphConnection,Eigen::aligned_allocator<GraphConnection>> connections;

	bool settings_showKFCameras;
	bool settings_showCurrentCamera;
	bool settings_showTrajectory;
	bool settings_showFullTrajectory;
	bool settings_showActiveConstraints;
	bool settings_showAllConstraints;

	float settings_scaledVarTH;
	float settings_absVarTH;
	float settings_minRelBS;
	int settings_sparsity;

	// Per-modality point cloud visibility, driven by the sidebar.
	bool settings_showPointsRGB = true;
	bool settings_showPointsThermal = false;
	static constexpr bool settings_pointImgColor = true;

	bool isPointCloudCamVisible(int cam_id) const;

	struct timeval last_track;
	struct timeval last_map;

	std::deque<float> lastNTrackingMs;
	std::deque<float> lastNMappingMs;

	// GT cam poses
	SE3 gtCamPoseMetric; // in metric frame, displayed in DSO frame
	SE3 firstCamPoseDSO; // DSO pose corresponding to the first groundtruth pose.
	SE3 firstGTCamPoseMetric;
	bool gtCamPoseSet = false;
	std::unique_ptr<dmvio::TransformDSOToIMU> transformDSOToIMU;
    dmvio::SystemStatus systemStatus;
    std::shared_ptr<double> normalizeCamSize;

    FollowCamMode followCam;

	std::shared_ptr<dmvio::SettingsUtil> settingsUtil;
};

}

}
