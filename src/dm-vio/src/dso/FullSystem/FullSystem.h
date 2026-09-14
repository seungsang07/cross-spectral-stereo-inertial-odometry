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
#define MAX_ACTIVE_FRAMES 100

#include <deque>
#include <map>
#include <memory>
#include <unordered_map>
#include "util/NumType.h"
#include "util/globalCalib.h"
#include "vector"
 
#include <iostream>
#include <fstream>
#include "FullSystem/Residuals.h"
#include "FullSystem/HessianBlocks.h"

#include "util/FrameShell.h"
#include "util/IndexThreadReduce.h"
#include "OptimizationBackend/EnergyFunctional.h"
#include "FullSystem/PixelSelector2.h"
#include "IMU/IMUIntegration.hpp"
#include "util/GTData.hpp"

#include "FullSystem/CrossSpectralStereoMatcher.h"
#include "FullSystem/MetricScaleGate.h"
#include "FullSystem/StereoSeedInjector.h"
#include "FullSystem/CrossSpectralMatchSelector.h"
#include "FullSystem/SpectralWeightPipeline.h"

#include <math.h>
#include "IMUInitialization/GravityInitializer.h"

#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <cv_bridge/cv_bridge.h>

#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/PoseArray.h>

#include <dmvio/SendImage.h>
#include <dmvio/SendPairsLite.h>
#include <dmvio/MatchCrossSpectralPair.h>

#include <std_msgs/Header.h>

#include <sophus/sim3.hpp>
#include <Eigen/Geometry>

#include <thread>
#include <condition_variable>

namespace dso
{
namespace IOWrap
{
class Output3DWrapper;
}

class PixelSelector;
class CrossSpectralMatchSelector;

class PCSyntheticPoint;
class CoarseTracker;
struct FrameHessian;
struct PointHessian;
class CoarseInitializer;
struct ImmaturePointTemporaryResidual;
class ImageAndExposure;
class CoarseDistanceMap;

class EnergyFunctional;

template<typename T> inline void deleteOut(std::vector<T*> &v, const int i)
{
	delete v[i];
	v[i] = v.back();
	v.pop_back();
}

template<typename T> inline void deleteOutPt(std::vector<T*> &v, const T* i)
{
	delete i;

	for(unsigned int k=0;k<v.size();k++)
		if(v[k] == i)
		{
			v[k] = v.back();
			v.pop_back();
		}
}
template<typename T> inline void deleteOutOrder(std::vector<T*> &v, const int i)
{
	delete v[i];
	for(unsigned int k=i+1; k<v.size();k++)
		v[k-1] = v[k];
	v.pop_back();
}
template<typename T> inline void deleteOutOrder(std::vector<T*> &v, const T* element)
{
	int i=-1;
	for(unsigned int k=0; k<v.size();k++)
	{
		if(v[k] == element)
		{
			i=k;
			break;
		}
	}
	assert(i!=-1);

	for(unsigned int k=i+1; k<v.size();k++)
		v[k-1] = v[k];
	v.pop_back();

	delete element;
}

struct PairIdx {
    int qidx;         // index into selPoints
    cv::Point2f p1;   // THERMAL coordinate
};

class FullSystem {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
	FullSystem(bool linearizeOperationPassed, const dmvio::IMUCalibration& imuCalibration,
               dmvio::IMUSettings& imuSettings, int camerasNum);
	virtual ~FullSystem();
	
	bool isCamActiveForTracking(const FrameHessian* fh, int cam_id);

	void addActiveFrame(std::vector<ImageAndExposure*> images, std::vector<cv::Mat> cv_color_imgs, int id, dmvio::IMUData* imuData, dmvio::GTData* gtData, SE3& relativePose, int numActiveCams, bool isNuc);

	void marginalizeFrame(FrameHessian* frame);
	void blockUntilMappingIsFinished();

	float optimize(int mnumOptIts);

	void printResult(std::string file, bool onlyLogKFPoses, bool saveMetricPoses, bool useCamToTrackingRef);

	void debugPlot(std::string name);

    std::vector<IOWrap::Output3DWrapper*> outputWrapper;

	bool isLost;
	bool initFailed;
	bool initialized;
	bool linearizeOperation;

	bool initDone_initializer;

	int camerasNum;

	void setGammaFunction(float* BInv);

private:
    dmvio::IMUIntegration imuIntegration;
    bool imuUsedBefore = false;
    dmvio::BAGTSAMIntegration* baIntegration = nullptr;

public:

	Sophus::SE3 firstPose; // contains transform from first to world.

private:
	CalibHessian Hcalib;

    dmvio::GravityInitializer gravityInit;

    double framesBetweenKFsRest = 0.0;

    bool lastIsNuc_ = false;       // last applied NUC state
    int  lastActiveCams_ = -1;     // last sent active camera count
	
	int optimizePoint(PointHessian* point, int minObs, bool flagOOB);
	PointHessian* optimizeImmaturePoint(ImmaturePoint* point, int minObs, ImmaturePointTemporaryResidual* residuals);

	double linAllPointSinle(PointHessian* point, float outlierTHSlack, bool plot);

    std::pair<Vec4, bool> trackNewCoarse(FrameHessian* fh, Sophus::SE3 *referenceToFrameHint = 0);

	void traceNewCoarsePerCam(FrameHessian* fh);

	void activatePoints();
	void activatePointsMT();
	void flagPointsForRemoval();
	void makeNewTracesPerCam(FrameHessian* newFrame, float* gtDepth);

	void initializeFromInitializerPerCam(FrameHessian* newFrame);
	void flagFramesForMarginalization(FrameHessian* newFH);

	void removeOutliers();

	void setPrecalcValues();

	void solveSystem(int iteration, double lambda);
	Vec3 linearizeAll(bool fixLinearization);
	bool doStepFromBackup(float stepfacC,float stepfacT,float stepfacR,float stepfacA,float stepfacD);
	void backupState(bool backupLastStep);
	void loadSateBackup();
	double calcLEnergy();

	double calcMEnergy(bool useNewValues);

	void linearizeAll_Reductor(bool fixLinearization, std::vector<PointFrameResidual*>* toRemove, int min, int max, Vec10* stats, int tid);
	void activatePointsMT_Reductor(std::vector<PointHessian*>* optimized,std::vector<ImmaturePoint*>* toOptimize,int min, int max, Vec10* stats, int tid);
	void applyRes_Reductor(bool copyJacobians, int min, int max, Vec10* stats, int tid);

	void printOptRes(const Vec3 &res, double resL, double resM, double resPrior, double LExact, float a, float b);

	void debugPlotTracking();

	std::vector<VecX> getNullspaces(
			std::vector<VecX> &nullspaces_pose,
			std::vector<VecX> &nullspaces_scale,
			std::vector<VecX> &nullspaces_affA,
			std::vector<VecX> &nullspaces_affB);

	void setNewFrameEnergyTH();

	long int statistics_lastNumOptIts;
	long int statistics_numDroppedPoints;
	long int statistics_numActivatedPoints;
	long int statistics_numCreatedPoints;
	long int statistics_numForceDroppedResBwd;
	long int statistics_numForceDroppedResFwd;
	long int statistics_numMargResFwd;
	long int statistics_numMargResBwd;
	float statistics_lastFineTrackRMSE;

	// Changed by the tracker thread, protected by trackMutex.
	boost::mutex trackMutex;
	std::vector<FrameShell*> allFrameHistory;
	std::vector<Sophus::SE3> gtPoses;
	CoarseInitializer* coarseInitializer;
	Vec5 lastCoarseRMSE;

	// Changed by the mapper thread, protected by mapMutex.
	boost::mutex mapMutex;
	std::vector<FrameShell*> allKeyFramesHistory;

	EnergyFunctional* ef;
	IndexThreadReduce<Vec10> treadReduce;

	float* selectionMap_cam[MAX_CAM_NUM];
	std::vector<float*> selectionMapVec;

	std::vector<PixelSelector*> pixelSelectors;

	CoarseDistanceMap* coarseDistanceMap;

	CoarseDistanceMap* coarseDistanceMap_cam[MAX_CAM_NUM];

	std::vector<FrameHessian*> frameHessians;	// ONLY changed in marginalizeFrame and addFrame.
	std::vector<PointFrameResidual*> activeResiduals;
	float currentMinActDist;

	std::vector<float> allResVec;

	boost::mutex coarseTrackerSwapMutex;			// tracker locks this to swap in coarseTracker_forNewKF
	CoarseTracker* coarseTracker_forNewKF;			// protected by [coarseTrackerSwapMutex].
	CoarseTracker* coarseTracker;					// protected by [trackMutex].
	float minIdJetVisTracker, maxIdJetVisTracker;
	float minIdJetVisDebug, maxIdJetVisDebug;

	// protects camToWorld of the shells
	boost::mutex& shellPoseMutex;

	void makeKeyFrame( FrameHessian* fh);
	void makeNonKeyFrame( FrameHessian* fh);
	void deliverTrackedFrame(FrameHessian* fh, bool needKF);

	void mappingLoop();

	// Tracking/mapping synchronization, protected by [trackMapSyncMutex].
	boost::mutex trackMapSyncMutex;
	boost::condition_variable trackedFrameSignal;
	boost::condition_variable mappedFrameSignal;
	std::deque<FrameHessian*> unmappedTrackedFrames;
	int needNewKFAfter;	// a new KF is needed with ID bigger than this
	boost::thread mappingThread;
	bool runMapping;
	bool needToKetchupMapping;

	// Asynchronous RGB/thermal matching.
	CrossSpectralStereoMatcher stereoMatcher_{&Hcalib};

	// Per-pattern-point spectral reliability weights.
	SpectralWeightPipeline spectralWeights_;

	// Decides when the trajectory may be published as metric (stereo, IMU off).
	MetricScaleGate metricGate_;

	// Injects cross-spectral matches as immature points with stereo depth.
	StereoSeedInjector stereoSeeds_{&Hcalib, metricGate_};

    void pumpStereoResults();
    void applyStereoResult(const StereoResult& res);

	int lastRefStopID;
	bool secondKeyframeDone;

	inline PixelSelector* ps(int cam_id) {
		return (cam_id >= 0 && cam_id < (int)pixelSelectors.size()) ? pixelSelectors[cam_id] : nullptr;
	}

};
}

