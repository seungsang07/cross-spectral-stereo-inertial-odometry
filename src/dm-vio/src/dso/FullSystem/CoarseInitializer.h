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
#include "OptimizationBackend/MatrixAccumulators.h"
#include "IOWrapper/Output3DWrapper.h"
#include "util/settings.h"
#include "vector"
#include <math.h>
#include "IMU/IMUIntegration.hpp"

#include <sophus/sim3.hpp>
using Sim3d = Sophus::Sim3d;
using Vec9f = Eigen::Matrix<float,9,1>;
using Mat99f = Eigen::Matrix<float,9,9, Eigen::RowMajor>;

namespace dso
{
struct CalibHessian;
struct FrameHessian;

struct Pnt
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
	float u,v;

	float idepth;
	bool isGood;
	Vec2f energy;		// (UenergyPhotometric, energyRegularizer)
	bool isGood_new;
	float idepth_new;
	Vec2f energy_new;
	float idepth_matched;

	float iR;
	float iRSumNum;

	float lastHessian;
	float lastHessian_new;

	// max stepsize for idepth (max. movement in pixel-space).
	float maxstep;

	// idx (x+y*w) of closest point one pyramid level above.
	int parent;
	float parentDist;

	// idx (x+y*w) of up to 10 nearest points in pixel space.
	int neighbours[10];
	float neighboursDist[10];

	float my_type;
	float outlierTH;

	float mdepth;
	float midepth;

	bool isFromSensor;

	int cam_id;
};

class CoarseInitializer {
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    CoarseInitializer(int ww, int hh, int numCameras);
	~CoarseInitializer();

	void setFirstMultiRGBThermal(CalibHessian* HCalib, FrameHessian* newFrameHessian);

	void setL0CandsFromMatches(const std::vector<std::vector<cv::Point2f>>& matchPtsPerCam,	CalibHessian* HCalib, FrameHessian* newFrameHessian);

	void initializeFirstFramePointsPerCam(const std::vector<std::vector<float>>& depthPerCamL0);

	std::vector<cv::Point2i> getL0SelectedPointsForCam(int cam_id) const;

	void finalizeFirstFrameInit();

	bool trackFrame(FrameHessian* newFrameHessian, std::vector<IOWrap::Output3DWrapper*> &wraps);
	
	void transformPointsToFront();

	bool trackMutliCamFrame(FrameHessian* newFrameHessian, std::vector<IOWrap::Output3DWrapper*> &wraps);

	int frameID;
	bool fixAffine;
	bool printDebug;

	Pnt* points[PYR_LEVELS];
	Pnt* points_cam[MAX_CAM_NUM][PYR_LEVELS];

	int numPoints[PYR_LEVELS];
	int numPoints_cam[MAX_CAM_NUM][PYR_LEVELS];

	std::vector<cv::Point2i> candPixels_cam[MAX_CAM_NUM][PYR_LEVELS];

	AffLight thisToNext_aff;
	SE3 thisToNext;
	Sim3d thisToNextSim3;

	FrameHessian* firstFrame;
	FrameHessian* newFrame;
private:

	Mat33 K[PYR_LEVELS];
	Mat33 Ki[PYR_LEVELS];
	double fx[PYR_LEVELS];
	double fy[PYR_LEVELS];
	double fxi[PYR_LEVELS];
	double fyi[PYR_LEVELS];
	double cx[PYR_LEVELS];
	double cy[PYR_LEVELS];
	double cxi[PYR_LEVELS];
	double cyi[PYR_LEVELS];

	Mat33 K_cam[MAX_CAM_NUM][PYR_LEVELS];
	Mat33 Ki_cam[MAX_CAM_NUM][PYR_LEVELS];
	float fx_cam[MAX_CAM_NUM][PYR_LEVELS];
	float fy_cam[MAX_CAM_NUM][PYR_LEVELS];
	float fxi_cam[MAX_CAM_NUM][PYR_LEVELS];
	float fyi_cam[MAX_CAM_NUM][PYR_LEVELS];
	float cx_cam[MAX_CAM_NUM][PYR_LEVELS];
	float cy_cam[MAX_CAM_NUM][PYR_LEVELS];
	float cxi_cam[MAX_CAM_NUM][PYR_LEVELS];
	float cyi_cam[MAX_CAM_NUM][PYR_LEVELS];

	int w[PYR_LEVELS];
	int h[PYR_LEVELS];
	
	int numCameras;

	void makeK(CalibHessian* HCalib);

	bool snapped;
	int snappedAt;

	Eigen::Vector3f* dINew[PYR_LEVELS];
	Eigen::Vector3f* dIFist[PYR_LEVELS];

	Eigen::DiagonalMatrix<float, 8> wM;

	std::vector<Vec10f> JbBuffer;
	std::vector<Vec10f> JbBuffer_new;

    std::array<Accumulator11, NUM_THREADS> accE;
	std::array<Accumulator9, NUM_THREADS> acc9s; // one acc for each worker thread.
	Accumulator9 acc9SC;

    IndexThreadReduce<double> reduce;

	Vec3f dGrads[PYR_LEVELS];

	float alphaK;
	float alphaW;
	float regWeight;
	float couplingWeight;

	Vec3f calcResAndGS(
			int lvl,
			Mat88f &H_out, Vec8f &b_out,
			Mat88f &H_out_sc, Vec8f &b_out_sc,
			const SE3 &refToNew, AffLight refToNew_aff,
			bool plot);

	Vec3f calcResAndGSPerCam(
			int lvl,
			Mat88f &H_out, Vec8f &b_out,
			Mat88f &H_out_sc, Vec8f &b_out_sc,
			const SE3 &refToNew, AffLight refToNew_aff,
			bool plot);

	Vec3f calcEC(int lvl);

	void optReg(int lvl);

	void propagateUp(int srcLvl);
	void propagateUpPerCam(int srcLvl);

	void propagateDown(int srcLvl);
	void propagateDownPerCam(int srcLvl);

	void resetPoints(int lvl);
	void resetPointsPerCam(int lvl);

	void doStep(int lvl, float lambda, Vec8f inc);
	void doStepPerCam(int lvl, float lambda, Vec8f inc);

	void applyStep(int lvl);
	void applyStepPerCam(int lvl);

    void debugPlot(int lvl, std::vector<IOWrap::Output3DWrapper*> &wraps);
	void debugPlotPerCam(int lvl, std::vector<IOWrap::Output3DWrapper*> &wraps);

	void makeNN();

};

struct FLANNPointcloud
{
    inline FLANNPointcloud() {num=0; points=0;}
    inline FLANNPointcloud(int n, Pnt* p) :  num(n), points(p) {}
	int num;
	Pnt* points;
	inline size_t kdtree_get_point_count() const { return num; }
	inline float kdtree_distance(const float *p1, const size_t idx_p2,size_t /*size*/) const
	{
		const float d0=p1[0]-points[idx_p2].u;
		const float d1=p1[1]-points[idx_p2].v;
		return d0*d0+d1*d1;
	}

	inline float kdtree_get_pt(const size_t idx, int dim) const
	{
		if (dim==0) return points[idx].u;
		else return points[idx].v;
	}
	template <class BBOX>
		bool kdtree_get_bbox(BBOX& /* bb */) const { return false; }
};

}

