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



#include "util/settings.h"
#include <boost/bind.hpp>


namespace dso
{
int pyrLevelsUsed = PYR_LEVELS;

bool setting_useIMU = true; // false disables all IMU integration.
bool setting_useGTSAMIntegration = true; // Needed when useIMU is true.

bool setting_useThermal=true;
bool setting_useEwgWeight = true;
bool setting_imuMetricFrame = false; // false: the DSO->IMU scale is estimated.

int setting_cameraMode = MODE_ODD_EYE;

int setting_numCams=2;
int setting_numCamsInit=2;

bool setting_useDepth = false;

bool setting_colorPointCloud = true;

int setting_drawMatchedPoints=0;
float setting_depthWeight=5;

std::vector<Mat66f> T_cam_ref_Adj_T;
std::vector<Mat66f> T_ref_cam_Adj;

std::vector<SE3> T_cam_ref;
std::vector<SE3> T_ref_cam;


float setting_thermalScale = 255.f / 16383.f;

int setting_ewgNumSamples = 200;
float setting_ewgPercentile = 0.90f;
int setting_ewgBorder = 2;
int setting_ewgCell = 8;
int setting_ewgMinDistPx = 16;
float setting_ewgSatThreshBits = 0.01f;
float setting_ewgGradThrRatio = 0.01f;
int setting_ewgEntropyWin = 9;
// Bits kept when binning intensities for the local entropy H_bits of Eq. (1).
int setting_ewgEntropyQbitsRgb = 8;
int setting_ewgEntropyQbitsThm = 14;
// Sensor bit depth B of Eq. (3), a property of the camera and therefore per modality.
int setting_ewgHnrSensorBitsRgb = 8;
int setting_ewgHnrSensorBitsThm = 14;
float setting_ewgHnrKappa = 1.0f;
float setting_ewgGradScalePow2Rgb = 0.0f;
// Extra power-of-two gain on the thermal gradient before Eq. (1).
float setting_ewgGradScalePow2Thm = 1.4f;
bool setting_ewgClampNegative = true;
bool setting_ewgNormalizeWeights = false;

// Seed
float setting_stereoSeedMinParallaxDeg   = 0.0625f;   // min parallax [deg], higher is stricter
float setting_stereoSeedMaxLineDistRel   = 0.05f; // max |X1-X2| / z, lower is stricter
float setting_stereoSeedReprojThreshPx   = 6.0f;   // max reprojection error [px], lower is stricter

// Prior
float setting_stereoPriorMinParallaxDeg  = 0.5f;   // min parallax [deg], higher is stricter
float setting_stereoPriorMaxLineDistRel  = 0.005f; // max |X1-X2| / z, lower is stricter
float setting_stereoPriorReprojThreshPx  = 2.0f;   // max reprojection error [px], lower is stricter
bool  setting_romaPixelCenterFix         = false;  // -0.5 px corner->centre fix on RoMa matches
bool  setting_localDisparityConsistency  = true;   // local disparity outlier rejection (priors)
int   setting_localDispMinNeighbours     = 6;      // fewer neighbours than this -> always pass
float setting_localDispTauMinPx          = 1.0f;   // px (plane-fit residual floor)
float setting_localDispK                 = 2.5f;   // tolerance = max(tauMin, k*MAD)
bool  setting_priorConfidenceScore       = true;   // rank anchor candidates by matcher confidence
float setting_priorConfidenceWeight      = 0.5f;   // multiplier is (1-w) + w*percentile

// Rank thermal anchor priors by gradient percentile.
bool  setting_thermalPriorGradientAware  = false;
float setting_thermalPriorGradientWeight = 0.5f;



int  HIST_BINS = 50;
int setting_nInitKFs = 15;
bool setting_bootMonoTraces = true;
int setting_priorSparsityBypassPerKF = 48;
bool setting_asyncMonoPipeline = true;
bool setting_stereoSeedInjection = true;
float setting_thermalMinTraceQuality = -1.f;
float setting_thermalEnergyTHScale = -1.f;
float setting_thermalWJI2Floor = 1.0f;

// true: every active point enters the coarse tracking depth map, not only anchor priors.
bool setting_depthMapAllCohorts = false;

// Point cohorts drawn in the Pangolin depth image (visualization only).
bool setting_depthImageShowGradient = true;
bool setting_depthImageShowSeed = false;
bool setting_depthImageShowPrior = true;

// With depthMapAllCohorts, min idepth_hessian for non-prior points in the coarse depth map; <= 0 disables.
float setting_depthMapMinIdepthH = -1.f;

// Min idepth_hessian for non-prior points in the depth image only; <= 0 disables.
float setting_depthImageMinIdepthH = 1e4f;

// Bitmask (1 << cohort) seeding the activation distance map: 0 mono, 1 seed, 2 prior.
int setting_distMapCohortMask = 7;

// Sort all activation candidates by raw gradient, pooled over cameras; takes precedence if both are on.
bool setting_activationOrderByGradient = false;

// Order only ordinary points, ranked per camera and interleaved; seeds and priors keep their positions.
bool setting_activationOrderOrdinaryPerCamera = true;

// Point preset selected with ODDEYE_POINT_MODE: mono1500, baseline1000 or gradient2000.
const char* setting_pointModeName = "mono1500";

// Target anchor-prior share of the window and minimum priors injected per keyframe.
float setting_priorTargetRatio = 0.35f;
int setting_priorMinPerKF = 120;


// Nonzero: prior on x / y translation in the coarse visual initializer (car datasets).
double setting_weightZeroPriorDSOInitY = 0.0;
double setting_weightZeroPriorDSOInitX = 0.0;
double setting_forceNoKFTranslationThresh = 0.0; // No KF if the metric translation is below this.

double setting_maxTimeBetweenKeyframes = 0;

// Negative: the positive value is used only in non-RT mode.
double setting_minFramesBetweenKeyframes = -0.5;


// minimum idepth for keeping points in the optimization window.
float setting_minIdepth = 0.02f;

float setting_keyframesPerSecond = 0;   // if !=0, takes a fixed number of KF per second.
bool setting_realTimeMaxKF = false;   // takes as many KFs as possible; breaks if the camera is stationary
float setting_maxShiftWeightT= 0.04f * (640+480);
float setting_maxShiftWeightR= 0.0f * (640+480);
float setting_maxShiftWeightRT= 0.02f * (640+480);
float setting_kfGlobalWeight = 1.3; // larger takes more KFs
float setting_maxAffineWeight= 2;

float setting_idepthFixPrior = 150*150;
float setting_idepthFixPriorMargFac = 600*600;
float setting_initialRotPrior = 1e11;
float setting_initialTransPrior = 1e10;
float setting_initialAffBPrior = 1e14;
float setting_initialAffAPrior = 1e14;
float setting_initialCalibHessian = 5e9;

int setting_solverMode = SOLVER_ORTHOGONALIZE_X_LATER;
double setting_solverModeDelta = 0.00001;
bool setting_forceAceptStep = false;

float setting_minIdepthH_act = 100;
float setting_minIdepthH_marg = 50;


float setting_desiredImmatureDensity = 750;
float setting_desiredPointDensity = 1500;

float setting_desiredMatchPoints = 5000;
float setting_matchDepthMin = 0.3;
float setting_matchDepthMax = 20;
float setting_minInitMatches = 1000;
int setting_kMinValidDepthInit = 700;

float setting_maxYDiffPx = 4;
float setting_reprojThreshPx = 1.5f;


bool setting_useRGBHistEqForMatching = true;

float setting_minPointsRemaining = 0.05;  // marg a frame if less than X% points remain.
float setting_maxLogAffFacInWindow = 0.7; // marg a frame if factor between intensities to current frame is larger than 1/X or X.


int   setting_minFrames = 7;
int   setting_maxFrames = 10;
int   setting_minFrameAge = 1;
int   setting_maxOptIterations=6;
int   setting_minOptIterations=1;
float setting_thOptIterations=1.2; // larger = break earlier

float setting_outlierTH = 12*12;					// higher -> less strict
float setting_outlierTHSumComponent = 50*50; 		// higher -> less gradient-based reweighting



int setting_pattern = 8;						// unused, the pattern is fixed in settings.h
float setting_margWeightFac = 0.5*0.5;          // factor on hessian when marginalizing, to account for inaccurate linearization points.

float setting_reTrackThreshold = 1.5; // larger = re-track more often

int   setting_minGoodActiveResForMarg=3;
int   setting_minGoodResForMarg=4;






// 0 = nothing, 1 = apply inv. response, 2 = also remove vignette.
int setting_photometricCalibration = 2;
bool setting_useExposure = true;
float setting_affineOptModeA = 1e12; //-1: fix. >=0: optimize (with prior, if > 0).
float setting_affineOptModeB = 1e8; //-1: fix. >=0: optimize (with prior, if > 0).

float setting_affineOptModeA_huberTH = 10000;
float setting_affineOptModeB_huberTH = 10000;
int setting_gammaWeightsPixelSelect = 1; // 1 = use original intensity for pixel selection; 0 = use gamma-corrected intensity.


float setting_huberTH = 9;
float setting_depth_huberTH = 9;

float setting_frameEnergyTHConstWeight = 0.5;
float setting_frameEnergyTHN = 0.7f;
float setting_frameEnergyTHFacMedian = 1.5;
float setting_overallEnergyTHWeight = 1;
float setting_coarseCutoffTH = 20;

float setting_minGradHistCut = 0.5;
float setting_minGradHistAdd = 5;
float setting_gradDownweightPerLevel = 0.75;
bool  setting_selectDirectionDistribution = true;

float setting_maxPixSearch = 0.027; // max epipolar search length, relative to image resolution
float setting_minTraceQuality = 3;
int setting_minTraceTestRadius = 2;
int setting_GNItsOnPointActivation = 3;
float setting_trace_stepsize = 1.0;				// stepsize for initial discrete search.
int setting_trace_GNIterations = 3;				// max # GN iterations
float setting_trace_GNThreshold = 0.1;				// GN stop after this stepsize.
float setting_trace_extraSlackOnTH = 1.2;			// for energy-based outlier check, be slightly more relaxed by this factor.
float setting_trace_slackInterval = 1.5;			// if pixel-interval is smaller than this, leave it be.
float setting_trace_minImprovementFactor = 2;

bool  setting_enableMotionIdepthHint = false;
// Require consistent viewpoint change before trusting motion-derived depth range.
int   setting_motionIdepthHintMinBaselineOKCount = 10;
int   setting_motionIdepthHintMinTraced = 10;
float setting_motionIdepthHintMinQuality = 5.0f;
// idepth_max / idepth_min <= ratio
float setting_motionIdepthHintMaxRangeRatio = 1.5f;

bool  setting_enableAdaptivePointSelection = true;
float setting_adaptivePointSelectionTargetFrac = 0.75f;  // aim for >= 75% of desired candidates
float setting_adaptivePointSelectionMinThFactor = 0.60f; // don't relax below this (risk of noise)
float setting_adaptivePointSelectionStep = 0.10f;
float setting_adaptivePointSelectionMinAbsGrad = 3.0f;   // gradient magnitude floor (lvl0)

bool setting_enableUniformSpatialDistribution = true;
int setting_uniformSpatialGridRows = 8;
int setting_uniformSpatialGridCols = 8;
int setting_uniformSpatialMinPointsPerCell = 1;



// for benchmarking different undistortion settings
float benchmarkSetting_fxfyfac = 0;
int benchmarkSetting_width = 0;
int benchmarkSetting_height = 0;
float benchmark_varNoise = 0;
float benchmark_varBlurNoise = 0;
float benchmark_initializerSlackFactor = 1;
int benchmark_noiseGridsize = 3;


float freeDebugParam1 = 1;
float freeDebugParam2 = 1;
float freeDebugParam3 = 1;
float freeDebugParam4 = 1;
float freeDebugParam5 = 1;



bool multiThreading = true;
bool disableAllDisplay = false;



bool goStepByStep = false;


bool setting_render_displayCoarseTrackingFull=false;
bool setting_render_renderWindowFrames=true;
bool setting_render_plotTrackingFull = false;
bool setting_render_display3D = true;
bool setting_render_displayResidual = true;
bool setting_render_displayVideo = true;
bool setting_render_displayDepth = true;

bool setting_fullResetRequested = false;

bool setting_debugout_runquiet = false;

int sparsityFactor = 5;	// not actually a setting, only some legacy stuff for coarse initializer.


void handleKey(char k)
{
	char kkk = k;
	switch(kkk)
	{
	case 'd': case 'D':
		freeDebugParam5 = ((int)(freeDebugParam5+1))%10;
		printf("new freeDebugParam5: %f!\n", freeDebugParam5);
		break;
	case 's': case 'S':
		freeDebugParam5 = ((int)(freeDebugParam5-1+10))%10;
		printf("new freeDebugParam5: %f!\n", freeDebugParam5);
		break;
	}

}




int staticPattern[10][40][2] = {
		{{0,0}, 	  {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},	// .
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-1},	  {-1,0},	   {0,0},	    {1,0},	     {0,1}, 	  {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},	// +
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{-1,-1},	  {1,1},	   {0,0},	    {-1,1},	     {1,-1}, 	  {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},	// x
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{-1,-1},	  {-1,0},	   {-1,1},		{-1,0},		 {0,0},		  {0,1},	   {1,-1},		{1,0},		 {1,1},       {-100,-100},	// full-tight
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-2},	  {-1,-1},	   {1,-1},		{-2,0},		 {0,0},		  {2,0},	   {-1,1},		{1,1},		 {0,2},       {-100,-100},	// full-spread-9
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-2},	  {-1,-1},	   {1,-1},		{-2,0},		 {0,0},		  {2,0},	   {-1,1},		{1,1},		 {0,2},       {-2,-2},   // full-spread-13
		 {-2,2},      {2,-2},      {2,2},       {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{-2,-2},     {-2,-1}, {-2,-0}, {-2,1}, {-2,2}, {-1,-2}, {-1,-1}, {-1,-0}, {-1,1}, {-1,2}, 										// full-25
		 {-0,-2},     {-0,-1}, {-0,-0}, {-0,1}, {-0,2}, {+1,-2}, {+1,-1}, {+1,-0}, {+1,1}, {+1,2},
		 {+2,-2}, 	  {+2,-1}, {+2,-0}, {+2,1}, {+2,2}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-2},	  {-1,-1},	   {1,-1},		{-2,0},		 {0,0},		  {2,0},	   {-1,1},		{1,1},		 {0,2},       {-2,-2},   // full-spread-21
		 {-2,2},      {2,-2},      {2,2},       {-3,-1},     {-3,1},      {3,-1}, 	   {3,1},       {1,-3},      {-1,-3},     {1,3},
		 {-1,3},      {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{0,-2},	  {-1,-1},	   {1,-1},		{-2,0},		 {0,0},		  {2,0},	   {-1,1},		{0,2},		 {-100,-100}, {-100,-100},	// 8 for SSE efficiency
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100},
		 {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}, {-100,-100}},

		{{-4,-4},     {-4,-2}, {-4,-0}, {-4,2}, {-4,4}, {-2,-4}, {-2,-2}, {-2,-0}, {-2,2}, {-2,4}, 										// full-45-SPREAD
		 {-0,-4},     {-0,-2}, {-0,-0}, {-0,2}, {-0,4}, {+2,-4}, {+2,-2}, {+2,-0}, {+2,2}, {+2,4},
		 {+4,-4}, 	  {+4,-2}, {+4,-0}, {+4,2}, {+4,4}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200},
		 {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}, {-200,-200}},
};

int staticPatternNum[10] = {
		1,
		5,
		5,
		9,
		9,
		13,
		25,
		21,
		8,
		25
};

int staticPatternPadding[10] = {
		1,
		1,
		1,
		1,
		2,
		2,
		2,
		3,
		2,
		4
};


}
