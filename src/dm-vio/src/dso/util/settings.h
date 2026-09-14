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

#include <string.h>
#include <string>
#include <cmath>
#include <vector>
#include <array>
#include "NumType.h"

namespace dso
{
#define SOLVER_SVD (int)1
#define SOLVER_ORTHOGONALIZE_SYSTEM (int)2
#define SOLVER_ORTHOGONALIZE_POINTMARG (int)4
#define SOLVER_ORTHOGONALIZE_FULL (int)8
#define SOLVER_SVD_CUT7 (int)16
#define SOLVER_REMOVE_POSEPRIOR (int)32
#define SOLVER_USE_GN (int)64
#define SOLVER_FIX_LAMBDA (int)128
#define SOLVER_ORTHOGONALIZE_X (int)256
#define SOLVER_MOMENTUM (int)512
#define SOLVER_STEPMOMENTUM (int)1024
#define SOLVER_ORTHOGONALIZE_X_LATER (int)2048

#define PYR_LEVELS 6

// Per-camera arrays are sized by MAX_CAM_NUM and indexed by CamId.
#define MAX_CAM_NUM 2

enum CamId
{
	RGB     = 0,   // visible-light camera
	THERMAL = 1    // LWIR camera
};

extern int pyrLevelsUsed;

extern bool setting_useIMU;
extern bool setting_useGTSAMIntegration;
extern bool setting_useThermal;
extern bool setting_useEwgWeight;
// Frontend is metric: pins the DSO->IMU scale to 1 and gates init on gravity instead of scale.
extern bool setting_imuMetricFrame;

extern int setting_nInitKFs;

// Also create ordinary gradient points during the boot window.
extern bool setting_bootMonoTraces;

// Max anchor priors per KF that may bypass the distance map; negative is unbounded.
extern int setting_priorSparsityBypassPerKF;

// Create a new KF's gradient points right after it joins the window.
extern bool setting_asyncMonoPipeline;

// Also inject non-anchor matches as depth seeds (negative idepth_matched).
extern bool setting_stereoSeedInjection;

// Thermal override of setting_minTraceQuality; <= 0 uses the shared value.
extern float setting_thermalMinTraceQuality;

// Thermal multiplier on the frame energy threshold; <= 0 uses the shared value.
extern float setting_thermalEnergyTHScale;

// Thermal wJI2_sum floor in residual linearization; <= 0 uses the default value 2.
extern float setting_thermalWJI2Floor;

// See settings.cpp.
extern bool setting_depthMapAllCohorts;
extern bool setting_depthImageShowGradient;
extern bool setting_depthImageShowSeed;
extern bool setting_depthImageShowPrior;
extern float setting_depthMapMinIdepthH;
extern float setting_depthImageMinIdepthH;
extern int setting_distMapCohortMask;
extern bool setting_activationOrderByGradient;
extern bool setting_activationOrderOrdinaryPerCamera;
extern const char* setting_pointModeName;
extern float setting_priorTargetRatio;
extern int setting_priorMinPerKF;


extern double setting_weightZeroPriorDSOInitY;
extern double setting_weightZeroPriorDSOInitX;
extern double setting_forceNoKFTranslationThresh;

extern double setting_maxTimeBetweenKeyframes;

extern double setting_minFramesBetweenKeyframes;

// The camera setup the system runs in, selected by the "camera_mode" setting.
enum CameraMode
{
	MODE_MONO_RGB     = 0,  // single visible-light camera
	MODE_MONO_THERMAL = 1,  // single LWIR camera
	MODE_ODD_EYE      = 2,  // RGB + thermal, rectified as one cross-spectral stereo pair
	MODE_RGB_STEREO   = 3   // two visible-light cameras
};

extern int setting_cameraMode;

// True in both two-camera modes.
inline bool setting_isTwoCameraMode()
{
	return setting_cameraMode == MODE_ODD_EYE || setting_cameraMode == MODE_RGB_STEREO;
}
extern int setting_numCams;
extern int setting_numCamsInit;

extern bool setting_useDepth;
extern bool setting_colorPointCloud;

extern int setting_drawMatchedPoints;
extern float setting_depthWeight;

// T_a_b maps a point from frame b into frame a; ref is cam 0 (RGB).
extern std::vector<SE3> T_cam_ref;             // reference camera -> camera i
extern std::vector<SE3> T_ref_cam;             // camera i -> reference camera

// Adjoints of the transforms above.
extern std::vector<Mat66f> T_cam_ref_Adj_T;    // T_cam_ref[i].Adj().transpose(), read by Residuals
extern std::vector<Mat66f> T_ref_cam_Adj;      // T_ref_cam[i].Adj(), read by CoarseInitializer



extern float setting_thermalScale;

extern int setting_ewgNumSamples;
extern float setting_ewgPercentile;
extern int setting_ewgBorder;
extern int setting_ewgCell;
extern int setting_ewgMinDistPx;
extern float setting_ewgSatThreshBits;
extern float setting_ewgGradThrRatio;
extern int setting_ewgEntropyWin;
extern int setting_ewgEntropyQbitsRgb;
extern int setting_ewgEntropyQbitsThm;
extern int setting_ewgHnrSensorBitsRgb;
extern int setting_ewgHnrSensorBitsThm;
// HNR = clip(E_high / (E_low + eps) * 2^B * kappa, 0, 1), paper Eq. 3.
extern float setting_ewgHnrKappa;
extern float setting_ewgGradScalePow2Rgb;
extern float setting_ewgGradScalePow2Thm;
extern bool setting_ewgClampNegative;
extern bool setting_ewgNormalizeWeights;






extern float setting_stereoSeedMinParallaxDeg;
extern float setting_stereoSeedMaxLineDistRel;
extern float setting_stereoSeedReprojThreshPx;

extern float setting_stereoPriorMinParallaxDeg;
extern float setting_stereoPriorMaxLineDistRel;
extern float setting_stereoPriorReprojThreshPx;

// Subtract 0.5 px from RoMa matches (corner origin to pixel center).
extern bool setting_romaPixelCenterFix;

// Reject anchor-prior candidates whose disparity disagrees with their neighbours.
extern bool  setting_localDisparityConsistency;   // master switch
extern int   setting_localDispMinNeighbours;      // below this many neighbours, never reject
extern float setting_localDispTauMinPx;           // floor on the tolerance, in pixels
extern float setting_localDispK;                  // tolerance = max(tauMin, k * MAD)

// Scale anchor-prior score by (1 - w) + w * per-KF matcher confidence percentile.
extern bool  setting_priorConfidenceScore;
extern float setting_priorConfidenceWeight;
extern bool  setting_thermalPriorGradientAware;
extern float setting_thermalPriorGradientWeight;








extern float setting_minIdepth;


extern float setting_keyframesPerSecond;
extern bool setting_realTimeMaxKF;
extern float setting_maxShiftWeightT;
extern float setting_maxShiftWeightR;
extern float setting_maxShiftWeightRT;
extern float setting_maxAffineWeight;
extern float setting_kfGlobalWeight;



extern float setting_idepthFixPrior;
extern float setting_idepthFixPriorMargFac;
extern float setting_initialRotPrior;
extern float setting_initialTransPrior;
extern float setting_initialAffBPrior;
extern float setting_initialAffAPrior;
extern float setting_initialCalibHessian;

extern int setting_solverMode;
extern double setting_solverModeDelta;


extern float setting_minIdepthH_act;
extern float setting_minIdepthH_marg;



extern float setting_maxIdepth;
extern float setting_maxPixSearch;
extern float setting_desiredImmatureDensity;
extern float setting_desiredPointDensity;
extern float setting_desiredMatchPoints;

extern float setting_matchDepthMin;
extern float setting_matchDepthMax;

extern float setting_minInitMatches;
extern int setting_kMinValidDepthInit;

extern float setting_maxYDiffPx;
extern float setting_reprojThreshPx;

extern bool setting_useRGBHistEqForMatching;

extern float setting_minPointsRemaining;
extern float setting_maxLogAffFacInWindow;
extern int setting_minFrames;
extern int setting_maxFrames;
extern int setting_minFrameAge;
extern int setting_maxOptIterations;
extern int setting_minOptIterations;
extern float setting_thOptIterations;
extern float setting_outlierTH;
extern float setting_outlierTHSumComponent;



extern int setting_pattern;
extern float setting_margWeightFac;
extern int setting_GNItsOnPointActivation;


extern float setting_minTraceQuality;
extern int setting_minTraceTestRadius;
extern float setting_reTrackThreshold;


extern int   setting_minGoodActiveResForMarg;
extern int   setting_minGoodResForMarg;
extern int   setting_minInlierVotesForMarg;




extern int setting_photometricCalibration;
extern bool setting_useExposure;
extern float setting_affineOptModeA;
extern float setting_affineOptModeB;
extern float setting_affineOptModeA_huberTH;
extern float setting_affineOptModeB_huberTH;
extern int setting_gammaWeightsPixelSelect;



extern bool setting_forceAceptStep;



extern float setting_huberTH;
extern float setting_depth_huberTH;


extern float benchmarkSetting_fxfyfac;
extern int benchmarkSetting_width;
extern int benchmarkSetting_height;
extern float benchmark_varNoise;
extern float benchmark_varBlurNoise;
extern int benchmark_noiseGridsize;
extern float benchmark_initializerSlackFactor;

extern float setting_frameEnergyTHConstWeight;
extern float setting_frameEnergyTHN;

extern float setting_frameEnergyTHFacMedian;
extern float setting_overallEnergyTHWeight;
extern float setting_coarseCutoffTH;

extern float setting_minGradHistCut;
extern float setting_minGradHistAdd;
extern float setting_gradDownweightPerLevel;
extern bool  setting_selectDirectionDistribution;


extern float setting_trace_stepsize;
extern int setting_trace_GNIterations;
extern float setting_trace_GNThreshold;
extern float setting_trace_extraSlackOnTH;
extern float setting_trace_slackInterval;
extern float setting_trace_minImprovementFactor;

// Motion-derived idepth range hint; not a metric prior and not a scale anchor.
extern bool  setting_enableMotionIdepthHint;
extern int   setting_motionIdepthHintMinBaselineOKCount;
extern int   setting_motionIdepthHintMinTraced;
extern float setting_motionIdepthHintMinQuality;
extern float setting_motionIdepthHintMaxRangeRatio; // idepth_max / idepth_min

// Relax thFactor down to a minimum when too few points, keeping an absolute gradient floor.
extern bool  setting_enableAdaptivePointSelection;
extern float setting_adaptivePointSelectionTargetFrac;   // target fraction of setting_desiredImmatureDensity
extern float setting_adaptivePointSelectionMinThFactor;  // lower bound for thFactor
extern float setting_adaptivePointSelectionStep;         // decrement step for thFactor
extern float setting_adaptivePointSelectionMinAbsGrad;   // absolute gradient magnitude floor (level0)

extern bool setting_enableUniformSpatialDistribution;
extern int setting_uniformSpatialGridRows;
extern int setting_uniformSpatialGridCols;
extern int setting_uniformSpatialMinPointsPerCell;


extern bool setting_render_displayCoarseTrackingFull;
extern bool setting_render_renderWindowFrames;
extern bool setting_render_plotTrackingFull;
extern bool setting_render_display3D;
extern bool setting_render_displayResidual;
extern bool setting_render_displayVideo;
extern bool setting_render_displayDepth;

extern bool setting_fullResetRequested;

extern bool setting_debugout_runquiet;

extern bool disableAllDisplay;








extern int sparsityFactor;
extern bool goStepByStep;
extern bool plotStereoImages;
extern bool multiThreading;

extern float freeDebugParam1;
extern float freeDebugParam2;
extern float freeDebugParam3;
extern float freeDebugParam4;
extern float freeDebugParam5;


void handleKey(char k);




extern int staticPattern[10][40][2];
extern int staticPatternNum[10];
extern int staticPatternPadding[10];

#define patternNum 8
#define patternP staticPattern[8]
#define patternPadding 2













}
