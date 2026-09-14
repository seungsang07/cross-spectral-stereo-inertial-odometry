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

#include "FullSystem/FullSystem.h"

#include "stdio.h"
#include "util/globalFuncs.h"
#include <Eigen/LU>
#include <algorithm>
#include "IOWrapper/ImageDisplay.h"
#include "util/globalCalib.h"
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include "FullSystem/PixelSelector.h"
#include "FullSystem/PixelSelector2.h"
#include "FullSystem/ResidualProjections.h"
#include "FullSystem/ImmaturePoint.h"
#include "FullSystem/PointCohort.h"

#include <cstdlib>
#include <limits>

#include "FullSystem/CoarseTracker.h"
#include "FullSystem/CoarseInitializer.h"
#include "FullSystem/EWGEstimator.h"

#include "OptimizationBackend/EnergyFunctional.h"
#include "OptimizationBackend/EnergyFunctionalStructs.h"

#include "IOWrapper/Output3DWrapper.h"
#include "util/ImageAndExposure.h"
#include <cmath>

#include "GTSAMIntegration/ExtUtils.h"

#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>
#include <ros/ros.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>

using dmvio::GravityInitializer;

namespace util
{

inline cv::Mat imageAndExposureToU16(const dso::ImageAndExposure* ie)
{
  if (!ie || !ie->image || ie->w <= 0 || ie->h <= 0)
    return {};

  cv::Mat src(ie->h, ie->w, CV_32F, const_cast<float*>(ie->image));
  cv::Mat clamped;
  cv::threshold(src, clamped, 16383.0, 16383.0, cv::THRESH_TRUNC);
  cv::threshold(clamped, clamped, 0.0, 0.0, cv::THRESH_TOZERO);

  cv::Mat dst;
  clamped.convertTo(dst, CV_16U);
  return dst;
}
}  // namespace util

namespace dso
{
int FrameHessian::instanceCounter = 0;
int PointHessian::instanceCounter = 0;
int CalibHessian::instanceCounter = 0;

boost::mutex FrameShell::shellPoseMutex{};

namespace
{
// True if the frame has both a visible and a thermal image.
bool hasRgbThermalImages(const FrameHessian* fh)
{
  return fh && fh->numCameras > THERMAL &&
         static_cast<int>(fh->cv_color_imgs.size()) > THERMAL &&
         !fh->cv_color_imgs[RGB].empty() &&
         !fh->cv_color_imgs[THERMAL].empty();
}

}  // namespace

FullSystem::FullSystem(bool linearizeOperationPassed, const dmvio::IMUCalibration& imuCalibration,
                       dmvio::IMUSettings& imuSettings, int camerasNum)
    : linearizeOperation(linearizeOperationPassed),
      imuIntegration(&Hcalib, imuCalibration, imuSettings, linearizeOperation),
      secondKeyframeDone(false),
      gravityInit(imuSettings.numMeasurementsGravityInit, imuCalibration),
      shellPoseMutex(FrameShell::shellPoseMutex),
      camerasNum(camerasNum)
{
  ros::NodeHandle nh_private("~");

  // Runtime overrides of settings through environment variables.
  if (const char* e = std::getenv("ODDEYE_BOOT_MONO_TRACES"))
    setting_bootMonoTraces = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_PRIOR_BYPASS_CAP"))
    setting_priorSparsityBypassPerKF = atoi(e);
  if (const char* e = std::getenv("ODDEYE_ASYNC_MONO_PIPELINE"))
    setting_asyncMonoPipeline = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_STEREO_SEEDS"))
    setting_stereoSeedInjection = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_THERMAL_MIN_TRACE_QUALITY"))
    setting_thermalMinTraceQuality = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_THERMAL_ENERGY_TH_SCALE"))
    setting_thermalEnergyTHScale = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_THERMAL_WJI2_FLOOR"))
    setting_thermalWJI2Floor = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_DEPTHMAP_ALL_COHORTS"))
    setting_depthMapAllCohorts = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_DEPTHIMAGE_SHOW_GRADIENT"))
    setting_depthImageShowGradient = (atoi(e) != 0);
  // The per-cohort variables below override ODDEYE_DEPTHIMAGE_SHOW_MATCHED.
  if (const char* e = std::getenv("ODDEYE_DEPTHIMAGE_SHOW_MATCHED"))
    setting_depthImageShowSeed = setting_depthImageShowPrior = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_DEPTHIMAGE_SHOW_SEED"))
    setting_depthImageShowSeed = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_DEPTHIMAGE_SHOW_PRIOR"))
    setting_depthImageShowPrior = (atoi(e) != 0);
  // Sets budget and activation order together; the explicit variables below still win.
  if (const char* e = std::getenv("ODDEYE_POINT_MODE"))
  {
    if (strcmp(e, "mono1500") == 0)
    {
      setting_pointModeName = "mono1500";
      setting_desiredPointDensity = 1500;
      setting_activationOrderByGradient = false;
      setting_activationOrderOrdinaryPerCamera = true;
    }
    else if (strcmp(e, "gradient2000") == 0)
    {
      setting_pointModeName = "gradient2000";
      setting_desiredPointDensity = 2000;
      setting_activationOrderByGradient = true;
      setting_activationOrderOrdinaryPerCamera = false;
    }
    else if (strcmp(e, "baseline1000") == 0)
    {
      setting_pointModeName = "baseline1000";
      setting_desiredPointDensity = 1000;
      setting_activationOrderByGradient = false;
      setting_activationOrderOrdinaryPerCamera = false;
    }
    else
      printf("[PointPolicy] unknown ODDEYE_POINT_MODE '%s', keeping %s\n", e, setting_pointModeName);
  }
  if (const char* e = std::getenv("ODDEYE_DEPTHMAP_MIN_IDEPTH_H"))
    setting_depthMapMinIdepthH = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_DEPTHIMAGE_MIN_IDEPTH_H"))
    setting_depthImageMinIdepthH = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_PRIOR_TARGET_RATIO"))
    setting_priorTargetRatio = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_PRIOR_MIN_PER_KF"))
    setting_priorMinPerKF = atoi(e);
  if (const char* e = std::getenv("ODDEYE_DISTMAP_COHORT_MASK"))
    setting_distMapCohortMask = atoi(e);
  if (const char* e = std::getenv("ODDEYE_ACT_ORDER_BY_GRAD"))
    setting_activationOrderByGradient = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_ACT_ORDER_ORDINARY_PER_CAM"))
    setting_activationOrderOrdinaryPerCamera = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_POINT_DENSITY"))
    setting_desiredPointDensity = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_IMMATURE_DENSITY"))
    setting_desiredImmatureDensity = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_THERMAL_PRIOR_GRAD_AWARE"))
    setting_thermalPriorGradientAware = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_THERMAL_PRIOR_GRAD_WEIGHT"))
    setting_thermalPriorGradientWeight = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_ROMA_PIXEL_CENTER_FIX"))
    setting_romaPixelCenterFix = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_LOCAL_DISPARITY_CONSISTENCY"))
    setting_localDisparityConsistency = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_LOCAL_DISP_MIN_NB"))
    setting_localDispMinNeighbours = atoi(e);
  if (const char* e = std::getenv("ODDEYE_LOCAL_DISP_TAU_MIN"))
    setting_localDispTauMinPx = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_LOCAL_DISP_K"))
    setting_localDispK = (float)atof(e);
  if (const char* e = std::getenv("ODDEYE_PRIOR_CONFIDENCE_SCORE"))
    setting_priorConfidenceScore = (atoi(e) != 0);
  if (const char* e = std::getenv("ODDEYE_PRIOR_CONFIDENCE_WEIGHT"))
    setting_priorConfidenceWeight = (float)atof(e);

  setting_useGTSAMIntegration = setting_useIMU;
  baIntegration = imuIntegration.getBAGTSAMIntegration().get();

  for (int cam_id = 0; cam_id < setting_numCams; cam_id++)
  {
    selectionMap_cam[cam_id] = new float[wG[0] * hG[0]];
    selectionMapVec.push_back(selectionMap_cam[cam_id]);
  }

  for (int cam_id = 0; cam_id < setting_numCams; cam_id++)
  {
    coarseDistanceMap_cam[cam_id] = new CoarseDistanceMap(wG[0], hG[0]);
  }

  pixelSelectors.resize(camerasNum, nullptr);
  for (int cam = 0; cam < camerasNum; ++cam)
  {
    pixelSelectors[cam] = new PixelSelector(wG[0], hG[0], Hcalib, /*used_cam_num_=*/1);
  }

  coarseTracker = new CoarseTracker(wG[0], hG[0], imuIntegration);
  coarseTracker_forNewKF = new CoarseTracker(wG[0], hG[0], imuIntegration);
  coarseInitializer = new CoarseInitializer(wG[0], hG[0], camerasNum);

  statistics_lastNumOptIts = 0;
  statistics_numDroppedPoints = 0;
  statistics_numActivatedPoints = 0;
  statistics_numCreatedPoints = 0;
  statistics_numForceDroppedResBwd = 0;
  statistics_numForceDroppedResFwd = 0;
  statistics_numMargResFwd = 0;
  statistics_numMargResBwd = 0;

  lastCoarseRMSE.setConstant(100);

  currentMinActDist = 2;
  initialized = false;

  ef = new EnergyFunctional(*baIntegration);
  ef->red = &this->treadReduce;

  isLost = false;
  initFailed = false;

  initDone_initializer = false;

  needNewKFAfter = -1;
  runMapping = true;
  mappingThread = boost::thread(&FullSystem::mappingLoop, this);

  stereoMatcher_.start();

  {
    RectifiedStereoConfig rectifiedStereoCfg;
    rectifiedStereoCfg.fx = Hcalib.fxl_cam(RGB);
    const dso::SE3 T_rgb_thm = T_ref_cam[THERMAL];
    // Full translation norm; the rectified x-baseline may not match raw extrinsics.
    rectifiedStereoCfg.baseline = T_rgb_thm.translation().cast<float>().norm();
    rectifiedStereoCfg.depthMin = setting_matchDepthMin;
    rectifiedStereoCfg.depthMax = (float)setting_matchDepthMax;
    rectifiedStereoCfg.maxYDiffPx = setting_maxYDiffPx;
    stereoMatcher_.configure(rectifiedStereoCfg);
  }

  lastRefStopID = 0;

  minIdJetVisDebug = -1;
  maxIdJetVisDebug = -1;
  minIdJetVisTracker = -1;
  maxIdJetVisTracker = -1;
}

FullSystem::~FullSystem()
{
  blockUntilMappingIsFinished();

  for (int cam_id = 0; cam_id < setting_numCams; cam_id++)
  {
    if (coarseDistanceMap_cam[cam_id])
    {
      delete coarseDistanceMap_cam[cam_id];
      coarseDistanceMap_cam[cam_id] = nullptr;
    }

    if (selectionMap_cam[cam_id])
    {
      delete[] selectionMap_cam[cam_id];
      selectionMap_cam[cam_id] = nullptr;
    }
  }

  for (auto* ps : pixelSelectors)
  {
    delete ps;
  }
  pixelSelectors.clear();

  for (FrameShell* s : allFrameHistory)
    delete s;
  for (FrameHessian* fh : unmappedTrackedFrames)
    delete fh;

  stereoMatcher_.stop();

  delete coarseTracker;
  delete coarseTracker_forNewKF;
  delete coarseInitializer;
  delete ef;

}

void FullSystem::setGammaFunction(float* BInv)
{
  if (BInv == 0)
    return;

  memcpy(Hcalib.Binv, BInv, sizeof(float) * 256);

  for (int i = 1; i < 255; i++)
  {
    // Find val such that Binv[val] = i.

    for (int s = 1; s < 255; s++)
    {
      if (BInv[s] <= i && BInv[s + 1] >= i)
      {
        Hcalib.B[i] = s + (i - BInv[s]) / (BInv[s + 1] - BInv[s]);
        break;
      }
    }
  }
  Hcalib.B[0] = 0;
  Hcalib.B[255] = 255;
}

void FullSystem::printResult(std::string file, bool onlyLogKFPoses, bool saveMetricPoses, bool useCamToTrackingRef)
{
  std::cout << "printing result to " << std::endl;
  boost::unique_lock<boost::mutex> lock(trackMutex);
  boost::unique_lock<boost::mutex> crlock(shellPoseMutex);

  std::ofstream myfile;
  myfile.open(file.c_str());
  myfile << std::setprecision(15);

  for (FrameShell* s : allFrameHistory)
  {
    if (!s->poseValid)
      continue;

    if (onlyLogKFPoses && s->marginalizedAt == s->id)
      continue;

    // firstPose is transformFirstToWorld; we want camToFirst.
    Sophus::SE3 camToWorld = s->camToWorld;

    // Use camToTrackingReference for nonKFs and the updated camToWorld for KFs.
    if (useCamToTrackingRef && s->keyframeId == -1)
    {
      camToWorld = s->trackingRef->camToWorld * s->camToTrackingRef;
    }
    Sophus::SE3 camToFirst = firstPose.inverse() * camToWorld;

    if (saveMetricPoses)
    {
      camToFirst =
          Sophus::SE3d(imuIntegration.getTransformDSOToIMU().transformPose(camToWorld.inverse().matrix()));
    }

    myfile << s->timestamp << " " << camToFirst.translation().x() << " " << camToFirst.translation().y() << " "
           << camToFirst.translation().z() << " " << camToFirst.so3().unit_quaternion().x() << " "
           << camToFirst.so3().unit_quaternion().y() << " " << camToFirst.so3().unit_quaternion().z() << " "
           << camToFirst.unit_quaternion().w() << "\n";
  }
  myfile.close();
}

std::pair<Vec4, bool> FullSystem::trackNewCoarse(FrameHessian* fh, Sophus::SE3* referenceToFrameHint)
{
  assert(allFrameHistory.size() > 0);

  for (IOWrap::Output3DWrapper* ow : outputWrapper)
    ow->pushLiveFrame(fh);

  FrameHessian* lastF = coarseTracker->lastRef;

  AffLight aff_last_2_l = AffLight(0, 0);

  // Seems to contain poses reference_to_newframe.
  std::vector<SE3, Eigen::aligned_allocator<SE3>> lastF_2_fh_tries;

  if (referenceToFrameHint)
  {
    // With a pose hint (typically IMU) the random initializations below are not needed.
    lastF_2_fh_tries.push_back(*referenceToFrameHint);
    {
      // Lock for global pose consistency.
      boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
      // Take affine light from the last frame where tracking was good.
      for (int i = allFrameHistory.size() - 2; i >= 0; i--)
      {
        FrameShell* slast = allFrameHistory[i];
        if (slast->trackingWasGood)
        {
          aff_last_2_l = slast->aff_g2l;
          break;
        }
        if (slast->trackingRef != lastF->shell)
        {
          std::cout << "WARNING: No well tracked frame with the same tracking ref available!" << std::endl;
          aff_last_2_l = lastF->aff_g2l();
          break;
        }
      }
    }
  }

  if (!referenceToFrameHint)
  {
    if (allFrameHistory.size() == 2)
    {
      for (unsigned int i = 0; i < lastF_2_fh_tries.size(); i++)
        lastF_2_fh_tries.push_back(SE3());

      coarseTracker->makeK(&Hcalib);
      coarseTracker->setCTRefForFirstFrame(frameHessians);
      lastF = coarseTracker->lastRef;
    }
    else
    {
      FrameShell* slast = allFrameHistory[allFrameHistory.size() - 2];
      FrameShell* sprelast = allFrameHistory[allFrameHistory.size() - 3];
      SE3 slast_2_sprelast;
      SE3 lastF_2_slast;
      {
        boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
        slast_2_sprelast = sprelast->camToWorld.inverse() * slast->camToWorld;
        lastF_2_slast = slast->camToWorld.inverse() * lastF->shell->camToWorld;
        aff_last_2_l = slast->aff_g2l;
      }
      SE3 fh_2_slast = slast_2_sprelast;  // assumed to be the same as fh_2_slast.

      lastF_2_fh_tries.push_back(fh_2_slast.inverse() * lastF_2_slast);  // assume constant motion.
      lastF_2_fh_tries.push_back(fh_2_slast.inverse() * fh_2_slast.inverse() *
                                 lastF_2_slast);  // assume double motion (frame skipped)
      lastF_2_fh_tries.push_back(SE3::exp(fh_2_slast.log() * 0.5).inverse() * lastF_2_slast);  // assume half motion.
      lastF_2_fh_tries.push_back(lastF_2_slast);                                               // assume zero motion.
      lastF_2_fh_tries.push_back(SE3());  // assume zero motion FROM KF.

      // Many rotation hypotheses; failing ones only cost the coarsest level.
      for (float rotDelta = 0.02; rotDelta < 0.05; rotDelta++)
      {
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, 0, 0), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, 0, rotDelta, 0), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, 0, 0, rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, 0, 0), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, 0, -rotDelta, 0), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, 0, 0, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, rotDelta, 0), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, 0, rotDelta, rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, 0, rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, rotDelta, 0), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, 0, -rotDelta, rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, 0, rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, -rotDelta, 0), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, 0, rotDelta, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, 0, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, -rotDelta, 0), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, 0, -rotDelta, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, 0, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, -rotDelta, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, -rotDelta, rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, rotDelta, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, -rotDelta, rotDelta, rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, -rotDelta, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, -rotDelta, rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, rotDelta, -rotDelta), Vec3(0, 0, 0)));
        lastF_2_fh_tries.push_back(
            fh_2_slast.inverse() * lastF_2_slast *
            SE3(Sophus::Quaterniond(1, rotDelta, rotDelta, rotDelta), Vec3(0, 0, 0)));
      }

      if (!slast->poseValid || !sprelast->poseValid || !lastF->shell->poseValid)
      {
        lastF_2_fh_tries.clear();
        lastF_2_fh_tries.push_back(SE3());
      }
    }
  }

  Vec3 flowVecs = Vec3(100, 100, 100);
  SE3 lastF_2_fh = SE3();
  AffLight aff_g2l = AffLight(0, 0);

  // Stop at the first good-enough hypothesis; skip levels worse than the best so far.

  bool trackingGoodRet = false;

  Vec5 achievedRes = Vec5::Constant(NAN);
  bool haveOneGood = false;
  int tryIterations = 0;
  int num_tmp = 0;
  for (unsigned int i = 0; i < lastF_2_fh_tries.size(); i++)
  {
    AffLight aff_g2l_this = aff_last_2_l;
    SE3 lastF_2_fh_this = lastF_2_fh_tries[i];
    bool trackingIsGood = coarseTracker->trackNewestCoarse(
        fh, lastF_2_fh_this, aff_g2l_this, pyrLevelsUsed - 1,
        achievedRes);  // in each level has to be at least as good as the last try.
    tryIterations++;

    if (trackingIsGood)
    {
      trackingGoodRet = true;
    }

    if (!trackingIsGood && setting_useIMU)
    {
      // In IMU mode the pose is still usable even if vision is bad.
      trackingIsGood = true;
    }

    if (i != 0 && num_tmp++ % 10 == 0)
    {
      printf(
          "RE-TRACK ATTEMPT %d with initOption %d and start-lvl %d (ab %f %f): %f %f %f %f %f -> %f %f %f %f %f "
          "trackingIsGood=%d\n",
          i, i, pyrLevelsUsed - 1, aff_g2l_this.a, aff_g2l_this.b, achievedRes[0], achievedRes[1], achievedRes[2],
          achievedRes[3], achievedRes[4], coarseTracker->lastResiduals[0], coarseTracker->lastResiduals[1],
          coarseTracker->lastResiduals[2], coarseTracker->lastResiduals[3], coarseTracker->lastResiduals[4],
          trackingIsGood);
    }

    if (trackingIsGood && std::isfinite((float)coarseTracker->lastResiduals[0]) &&
        !(coarseTracker->lastResiduals[0] >= achievedRes[0]))
    {
      flowVecs = coarseTracker->lastFlowIndicators;
      aff_g2l = aff_g2l_this;
      lastF_2_fh = lastF_2_fh_this;
      haveOneGood = true;
    }

    if (haveOneGood)
    {
      for (int i = 0; i < 5; i++)
      {
        if (!std::isfinite((float)achievedRes[i]) ||
            achievedRes[i] > coarseTracker->lastResiduals[i])
          achievedRes[i] = coarseTracker->lastResiduals[i];
      }
    }

    if (haveOneGood && achievedRes[0] < lastCoarseRMSE[0] * setting_reTrackThreshold)
      break;
  }

  if (!haveOneGood)
  {
    flowVecs = Vec3(0, 0, 0);
    aff_g2l = aff_last_2_l;
    lastF_2_fh = lastF_2_fh_tries[0];
    if (lastF_2_fh.translation().norm() > 100000 || lastF_2_fh.matrix().hasNaN())
    {
      std::cout << "TRACKING FAILED ENTIRELY, NO HOPE TO RECOVER" << std::endl;
      std::cerr << "TRACKING FAILED ENTIRELY, NO HOPE TO RECOVER" << std::endl;
      exit(1);
    }
  }

  // Keep the last finite baseline; a NaN achievedRes[0] would disable the early break for later frames.
  const bool coarseRMSEValid = haveOneGood && std::isfinite((double)achievedRes[0]);
  if (coarseRMSEValid)
  {
    lastCoarseRMSE = achievedRes;
  }

  // no lock required, as fh is not used anywhere yet.
  fh->shell->camToTrackingRef = lastF_2_fh.inverse();
  fh->shell->trackingRef = lastF->shell;
  fh->shell->aff_g2l = aff_g2l;
  fh->shell->camToWorld = fh->shell->trackingRef->camToWorld * fh->shell->camToTrackingRef;
  fh->shell->trackingWasGood = trackingGoodRet;

  if (coarseTracker->firstCoarseRMSE < 0)
    coarseTracker->firstCoarseRMSE = achievedRes[0];

  if (!setting_debugout_runquiet)
    printf("Coarse Tracker tracked ab = %f %f (exp %f). Res %f!\n", aff_g2l.a, aff_g2l.b, fh->ab_exposure,
           achievedRes[0]);

  return std::make_pair(Vec4(achievedRes[0], flowVecs[0], flowVecs[1], flowVecs[2]), trackingGoodRet);
}

void FullSystem::traceNewCoarsePerCam(FrameHessian* fh)
{
  constexpr float kMinBaseLen = 0.05f;      // [m]
  constexpr float kMinBaseAngleDeg = 2.0f;  // [deg]
  constexpr int kMinBaselineFrames = 2;     // min baseline-OK count

  boost::unique_lock<boost::mutex> lock(mapMutex);

  int trace_total = 0, trace_good = 0, trace_oob = 0, trace_out = 0, trace_skip = 0, trace_badcondition = 0,
      trace_uninitialized = 0;

  Mat33f K = Mat33f::Identity();
  K(0, 0) = Hcalib.fxl();
  K(1, 1) = Hcalib.fyl();
  K(0, 2) = Hcalib.cxl();
  K(1, 2) = Hcalib.cyl();

  std::vector<Mat33f> K_cam;
  std::vector<Mat33f> K_inv_cam;
  for (int cam_id = 0; cam_id < fh->numCameras; cam_id++)
  {
    Mat33f K_tmp = Mat33f::Identity();
    K_tmp(0, 0) = Hcalib.fxl_cam(cam_id);
    K_tmp(1, 1) = Hcalib.fyl_cam(cam_id);
    K_tmp(0, 2) = Hcalib.cxl_cam(cam_id);
    K_tmp(1, 2) = Hcalib.cyl_cam(cam_id);

    K_cam.push_back(K_tmp);
    K_inv_cam.push_back(K_tmp.inverse());
  }

  for (FrameHessian* host : frameHessians)
  {
    cv::Mat hostImg = cv::Mat::zeros(hG[0], wG[0], CV_8U);
    cv::Mat hostImg_color;

    SE3 hostToNew = fh->PRE_worldToCam * host->PRE_camToWorld;

    Vec2f aff =
        AffLight::fromToVecExposure(host->ab_exposure, fh->ab_exposure, host->aff_g2l(), fh->aff_g2l()).cast<float>();

    const int numActiveCams = fh->numCameras;
    std::vector<SE3> hostToNew_cam(numActiveCams);
    std::vector<Mat33f> KRKi_cam(numActiveCams);
    std::vector<Mat33f> RKi_cam(numActiveCams);
    std::vector<Vec3f> Kt_cam(numActiveCams);
    std::vector<double> baseLen(numActiveCams, 0.0);
    std::vector<double> baseAng(numActiveCams, 0.0);

    for (int cam_id = 0; cam_id < fh->numCameras; cam_id++)
    {
      hostToNew_cam[cam_id] = T_cam_ref[cam_id] * hostToNew * T_ref_cam[cam_id];
      KRKi_cam[cam_id] =
          K_cam[cam_id] * hostToNew_cam[cam_id].rotationMatrix().cast<float>() * K_inv_cam[cam_id];
      RKi_cam[cam_id] = hostToNew_cam[cam_id].rotationMatrix().cast<float>() * K_inv_cam[cam_id];
      Kt_cam[cam_id] = K_cam[cam_id] * hostToNew_cam[cam_id].translation().cast<float>();

      baseLen[cam_id] = hostToNew_cam[cam_id].translation().norm();
      const double cos_ang = hostToNew_cam[cam_id].rotationMatrix()(2, 2);
      baseAng[cam_id] = std::acos(std::clamp(cos_ang, -1.0, 1.0)) * 180.0 / M_PI;
    }

    for (ImmaturePoint* impt : host->immaturePoints)
    {
      if (impt->cam_id >= fh->numCameras || impt->cam_id >= host->numCameras)
      {
        trace_skip++;
        trace_total++;
        continue;
      }

      impt->traceOnPerCam(fh, KRKi_cam[impt->cam_id], Kt_cam[impt->cam_id], aff, &Hcalib, false,
                            impt->cam_id);
      if (impt->lastTraceStatus == ImmaturePointStatus::IPS_GOOD)
      {
        trace_good++;
        impt->numTraced++;

        const double len = baseLen[impt->cam_id];
        const double angle = baseAng[impt->cam_id];
        const bool baselineOK = (len > kMinBaseLen) || (angle > kMinBaseAngleDeg);

        if (baselineOK)
          impt->baselineOKCount++;

        // Motion-derived idepth hint for warp/init only; never written to idepth_matched.
        if (setting_enableMotionIdepthHint &&
            std::isfinite(impt->idepth_hint) && impt->idepth_hint <= 0.f)
        {
          const float id_st = impt->idepth_matched;
          const bool hasStereoSeed = std::isfinite(id_st) && (std::fabs(id_st) > 0.f);

          if (!hasStereoSeed &&
              impt->baselineOKCount >= setting_motionIdepthHintMinBaselineOKCount &&
              impt->numTraced >= setting_motionIdepthHintMinTraced &&
              impt->quality >= setting_motionIdepthHintMinQuality &&
              std::isfinite(impt->idepth_min) && std::isfinite(impt->idepth_max) &&
              impt->idepth_min > 0.f && impt->idepth_max > impt->idepth_min)
          {
            const float ratio = impt->idepth_max / impt->idepth_min;
            if (std::isfinite(ratio) && ratio <= setting_motionIdepthHintMaxRangeRatio)
            {
              const float hint = 0.5f * (impt->idepth_min + impt->idepth_max);
              if (std::isfinite(hint) && hint > 0.f)
                impt->idepth_hint = hint;
            }
          }
        }
      }

      if (impt->lastTraceStatus == ImmaturePointStatus::IPS_BADCONDITION)
        trace_badcondition++;
      if (impt->lastTraceStatus == ImmaturePointStatus::IPS_OOB)
        trace_oob++;
      if (impt->lastTraceStatus == ImmaturePointStatus::IPS_OUTLIER)
        trace_out++;
      if (impt->lastTraceStatus == ImmaturePointStatus::IPS_SKIPPED)
        trace_skip++;
      if (impt->lastTraceStatus == ImmaturePointStatus::IPS_UNINITIALIZED)
        trace_uninitialized++;
      trace_total++;
    }
  }
}

void FullSystem::activatePointsMT_Reductor(std::vector<PointHessian*>* optimized,
                                           std::vector<ImmaturePoint*>* toOptimize, int min, int max, Vec10* stats,
                                           int tid)
{
  ImmaturePointTemporaryResidual* tr = new ImmaturePointTemporaryResidual[frameHessians.size()];
  for (int k = min; k < max; k++)
  {
    (*optimized)[k] = optimizeImmaturePoint((*toOptimize)[k], 1, tr);
  }

  delete[] tr;
}

// Only compared within one camera, so the raw level-0 squared gradient suffices.
static float getActivationGradientScore(const ImmaturePoint* ph)
{
  if (!ph || !ph->host)
    return 0.f;
  float* ag = ph->host->absSquaredGrad[ph->cam_id][0];
  if (!ag)
    return 0.f;
  const int gx = std::min(std::max((int)std::lround(ph->u), 0), wG[0] - 1);
  const int gy = std::min(std::max((int)std::lround(ph->v), 0), hG[0] - 1);
  return ag[gx + gy * wG[0]];
}

// Keeps roughly setting_desiredPointDensity points; runs in the mapping thread.
void FullSystem::activatePointsMT()
{
  if (ef->nPoints < setting_desiredPointDensity * 0.66)
    currentMinActDist -= 0.8;
  if (ef->nPoints < setting_desiredPointDensity * 0.8)
    currentMinActDist -= 0.5;
  else if (ef->nPoints < setting_desiredPointDensity * 0.9)
    currentMinActDist -= 0.2;
  else if (ef->nPoints < setting_desiredPointDensity)
    currentMinActDist -= 0.1;

  if (ef->nPoints > setting_desiredPointDensity * 1.5)
    currentMinActDist += 0.8;
  if (ef->nPoints > setting_desiredPointDensity * 1.3)
    currentMinActDist += 0.5;
  if (ef->nPoints > setting_desiredPointDensity * 1.15)
    currentMinActDist += 0.2;
  if (ef->nPoints > setting_desiredPointDensity)
    currentMinActDist += 0.1;

  if (currentMinActDist < 0)
    currentMinActDist = 0;
  if (currentMinActDist > 4)
    currentMinActDist = 4;

  if (!setting_debugout_runquiet)
    printf("SPARSITY:  MinActDist %f (need %d points, have %d points)!\n", currentMinActDist,
           (int)(setting_desiredPointDensity), ef->nPoints);

  // Distance maps from active points warped into the newest frame, for sparsity.
  FrameHessian* newestHs = frameHessians.back();
  const int numActiveCams = (int)newestHs->numCameras;

  for (int cam_id = 0; cam_id < numActiveCams; cam_id++)
  {
    coarseDistanceMap_cam[cam_id]->makeK(&Hcalib);
    coarseDistanceMap_cam[cam_id]->makeDistanceMapPerCam(frameHessians, newestHs, cam_id);
  }

  // Budget for anchor priors allowed to bypass the distance map.
  int priorBypassBudget = (setting_priorSparsityBypassPerKF < 0) ? std::numeric_limits<int>::max()
                                                                 : setting_priorSparsityBypassPerKF;

  // Candidate that passed the trace-quality gate, kept for the sparsity pass.
  struct ActCand
  {
    ImmaturePoint* ph;
    FrameHessian* host;
    unsigned int idx;
    int u1, v1;
    float ptpx;
    float grad;
    int cam;
    bool isMono;
    bool hasPrior;
  };
  std::vector<ActCand> cands;
  cands.reserve(20000);

  std::vector<ImmaturePoint*> toOptimize;
  toOptimize.reserve(20000);
  int nActivated[2] = {0, 0};
  int nStatus[2][6] = {{0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}};  // good,oob,outlier,skipped,badcondition,uninitialized

  std::vector<int> activatedCount(numActiveCams, 0);
  for (FrameHessian* host : frameHessians)
  {
    if (host == newestHs)
      continue;

    const int numActiveCams = std::min((int)newestHs->numCameras, (int)host->numCameras);

    SE3 fhToNew = newestHs->PRE_worldToCam * host->PRE_camToWorld;
    std::vector<SE3> fhCamToNewCam(numActiveCams);
    std::vector<Mat33f> KRKi_cam(numActiveCams);
    std::vector<Vec3f> Kt_cam(numActiveCams);

    // Warp from level 0 into level 1.
    for (int cam_id = 0; cam_id < numActiveCams; cam_id++)
    {
      fhCamToNewCam[cam_id] = T_cam_ref[cam_id] * fhToNew * T_ref_cam[cam_id];
      KRKi_cam[cam_id] = (coarseDistanceMap_cam[cam_id]->K_cam[cam_id][1] *
                               fhCamToNewCam[cam_id].rotationMatrix().cast<float>() *
                               coarseDistanceMap_cam[cam_id]->Ki_cam[cam_id][0]);
      Kt_cam[cam_id] =
          (coarseDistanceMap_cam[cam_id]->K_cam[cam_id][1] * fhCamToNewCam[cam_id].translation().cast<float>());
    }

    for (unsigned int i = 0; i < host->immaturePoints.size(); i += 1)
    {
      ImmaturePoint* ph = host->immaturePoints[i];
      if (!ph)
        continue;
      if (ph->cam_id >= host->numCameras || ph->cam_id >= numActiveCams)
        continue;

      ph->idxInImmaturePoints = i;

      const int cohort = cohortOf(ph->idepth_matched);
      const int cam = ph->cam_id;

      if (!std::isfinite(ph->idepth_max) || ph->lastTraceStatus == IPS_OUTLIER)
      {
        delete ph;
        host->immaturePoints[i] = 0;
        continue;
      }

      bool canActivate = false;
      // Anchor priors may activate before high trace quality so scale locks in early.
      const float id_st = ph->idepth_matched;
      const bool hasStereoSeed = std::isfinite(id_st) && (std::fabs(id_st) > 0.f);
      const bool hasStereoPrior = std::isfinite(id_st) && (id_st > 0.f);  // anchor-only
      if (hasStereoPrior)
      {
        canActivate = true;
      }
      else
      {
        // Thermal epipolar curves are flatter; a negative setting_thermalMinTraceQuality keeps the shared value.
        const float minTraceQ = (ph->cam_id == THERMAL && setting_thermalMinTraceQuality > 0.f)
                                    ? setting_thermalMinTraceQuality
                                    : setting_minTraceQuality;
        canActivate = (ph->lastTraceStatus == IPS_GOOD || ph->lastTraceStatus == IPS_SKIPPED ||
                       ph->lastTraceStatus == IPS_BADCONDITION || ph->lastTraceStatus == IPS_OOB) &&
                      ph->lastTracePixelInterval < 8 && ph->quality > minTraceQ &&
                      ((ph->idepth_max + ph->idepth_min) > 0.f);
      }

      nStatus[ph->cam_id][ph->lastTraceStatus]++;

      if (canActivate)
      {
        nActivated[ph->cam_id]++;
      }

      if (!canActivate)
      {
        if (ph->host->flaggedForMarginalization || ph->lastTraceStatus == IPS_OOB)
        {
          delete ph;
          host->immaturePoints[i] = 0;
        }
        continue;
      }

      // Warp with |idepth_matched| for stereo points, else the idepth hint or range mean.
      float idepth_for_warp = 0.5f * (ph->idepth_max + ph->idepth_min);
      if (hasStereoSeed)
        idepth_for_warp = std::fabs(ph->idepth_matched);
      else if (std::isfinite(ph->idepth_hint) && ph->idepth_hint > 0.f)
        idepth_for_warp = ph->idepth_hint;
      Vec3f ptp = KRKi_cam[ph->cam_id] * Vec3f(ph->u, ph->v, 1) + Kt_cam[ph->cam_id] * idepth_for_warp;

      int u = ptp[0] / ptp[2] + 0.5f;
      int v = ptp[1] / ptp[2] + 0.5f;

      if ((u > 0 && v > 0 && u < wG[1] && v < hG[1]))
      {
        // Sparsity is tested in a second pass so the candidate order can change.
        ActCand cand;
        cand.ph = ph;
        cand.host = host;
        cand.idx = i;
        cand.u1 = u;
        cand.v1 = v;
        cand.ptpx = ptp[0];
        cand.hasPrior = hasStereoPrior;
        cand.cam = cam;
        cand.isMono = (cohort == COH_MONO);
        cand.grad = getActivationGradientScore(ph);
        cands.push_back(cand);
      }
      else
      {
        delete ph;
        host->immaturePoints[i] = 0;
      }
    }
  }

  // Identical to inline testing unless an activation order setting reorders candidates.
  if (setting_activationOrderByGradient)
  {
    // One pooled ordering over both cameras and all cohorts.
    std::stable_sort(cands.begin(), cands.end(),
                     [](const ActCand& a, const ActCand& b) { return a.grad > b.grad; });
  }
  else if (setting_activationOrderOrdinaryPerCamera)
  {
    // Ordinary candidates are ranked per camera and interleaved; seed/prior keep their positions.
    std::vector<size_t> ordinarySlots;   // where the ordinary candidates sat in `cands`
    std::vector<ActCand> rgbOrdinary, thmOrdinary;
    ordinarySlots.reserve(cands.size());
    for (size_t i = 0; i < cands.size(); ++i)
    {
      const ActCand& c = cands[i];
      if (!c.isMono || c.cam < 0 || c.cam > 1)
        continue;  // seed, prior and any third camera keep their place untouched
      ordinarySlots.push_back(i);
      (c.cam == RGB ? rgbOrdinary : thmOrdinary).push_back(c);
    }

    if (!ordinarySlots.empty())
    {
      auto byScore = [](const ActCand& a, const ActCand& b) { return a.grad > b.grad; };
      std::stable_sort(rgbOrdinary.begin(), rgbOrdinary.end(), byScore);
      std::stable_sort(thmOrdinary.begin(), thmOrdinary.end(), byScore);

      std::vector<ActCand> ordered;
      ordered.reserve(ordinarySlots.size());
      const size_t nr = rgbOrdinary.size(), nt = thmOrdinary.size();
      for (size_t k = 0; k < std::max(nr, nt); ++k)
      {
        if (k < nr) ordered.push_back(rgbOrdinary[k]);
        if (k < nt) ordered.push_back(thmOrdinary[k]);
      }

      for (size_t i = 0; i < ordinarySlots.size(); ++i)
        cands[ordinarySlots[i]] = ordered[i];
    }
  }

  for (const ActCand& cand : cands)
  {
    ImmaturePoint* ph = cand.ph;
    const int cam = ph->cam_id;

    float dist = coarseDistanceMap_cam[cam]->fwdWarpedIDDistFinal[cand.u1 + wG[1] * cand.v1] +
                 (cand.ptpx - floorf((float)(cand.ptpx)));

    // Anchor priors failing the sparsity test are forced in while the per-KF budget lasts.
    const bool distOk = (dist >= currentMinActDist * ph->my_type);
    bool forcedBypass = false;
    if (!distOk && cand.hasPrior && priorBypassBudget > 0)
    {
      forcedBypass = true;
      --priorBypassBudget;
    }

    if (distOk || forcedBypass)
    {
      coarseDistanceMap_cam[cam]->addIntoDistFinal(cand.u1, cand.v1);
      toOptimize.push_back(ph);
      activatedCount[cam]++;
    }
  }

  std::vector<PointHessian*> optimized;
  optimized.resize(toOptimize.size());

  if (multiThreading)
    treadReduce.reduce(
        boost::bind(&FullSystem::activatePointsMT_Reductor, this, &optimized, &toOptimize, _1, _2, _3, _4), 0,
        toOptimize.size(), 50);
  else
    activatePointsMT_Reductor(&optimized, &toOptimize, 0, toOptimize.size(), 0, 0);

  for (unsigned k = 0; k < toOptimize.size(); k++)
  {
    PointHessian* newpoint = optimized[k];
    ImmaturePoint* ph = toOptimize[k];

    if (newpoint != 0 && newpoint != (PointHessian*)((long)(-1)))
    {
      newpoint->host->immaturePoints[ph->idxInImmaturePoints] = 0;
      newpoint->host->pointHessians.push_back(newpoint);

      if (setting_isTwoCameraMode())
      {
        newpoint->idepth_matched = ph->idepth_matched;  // keep sign (seed vs prior)
        if (ph->idepth_matched > 0.f && std::isfinite(ph->idepth_matched))
        {
          newpoint->hasDepthPrior = true;
          newpoint->hasMetricScale = true;
        }
        else
        {
          newpoint->hasDepthPrior = false;
          newpoint->hasMetricScale = false;
        }
      }

      ef->insertPoint(newpoint);
      for (PointFrameResidual* r : newpoint->residuals)
      {
        ef->insertResidual(r);
      }
      assert(newpoint->efPoint != 0);
      delete ph;
    }
    else if (newpoint == (PointHessian*)((long)(-1)) || ph->lastTraceStatus == IPS_OOB)
    {
      ph->host->immaturePoints[ph->idxInImmaturePoints] = 0;
      delete ph;
    }
    else
    {
      assert(newpoint == 0 || newpoint == (PointHessian*)((long)(-1)));
    }
  }

  // Metric-ready gating (IMU off, stereo mode).
  metricGate_.update(frameHessians);

  for (FrameHessian* host : frameHessians)
  {
    for (int i = 0; i < (int)host->immaturePoints.size(); i++)
    {
      if (host->immaturePoints[i] == 0)
      {
        host->immaturePoints[i] = host->immaturePoints.back();
        host->immaturePoints.pop_back();
        i--;
      }
    }
  }
}

void FullSystem::flagPointsForRemoval()
{
  assert(EFIndicesValid);

  std::vector<FrameHessian*> fhsToKeepPoints;
  std::vector<FrameHessian*> fhsToMargPoints;

  {
    for (int i = ((int)frameHessians.size()) - 1; i >= 0 && i >= ((int)frameHessians.size()); i--)
      if (!frameHessians[i]->flaggedForMarginalization)
        fhsToKeepPoints.push_back(frameHessians[i]);

    for (int i = 0; i < (int)frameHessians.size(); i++)
      if (frameHessians[i]->flaggedForMarginalization)
        fhsToMargPoints.push_back(frameHessians[i]);
  }

  int flag_oob = 0, flag_in = 0, flag_inin = 0, flag_nores = 0;

  for (FrameHessian* host : frameHessians)
  {
    for (unsigned int i = 0; i < host->pointHessians.size(); i++)
    {
      PointHessian* ph = host->pointHessians[i];
      if (ph == 0)
        continue;

      if (ph->idepth_scaled < setting_minIdepth || ph->residuals.size() == 0)
      {
        host->pointHessiansOut.push_back(ph);
        ph->efPoint->stateFlag = EFPointStatus::PS_DROP;
        host->pointHessians[i] = 0;
        flag_nores++;
      }
      else if (ph->isOOB(fhsToKeepPoints, fhsToMargPoints) || host->flaggedForMarginalization)
      {
        flag_oob++;
        if (ph->isInlierNew())
        {
          flag_in++;
          int ngoodRes = 0;
          for (PointFrameResidual* r : ph->residuals)
          {
            r->resetOOB();
            r->linearize(&Hcalib);
            r->efResidual->isLinearized = false;
            r->applyRes(true);
            if (r->efResidual->isActive())
            {
              r->efResidual->fixLinearizationF(ef);
              ngoodRes++;
            }
          }
          if (ph->idepth_hessian > setting_minIdepthH_marg)
          {
            flag_inin++;
            ph->efPoint->stateFlag = EFPointStatus::PS_MARGINALIZE;
            host->pointHessiansMarginalized.push_back(ph);
          }
          else
          {
            ph->efPoint->stateFlag = EFPointStatus::PS_DROP;
            host->pointHessiansOut.push_back(ph);
          }
        }
        else
        {
          host->pointHessiansOut.push_back(ph);
          ph->efPoint->stateFlag = EFPointStatus::PS_DROP;
        }

        host->pointHessians[i] = 0;
      }
    }

    for (int i = 0; i < (int)host->pointHessians.size(); i++)
    {
      if (host->pointHessians[i] == 0)
      {
        host->pointHessians[i] = host->pointHessians.back();
        host->pointHessians.pop_back();
        i--;
      }
    }
  }
}

void FullSystem::addActiveFrame(std::vector<ImageAndExposure*> images, std::vector<cv::Mat> cv_color_imgs,
                                int id, dmvio::IMUData* imuData,
                                dmvio::GTData* gtData, SE3& relativePose, int numActiveCams, bool isNuc)
{
  std::vector<ImageAndExposure*> rgbThermalImages;
  for (int i = 0; i < images.size(); i++)
    rgbThermalImages.push_back(images[i]);

  boost::unique_lock<boost::mutex> lock(trackMutex);

  FrameHessian* fh = new FrameHessian(numActiveCams);

  if (!cv_color_imgs.empty()) fh->cv_color_imgs = cv_color_imgs;
  fh->cv_imgs.clear();

  FrameShell* shell = new FrameShell();
  shell->camToWorld = SE3();  // no lock required, as fh is not used anywhere yet.
  shell->aff_g2l = AffLight(0, 0);
  shell->marginalizedAt = shell->id = allFrameHistory.size();
  shell->timestamp = rgbThermalImages[RGB]->timestamp;
  shell->incoming_id = id;
  fh->shell = shell;
  allFrameHistory.push_back(shell);

  fh->ab_exposure = rgbThermalImages[RGB]->exposure_time;

  fh->makeMultiImages(rgbThermalImages, &Hcalib);
  const bool needEWGSource = setting_useEwgWeight;
  if (needEWGSource && setting_cameraMode == MODE_ODD_EYE && fh->numCameras > THERMAL &&
      (int)rgbThermalImages.size() > THERMAL)
  {
    fh->cv_imgs.resize(fh->numCameras);
    fh->cv_imgs[THERMAL] = util::imageAndExposureToU16(rgbThermalImages[THERMAL]);
  }
  spectralWeights_.prepareFrame(fh);

  if (!initialized)
  {
    if (coarseInitializer->frameID < 0)
    {
      // First frame: no IMU data is accumulated for the BA.

      if (setting_isTwoCameraMode() && hasRgbThermalImages(fh))
      {
        std::cout << "Coarse Initializer: First frame with stereo matching.\n";

        cv::Mat rgbForMatcher = fh->cv_color_imgs[RGB];
        if (setting_useRGBHistEqForMatching)
        {
          cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE();
          clahe->setClipLimit(2.0);
          clahe->setTilesGridSize(cv::Size(8, 8));
          clahe->apply(fh->cv_color_imgs[RGB], rgbForMatcher);
        }
        
        const std::string matcherModel = (setting_cameraMode == MODE_RGB_STEREO) ? "roma_rgb" : "roma";
        std::vector<CrossSpectralMatch> matches = stereoMatcher_.match(rgbForMatcher, fh->cv_color_imgs[THERMAL], matcherModel);

        std::vector<CrossSpectralMatch> selectedMatches;
        const bool useGradFilter = (setting_cameraMode == MODE_ODD_EYE);
        stereoMatcher_.selector().selectMatches(rgbForMatcher, fh->cv_color_imgs[THERMAL], matches,
                                               selectedMatches, setting_desiredMatchPoints,
                                               useGradFilter);

        StereoResult res;
        res.frameId = fh->shell->id;

        res.ptsRgb.reserve(selectedMatches.size());
        res.ptsThm.reserve(selectedMatches.size());
        res.zRgb.reserve(selectedMatches.size());
        res.zThm.reserve(selectedMatches.size());
        res.isPrior.reserve(selectedMatches.size());

        size_t cntYReject = 0;
        size_t cntGeomOk = 0;
        size_t cntSeedOk = 0;
        size_t cntPriorOk = 0;

        for (const auto& m : selectedMatches)
        {
          if (setting_cameraMode == MODE_ODD_EYE &&
              std::fabs(m.p_rgb.y - m.p_thm.y) > setting_maxYDiffPx * 5.0f)
          {
            ++cntYReject;
            continue;
          }

          StereoTriangulation tri;
          if (!stereoMatcher_.selector().triangulateMatch(m.p_rgb, m.p_thm, tri))
            continue;

          ++cntGeomOk;

          StereoDepthQuality q;
          if (!stereoMatcher_.selector().computeStereoQuality(m.p_rgb, m.p_thm, tri, q))
            continue;

          if (!q.seedOk) continue;
          
          ++cntSeedOk;
          
          const bool isPrior = (setting_cameraMode == MODE_RGB_STEREO) ? q.seedOk : q.priorOk;
          if (isPrior) ++cntPriorOk;

          // Init does not force priors: isPrior=1 only if priorOk, else seed.
          res.ptsRgb.push_back(m.p_rgb);
          res.ptsThm.push_back(m.p_thm);
          res.zRgb.push_back(q.zRGB);
          res.zThm.push_back(q.zTHM);
          res.isPrior.push_back(isPrior ? 1 : 0);
          res.conf.push_back(m.conf);
        }

        // Only abort after scanning all matches.
        if (res.ptsRgb.empty())
        {
          std::cerr << "[InitializerFirstFrame] No valid stereo seeds after quality gate. "
                    << "(raw=" << matches.size()
                    << ", selected=" << selectedMatches.size()
                    << ", yReject=" << cntYReject
                    << ", geomOk=" << cntGeomOk
                    << ", seedOk=" << cntSeedOk
                    << ", priorOk=" << cntPriorOk
                    << ", maxYDiffPx=" << setting_maxYDiffPx << ")\n";
          fh->shell->poseValid = false;
          delete fh;
          return;
        }

        std::vector<float> z_rgb(res.ptsRgb.size(), -1.f);
        std::vector<float> z_thm(res.ptsRgb.size(), -1.f);

        // Init accepts seedOk depths; priorOk depths stay positive as metric priors.
        for (size_t i = 0; i < res.ptsRgb.size(); ++i)
        {
          const bool isAnchorPrior = (res.isPrior[i] != 0);
          const float zRGB = res.zRgb[i];
          const float zTHM = res.zThm[i];

          z_rgb[i] = isAnchorPrior ?  zRGB : -zRGB;
          z_thm[i] = isAnchorPrior ?  zTHM : -zTHM;
        }

        size_t validDepthCnt = 0;
        size_t priorCnt = 0;
        for (size_t i = 0; i < z_rgb.size(); ++i)
        {
          const float zRgb = z_rgb[i];
          const float zAbs = std::fabs(zRgb);
          if (std::isfinite(zAbs) && zAbs > setting_matchDepthMin && zAbs < (float)setting_matchDepthMax)
          {
            ++validDepthCnt;
            if (zRgb > 0.f)
              ++priorCnt;
          }
        }

        // RGB-RGB stereo uses unrectified RoMa correspondences.
        const int minValidDepthInit =
            (setting_cameraMode == MODE_RGB_STEREO) ? std::min(setting_kMinValidDepthInit, 500) : setting_kMinValidDepthInit;
        if (validDepthCnt < minValidDepthInit)
        {
          std::cerr << "[InitializerFirstFrame] Too few valid depths(seedOk): " << validDepthCnt << " < "
                    << minValidDepthInit << " (priorCnt=" << priorCnt
                    << ", matches=" << selectedMatches.size() << ") -> defer init.\n";
          fh->shell->poseValid = false;
          delete fh;
          return;
        }

        std::vector<std::vector<cv::Point2f>> matchPtsPerCam(setting_numCams);
        matchPtsPerCam[RGB] = res.ptsRgb;
        matchPtsPerCam[THERMAL] = res.ptsThm;

        coarseInitializer->setL0CandsFromMatches(matchPtsPerCam, &Hcalib, fh);

        {
          std::vector<cv::Point2i> selPtsPerCam[fh->numCameras];
          std::vector<float> weightPerCam[fh->numCameras];

          for (int cam_id = 0; cam_id < setting_numCams; ++cam_id)
          {
            selPtsPerCam[cam_id] = coarseInitializer->getL0SelectedPointsForCam(cam_id);
            std::fill(selectionMapVec[cam_id], selectionMapVec[cam_id] + wG[0] * hG[0], 0.f);
            weightPerCam[cam_id].resize(selPtsPerCam[cam_id].size(), 1.f);

            for (size_t i = 0; i < selPtsPerCam[cam_id].size() && i < weightPerCam[cam_id].size(); ++i)
            {
              const auto& p = selPtsPerCam[cam_id][i];
              if (p.x < 0 || p.y < 0 || p.x >= wG[0] || p.y >= hG[0])
                continue;
              selectionMapVec[cam_id][p.x + p.y * wG[0]] = weightPerCam[cam_id][i];
            }
          }
        }

        std::vector<std::vector<float>> depthPerCam(fh->numCameras);
        for (int cam_id = 0; cam_id < fh->numCameras; ++cam_id)
          depthPerCam[cam_id].assign(wG[0] * hG[0], -1.f);

        for (size_t i = 0; i < res.ptsRgb.size(); ++i)
        {
          const float zRgb = z_rgb[i];  // may be negative (seed-only)
          const float zThm = z_thm[i];  // may be negative (seed-only)

          const cv::Point2f& p_rgb = res.ptsRgb[i];
          const cv::Point2f& p_thm = res.ptsThm[i];

          const float zRgbAbs = std::fabs(zRgb);
          const float zThmAbs = std::fabs(zThm);

          if (std::isfinite(zRgbAbs) && zRgbAbs > setting_matchDepthMin && zRgbAbs < (float)setting_matchDepthMax)
          {
            int xr = (int)std::lround(p_rgb.x);
            int yr = (int)std::lround(p_rgb.y);
            if (xr > 0 && yr > 0 && xr < wG[0] && yr < hG[0])
            {
              int idxRgb = xr + yr * wG[0];
              float& slotRgb = depthPerCam[RGB][idxRgb];
              if (!std::isfinite(slotRgb) || slotRgb == -1.f)
                slotRgb = zRgb;
              else
                slotRgb = (std::fabs(zRgb) < std::fabs(slotRgb)) ? zRgb : slotRgb;
            }
          }

          if (THERMAL < fh->numCameras && std::isfinite(zThmAbs) && zThmAbs > setting_matchDepthMin &&
              zThmAbs < (float)setting_matchDepthMax)
          {
            int xt = (int)std::lround(p_thm.x);
            int yt = (int)std::lround(p_thm.y);
            if (xt > 0 && yt > 0 && xt < wG[0] && yt < hG[0])
            {
              int idxThm = xt + yt * wG[0];
              float& slotThm = depthPerCam[THERMAL][idxThm];
              if (!std::isfinite(slotThm) || slotThm == -1.f)
                slotThm = zThm;
              else
                slotThm = (std::fabs(zThm) < std::fabs(slotThm)) ? zThm : slotThm;
            }
          }
        }

        coarseInitializer->initializeFirstFramePointsPerCam(depthPerCam);
        coarseInitializer->finalizeFirstFrameInit();
      }

      else
        coarseInitializer->setFirstMultiRGBThermal(&Hcalib, fh);

      if (setting_useIMU)
        gravityInit.addMeasure(*imuData, Sophus::SE3d());

      for (IOWrap::Output3DWrapper* ow : outputWrapper)
        ow->publishSystemStatus(dmvio::VISUAL_INIT);
    }
    else
    {
      bool initDone = coarseInitializer->trackMutliCamFrame(fh, outputWrapper);

      if (setting_useIMU)
      {
        imuIntegration.addIMUDataToBA(*imuData);
        Sophus::SE3 imuToWorld = gravityInit.addMeasure(*imuData, Sophus::SE3d());
        if (initDone)
        {
          firstPose =
              imuToWorld * imuIntegration.TS_cam_imu.inverse();  // TS_cam_imu.inverse(): extrinsic from cam to imu
        }
      }

      if (initDone)
      {
        initializeFromInitializerPerCam(fh);

        if (setting_useIMU && linearizeOperation)
        {
          imuIntegration.setGTData(gtData, fh->shell->id);
        }

        lock.unlock();
        for (IOWrap::Output3DWrapper* ow : outputWrapper)
          ow->publishSystemStatus(dmvio::VISUAL_ONLY);

        deliverTrackedFrame(fh, true);
      }
      else
      {
        double timeBetweenFrames = fh->shell->timestamp - coarseInitializer->firstFrame->shell->timestamp;

        if (timeBetweenFrames > imuIntegration.getImuSettings().maxTimeBetweenInitFrames)
        {
          // Do full reset so that the next frame becomes the first initializer frame.
          setting_fullResetRequested = true;
        }
        else
        {
          fh->shell->poseValid = false;
          delete fh;
        }
      }
    }
    return;
  }
  else
  {
    int lastFrameId = -1;

    bool trackingRefChanged = false;
    if (coarseTracker_forNewKF->refFrameID > coarseTracker->refFrameID)
    {
      boost::unique_lock<boost::mutex> crlock(coarseTrackerSwapMutex);
      CoarseTracker* tmp = coarseTracker;
      coarseTracker = coarseTracker_forNewKF;
      coarseTracker_forNewKF = tmp;

      if (dso::setting_useIMU)
      {
        // BA for new keyframe has finished and we have a new tracking reference.
        // if (!setting_debugout_runquiet)
        // {
        //   std::cout << "New ref frame id: " << coarseTracker->refFrameID
        //             << " prepared keyframe id: " << imuIntegration.getPreparedKeyframe() << std::endl;
        // }

        lastFrameId = coarseTracker->refFrameID;

        assert(coarseTracker->refFrameID == imuIntegration.getPreparedKeyframe());
        SE3 lastRefToNewRef = imuIntegration.initCoarseGraph();
        trackingRefChanged = true;
      }
    }

    SE3* referenceToFramePassed = 0;
    SE3 referenceToFrame;
    if (dso::setting_useIMU)
    {
      referenceToFrame =
          imuIntegration.addIMUData(*imuData, fh->shell->id, fh->shell->timestamp, trackingRefChanged, lastFrameId);
      // Once initialized, the IMU prediction initializes coarse tracking.
      referenceToFramePassed = &referenceToFrame;
      if (!imuIntegration.isCoarseInitialized())
      {
        referenceToFramePassed = nullptr;
      }
      // Reject diverged coarse IMU hints; trackNewCoarse falls back to its own hypotheses.
      if (referenceToFramePassed && coarseTracker->lastRef)
      {
        const double dtRef = std::abs(fh->shell->timestamp - coarseTracker->lastRef->shell->timestamp);
        const double maxTrans = 100.0 * std::max(dtRef, 0.05) + 1.0;  // 100 m/s bound plus slack
        const double hintNorm = referenceToFrame.translation().norm();
        if (!std::isfinite(hintNorm) || hintNorm > maxTrans || referenceToFrame.matrix().hasNaN())
        {
          std::cout << "WARNING: rejecting implausible IMU pose hint: |t|=" << hintNorm << " m over "
                    << dtRef << " s (max " << maxTrans << "), frameId=" << fh->shell->id << std::endl;
          referenceToFramePassed = nullptr;
        }
      }

      imuIntegration.addIMUDataToBA(*imuData);
    }

    // Rebuild the coarse template if the active camera count changed.
    {
      static int s_prevLayout = -1;
      const int layoutNow =
          std::min((int)setting_numCams,
                   std::min((int)fh->numCameras, (bool)coarseTracker->lastRef ? (int)coarseTracker->lastRef->numCameras
                                                                              : (int)fh->numCameras));

      if (s_prevLayout != -1 && layoutNow != s_prevLayout)
      {
        coarseTracker->makeK(&Hcalib);
        coarseTracker->setCoarseTrackingRef(frameHessians);
        coarseTracker->firstCoarseRMSE = -1;
        if (!setting_debugout_runquiet)
          std::cout << "[LAYOUT] switched: " << s_prevLayout << " -> " << layoutNow << " (coarse ref rebuilt)\n";
      }
      s_prevLayout = layoutNow;
    }

    std::pair<Vec4, bool> pair = trackNewCoarse(fh, referenceToFramePassed);

    dso::Vec4 tres = std::move(pair.first);
    bool forceNoKF = !pair.second;  // If coarse tracking was bad don't make KF.
    bool forceKF = false;
    if (!std::isfinite((double)tres[0]) || !std::isfinite((double)tres[1]) || !std::isfinite((double)tres[2]) ||
        !std::isfinite((double)tres[3]))
    {
      if (setting_useIMU)
      {
        // If completely Nan, don't force noKF!
        forceNoKF = false;
        forceKF = true;  // actually we force a KF in that situation as there are no points to track.
      }
      else
      {
        printf("Initial Tracking failed: LOST!\n");
        isLost = true;
        return;
      }
    }

    double timeSinceLastKeyframe = fh->shell->timestamp - allKeyFramesHistory.back()->timestamp;

    bool needToMakeKF = false;
    if (setting_keyframesPerSecond > 0)
    {
      needToMakeKF = allFrameHistory.size() == 1 || (fh->shell->timestamp - allKeyFramesHistory.back()->timestamp) >
                                                        0.95f / setting_keyframesPerSecond;
    }
    else
    {
      Vec2 refToFh = AffLight::fromToVecExposure(coarseTracker->lastRef->ab_exposure, fh->ab_exposure,
                                                 coarseTracker->lastRef_aff_g2l, fh->shell->aff_g2l);

      needToMakeKF =
          allFrameHistory.size() == 1 ||
          setting_kfGlobalWeight * setting_maxShiftWeightT * sqrtf((double)tres[1]) / (wG[0] + hG[0]) +
                  setting_kfGlobalWeight * setting_maxShiftWeightR * sqrtf((double)tres[2]) / (wG[0] + hG[0]) +
                  setting_kfGlobalWeight * setting_maxShiftWeightRT * sqrtf((double)tres[3]) / (wG[0] + hG[0]) +
                  setting_kfGlobalWeight * setting_maxAffineWeight * fabs(logf((float)refToFh[0])) >
              1 ||
          2 * coarseTracker->firstCoarseRMSE < tres[0] ||
          (setting_maxTimeBetweenKeyframes > 0 && timeSinceLastKeyframe > setting_maxTimeBetweenKeyframes) || forceKF;

      if (needToMakeKF && !setting_debugout_runquiet)
      {
        std::cout << "Time since last keyframe: " << timeSinceLastKeyframe << std::endl;
      }
    }

    double transNorm = fh->shell->camToTrackingRef.translation().norm() * imuIntegration.getCoarseScale();
    if (imuIntegration.isCoarseInitialized() && transNorm < setting_forceNoKFTranslationThresh)
      if (setting_useIMU && imuIntegration.isCoarseInitialized() &&
          transNorm < setting_forceNoKFTranslationThresh)
      {
        forceNoKF = true;
      }

    if (forceNoKF)
    {
      std::cout << "Forcing NO KF!" << std::endl;
      needToMakeKF = false;
    }

    if (needToMakeKF)
    {
      int prevKFId = fh->shell->trackingRef->id;
      // Accurate in non-RT mode; in RT mode the makeKeyframe printout is correct.
      int framesBetweenKFs = fh->shell->id - prevKFId - 1;

      // Enforce setting_minFramesBetweenKeyframes.
      if (framesBetweenKFs < (int)setting_minFramesBetweenKeyframes)  // if integer value is smaller we just skip.
      {
        std::cout << "Skipping KF because of minFramesBetweenKeyframes." << std::endl;
        needToMakeKF = false;
      }
      else if (framesBetweenKFs < setting_minFramesBetweenKeyframes)  // Enforce it for non-integer values.
      {
        double fractionalPart = setting_minFramesBetweenKeyframes - (int)setting_minFramesBetweenKeyframes;
        framesBetweenKFsRest += fractionalPart;
        if (framesBetweenKFsRest >= 1.0)
        {
          std::cout << "Skipping KF because of minFramesBetweenKeyframes." << std::endl;
          needToMakeKF = false;
          framesBetweenKFsRest--;
        }
      }
    }

    if (setting_useIMU)
    {
      imuIntegration.finishCoarseTracking(*(fh->shell), needToMakeKF);
    }

    if (needToMakeKF && setting_useIMU && linearizeOperation)
    {
      imuIntegration.setGTData(gtData, fh->shell->id);
    }

    for (IOWrap::Output3DWrapper* ow : outputWrapper)
    {
      ow->publishCamPose(fh->shell, &Hcalib);
    }

    const int viewerActiveCams = isNuc ? 1 : std::min((int)setting_numCams, (int)fh->numCameras);
    if (viewerActiveCams != lastActiveCams_ || isNuc != lastIsNuc_)
    {
      for (IOWrap::Output3DWrapper* ow : outputWrapper)
        ow->setActiveCamCount(viewerActiveCams);
      lastActiveCams_ = viewerActiveCams;
      lastIsNuc_ = isNuc;
    }

    FrameHessian* lastRefFH = coarseTracker->lastRef;
    if (lastRefFH != nullptr && lastRefFH->shell != nullptr && fh->shell != nullptr)
    {
      SE3 lastFramePoseW = lastRefFH->shell->camToWorld;
      SE3 currentFramePoseW = fh->shell->camToWorld;
      SE3 lastFrameToCurrent = lastFramePoseW.inverse() * currentFramePoseW;
      relativePose = lastFrameToCurrent;
    }

    lock.unlock();

    deliverTrackedFrame(fh, needToMakeKF);

    metricGate_.announceOnce();

    return;
  }
}

void FullSystem::deliverTrackedFrame(FrameHessian* fh, bool needKF)
{
  // needKF and actual keyframe creation can disagree (e.g. the second tracked frame).

  bool alreadyPreparedKF = setting_useIMU && imuIntegration.getPreparedKeyframe() != -1 && !linearizeOperation;

  if (!setting_debugout_runquiet)
  {
    std::cout << "Frame history size: " << allFrameHistory.size() << std::endl;
  }

  if ((needKF || (!secondKeyframeDone && !linearizeOperation)) && setting_useIMU && !alreadyPreparedKF)
  {
    // Frame will become a KF: not marginalized in addIMUData; resets BA preintegration.
    if (!setting_debugout_runquiet)
    {
      std::cout << "Preparing keyframe: " << fh->shell->id << std::endl;
    }
    imuIntegration.prepareKeyframe(fh->shell->id);

    if (!needKF)
    {
      secondKeyframeDone = true;
    }
  }
  else
  {
    if (!setting_debugout_runquiet)
    {
      std::cout << "Creating a non-keyframe: " << fh->shell->id << std::endl;
    }
  }

  if (linearizeOperation)
  {
    if (goStepByStep && lastRefStopID != coarseTracker->refFrameID)
    {
      MinimalImageF3 img(wG[0], hG[0], fh->dI[RGB]);
      IOWrap::displayImage("frameToTrack", &img);
      while (true)
      {
        char k = IOWrap::waitKey(0);
        if (k == ' ')
          break;
        handleKey(k);
      }
      lastRefStopID = coarseTracker->refFrameID;
    }
    else
      handleKey(IOWrap::waitKey(1));

    if (needKF)
    {
      if (setting_useIMU)
      {
        imuIntegration.keyframeCreated(fh->shell->id);
      }
      makeKeyFrame(fh);
    }
    else
      makeNonKeyFrame(fh);
  }
  else
  {
    boost::unique_lock<boost::mutex> lock(trackMapSyncMutex);
    unmappedTrackedFrames.push_back(fh);

    // If the prepared KF is still in the queue right now the current frame will become a KF instead.
    if (alreadyPreparedKF && !imuIntegration.isPreparedKFCreated())
    {
      imuIntegration.prepareKeyframe(fh->shell->id);
      needKF = true;
    }

    if (setting_useIMU)
    {
      if (needKF)
        needNewKFAfter = imuIntegration.getPreparedKeyframe();
    }
    else
    {
      if (needKF)
        needNewKFAfter = fh->shell->trackingRef->id;
    }
    trackedFrameSignal.notify_all();

    while (coarseTracker_forNewKF->refFrameID == -1 && coarseTracker->refFrameID == -1)
    {
      mappedFrameSignal.wait(lock);
    }

    lock.unlock();
  }
}

void FullSystem::applyStereoResult(const StereoResult& res)
{
  boost::unique_lock<boost::mutex> lock(mapMutex);
  FrameHessian* fh = nullptr;
  for (FrameHessian* F : frameHessians)
  {
    if (F->shell && F->shell->id == res.frameId)
    {
      fh = F;
      break;
    }
  }

  if (!fh || fh->flaggedForMarginalization)
  {
    std::cerr << "[applyStereoResult] skip: frame not in window or marginalized (id=" << res.frameId << ")\n";
    return;
  }
  stereoSeeds_.apply(fh, res, frameHessians);
}

void FullSystem::pumpStereoResults()
{
  StereoResult res;
  while (stereoMatcher_.popAnyResult(res))
    applyStereoResult(res);
}

void FullSystem::mappingLoop()
{
  boost::unique_lock<boost::mutex> lock(trackMapSyncMutex);

  while (runMapping)
  {
    lock.unlock();
    pumpStereoResults();
    lock.lock();

    while (unmappedTrackedFrames.size() == 0)
    {
      trackedFrameSignal.wait(lock);
      if (!runMapping)
        return;
    }

    FrameHessian* fh = unmappedTrackedFrames.front();
    unmappedTrackedFrames.pop_front();

    if (!setting_debugout_runquiet)
    {
      std::cout << "Current mapping id: " << fh->shell->id << " create KF after: " << needNewKFAfter << std::endl;
    }

    // guaranteed to make a KF for the very first two tracked frames.
    if (allKeyFramesHistory.size() <= 2)
    {
      if (setting_useIMU)
      {
        imuIntegration.keyframeCreated(fh->shell->id);
      }

      lock.unlock();
      makeKeyFrame(fh);
      lock.lock();
      mappedFrameSignal.notify_all();
      continue;
    }

    if (unmappedTrackedFrames.size() > 3)
    {
      needToKetchupMapping = true;
    }

    if (unmappedTrackedFrames.size() > 0)  // if there are other frames to track, do that first.
    {
      if (setting_useIMU && needNewKFAfter == fh->shell->id)
      {
        if (!dso::setting_debugout_runquiet)
        {
          std::cout << "WARNING: Prepared keyframe got skipped!" << std::endl;
        }
        imuIntegration.skipPreparedKeyframe();
      }

      lock.unlock();
      makeNonKeyFrame(fh);
      lock.lock();

      if (needToKetchupMapping && unmappedTrackedFrames.size() > 0)
      {
        FrameHessian* fh = unmappedTrackedFrames.front();
        unmappedTrackedFrames.pop_front();
        {
          boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
          assert(fh->shell->trackingRef != 0);
          fh->shell->camToWorld = fh->shell->trackingRef->camToWorld * fh->shell->camToTrackingRef;
          fh->setEvalPT_scaled(fh->shell->camToWorld.inverse(), fh->shell->aff_g2l);
        }
        delete fh;
      }
    }
    else
    {
      // Release a prepared keyframe whose reference swap never happened; otherwise no keyframe is ever created again.
      constexpr int kMaxFramesPastPreparedKF = 10;
      if (setting_useIMU && needNewKFAfter >= 0 &&
          fh->shell->id > needNewKFAfter + kMaxFramesPastPreparedKF)
      {
        imuIntegration.skipPreparedKeyframe();
        needNewKFAfter = -1;
      }

      bool createKF = setting_useIMU ? needNewKFAfter == fh->shell->id
                                     : needNewKFAfter >= frameHessians.back()->shell->id;
      if (setting_realTimeMaxKF || createKF)
      {
        if (setting_useIMU)
        {
          imuIntegration.keyframeCreated(fh->shell->id);
        }

        lock.unlock();
        makeKeyFrame(fh);  // Only make Keyframe in this case.
        needToKetchupMapping = false;
        lock.lock();
      }
      else
      {
        lock.unlock();
        makeNonKeyFrame(fh);
        lock.lock();
      }
    }
    mappedFrameSignal.notify_all();
  }
  printf("MAPPING FINISHED!\n");
}

void FullSystem::blockUntilMappingIsFinished()
{
  boost::unique_lock<boost::mutex> lock(trackMapSyncMutex);
  runMapping = false;
  trackedFrameSignal.notify_all();
  lock.unlock();

  mappingThread.join();
}

void FullSystem::makeNonKeyFrame(FrameHessian* fh)
{
  // needs to be set by mapping thread. no lock required since we are in mapping thread.
  {
    boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
    assert(fh->shell->trackingRef != 0);
    fh->shell->camToWorld = fh->shell->trackingRef->camToWorld * fh->shell->camToTrackingRef;
    fh->setEvalPT_scaled(fh->shell->camToWorld.inverse(), fh->shell->aff_g2l);
  }

  traceNewCoarsePerCam(fh);
  delete fh;
}

void FullSystem::makeKeyFrame(FrameHessian* fh)
{
  static double lastRequestTime = 0;
  double currentTime = fh->shell->timestamp;

  if (setting_isTwoCameraMode() && hasRgbThermalImages(fh))
  {
    StereoJob job;
    job.frameId = fh->shell->id;
    job.timestamp = fh->shell->timestamp;

    job.rgbMono8 = fh->cv_color_imgs[RGB].clone();
    job.thmMono8 = fh->cv_color_imgs[THERMAL].clone();
    job.model = (setting_cameraMode == MODE_RGB_STEREO) ? "roma_rgb" : "roma";

    stereoMatcher_.enqueue(std::move(job));

    lastRequestTime = currentTime;
  }

  // needs to be set by mapping thread
  {
    boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
    assert(fh->shell->trackingRef != 0);
    fh->shell->camToWorld = fh->shell->trackingRef->camToWorld * fh->shell->camToTrackingRef;
    fh->setEvalPT_scaled(fh->shell->camToWorld.inverse(), fh->shell->aff_g2l);

    int prevKFId = fh->shell->trackingRef->id;
    int framesBetweenKFs = fh->shell->id - prevKFId - 1;
    if (!setting_debugout_runquiet)
    {
      std::cout << "Frames between KFs: " << framesBetweenKFs << std::endl;
    }
  }

  traceNewCoarsePerCam(fh);

  boost::unique_lock<boost::mutex> lock(mapMutex);

  flagFramesForMarginalization(fh);

  fh->idx = frameHessians.size();
  frameHessians.push_back(fh);
  fh->frameID = allKeyFramesHistory.size();
  fh->shell->keyframeId = fh->frameID;
  allKeyFramesHistory.push_back(fh->shell);

  ef->insertFrame(fh, &Hcalib);

  setPrecalcValues();

  int numFwdResAdde = 0;
  for (FrameHessian* hostFrame : frameHessians)  // host, target
  {
    if (hostFrame == fh)
      continue;
    for (PointHessian* ph : hostFrame->pointHessians)
    {
      if (ph->cam_id >= hostFrame->numCameras || ph->cam_id >= fh->numCameras)
        continue;

      PointFrameResidual* r = new PointFrameResidual(ph, hostFrame, fh);

      r->setState(ResState::IN);
      ph->residuals.push_back(r);
      ef->insertResidual(r);
      ph->lastResiduals[1] = ph->lastResiduals[0];
      ph->lastResiduals[0] = std::pair<PointFrameResidual*, ResState>(r, ResState::IN);
      numFwdResAdde += 1;
    }
  }

  // Created before any matcher work, so ordinary points do not depend on stereo result timing.
  const bool monoTracesAllowedHere =
      !(setting_isTwoCameraMode() && (!metricGate_.ready()) && fh->shell &&
        fh->shell->keyframeId >= 0 && fh->shell->keyframeId < setting_nInitKFs) ||
      setting_bootMonoTraces;
  if (setting_asyncMonoPipeline && monoTracesAllowedHere)
  {
    makeNewTracesPerCam(fh, 0);
  }

  // Apply stereo seeds before activation so early scale is metric.
  // Only the first mapping keyframe (history size 2) waits for the matcher.
  const int kWaitKFs = 2;
  const bool depthOnlyBoot = setting_isTwoCameraMode() && (!metricGate_.ready()) && fh && fh->shell &&
                             (fh->shell->keyframeId >= 0) && (fh->shell->keyframeId < setting_nInitKFs);
  const int kWaitMs = depthOnlyBoot ? 600 : 150;  // longer wait during depth-only boot avoids monocular seeds

  if (setting_isTwoCameraMode() && fh->shell)
  {
    StereoResult sr;
    const bool doWait = ((int)allKeyFramesHistory.size() <= kWaitKFs);

    bool got = stereoMatcher_.popResultForFrame(fh->shell->id, sr);
    if (!got && doWait)
    {
      auto tEnd = std::chrono::steady_clock::now() + std::chrono::milliseconds(kWaitMs);
      while (!got && std::chrono::steady_clock::now() < tEnd)
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        got = stereoMatcher_.popResultForFrame(fh->shell->id, sr);
      }
    }

    if (got)
    {
      stereoSeeds_.apply(fh, sr, frameHessians);
    }
    else if (doWait)
    {
      std::cout << "[StereoSync] KF " << fh->shell->id << " no stereo result within " << kWaitMs
                << "ms; proceeding monocular for this KF.\n";
    }
  }

  activatePointsMT();
  ef->makeIDX();

  if (setting_useGTSAMIntegration)
  {
    // Adds new keyframe to the BA graph, together with matching factors (e.g. IMUFactors).
    baIntegration->addKeyframeToBA(fh->shell->id, fh->shell->camToWorld, ef->frames);
  }

  fh->frameEnergyTH = frameHessians.back()->frameEnergyTH;
  float rmse = optimize(setting_maxOptIterations);

  if (allKeyFramesHistory.size() <= 4)
  {
    if (allKeyFramesHistory.size() == 2 &&
        rmse > 20 * benchmark_initializerSlackFactor)
    {
      std::cout << "I THINK INITIALIZATION FAILED! Resetting."
                << "allKeyFramesHistory.size(): " << allKeyFramesHistory.size() << " rmse: " << rmse << std::endl;
      initFailed = true;
    }

    if (allKeyFramesHistory.size() == 3 && rmse > 13 * benchmark_initializerSlackFactor)
    {
      std::cout << "I THINK INITIALIZATION FAILED! Resetting."
                << "allKeyFramesHistory.size(): " << allKeyFramesHistory.size() << " rmse: " << rmse << std::endl;
      initFailed = true;
    }

    if (allKeyFramesHistory.size() == 4 && rmse > 9 * benchmark_initializerSlackFactor)
    {
      std::cout << "I THINK INITIALIZATION FAILED! Resetting."
                << "allKeyFramesHistory.size(): " << allKeyFramesHistory.size() << " rmse: " << rmse << std::endl;
      initFailed = true;
    }
  }

  removeOutliers();

  if (setting_useIMU)
  {
    imuIntegration.postOptimization(fh->shell->id);
  }

  bool imuReady = false;
  {
    boost::unique_lock<boost::mutex> crlock(coarseTrackerSwapMutex);

    if (setting_useIMU)
    {
      imuReady = imuIntegration.finishKeyframeOptimization(fh->shell->id);
    }

    coarseTracker_forNewKF->makeK(&Hcalib);

    coarseTracker_forNewKF->setCoarseTrackingRef(frameHessians);

    // Separate buffer, so the coarse tracking reference is untouched.
    coarseTracker_forNewKF->buildVizDepthMap(frameHessians, fh->numCameras);
    coarseTracker_forNewKF->debugPlotIDepthMapPerCam(&minIdJetVisTracker, &maxIdJetVisTracker, outputWrapper,
                                                       fh->numCameras);
  }

  debugPlot("post Optimize");

  for (auto* ow : outputWrapper)
  {
    if (imuReady && !imuUsedBefore)
    {
      // First time after IMU init: the published scale is now useful.
      ow->publishSystemStatus(dmvio::VISUAL_INERTIAL);
    }
    ow->publishTransformDSOToIMU(imuIntegration.getTransformDSOToIMU());
  }

  imuUsedBefore = imuReady;

  flagPointsForRemoval();
  ef->dropPointsF();
  getNullspaces(ef->lastNullspaces_pose, ef->lastNullspaces_scale, ef->lastNullspaces_affA, ef->lastNullspaces_affB);
  ef->marginalizePointsF();

  std::vector<float> depthMapVec;
  std::vector<float> depthPerPixel(wG[0] * hG[0], -1.f);

  bool stereoStatus = hasRgbThermalImages(fh);

  // With setting_asyncMonoPipeline these points were created earlier in this function.
  if (!setting_asyncMonoPipeline && (!depthOnlyBoot || setting_bootMonoTraces))
  {
    makeNewTracesPerCam(fh, 0);
  }

  for (IOWrap::Output3DWrapper* ow : outputWrapper)
  {
    ow->publishGraph(ef->connectivityMap);
    ow->publishKeyframes(frameHessians, stereoStatus, &Hcalib, fh->numCameras);
  }

  for (unsigned int i = 0; i < frameHessians.size(); i++)
    if (frameHessians[i]->flaggedForMarginalization)
    {
      marginalizeFrame(frameHessians[i]);
      i = 0;
      if (setting_useGTSAMIntegration)
      {
        baIntegration->updateBAOrdering(ef->frames);
      }
    }

  if (setting_useGTSAMIntegration)
  {
    baIntegration->updateBAValues(ef->frames);
  }

  if (setting_useIMU)
  {
    imuIntegration.finishKeyframeOperations(fh->shell->id);
  }
}

void FullSystem::initializeFromInitializerPerCam(FrameHessian* newFrame)
{
  boost::unique_lock<boost::mutex> lock(mapMutex);
  const int numActiveCams = newFrame->numCameras;

  FrameHessian* firstFrame = coarseInitializer->firstFrame;

  firstFrame->idx = frameHessians.size();
  frameHessians.push_back(firstFrame);
  firstFrame->frameID = allKeyFramesHistory.size();
  allKeyFramesHistory.push_back(firstFrame->shell);

  ef->insertFrame(firstFrame, &Hcalib);
  setPrecalcValues();

  baIntegration->addFirstBAFrame(firstFrame->shell->id);

  firstFrame->pointHessians.reserve(wG[0] * hG[0] * 0.2f * numActiveCams);
  firstFrame->pointHessiansMarginalized.reserve(wG[0] * hG[0] * 0.2f * numActiveCams);
  firstFrame->pointHessiansOut.reserve(wG[0] * hG[0] * 0.2f * numActiveCams);

  int numPointsTotal = 0;
  for (int cam_id = 0; cam_id < numActiveCams; cam_id++)
  {
    numPointsTotal += coarseInitializer->numPoints_cam[cam_id][0];
  }

  float sumID = 1e-5, numID = 1e-5;

  double sumFirst = 0.0;
  double sumSecond = 0.0;

  float rescaleFactor = 1;
  SE3 firstToNew = coarseInitializer->thisToNext;

  for (int cam_id = 0; cam_id < numActiveCams; cam_id++)
  {
    for (int i = 0; i < coarseInitializer->numPoints_cam[cam_id][0]; i++)
    {
      sumID += coarseInitializer->points_cam[cam_id][0][i].iR;
      numID++;
    }
  }

  initDone_initializer = true;

  for (int cam_id = 0; cam_id < numActiveCams; cam_id++)
  {
    float keepPercentage = setting_desiredPointDensity / coarseInitializer->numPoints_cam[cam_id][0];

    if (!setting_debugout_runquiet)
      printf("Initialization: keep %.1f%% (need %d, have %d)!\n", 100 * keepPercentage,
             (int)(setting_desiredPointDensity), numPointsTotal);

    for (int i = 0; i < coarseInitializer->numPoints_cam[cam_id][0]; i++)
    {
      Pnt* point = coarseInitializer->points_cam[cam_id][0] + i;

      ImmaturePoint* pt =
          new ImmaturePoint(point->u + 0.5f, point->v + 0.5f, firstFrame, point->my_type, &Hcalib, cam_id);

      if (setting_isTwoCameraMode() && std::isfinite(point->idepth_matched) &&
          std::fabs(point->idepth_matched) > 0.f)
      {
        const float idepthStereo = std::fabs(point->idepth_matched);
        float depth = 1 / idepthStereo;
        float unc = 0.2f;  // 20% uncertainty
        pt->idepth_min = 1.0f / (depth * (1.0f + unc));
        pt->idepth_max = 1.0f / (depth * (1.0f - unc));

        if (!std::isfinite(pt->energyTH))
        {
          delete pt;
          continue;
        }

        PointHessian* ph = new PointHessian(pt, &Hcalib);
        delete pt;
        if (!std::isfinite(ph->energyTH))
        {
          delete ph;
          continue;
        }

        ph->setIdepthScaled(idepthStereo);
        ph->setIdepthZero(idepthStereo);

        // Keep the initializer's signed depth: +id anchor prior, -id seed-only (as in StereoSeedInjector).
        ph->idepth_matched = point->idepth_matched;

        // Only +idepth_matched represents an anchor-quality depth prior.
        const bool isAnchorPrior = (point->idepth_matched > 0.f);
        ph->hasDepthPrior = isAnchorPrior;
        ph->hasMetricScale = isAnchorPrior;

        ph->setPointStatus(PointHessian::ACTIVE);
        firstFrame->pointHessians.push_back(ph);
        ef->insertPoint(ph);
      }
      else
      {
        // Fallback: no stereo depth at all.

        if (!std::isfinite(pt->energyTH))
        {
          delete pt;
          continue;
        }

        pt->idepth_max = pt->idepth_min = 1;
        PointHessian* ph = new PointHessian(pt, &Hcalib);
        delete pt;
        if (!std::isfinite(ph->energyTH))
        {
          delete ph;
          continue;
        }

        ph->setIdepthScaled(point->iR * rescaleFactor);  // set idepth and idepth_scaled
        ph->setIdepthZero(ph->idepth);
        ph->hasDepthPrior = false;
        ph->hasMetricScale = false;

        ph->setPointStatus(PointHessian::ACTIVE);
        firstFrame->pointHessians.push_back(ph);
        ef->insertPoint(ph);
      }
    }
  }

  // really no lock required, as we are initializing.
  {
    boost::unique_lock<boost::mutex> crlock(shellPoseMutex);
    firstFrame->shell->camToWorld = firstPose;
    firstFrame->shell->aff_g2l = AffLight(0, 0);
    firstFrame->setEvalPT_scaled(firstFrame->shell->camToWorld.inverse(), firstFrame->shell->aff_g2l);
    firstFrame->shell->trackingRef = 0;
    firstFrame->shell->camToTrackingRef = SE3();
    firstFrame->shell->keyframeId = 0;

    newFrame->shell->camToWorld = firstPose * firstToNew.inverse();
    newFrame->shell->aff_g2l = AffLight(0, 0);
    newFrame->setEvalPT_scaled(newFrame->shell->camToWorld.inverse(), newFrame->shell->aff_g2l);
    newFrame->shell->trackingRef = firstFrame->shell;
    newFrame->shell->camToTrackingRef = firstToNew.inverse();
  }

  imuIntegration.finishCoarseTracking(*(newFrame->shell), true);  // pose, will become KF

  initialized = true;
  printf("INITIALIZE FROM INITIALIZER (%d pts)!\n", (int)firstFrame->pointHessians.size());
}

void FullSystem::makeNewTracesPerCam(FrameHessian* newFrame, float* gtDepth)
{
  const int numActiveCams = newFrame ? newFrame->numCameras : 0;
  if (numActiveCams < 1)
    return;

  SE3 relativePose;
  if (frameHessians.size() > 1)
  {
    FrameHessian* prevFrame = frameHessians[frameHessians.size() - 2];
    relativePose = newFrame->PRE_worldToCam * prevFrame->PRE_camToWorld;
  }

  for (int cam_id = 0; cam_id < numActiveCams; ++cam_id)
    if (ps(cam_id))
      ps(cam_id)->allowFast = true;

  static int s_dumpId = 0;
  const std::string baseName = "MotionField/" + std::to_string(s_dumpId);

  int sumNumPts = 0;
  std::vector<int> numPts(numActiveCams, 0);
  for (int cam_id = 0; cam_id < numActiveCams; ++cam_id)
  {
    if (!ps(cam_id))
      continue;
    if (newFrame->cv_color_imgs.size() <= (size_t)cam_id)
      continue;
    if (newFrame->cv_color_imgs[cam_id].empty())
      continue;

    std::fill(selectionMapVec[cam_id], selectionMapVec[cam_id] + wG[0] * hG[0], 0.f);
    cv::Mat imageOut = newFrame->cv_color_imgs[cam_id].clone();
    numPts[cam_id] =
        ps(cam_id)->makePerCamMaps(newFrame, selectionMapVec[cam_id], setting_desiredImmatureDensity, cam_id,
                                     /*motionGuidedSelect=*/true, imageOut, relativePose,
                                     /*recursionsLeft=*/1,
                                     /*plot=*/false,
                                     /*thFactor=*/1.0f, baseName);
    sumNumPts += numPts[cam_id];
  }

  ++s_dumpId;

  spectralWeights_.computeSparseWeightsForSelectedPoints(newFrame, selectionMapVec);

  newFrame->pointHessians.reserve((int)(sumNumPts * 1.2f));
  newFrame->pointHessiansMarginalized.reserve((int)(sumNumPts * 1.2f));
  newFrame->pointHessiansOut.reserve((int)(sumNumPts * 1.2f));

  for (int cam_id = 0; cam_id < numActiveCams; ++cam_id)
  {
    for (int y = patternPadding + 1; y < hG[0] - patternPadding - 2; ++y)
    {
      for (int x = patternPadding + 1; x < wG[0] - patternPadding - 2; ++x)
      {
        const int idx = x + y * wG[0];
        const float w = selectionMapVec[cam_id][idx];
        if (w == 0.f)
          continue;

        ImmaturePoint* impt = new ImmaturePoint(x, y, newFrame, w, &Hcalib, cam_id);
        if (!std::isfinite(impt->energyTH))
        {
          delete impt;
          continue;
        }
        newFrame->immaturePoints.push_back(impt);
      }
    }
  }
}

void FullSystem::setPrecalcValues()
{
  for (FrameHessian* fh : frameHessians)
  {
    fh->targetPrecalc.resize(frameHessians.size());
    for (unsigned int i = 0; i < frameHessians.size(); i++)
      fh->targetPrecalc[i].set(fh, frameHessians[i], &Hcalib);
  }

  ef->setDeltaF(&Hcalib);
}

}  // namespace dso
