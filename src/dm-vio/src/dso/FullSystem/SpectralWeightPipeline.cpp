#include "FullSystem/SpectralWeightPipeline.h"

#include <algorithm>
#include <cmath>
#include <memory>

#include <opencv2/opencv.hpp>

#include "FullSystem/EWGEstimator.h"
#include "FullSystem/HessianBlocks.h"
#include "util/FrameShell.h"
#include "util/globalCalib.h"
#include "util/settings.h"

namespace dso
{

namespace
{
float srwMeanPositiveFinite(const std::vector<float>& weights)
{
  double sum = 0.0;
  int n = 0;
  for (float w : weights)
  {
    if (std::isfinite(w) && w > 0.0f)
    {
      sum += w;
      ++n;
    }
  }
  return n > 0 ? static_cast<float>(sum / n) : 0.0f;
}
}  // namespace

SpectralWeightPipeline::SpectralWeightPipeline()
{
  EWGEstimatorConfig ewgCfg;
  ewgCfg.numSamples = setting_ewgNumSamples;
  ewgCfg.percentile = setting_ewgPercentile;
  ewgCfg.border = setting_ewgBorder;
  ewgCfg.cell = setting_ewgCell;
  ewgCfg.minDistPx = setting_ewgMinDistPx;
  ewgCfg.satThreshBits = setting_ewgSatThreshBits;
  ewgCfg.gradThrRatio = setting_ewgGradThrRatio;
  ewgCfg.entropyWin = setting_ewgEntropyWin;
  ewgCfg.entropyQbitsRgb = setting_ewgEntropyQbitsRgb;
  ewgCfg.entropyQbitsThm = setting_ewgEntropyQbitsThm;
  ewgCfg.hnrSensorBitsRgb = setting_ewgHnrSensorBitsRgb;
  ewgCfg.hnrSensorBitsThm = setting_ewgHnrSensorBitsThm;
  ewgCfg.hnrKappa = setting_ewgHnrKappa;
  ewgCfg.gradScalePow2Rgb = setting_ewgGradScalePow2Rgb;
  ewgCfg.gradScalePow2Thm = setting_ewgGradScalePow2Thm;
  ewgCfg.clampNegativeToZero = setting_ewgClampNegative;
  ewgCfg.normalizeWeights = setting_ewgNormalizeWeights;
  estimator_ = std::make_unique<EWGEstimator>(ewgCfg);
}

SpectralWeightPipeline::~SpectralWeightPipeline() = default;

void SpectralWeightPipeline::prepareFrame(FrameHessian* fh)
{
  if (!fh || !estimator_)
    return;
  fh->publishEwgWeightPyramid(nullptr);
  fh->ewgRgbModalityWeight = 1.0f;
  fh->ewgThmModalityWeight = 1.0f;
  fh->ewgHnrRgb = 0.0f;
  fh->ewgHnrThm = 0.0f;

  if (!setting_useEwgWeight)
  {
    return;
  }
  if (setting_cameraMode != MODE_ODD_EYE)
  {
    return;
  }
  if ((int)fh->cv_color_imgs.size() <= THERMAL)
  {
    return;
  }
  if (fh->cv_color_imgs[RGB].empty() || fh->cv_color_imgs[THERMAL].empty())
  {
    return;
  }

  const cv::Mat& rgb_src = fh->cv_color_imgs[RGB];
  cv::Mat thm_src = ((int)fh->cv_imgs.size() > THERMAL) ? fh->cv_imgs[THERMAL] : cv::Mat();
  if (!(rgb_src.type() == CV_8UC3 || rgb_src.type() == CV_8U))
  {
    return;
  }

  if (thm_src.type() != CV_16U)
  {
    return;
  }

  // Dense EWG maps are deferred (per-pixel entropy is expensive); sparse weights come later.
  return;

  cv::Mat rgbBgr8 = rgb_src;
  if (rgb_src.type() == CV_8U)
    cv::cvtColor(rgb_src, rgbBgr8, cv::COLOR_GRAY2BGR);

  EWGResult res = estimator_->compute(rgbBgr8, thm_src);
  if (!res.valid)
  {
    return;
  }

  fh->ewgRgbModalityWeight = std::max(0.0f, res.rgb.modalityWeight);
  fh->ewgThmModalityWeight = std::max(0.0f, res.thermal.modalityWeight);
  fh->ewgHnrRgb = res.rgb.hnr;
  fh->ewgHnrThm = res.thermal.hnr;

  // Published only once complete.
  auto pyramid = std::make_unique<FrameHessian::EwgWeightPyramid>(std::max(0, fh->numCameras));

  auto buildWeightPyramid = [&](int cam_id, const cv::Mat& lvl0)
  {
    if (cam_id < 0 || cam_id >= fh->numCameras || lvl0.empty())
      return;
    std::vector<cv::Mat>& camPyr = (*pyramid)[cam_id];
    camPyr.resize(pyrLevelsUsed);
    for (int lvl = 0; lvl < pyrLevelsUsed; ++lvl)
    {
      const cv::Size targetSize(wG_cam[cam_id][lvl], hG_cam[cam_id][lvl]);
      if (targetSize.width <= 0 || targetSize.height <= 0)
        continue;
      if (lvl == 0 && lvl0.size() == targetSize)
        camPyr[lvl] = lvl0;
      else
        cv::resize(lvl == 0 ? lvl0 : camPyr[lvl - 1],
                   camPyr[lvl],
                   targetSize,
                   0.0,
                   0.0,
                   cv::INTER_AREA);
    }
  };

  buildWeightPyramid(RGB, estimator_->computeRgbWeightMap(rgbBgr8));
  buildWeightPyramid(THERMAL, estimator_->computeThmWeightMap(thm_src));

  fh->publishEwgWeightPyramid(std::move(pyramid));
}

void SpectralWeightPipeline::computeSparseWeightsForSelectedPoints(
    FrameHessian* fh, const std::vector<float*>& selectionMapVec)
{
  if (!fh || !estimator_)
    return;
  if (!setting_useEwgWeight)
    return;
  if (setting_cameraMode != MODE_ODD_EYE || fh->numCameras <= THERMAL)
    return;
  if ((int)fh->cv_color_imgs.size() <= THERMAL || fh->cv_color_imgs[RGB].empty() || fh->cv_color_imgs[THERMAL].empty())
    return;

  const cv::Mat& rgb_src = fh->cv_color_imgs[RGB];
  const cv::Mat thm_src = ((int)fh->cv_imgs.size() > THERMAL) ? fh->cv_imgs[THERMAL] : cv::Mat();
  if (!(rgb_src.type() == CV_8UC3 || rgb_src.type() == CV_8U) || thm_src.type() != CV_16U)
    return;

  cv::Mat rgbBgr8 = rgb_src;
  if (rgb_src.type() == CV_8U)
    cv::cvtColor(rgb_src, rgbBgr8, cv::COLOR_GRAY2BGR);

  std::vector<std::vector<cv::Point>> centerPts(fh->numCameras);
  std::vector<std::vector<cv::Point>> patchPts(fh->numCameras);
  for (int cam_id = 0; cam_id < fh->numCameras; ++cam_id)
  {
    if (cam_id >= (int)selectionMapVec.size() || !selectionMapVec[cam_id])
      continue;

    centerPts[cam_id].reserve(setting_desiredImmatureDensity);
    patchPts[cam_id].reserve(setting_desiredImmatureDensity * patternNum);
    for (int y = patternPadding + 1; y < hG[0] - patternPadding - 2; ++y)
      for (int x = patternPadding + 1; x < wG[0] - patternPadding - 2; ++x)
      {
        const int idx = x + y * wG[0];
        if (selectionMapVec[cam_id][idx] == 0.0f)
          continue;

        centerPts[cam_id].push_back({x, y});
        for (int k = 0; k < patternNum; ++k)
        {
          const int px = x + patternP[k][0];
          const int py = y + patternP[k][1];
          if (px >= 0 && py >= 0 && px < wG[0] && py < hG[0])
            patchPts[cam_id].push_back({px, py});
        }
      }
  }

  std::vector<std::vector<float>> patchWeights(fh->numCameras);

  // Built unconditionally: HNR is published even for a camera with no selected points.
  const EWGEstimator::ModalityPreprocess rgbPrep = estimator_->prepareRgb(rgbBgr8);
  const EWGEstimator::ModalityPreprocess thmPrep = estimator_->prepareThm(thm_src);

  if (!centerPts[RGB].empty())
  {
    patchWeights[RGB] = estimator_->computeRgbWeights(rgbPrep, patchPts[RGB]);
  }
  if (!centerPts[THERMAL].empty())
  {
    patchWeights[THERMAL] = estimator_->computeThmWeights(thmPrep, patchPts[THERMAL]);
  }

  fh->ewgRgbModalityWeight = srwMeanPositiveFinite(patchWeights[RGB]);
  fh->ewgThmModalityWeight = srwMeanPositiveFinite(patchWeights[THERMAL]);
  fh->ewgHnrRgb = rgbPrep.hnr;
  fh->ewgHnrThm = thmPrep.hnr;

  // The tracking thread may still read the old weights, so build aside and publish at the end.
  auto pyramid = std::make_unique<FrameHessian::EwgWeightPyramid>(std::max(0, fh->numCameras));

  auto buildSparsePyramid = [&](int cam_id)
  {
    if (cam_id < 0 || cam_id >= fh->numCameras)
      return;

    cv::Mat lvl0(hG[0], wG[0], CV_32F, cv::Scalar(1.0f));
    const size_t n = std::min(patchPts[cam_id].size(), patchWeights[cam_id].size());
    for (size_t i = 0; i < n; ++i)
    {
      const cv::Point& p = patchPts[cam_id][i];
      const float w = patchWeights[cam_id][i];
      if (p.x < 0 || p.y < 0 || p.x >= lvl0.cols || p.y >= lvl0.rows)
        continue;
      lvl0.at<float>(p.y, p.x) = (std::isfinite(w) && w >= 0.0f) ? w : 1.0f;
    }

    std::vector<cv::Mat>& camPyr = (*pyramid)[cam_id];
    camPyr.resize(pyrLevelsUsed);
    for (int lvl = 0; lvl < pyrLevelsUsed; ++lvl)
    {
      const cv::Size targetSize(wG_cam[cam_id][lvl], hG_cam[cam_id][lvl]);
      if (targetSize.width <= 0 || targetSize.height <= 0)
        continue;
      if (lvl == 0)
        camPyr[lvl] = lvl0;
      else
        cv::resize(camPyr[lvl - 1], camPyr[lvl], targetSize, 0.0, 0.0, cv::INTER_AREA);
    }
  };

  buildSparsePyramid(RGB);
  buildSparsePyramid(THERMAL);

  fh->publishEwgWeightPyramid(std::move(pyramid));
}

}
