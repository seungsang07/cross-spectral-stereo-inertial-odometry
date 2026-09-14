#include "CrossSpectralMatchSelector.h"
#include <cmath>
#include <algorithm>
#include <opencv2/imgproc.hpp> 

namespace dso
{

CrossSpectralMatchSelector::CrossSpectralMatchSelector()
  : CrossSpectralMatchSelector(nullptr)
{
}

CrossSpectralMatchSelector::CrossSpectralMatchSelector(CalibHessian* HCalib)
  : HCalib_(HCalib)
{
}

CrossSpectralMatchSelector::MatchGradients CrossSpectralMatchSelector::computeMatchGradients(
    const cv::Mat& rgbF32,
    const cv::Mat& thmF32,
    const cv::Point2f& pRGB,
    const cv::Point2f& pTHM) const
{
    float gradThreshRGB = 10.0f;
    float gradThreshTHM = 10.0f;
    float angleThreshDeg = 30.0f;

    MatchGradients gi{};
    gi.valid = false;

    const int wRgb = rgbF32.cols;
    const int hRgb = rgbF32.rows;
    const int wThm = thmF32.cols;
    const int hThm = thmF32.rows;

    int xr = (int)std::lround(pRGB.x);
    int yr = (int)std::lround(pRGB.y);
    int xt = (int)std::lround(pTHM.x);
    int yt = (int)std::lround(pTHM.y);

    if (xr < 1 || xr >= wRgb-1 || yr < 1 || yr >= hRgb-1) return gi;
    if (xt < 1 || xt >= wThm-1 || yt < 1 || yt >= hThm-1) return gi;

    const float* rowRgb      = rgbF32.ptr<float>(yr);
    const float* rowRgb_up   = rgbF32.ptr<float>(yr-1);
    const float* rowRgb_down = rgbF32.ptr<float>(yr+1);

    gi.gxRgb  = 0.5f * (rowRgb[xr+1] - rowRgb[xr-1]);
    gi.gyRgb  = 0.5f * (rowRgb_down[xr] - rowRgb_up[xr]);
    gi.magRgb = std::sqrt(gi.gxRgb*gi.gxRgb + gi.gyRgb*gi.gyRgb);

    const float* rowThm      = thmF32.ptr<float>(yt);
    const float* rowThm_up   = thmF32.ptr<float>(yt-1);
    const float* rowThm_down = thmF32.ptr<float>(yt+1);

    gi.gxThm  = 0.5f * (rowThm[xt+1] - rowThm[xt-1]);
    gi.gyThm  = 0.5f * (rowThm_down[xt] - rowThm_up[xt]);
    gi.magThm = std::sqrt(gi.gxThm*gi.gxThm + gi.gyThm*gi.gyThm);

    // Scale Sobel-based thresholds to central-difference gradients.
    const float thrRgb = gradThreshRGB * 0.125f;
    const float thrThm = gradThreshTHM * 0.125f;

    if (gi.magRgb < thrRgb || gi.magThm < thrThm)
        return gi;

    const float denom = gi.magRgb * gi.magThm;
    if (denom < 1e-6f)
        return gi;

    float cosAng = (gi.gxRgb*gi.gxThm + gi.gyRgb*gi.gyThm) / denom;
    gi.cosAngleAbs = std::fabs(cosAng);

    const float cosMin =
        std::cos(angleThreshDeg * (float)M_PI / 180.0f);

    if (gi.cosAngleAbs < cosMin)
        return gi;

    gi.valid = true;
    return gi;
}

bool CrossSpectralMatchSelector::triangulateMatch(
    const cv::Point2f& pRGB,
    const cv::Point2f& pTHM,
    StereoTriangulation& tri) const
{
    tri = StereoTriangulation();
    if (!HCalib_) return false;

    if (setting_cameraMode == MODE_ODD_EYE &&
        std::fabs(pRGB.y - pTHM.y) > setting_maxYDiffPx * 4.0f)
        return false;

    const float fxRgb = HCalib_->fxl_cam(RGB);
    const float fyRgb = HCalib_->fyl_cam(RGB);
    const float cxRgb = HCalib_->cxl_cam(RGB);
    const float cyRgb = HCalib_->cyl_cam(RGB);

    const float fxThm = HCalib_->fxl_cam(THERMAL);
    const float fyThm = HCalib_->fyl_cam(THERMAL);
    const float cxThm = HCalib_->cxl_cam(THERMAL);
    const float cyThm = HCalib_->cyl_cam(THERMAL);

    if (!(fxRgb > 1e-6f && fyRgb > 1e-6f && fxThm > 1e-6f && fyThm > 1e-6f))
        return false;

    Eigen::Vector3f a((pRGB.x - cxRgb) / fxRgb, (pRGB.y - cyRgb) / fyRgb, 1.f);
    Eigen::Vector3f bearing_thm((pTHM.x - cxThm) / fxThm, (pTHM.y - cyThm) / fyThm, 1.f);
    a.normalize();
    bearing_thm.normalize();

    const SE3 T_rgb_thm = T_ref_cam[THERMAL];  // THM -> RGB
    const Eigen::Matrix3f R = T_rgb_thm.rotationMatrix().cast<float>();
    const Eigen::Vector3f t = T_rgb_thm.translation().cast<float>();

    Eigen::Vector3f b = (R * bearing_thm).normalized();

    const float cosang = std::max(-1.f, std::min(1.f, a.dot(b)));
    tri.parallaxDeg = std::acos(cosang) * (180.0f / (float)M_PI);

    const float aa = 1.f, bb = 1.f;
    const float ab = a.dot(b);
    const float ac = a.dot(t);
    const float bc = b.dot(t);
    const float denom = aa * bb - ab * ab;
    if (std::fabs(denom) < 1e-6f) return false;

    const float s = (ac * bb - bc * ab) / denom;
    const float l = (ac * ab - bc * aa) / denom;
    if (!(s > 0.f && l > 0.f) || !std::isfinite(s) || !std::isfinite(l))
        return false;

    const Eigen::Vector3f X1 = s * a;
    const Eigen::Vector3f X2 = t + l * b;
    tri.lineDist = (X1 - X2).norm();
    tri.X_rgb = 0.5f * (X1 + X2);

    const float zRgb = tri.X_rgb.z();
    if (!(zRgb > setting_matchDepthMin && zRgb < (float)setting_matchDepthMax) || !std::isfinite(zRgb))
        return false;

    const SE3 T_thm_rgb = T_rgb_thm.inverse();
    const Eigen::Vector3f X_thm = (T_thm_rgb * SE3::Point(tri.X_rgb.cast<double>())).cast<float>();
    const float zThm = X_thm.z();
    if (!(zThm > setting_matchDepthMin && zThm < (float)setting_matchDepthMax) || !std::isfinite(zThm))
        return false;

    tri.zRGB = zRgb;
    tri.zTHM = zThm;
    return true;
}

bool CrossSpectralMatchSelector::computeStereoQuality(
    const cv::Point2f& pRGB,
    const cv::Point2f& pTHM,
    const StereoTriangulation& tri,
    StereoDepthQuality& q) const
{
    q = StereoDepthQuality();
    if (!HCalib_) return false;

    q.zRGB = tri.zRGB;
    q.zTHM = tri.zTHM;
    q.parallaxDeg = tri.parallaxDeg;
    q.lineDist = tri.lineDist;

    const float fxRgb = HCalib_->fxl_cam(RGB);
    const float fyRgb = HCalib_->fyl_cam(RGB);
    const float cxRgb = HCalib_->cxl_cam(RGB);
    const float cyRgb = HCalib_->cyl_cam(RGB);

    const float fxThm = HCalib_->fxl_cam(THERMAL);
    const float fyThm = HCalib_->fyl_cam(THERMAL);
    const float cxThm = HCalib_->cxl_cam(THERMAL);
    const float cyThm = HCalib_->cyl_cam(THERMAL);

    const SE3 T_rgb_thm = T_ref_cam[THERMAL];
    const SE3 T_thm_rgb = T_rgb_thm.inverse();

    const Eigen::Vector3f X_rgb = tri.X_rgb;
    const Eigen::Vector3f X_thm = (T_thm_rgb * SE3::Point(X_rgb.cast<double>())).cast<float>();

    {
        const float uRgb = fxRgb * (X_rgb.x() / X_rgb.z()) + cxRgb;
        const float vRgb = fyRgb * (X_rgb.y() / X_rgb.z()) + cyRgb;
        q.reprojErrRGB = std::sqrt((uRgb - pRGB.x)*(uRgb - pRGB.x) + (vRgb - pRGB.y)*(vRgb - pRGB.y));
    }
    {
        const float uThm = fxThm * (X_thm.x() / X_thm.z()) + cxThm;
        const float vThm = fyThm * (X_thm.y() / X_thm.z()) + cyThm;
        q.reprojErrTHM = std::sqrt((uThm - pTHM.x)*(uThm - pTHM.x) + (vThm - pTHM.y)*(vThm - pTHM.y));
    }

    const float lineRel = q.lineDist / std::max(1e-6f, q.zRGB);

    const bool reprojSeedOk =
        (q.reprojErrRGB <= setting_stereoSeedReprojThreshPx) &&
        (q.reprojErrTHM <= setting_stereoSeedReprojThreshPx);

    const bool reprojPriorOk =
        (q.reprojErrRGB <= setting_stereoPriorReprojThreshPx) &&
        (q.reprojErrTHM <= setting_stereoPriorReprojThreshPx);

    q.seedOk =
        (q.parallaxDeg >= setting_stereoSeedMinParallaxDeg) &&
        (lineRel <= setting_stereoSeedMaxLineDistRel) &&
        reprojSeedOk;

    q.priorOk =
        (q.parallaxDeg >= setting_stereoPriorMinParallaxDeg) &&
        (lineRel <= setting_stereoPriorMaxLineDistRel) &&
        reprojPriorOk;

    return true;
}

float CrossSpectralMatchSelector::gradientScore(const MatchGradients& g) const
{
    return g.magRgb * g.magThm * g.cosAngleAbs;
}

void CrossSpectralMatchSelector::selectMatches(
  const cv::Mat& imgRGB,
  const cv::Mat& imgTHM,
  const std::vector<CrossSpectralMatch>& inMatches,
  std::vector<CrossSpectralMatch>& outMatches,
  int desiredNumPoints,
  bool useGradientFilter) const
{
    
  outMatches.clear();

  if (inMatches.empty() || imgRGB.empty() || imgTHM.empty())
      return;

  cv::Mat rgbGray, thmGray;
  if (imgRGB.channels() == 3)
      cv::cvtColor(imgRGB, rgbGray, cv::COLOR_BGR2GRAY);
  else rgbGray = imgRGB;

  if (imgTHM.channels() == 3)
      cv::cvtColor(imgTHM, thmGray, cv::COLOR_BGR2GRAY);
  else thmGray = imgTHM;

  cv::Mat rgbF32, thmF32;
  rgbGray.convertTo(rgbF32, CV_32F, 1.0f);
  thmGray.convertTo(thmF32, CV_32F, 1.0f);

  struct Candidate
  {
      CrossSpectralMatch m;
      MatchGradients     g;
      float              score;
  };

  std::vector<Candidate> candidates;
  candidates.reserve(inMatches.size());

  for (const auto& m : inMatches)
  {
      if (!useGradientFilter)
      {
          Candidate c;
          c.m     = m;
          c.g     = {};
          c.score = 1.0f;
          candidates.push_back(c);
          continue;
      }

      MatchGradients gi = computeMatchGradients(rgbF32, thmF32, m.p_rgb, m.p_thm);
      if (!gi.valid)
          continue;

      Candidate c;
      c.m     = m;
      c.g     = gi;
      c.score = gradientScore(gi);
      candidates.push_back(c);
  }

  if (candidates.empty())
      return;

  if (desiredNumPoints <= 0)
  {
      outMatches.reserve(candidates.size());
      for (const auto& c : candidates)
          outMatches.push_back(c.m);
      return;
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) {
                return a.score > b.score;
            });

  if ((int)candidates.size() > desiredNumPoints)
      candidates.resize(desiredNumPoints);

  outMatches.reserve(candidates.size());
  for (const auto& c : candidates)
      outMatches.push_back(c.m);
}

} // namespace dso
