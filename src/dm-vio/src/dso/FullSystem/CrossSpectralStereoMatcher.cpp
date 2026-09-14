#include "FullSystem/CrossSpectralStereoMatcher.h"

#include <algorithm>
#include <cmath>
#include <iostream>

#include <cv_bridge/cv_bridge.h>
#include <ros/ros.h>

#include <dmvio/MatchCrossSpectralPair.h>

#include "FullSystem/ConfidenceFatal.h"
#include "FullSystem/HessianBlocks.h"
#include "util/FrameShell.h"
#include "util/globalCalib.h"
#include "util/settings.h"

namespace dso
{

CrossSpectralStereoMatcher::CrossSpectralStereoMatcher(CalibHessian* HCalib)
    : HCalib_(HCalib), selector_(new CrossSpectralMatchSelector(HCalib))
{
}

CrossSpectralStereoMatcher::~CrossSpectralStereoMatcher()
{
  stop();
  delete selector_;
  selector_ = nullptr;
}

void CrossSpectralStereoMatcher::start()
{
  running_ = true;
  thread_ = std::thread(&CrossSpectralStereoMatcher::workerLoop, this);
}

void CrossSpectralStereoMatcher::stop()
{
  running_.store(false);
  jobCv_.notify_all();
  if (thread_.joinable())
    thread_.join();
}

void CrossSpectralStereoMatcher::enqueue(StereoJob&& job)
{
  {
    std::lock_guard<std::mutex> lk(jobMtx_);
    while (!jobs_.empty())
    {
      jobs_.pop();
    }

    jobs_.push(std::move(job));
  }

  jobCv_.notify_one();
}

bool CrossSpectralStereoMatcher::popResultForFrame(int frameId, StereoResult& out)
{
  std::lock_guard<std::mutex> lk(resMtx_);
  bool found = false;
  std::queue<StereoResult> tmp;
  while (!results_.empty())
  {
    StereoResult r = std::move(results_.front());
    results_.pop();
    if (!found && r.frameId == frameId)
    {
      out = std::move(r);
      found = true;
    }
    else
    {
      tmp.push(std::move(r));
    }
  }
  results_ = std::move(tmp);
  return found;
}


bool CrossSpectralStereoMatcher::popAnyResult(StereoResult& out)
{
  std::lock_guard<std::mutex> lk(resMtx_);
  if (results_.empty())
    return false;
  out = std::move(results_.front());
  results_.pop();
  return true;
}

void CrossSpectralStereoMatcher::workerLoop()
{
  while (running_)
  {
    StereoJob job;

    {
      std::unique_lock<std::mutex> lk(jobMtx_);
      jobCv_.wait(lk, [&] { return !jobs_.empty() || !running_; });

      if (!running_)
        break;

      job = std::move(jobs_.front());
      jobs_.pop();
    }

    cv::Mat rgbForMatcher = job.rgbMono8;
    if (setting_useRGBHistEqForMatching)
    {
      // Local (CLAHE) rather than global equalization, for uneven illumination.
      cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE();
      clahe->setClipLimit(2.0);
      clahe->setTilesGridSize(cv::Size(8, 8));
      clahe->apply(job.rgbMono8, rgbForMatcher);
    }

    std::vector<CrossSpectralMatch> matches = match(rgbForMatcher, job.thmMono8, job.model);

    std::vector<CrossSpectralMatch> selectedMatches;
    const bool useGradFilter = (setting_cameraMode == MODE_ODD_EYE);
    selector_->selectMatches(job.rgbMono8, job.thmMono8, matches, selectedMatches,
                             setting_desiredMatchPoints, useGradFilter);

    if (selectedMatches.empty())
      continue;

    StereoResult res;
    res.frameId = job.frameId;
    res.ptsRgb.reserve(selectedMatches.size());
    res.ptsThm.reserve(selectedMatches.size());
    res.zRgb.reserve(selectedMatches.size());
    res.zThm.reserve(selectedMatches.size());
    res.isPrior.reserve(selectedMatches.size());
    res.conf.reserve(selectedMatches.size());

    for (const auto& m : selectedMatches)
    {
      StereoTriangulation tri;
      if (!selector_->triangulateMatch(m.p_rgb, m.p_thm, tri)) continue;

      StereoDepthQuality q;
      if (!selector_->computeStereoQuality(m.p_rgb, m.p_thm, tri, q)) continue;

      if (!q.seedOk)
        continue;
      
      const bool isPrior = (setting_cameraMode == MODE_RGB_STEREO) ? q.seedOk : q.priorOk;
      res.ptsRgb.push_back(m.p_rgb);
      res.ptsThm.push_back(m.p_thm);
      res.zRgb.push_back(q.zRGB);
      res.zThm.push_back(q.zTHM);
      res.isPrior.push_back(isPrior ? 1 : 0);
      res.conf.push_back(m.conf);
    }


    {
      std::lock_guard<std::mutex> lk(resMtx_);
      results_.push(std::move(res));
    }
  }
}


std::vector<CrossSpectralMatch> CrossSpectralStereoMatcher::match(const cv::Mat& rgbMono8, const cv::Mat& thmMono8,
                                                         const std::string& model)
{
  std::vector<CrossSpectralMatch> out;

  static ros::ServiceClient cli = ros::NodeHandle().serviceClient<dmvio::MatchCrossSpectralPair>("/match_cross_spectral_pair");

  if (!cli.waitForExistence(ros::Duration(0.2)))
  {
    // Not being up yet is normal at start-up, so only warn.
    ROS_WARN_STREAM_THROTTLE(2.0, "[RoMa] service /match_cross_spectral_pair is not available.");
    return out;
  }

  dmvio::MatchCrossSpectralPair srv;
  srv.request.model = model;
  cv_bridge::CvImage({}, "mono8", rgbMono8).toImageMsg(srv.request.rgb_image);
  cv_bridge::CvImage({}, "mono8", thmMono8).toImageMsg(srv.request.thermal_image);

  const bool called = cli.call(srv);
  if (!called || !srv.response.accepted)
  {
    // Service is advertised but the call failed: treat as an interface mismatch.
    if (!called && setting_priorConfidenceScore)
      confguard::fatal("The service /match_cross_spectral_pair is advertised but the call failed\n"
                       "(service definition mismatch?, model=%s, %dx%d).",
                       model.c_str(), rgbMono8.cols, rgbMono8.rows);
    ROS_WARN_STREAM_THROTTLE(2.0, "[RoMa] service call failed or response was rejected"
                                      << " (model=" << model
                                      << ", img0=" << rgbMono8.cols << "x" << rgbMono8.rows
                                      << ", img1=" << thmMono8.cols << "x" << thmMono8.rows << ")");
    return out;
  }

  const auto& x0 = srv.response.mk0_x_rgb;
  const auto& y0 = srv.response.mk0_y_rgb;
  const auto& x1 = srv.response.mk1_x_rgb;
  const auto& y1 = srv.response.mk1_y_rgb;
  const auto& cf = srv.response.mconf_rgb;

  size_t n = std::min({x0.size(), y0.size(), x1.size(), y1.size()});
  const bool haveConf = (cf.size() == n);

  // With ranking on, every match needs a finite confidence in [0, 1].
  if (setting_priorConfidenceScore && n > 0)
  {
    if (cf.empty())
      confguard::fatal("The response carried no confidence: %zu matches, 0 confidences.", n);
    if (cf.size() != n)
      confguard::fatal("Confidence count does not match the match count: %zu matches, %zu "
                       "confidences.", n, cf.size());
    size_t bad = 0;
    float firstBad = 0.f;
    size_t firstBadIdx = 0;
    for (size_t i = 0; i < n; ++i)
      if (!std::isfinite(cf[i]) || cf[i] < 0.f || cf[i] > 1.f)
      {
        if (!bad) { firstBad = cf[i]; firstBadIdx = i; }
        ++bad;
      }
    if (bad)
      confguard::fatal("%zu of %zu confidences are not a finite value in [0, 1]\n"
                       "(first offender: index %zu, value %g).", bad, n, firstBadIdx, firstBad);
  }
  // Matcher coords are corner-origin; OpenCV and DSO use pixel centres. The shift cancels in disparity.
  const float kPixelCentreShift = setting_romaPixelCenterFix ? 0.5f : 0.f;

  out.reserve(n);
  for (size_t i = 0; i < n; ++i)
  {
    CrossSpectralMatch m;
    m.p_rgb = cv::Point2f(x0[i] - kPixelCentreShift, y0[i] - kPixelCentreShift);
    m.p_thm = cv::Point2f(x1[i] - kPixelCentreShift, y1[i] - kPixelCentreShift);
    m.conf = haveConf ? cf[i] : -1.f;
    out.push_back(m);
  }
  return out;
}

}
