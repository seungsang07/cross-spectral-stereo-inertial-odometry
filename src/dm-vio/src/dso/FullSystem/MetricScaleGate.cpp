#include "FullSystem/MetricScaleGate.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

#include "FullSystem/HessianBlocks.h"
#include "util/FrameShell.h"
#include "util/settings.h"

namespace dso
{

void MetricScaleGate::foldIntoWindow(int seedCount, int priorCount)
{
  const double frac = seedCount > 0 ? (double)priorCount / (double)seedCount : 0.0;

  fracHist_.push_back(frac);
  priorHist_.push_back(priorCount);
  seedHist_.push_back(seedCount);
  while ((int)fracHist_.size() > window_)
    fracHist_.pop_front();
  while ((int)priorHist_.size() > window_)
    priorHist_.pop_front();
  while ((int)seedHist_.size() > window_)
    seedHist_.pop_front();

  if ((int)fracHist_.size() == window_)
  {
    bool ok = true;
    for (int i = 0; i < window_; ++i)
    {
      ok = ok && fracHist_[i] >= fracThresh_ && priorHist_[i] >= minPriorPts_ && seedHist_[i] >= minSeedPts_;
    }
    if (ok)
    {
      ready_ = true;
      announced_ = false;  // announce once in tracking thread
    }
  }
}

void MetricScaleGate::recordFrameEvidence(int frameId, int seedCount, int priorCount)
{
  // Fold here, not in update(): async results arrive after their keyframe update(). One sample per frame.
  const bool alreadyFolded = seedCountByFrame_.count(frameId) != 0;

  seedCountByFrame_[frameId] = seedCount;
  priorCountByFrame_[frameId] = priorCount;

  if (!alreadyFolded && setting_isTwoCameraMode() && !setting_useIMU && !ready_)
    foldIntoWindow(seedCount, priorCount);
}

void MetricScaleGate::update(const std::vector<FrameHessian*>& frameHessians)
{
  (void)frameHessians;
}

void MetricScaleGate::announceOnce()
{
  if (!(setting_isTwoCameraMode() && !setting_useIMU && ready_ && !announced_))
    return;

  announced_ = true;
  std::cout << "[MetricReady] start publishing odometry (window=" << window_
            << ", frac>=" << fracThresh_ << ", metricPts>=" << minPriorPts_
            << ", validDepth>=" << minSeedPts_ << ")\n";
}

std::pair<int, int> MetricScaleGate::countWindowActivePriorNonPrior(
    const std::vector<FrameHessian*>& frameHessians)
{
  int prior = 0;
  int nonp  = 0;

  auto countVec = [&](const std::vector<PointHessian*>& pts)
  {
    for (PointHessian* ph : pts)
    {
      if (!ph) continue;
      if (!std::isfinite(ph->idepth) || !(ph->idepth > 0.f)) continue;

      if (ph->hasDepthPrior)
      {
        const float idst = ph->idepth_matched;
        if (std::isfinite(idst) && idst > 0.f)
          ++prior;
        else
          ++nonp;
      }
      else
      {
        ++nonp;
      }
    }
  };

  for (FrameHessian* fh : frameHessians)
  {
    if (!fh) continue;
    countVec(fh->pointHessians);
    countVec(fh->pointHessiansMarginalized);
    // pointHessiansOut is excluded, it is already being dropped.
  }

  return {prior, nonp};
}

}
