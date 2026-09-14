#pragma once

#include <vector>

#include "FullSystem/CrossSpectralStereoMatcher.h"
#include "FullSystem/MetricScaleGate.h"

namespace dso
{

struct FrameHessian;
class CalibHessian;

// Turns matches into immature points: seeds (idepth_matched < 0) or anchor priors (> 0).
// Priors are injected only up to a target window fraction, grid-thinned.
class StereoSeedInjector
{
public:
    StereoSeedInjector(CalibHessian* HCalib, MetricScaleGate& metricGate);

    // Inject the seeds and priors of res into fh and record them with the gate.
    void apply(FrameHessian* fh, const StereoResult& res, const std::vector<FrameHessian*>& frameHessians);

private:
    CalibHessian* HCalib_ = nullptr;
    MetricScaleGate& metricGate_;
};

}
