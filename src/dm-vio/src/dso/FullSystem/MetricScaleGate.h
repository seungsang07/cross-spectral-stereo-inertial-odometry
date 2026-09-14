#pragma once

#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dso
{

struct FrameHessian;

// Withholds odometry output in stereo no-IMU modes until stereo prior evidence is stable over a window of keyframes.
class MetricScaleGate
{
public:
    bool ready() const { return ready_; }

    // Record one frame's stereo yield; called when seeds are injected.
    void recordFrameEvidence(int frameId, int seedCount, int priorCount);

    // No-op; the window is updated in recordFrameEvidence().
    void update(const std::vector<FrameHessian*>& frameHessians);

    // Print the one-time publishing line. Called from the tracking thread.
    void announceOnce();

    // Count active window points with and without a stereo depth prior.
    static std::pair<int, int> countWindowActivePriorNonPrior(const std::vector<FrameHessian*>& frameHessians);

private:
    /// Push one evidence sample into the running window and re-check readiness.
    void foldIntoWindow(int seedCount, int priorCount);

    bool ready_ = false;
    bool announced_ = false;

    int window_ = 3;                ///< number of recent keyframes that all have to pass
    double fracThresh_ = 0.02;      ///< priorCnt / seedCnt
    int minPriorPts_ = 20;          ///< per-keyframe anchor priors (priorOk)
    int minSeedPts_ = 300;          ///< per-keyframe stereo seeds (seedOk)

    std::deque<double> fracHist_;
    std::deque<int> priorHist_;
    std::deque<int> seedHist_;

    /// Anchor priors (priorOk) and stereo seeds (seedOk) per frame id.
    std::unordered_map<int, int> priorCountByFrame_;
    std::unordered_map<int, int> seedCountByFrame_;
};

}
