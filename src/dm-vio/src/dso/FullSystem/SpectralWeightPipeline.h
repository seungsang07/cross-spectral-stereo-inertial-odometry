#pragma once

#include <memory>
#include <vector>

namespace dso
{

class EWGEstimator;
struct FrameHessian;

// Spectral reliability weights (SRW) for RGB and thermal, computed per pattern point.
class SpectralWeightPipeline
{
public:
    SpectralWeightPipeline();
    ~SpectralWeightPipeline();

    SpectralWeightPipeline(const SpectralWeightPipeline&) = delete;
    SpectralWeightPipeline& operator=(const SpectralWeightPipeline&) = delete;

    // Reset per-frame spectral weight fields and validate both modalities.
    void prepareFrame(FrameHessian* fh);

    // Build per-pattern-point weight pyramids for the selected points.
    void computeSparseWeightsForSelectedPoints(FrameHessian* fh,
                                               const std::vector<float*>& selectionMapVec);

private:
    std::unique_ptr<EWGEstimator> estimator_;
};

}
