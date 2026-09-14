#pragma once

#include <cmath>

namespace dso
{

// Where a point's inverse depth came from, read off idepth_matched:
// mono (0 or non-finite), stereo seed (< 0), cross-spectral prior (> 0).
enum PointCohort
{
  COH_MONO = 0,
  COH_SEED = 1,
  COH_PRIOR = 2,
  COH_N = 3
};

inline int cohortOf(float idepthFromStereo)
{
  if (!std::isfinite(idepthFromStereo) || idepthFromStereo == 0.f)
    return COH_MONO;
  return idepthFromStereo > 0.f ? COH_PRIOR : COH_SEED;
}

}  // namespace dso
