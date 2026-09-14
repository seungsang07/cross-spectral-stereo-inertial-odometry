#include "FullSystem/StereoSeedInjector.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

#include "FullSystem/ConfidenceFatal.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/ImmaturePoint.h"
#include "util/FrameShell.h"
#include "util/globalCalib.h"
#include "util/settings.h"

namespace dso
{

StereoSeedInjector::StereoSeedInjector(CalibHessian* HCalib, MetricScaleGate& metricGate)
    : HCalib_(HCalib), metricGate_(metricGate)
{
}

void StereoSeedInjector::apply(FrameHessian* fh, const StereoResult& res,
                               const std::vector<FrameHessian*>& frameHessians)
{
  if (!fh || !fh->shell)
    return;
  if (fh->flaggedForMarginalization)
    return;

  const int w = wG[0];
  const int h = hG[0];

  if (fh->numCameras <= THERMAL)
    return;
  if (fh->cv_color_imgs.size() <= (size_t)RGB || fh->cv_color_imgs[RGB].empty())
    return;

  const int xmin = patternPadding + 1;
  const int ymin = patternPadding + 1;
  const int xmax = w - patternPadding - 2;
  const int ymax = h - patternPadding - 2;

  // Add stereo immature points at the matched locations.
  if (!res.ptsRgb.empty())
  {

    // Adaptive prior count from the window-wide prior ratio.
    const bool depthOnlyBoot =
        setting_isTwoCameraMode() && (!metricGate_.ready()) &&
        fh && fh->shell &&
        (fh->shell->keyframeId >= 0) &&
        (fh->shell->keyframeId < setting_nInitKFs);

    const double rTarget = depthOnlyBoot ? 0.60 : (double)setting_priorTargetRatio;

    const int minPriorPerKF = depthOnlyBoot ? 800 : setting_priorMinPerKF;
    const int maxPriorPerKF = depthOnlyBoot ? 2500 : 1500;

    const auto cnt = MetricScaleGate::countWindowActivePriorNonPrior(frameHessians);
    const int Pwin = cnt.first;
    const int Nwin = cnt.second;
    const int Twin = Pwin + Nwin;

    int needPrior = 0;
    if (Twin > 0 && rTarget > 1e-6 && rTarget < 0.999)
    {
      const double rhs =
          (rTarget * (double)Twin - (double)Pwin) / (1.0 - rTarget);
      needPrior = (int)std::ceil(std::max(0.0, rhs));
    }

    needPrior = std::max(needPrior, minPriorPerKF);
    needPrior = std::min(needPrior, maxPriorPerKF);

    const size_t N = std::min(res.ptsRgb.size(), res.ptsThm.size());
    size_t seedCnt = 0;
    size_t priorCnt = 0;

    fh->immaturePoints.reserve(fh->immaturePoints.size() + 2 * N);

    auto tryAppendStereoImmature = [&](int cam_id, int x, int y, float zSigned)
    {
      if (cam_id < 0 || cam_id >= fh->numCameras)
        return;
      if (x < xmin || y < ymin || x > xmax || y > ymax)
        return;

      const float zAbs = std::fabs(zSigned);
      if (!(std::isfinite(zAbs) && zAbs > setting_matchDepthMin && zAbs < setting_matchDepthMax))
        return;

      ImmaturePoint* impt = new ImmaturePoint(x, y, fh, /*type(weight)=*/1.0f, HCalib_, cam_id);
      if (!std::isfinite(impt->energyTH))
      {
        delete impt;
        return;
      }

      const float id = 1.f / zAbs;
      // Sign encodes role: +idepth anchor prior, -idepth seed only (never a metric prior).
      impt->idepth_matched = (zSigned > 0.f) ? id : -id;

      // Ensure a sane search range when not set
      if (!std::isfinite(impt->idepth_min) || !std::isfinite(impt->idepth_max) || impt->idepth_min <= 0.f || impt->idepth_max <= 0.f || impt->idepth_min >= impt->idepth_max)
      {
        const float lo = std::max(1e-6f, id * 0.75f);
        const float hi = id * 1.5f;
        impt->idepth_min = lo;
        impt->idepth_max = hi;
      }

      fh->immaturePoints.push_back(impt);
    };

    const size_t N2 = std::min({ res.ptsRgb.size(), res.ptsThm.size(),
                                 res.zRgb.size(), res.zThm.size(), res.isPrior.size() });

    // Build prior and seed-only candidate lists.
    struct Cand
    {
      int i = -1;
      int x = 0, y = 0;
      float score = 0.f;
    };

    // Grid thinning for wide distribution
    const int cell = depthOnlyBoot ? 20 : 24;  // px
    const int gw = std::max(1, w / cell);
    const int gh = std::max(1, h / cell);
    const int gridSize = gw * gh;

    auto gridKey = [&](int x, int y)->int
    {
      const int gx = std::min(gw-1, std::max(0, x / cell));
      const int gy = std::min(gh-1, std::max(0, y / cell));
      return gx + gy * gw;
    };

    // per-cell best prior candidate (by score)
    std::unordered_map<int, Cand> bestPrior;
    bestPrior.reserve((size_t)gridSize);

    std::vector<int> seedIdx;
    seedIdx.reserve(N2);

    auto safeScore = [&](float zAbs, int x, int y)->float
    {
      // Prefer nearer depths gently; tiny deterministic jitter breaks ties.
      const float invz = 1.f / std::max(1e-3f, zAbs);
      const uint32_t h = (uint32_t)(x * 73856093) ^ (uint32_t)(y * 19349663);
      const float jit = (float)(h & 1023) * (1.f / 1023.f) * 1e-3f;
      return invz + jit;
    };

    std::vector<char> priorRejected(N2, 0);
    std::vector<float> priorConfPct(N2, -1.f);

    // Confidence scales the score by [1-w, 1]; missing confidence leaves it unchanged.
    auto confMultiplier = [&](int idx) -> float
    {
      if (!setting_priorConfidenceScore) return 1.f;
      if (idx < 0 || (size_t)idx >= priorConfPct.size())
        confguard::fatal("A prior candidate has no confidence percentile slot at all\n"
                         "(kf=%d, match index=%d, pool size=%zu).",
                         fh->frameID, idx, priorConfPct.size());
      const float pct = priorConfPct[(size_t)idx];
      if (!(pct >= 0.f))
        confguard::fatal("A prior candidate reached the ranking without a confidence percentile\n"
                         "(kf=%d, match index=%d, percentile=%g).",
                         fh->frameID, idx, pct);
      const float w = std::min(1.f, std::max(0.f, setting_priorConfidenceWeight));
      return (1.f - w) + w * pct;
    };

    // Local disparity consistency check for anchor candidates (seeds untouched); rejects only if setting_localDisparityConsistency.
    {
      struct PCand
      {
        int i;
        int cell;
        float d;      // disparity x_rgb - x_thm, from the float match coordinates
        float uR, vR;
        float med = 0.f, mad = 0.f, resid = 0.f;
        float conf = -1.f, confPct = -1.f;
      };

      std::vector<PCand> pc;
      pc.reserve(N2);
      std::vector<std::vector<int>> cellOf((size_t)gridSize);

      for (size_t i = 0; i < N2; ++i)
      {
        if (res.isPrior[i] == 0)
          continue;
        const cv::Point2f& pR = res.ptsRgb[i];
        const cv::Point2f& pT = res.ptsThm[i];
        const int xr = (int)std::lround(pR.x);
        const int yr = (int)std::lround(pR.y);
        if (xr < xmin || yr < ymin || xr > xmax || yr > ymax) continue;
        const float zAbs = std::fabs(res.zRgb[i]);
        if (!(std::isfinite(zAbs) && zAbs > setting_matchDepthMin && zAbs < setting_matchDepthMax))
          continue;

        PCand c;
        c.i = (int)i;
        c.cell = gridKey(xr, yr);
        c.d = pR.x - pT.x;
        c.uR = pR.x; c.vR = pR.y;
        c.conf = (i < res.conf.size()) ? res.conf[i] : -1.f;
        if (!std::isfinite(c.conf)) c.conf = -1.f;
        if (setting_priorConfidenceScore && c.conf < 0.f)
          confguard::fatal("A prior candidate carries no usable confidence\n"
                           "(kf=%d, match index=%zu, StereoResult::conf size=%zu, value=%g).",
                           fh->frameID, i, res.conf.size(),
                           (i < res.conf.size()) ? res.conf[i] : -1.f);
        if (!std::isfinite(c.d)) continue;
        cellOf[(size_t)c.cell].push_back((int)pc.size());
        pc.push_back(c);
      }

      auto medianOf = [](std::vector<float>& v) -> float
      {
        const size_t m = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + m, v.end());
        return v[m];
      };

      // Reference disparity: robust plane fit to neighbour disparities (a median is biased on slanted surfaces).
      struct CellFit { float a, b, c, scale; bool ok; };
      std::vector<CellFit> fit((size_t)gridSize, CellFit{0.f, 0.f, 0.f, 0.f, false});
      std::vector<char> fitDone((size_t)gridSize, 0);
      std::vector<int> nbIdx;
      std::vector<float> nbRes;

      auto fitCell = [&](int cellId) -> const CellFit&
      {
        if (fitDone[(size_t)cellId])
          return fit[(size_t)cellId];
        fitDone[(size_t)cellId] = 1;
        CellFit& f = fit[(size_t)cellId];

        const int gx = cellId % gw, gy = cellId / gw;
        nbIdx.clear();
        for (int oy = -1; oy <= 1; ++oy)
          for (int ox = -1; ox <= 1; ++ox)
          {
            const int nx = gx + ox, ny = gy + oy;
            if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
            for (int idx : cellOf[(size_t)(nx + ny * gw)]) nbIdx.push_back(idx);
          }
        if ((int)nbIdx.size() < setting_localDispMinNeighbours + 1)
          return f;                       // +1: the candidate itself is in this list

        // Centre the coordinates on the cell so the normal equations stay well conditioned.
        const float u0 = (gx + 0.5f) * cell, v0 = (gy + 0.5f) * cell;
        auto solve = [&](const std::vector<float>& wgt) -> bool
        {
          Eigen::Matrix3f A = Eigen::Matrix3f::Zero();
          Eigen::Vector3f rhs = Eigen::Vector3f::Zero();
          for (size_t t = 0; t < nbIdx.size(); ++t)
          {
            const PCand& n = pc[(size_t)nbIdx[t]];
            const float wq = wgt.empty() ? 1.f : wgt[t];
            Eigen::Vector3f g(n.uR - u0, n.vR - v0, 1.f);
            A.noalias() += wq * g * g.transpose();
            rhs.noalias() += wq * g * n.d;
          }
          Eigen::LDLT<Eigen::Matrix3f> ldlt(A);
          if (ldlt.info() != Eigen::Success) return false;
          const Eigen::Vector3f x = ldlt.solve(rhs);
          if (!x.allFinite()) return false;
          f.a = x[0]; f.b = x[1]; f.c = x[2];
          return true;
        };

        if (!solve({}))
          return f;
        // One IRLS pass, then MAD of the residuals as the local noise scale.
        nbRes.clear();
        nbRes.reserve(nbIdx.size());
        for (int idx : nbIdx)
        {
          const PCand& n = pc[(size_t)idx];
          nbRes.push_back(std::fabs(n.d - (f.a * (n.uR - u0) + f.b * (n.vR - v0) + f.c)));
        }
        std::vector<float> tmp = nbRes;
        const float s0 = medianOf(tmp) + 1e-6f;
        std::vector<float> wgt(nbIdx.size());
        for (size_t t = 0; t < nbIdx.size(); ++t)
        {
          const float q = nbRes[t] / (3.f * s0);
          wgt[t] = 1.f / (1.f + q * q);
        }
        if (!solve(wgt))
          return f;
        nbRes.clear();
        for (int idx : nbIdx)
        {
          const PCand& n = pc[(size_t)idx];
          nbRes.push_back(std::fabs(n.d - (f.a * (n.uR - u0) + f.b * (n.vR - v0) + f.c)));
        }
        f.scale = medianOf(nbRes);
        f.ok = true;
        return f;
      };

      // Per-keyframe percentile of matcher confidence among prior candidates.
      {
        std::vector<float> cs;
        cs.reserve(pc.size());
        for (const PCand& c : pc)
          if (c.conf >= 0.f) cs.push_back(c.conf);
        std::sort(cs.begin(), cs.end());
        // A single-candidate pool gets percentile 1; only a pool without any confidence is an error.
        if (setting_priorConfidenceScore && !pc.empty() && cs.empty())
          confguard::fatal("No valid confidence among this keyframe's prior candidates\n"
                           "(kf=%d, %zu prior candidates, 0 of them with a confidence).",
                           fh->frameID, pc.size());
        for (PCand& c : pc)
        {
          if (c.conf < 0.f || cs.empty()) continue;
          if (cs.size() == 1) { c.confPct = 1.f; continue; }
          const size_t lo =
              (size_t)(std::lower_bound(cs.begin(), cs.end(), c.conf) - cs.begin());
          c.confPct = (float)lo / (float)(cs.size() - 1);
        }
        for (const PCand& c : pc)
        {
          priorConfPct[(size_t)c.i] = c.confPct;
        }
      }

      for (size_t k = 0; k < pc.size(); ++k)
      {
        PCand& c = pc[k];
        const CellFit& f = fitCell(c.cell);
        if (!f.ok)
        {
          continue;                                   // fallback: too little context, always pass
        }

        const int gx = c.cell % gw, gy = c.cell / gw;
        const float u0 = (gx + 0.5f) * cell, v0 = (gy + 0.5f) * cell;
        c.med = f.a * (c.uR - u0) + f.b * (c.vR - v0) + f.c;   // the plane's disparity here
        c.mad = f.scale;
        c.resid = std::fabs(c.d - c.med);

        const float tol = std::max(setting_localDispTauMinPx, setting_localDispK * c.mad);
        if (c.resid > tol)
        {
          if (setting_localDisparityConsistency)
            priorRejected[(size_t)c.i] = 1;
        }
      }
    }

    for (size_t i = 0; i < N2; ++i)
    {
      const bool isPrior = (res.isPrior[i] != 0);
      const cv::Point2f& pRGB = res.ptsRgb[i];

      const int xr = (int)std::lround(pRGB.x);
      const int yr = (int)std::lround(pRGB.y);
      if (xr < xmin || yr < ymin || xr > xmax || yr > ymax) continue;
      const float zAbs = std::fabs(res.zRgb[i]);
      if (!(std::isfinite(zAbs) && zAbs > setting_matchDepthMin && zAbs < setting_matchDepthMax)) continue;

      if (isPrior)
      {
        if (priorRejected[i]) continue;   // local disparity consistency, anchors only
        const int k = gridKey(xr, yr);
        const float sc = safeScore(zAbs, xr, yr) * confMultiplier((int)i);
        auto it = bestPrior.find(k);
        if (it == bestPrior.end() || sc > it->second.score)
          bestPrior[k] = Cand{ (int)i, xr, yr, sc };
      }
      else
      {
        seedIdx.push_back((int)i);
      }
    }

    // Thermal anchor candidates: same gate and budget, ranked within a cell by gradient percentile so they can be re-observed.
    struct ThmCand
    {
      int i = -1;
      int x = 0, y = 0;
      float z = 0.f;
      float grad = 0.f;   // raw absSquaredGrad at the thermal match pixel
      float pct = 0.f;    // its percentile among this keyframe's thermal anchor candidates
      float score = 0.f;
    };

    const bool thmGradAware = setting_thermalPriorGradientAware && (THERMAL < fh->numCameras);
    const float wGrad = std::min(1.f, std::max(0.f, setting_thermalPriorGradientWeight));

    // Thermal level-0 gradient; without it the ranking falls back to the depth score.
    const float* thmGrad = nullptr;
    if (thmGradAware && (int)fh->absSquaredGrad.size() > THERMAL &&
        (int)fh->absSquaredGrad[THERMAL].size() > 0)
      thmGrad = fh->absSquaredGrad[THERMAL][0];

    std::vector<ThmCand> thmCands;
    std::unordered_map<int, ThmCand> bestThmPrior;
    if (thmGradAware)
    {
      thmCands.reserve(N2);
      for (size_t i = 0; i < N2; ++i)
      {
        if (res.isPrior[i] == 0)
          continue;  // priorOk candidates only
        if (priorRejected[i])
          continue;  // local disparity consistency applies to thermal anchors too
        const cv::Point2f& pTHM = res.ptsThm[i];
        const int xt = (int)std::lround(pTHM.x);
        const int yt = (int)std::lround(pTHM.y);
        if (xt < xmin || yt < ymin || xt > xmax || yt > ymax) continue;
        const float zt = std::fabs(res.zThm[i]);
        if (!(std::isfinite(zt) && zt > setting_matchDepthMin && zt < setting_matchDepthMax))
          continue;

        ThmCand c;
        c.i = (int)i;
        c.x = xt;
        c.y = yt;
        c.z = zt;
        c.grad = thmGrad ? thmGrad[xt + yt * w] : 0.f;
        if (!std::isfinite(c.grad) || c.grad < 0.f)
          c.grad = 0.f;
        thmCands.push_back(c);
      }

      // Camera-local percentile, so thermal scale and gain never enter the comparison.
      std::vector<float> gsorted;
      gsorted.reserve(thmCands.size());
      for (const ThmCand& c : thmCands) gsorted.push_back(c.grad);
      std::sort(gsorted.begin(), gsorted.end());

      bestThmPrior.reserve((size_t)gridSize);
      for (ThmCand& c : thmCands)
      {
        const size_t lo =
            (size_t)(std::lower_bound(gsorted.begin(), gsorted.end(), c.grad) - gsorted.begin());
        c.pct = (gsorted.size() > 1) ? (float)lo / (float)(gsorted.size() - 1) : 1.f;
        // Multiplier stays in [1 - wGrad, 1]: flat patches are demoted, not discarded.
        c.score = safeScore(c.z, c.x, c.y) * ((1.f - wGrad) + wGrad * c.pct) * confMultiplier(c.i);

        const int k = gridKey(c.x, c.y);
        auto it = bestThmPrior.find(k);
        if (it == bestThmPrior.end() || c.score > it->second.score)
          bestThmPrior[k] = c;
      }
    }

    // Select up to needPrior priors across the grid.
    std::vector<Cand> priorChosen;
    priorChosen.reserve(bestPrior.size());
    for (auto& kv : bestPrior) priorChosen.push_back(kv.second);

    // sort by score desc, then take first K
    std::sort(priorChosen.begin(), priorChosen.end(),
              [](const Cand& a, const Cand& b){ return a.score > b.score; });

    int takePrior = std::min((int)priorChosen.size(), needPrior);

    // Append chosen priors as +depth, then some seeds as -depth.
    for (int k = 0; k < takePrior; ++k)
    {
      const int i = priorChosen[k].i;
      if (i < 0) continue;

      const cv::Point2f& pRGB = res.ptsRgb[i];
      const cv::Point2f& pTHM = res.ptsThm[i];
      const float zRGB = res.zRgb[i];
      const float zTHM = res.zThm[i];

      const int xr = (int)std::lround(pRGB.x);
      const int yr = (int)std::lround(pRGB.y);
      const int xt = (int)std::lround(pTHM.x);
      const int yt = (int)std::lround(pTHM.y);

      // Prior: positive sign
      tryAppendStereoImmature(RGB, xr, yr, +zRGB);
      if (THERMAL < fh->numCameras && !thmGradAware)
        tryAppendStereoImmature(THERMAL, xt, yt, +zTHM);

      ++seedCnt;   // prior is also a valid seed
      ++priorCnt;
    }

    // Thermal anchors from the gradient-aware ranking, same per-keyframe budget.
    int takeThmPrior = 0;
    if (thmGradAware)
    {
      std::vector<ThmCand> thmChosen;
      thmChosen.reserve(bestThmPrior.size());
      for (auto& kv : bestThmPrior) thmChosen.push_back(kv.second);
      std::sort(thmChosen.begin(), thmChosen.end(),
                [](const ThmCand& a, const ThmCand& b){ return a.score > b.score; });

      takeThmPrior = std::min((int)thmChosen.size(), needPrior);
      for (int k = 0; k < takeThmPrior; ++k)
      {
        const int ti = thmChosen[k].i;
        tryAppendStereoImmature(THERMAL, thmChosen[k].x, thmChosen[k].y, +res.zThm[ti]);
      }
    }

    // Seeds carry no metric constraint, only an initial inverse depth and search range.
    const int maxSeedPerKF = depthOnlyBoot ? 2500 : 1200;
    int seedTake = setting_stereoSeedInjection ? std::min((int)seedIdx.size(), maxSeedPerKF) : 0;

    for (int k = 0; k < seedTake; ++k)
    {
      const int i = seedIdx[k];
      if (i < 0) continue;

      const cv::Point2f& pRGB = res.ptsRgb[i];
      const cv::Point2f& pTHM = res.ptsThm[i];
      const float zRGB = res.zRgb[i];
      const float zTHM = res.zThm[i];

      const int xr = (int)std::lround(pRGB.x);
      const int yr = (int)std::lround(pRGB.y);
      const int xt = (int)std::lround(pTHM.x);
      const int yt = (int)std::lround(pTHM.y);

      // SEED-ONLY: negative sign
      tryAppendStereoImmature(RGB, xr, yr, -zRGB);
      if (THERMAL < fh->numCameras) tryAppendStereoImmature(THERMAL, xt, yt, -zTHM);
      ++seedCnt;
    }


    // Record for metric-ready gating: seedCnt includes priors, priorCnt counts anchors only.
    metricGate_.recordFrameEvidence(res.frameId, (int)seedCnt, (int)priorCnt);
  }
  else
  {
    metricGate_.recordFrameEvidence(res.frameId, 0, 0);
  }
}

}
