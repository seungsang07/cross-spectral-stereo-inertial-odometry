#include "FullSystem/EWGEstimator.h"

#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dso
{

namespace
{

inline float entropyFromTouchedBins(const std::vector<int>& hist, const std::vector<int>& touched, float area)
{
  const float invLog2 = -1.0f / std::log(2.0f);
  float H = 0.0f;
  for (int bin : touched)
  {
    const int c = hist[bin];
    if (c == 0)
      continue;
    const float p = c / area;
    H += p * std::log(p);
  }
  return H * invLog2;
}
inline int currentThreadIndex()
{
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}
}  // namespace

EWGEstimator::EWGEstimator(const EWGEstimatorConfig& config) : cfg_(config)
{
  scratchPool(1);
}

int EWGEstimator::weightLoopThreads(size_t numPoints) const
{
  int threads = std::max(1, cfg_.weightThreads);
#ifdef _OPENMP
  threads = std::min(threads, std::max(1, omp_get_max_threads()));
#else
  threads = 1;
#endif
  // A thread that would get only a handful of points costs more to start than it saves.
  constexpr size_t kMinPointsPerThread = 256;
  const size_t byWork = std::max<size_t>(1, numPoints / kMinPointsPerThread);
  return static_cast<int>(std::min<size_t>(static_cast<size_t>(threads), byWork));
}

std::vector<EWGEstimator::EntropyScratch>& EWGEstimator::scratchPool(int threads)
{
  const size_t want = static_cast<size_t>(std::max(1, threads));
  const size_t had = scratchPool_.size();
  if (want > had)
  {
    const int keep = std::min(std::max(cfg_.entropyQbitsThm, 9), 14);
    scratchPool_.resize(want);
    for (size_t i = had; i < want; ++i)
    {
      scratchPool_[i].histU8.assign(256, 0);
      scratchPool_[i].histU16.assign(static_cast<size_t>(1) << keep, 0);
      scratchPool_[i].touchedBins.reserve(static_cast<size_t>(cfg_.entropyWin) * cfg_.entropyWin);
    }
  }
  return scratchPool_;
}

cv::Mat EWGEstimator::toGray01(const cv::Mat& img)
{
  CV_Assert(!img.empty());
  cv::Mat f;
  if (img.depth() == CV_16U)
    img.convertTo(f, CV_32F, 1.0 / 16383.0);
  else if (img.depth() == CV_8U)
    img.convertTo(f, CV_32F, 1.0 / 255.0);
  else if (img.depth() == CV_32F)
    f = img;
  else
    CV_Error(cv::Error::StsUnsupportedFormat, "EWG toGray01 supports CV_8U/CV_16U/CV_32F only.");

  if (f.channels() == 3)
  {
    cv::Mat g;
    cv::cvtColor(f, g, cv::COLOR_BGR2GRAY);
    return g;
  }
  CV_Assert(f.channels() == 1);
  return f;
}

void EWGEstimator::haarLevel(const cv::Mat& src32f, cv::Mat& LL, cv::Mat& LH, cv::Mat& HL, cv::Mat& HH)
{
  CV_Assert(src32f.type() == CV_32F);
  const int H = src32f.rows;
  const int W = src32f.cols;
  const int H2 = H / 2;
  const int W2 = W / 2;
  cv::Mat tmpL(H, W2, CV_32F), tmpH(H, W2, CV_32F);
  const float s = 1.0f / std::sqrt(2.0f);

  for (int y = 0; y < H; ++y)
  {
    const float* src = src32f.ptr<float>(y);
    float* tL = tmpL.ptr<float>(y);
    float* tH = tmpH.ptr<float>(y);
    for (int x = 0; x < W2; ++x)
    {
      const float a = src[2 * x];
      const float b = src[2 * x + 1];
      tL[x] = s * (a + b);
      tH[x] = s * (a - b);
    }
  }

  LL.create(H2, W2, CV_32F);
  LH.create(H2, W2, CV_32F);
  HL.create(H2, W2, CV_32F);
  HH.create(H2, W2, CV_32F);
  for (int x = 0; x < W2; ++x)
  {
    for (int y = 0; y < H2; ++y)
    {
      const float aL = tmpL.at<float>(2 * y, x);
      const float bL = tmpL.at<float>(2 * y + 1, x);
      LL.at<float>(y, x) = s * (aL + bL);
      HL.at<float>(y, x) = s * (aL - bL);

      const float aH = tmpH.at<float>(2 * y, x);
      const float bH = tmpH.at<float>(2 * y + 1, x);
      LH.at<float>(y, x) = s * (aH + bH);
      HH.at<float>(y, x) = s * (aH - bH);
    }
  }
}

float EWGEstimator::haarNoiseRatio(const cv::Mat& gray01, int sensorBits)
{
  CV_Assert(gray01.type() == CV_32F && gray01.channels() == 1);
  cv::Mat cur = gray01;
  if ((cur.rows % 2) != 0 || (cur.cols % 2) != 0)
    cv::copyMakeBorder(gray01, cur, 0, cur.rows % 2, 0, cur.cols % 2, cv::BORDER_REFLECT_101);

  cv::Mat LL, LH1, HL1, HH1;
  haarLevel(cur, LL, LH1, HL1, HH1);

  if ((LL.rows % 2) != 0 || (LL.cols % 2) != 0)
  {
    cv::Mat LLPad;
    cv::copyMakeBorder(LL, LLPad, 0, LL.rows % 2, 0, LL.cols % 2, cv::BORDER_REFLECT_101);
    cv::Mat LL2, t1, t2, t3;
    haarLevel(LLPad, LL2, t1, t2, t3);
    LL = LL2;
  }

  auto meanPow = [](const cv::Mat& m, int p) -> double {
    cv::Mat t;
    cv::pow(m, p, t);
    return cv::mean(t)[0];
  };

  const double eLow = meanPow(LL, 4);
  const double eHp1 = (meanPow(LH1, 2) + meanPow(HL1, 2) + meanPow(HH1, 2)) / 3.0;
  const double ratio = (eHp1 / (eLow + 1e-12)) * std::pow(2.0, sensorBits) * cfg_.hnrKappa;
  return static_cast<float>(std::clamp(ratio, 0.0, 1.0));
}

cv::Mat EWGEstimator::gradMagnitude01(const cv::Mat& img, bool isAlreadyGray01)
{
  cv::Mat g = isAlreadyGray01 ? img : toGray01(img);
  CV_Assert(g.type() == CV_32F && g.channels() == 1);
  cv::Mat gx, gy, mag;
  cv::Sobel(g, gx, CV_32F, 1, 0, 3);
  cv::Sobel(g, gy, CV_32F, 0, 1, 3);
  cv::magnitude(gx, gy, mag);
  return mag;
}

float EWGEstimator::percentileThreshold(const cv::Mat& mag, float perc)
{
  CV_Assert(mag.type() == CV_32F && perc >= 0.f && perc <= 1.f);
  percentileBuffer_.resize(mag.total());
  size_t idx = 0;
  for (int y = 0; y < mag.rows; ++y)
  {
    const float* p = mag.ptr<float>(y);
    for (int x = 0; x < mag.cols; ++x)
      percentileBuffer_[idx++] = p[x];
  }
  if (percentileBuffer_.empty())
    return 0.0f;
  const size_t k = std::min(percentileBuffer_.size() - 1,
                            static_cast<size_t>((1.0 - perc) * static_cast<double>(percentileBuffer_.size())));
  std::nth_element(percentileBuffer_.begin(),
                   percentileBuffer_.begin() + static_cast<long>(k),
                   percentileBuffer_.end(),
                   std::greater<float>());
  return percentileBuffer_[k];
}

std::vector<cv::Point> EWGEstimator::sampleHighGradPoints(const cv::Mat& mag)
{
  CV_Assert(mag.type() == CV_32F);
  const int H = mag.rows;
  const int W = mag.cols;
  if (H <= 2 * cfg_.border || W <= 2 * cfg_.border || cfg_.numSamples <= 0)
    return {};

  const float thr = percentileThreshold(mag, cfg_.percentile);
  std::vector<cv::Point> cand;
  cand.reserve((H * W) / 10);
  for (int y = cfg_.border; y < H - cfg_.border; ++y)
  {
    const float* p = mag.ptr<float>(y);
    for (int x = cfg_.border; x < W - cfg_.border; ++x)
    {
      if (p[x] >= thr)
        cand.emplace_back(x, y);
    }
  }
  if (cand.empty())
    return {};

  cv::RNG rng(static_cast<uint64>(cv::getTickCount()));
  for (int i = 0; i < static_cast<int>(cand.size()); ++i)
    std::swap(cand[i], cand[rng.uniform(0, static_cast<int>(cand.size()))]);

  const int gs = std::max(1, cfg_.cell);
  const int GW = std::max(1, (W + gs - 1) / gs);
  const int GH = std::max(1, (H + gs - 1) / gs);
  std::vector<std::vector<int>> grid(static_cast<size_t>(GW * GH));

  const int minDist = std::max(1, cfg_.minDistPx);
  const int R2 = minDist * minDist;
  std::vector<cv::Point> out;
  out.reserve(static_cast<size_t>(cfg_.numSamples));

  for (const cv::Point& pt : cand)
  {
    if (static_cast<int>(out.size()) >= cfg_.numSamples)
      break;
    const int gx = std::min(GW - 1, std::max(0, pt.x / gs));
    const int gy = std::min(GH - 1, std::max(0, pt.y / gs));
    bool ok = true;
    for (int yy = std::max(0, gy - 2); yy <= std::min(GH - 1, gy + 2) && ok; ++yy)
    {
      for (int xx = std::max(0, gx - 2); xx <= std::min(GW - 1, gx + 2) && ok; ++xx)
      {
        const auto& bucket = grid[yy * GW + xx];
        for (int id : bucket)
        {
          const cv::Point& q = out[id];
          const int dx = pt.x - q.x;
          const int dy = pt.y - q.y;
          if (dx * dx + dy * dy < R2)
          {
            ok = false;
            break;
          }
        }
      }
    }
    if (!ok)
      continue;

    grid[gy * GW + gx].push_back(static_cast<int>(out.size()));
    out.push_back(pt);
  }

  return out;
}

float EWGEstimator::entropyAtPointU8(const cv::Mat& u8, cv::Point p, EntropyScratch& scratch) const
{
  CV_Assert(u8.type() == CV_8U && (cfg_.entropyWin % 2) == 1);
  std::vector<int>& histU8_ = scratch.histU8;
  std::vector<int>& touchedBins_ = scratch.touchedBins;
  const int srcBits = 8;
  const int keep = std::min(std::max(cfg_.entropyQbitsRgb, 1), srcBits);
  const int shift = srcBits - keep;
  touchedBins_.clear();
  const int r = cfg_.entropyWin / 2;
  const float area = static_cast<float>(cfg_.entropyWin * cfg_.entropyWin);
  for (int dy = -r; dy <= r; ++dy)
  {
    const int yy = cv::borderInterpolate(p.y + dy, u8.rows, cv::BORDER_REFLECT_101);
    const uchar* row = u8.ptr<uchar>(yy);
    for (int dx = -r; dx <= r; ++dx)
    {
      const int xx = cv::borderInterpolate(p.x + dx, u8.cols, cv::BORDER_REFLECT_101);
      const int bin = row[xx] >> shift;
      if (histU8_[bin]++ == 0)
        touchedBins_.push_back(bin);
    }
  }
  const float entropy = entropyFromTouchedBins(histU8_, touchedBins_, area);
  for (int bin : touchedBins_)
    histU8_[bin] = 0;
  return entropy;
}

float EWGEstimator::entropyAtPointU16Q(const cv::Mat& u16, cv::Point p, EntropyScratch& scratch) const
{
  CV_Assert(u16.type() == CV_16U && (cfg_.entropyWin % 2) == 1);
  std::vector<int>& histU16_ = scratch.histU16;
  std::vector<int>& touchedBins_ = scratch.touchedBins;
  const int srcBits = 14;
  const int keep = std::min(std::max(cfg_.entropyQbitsThm, 9), srcBits);
  const int shift = std::max(0, srcBits - keep);
  const int bins = 1 << keep;
  if (static_cast<int>(histU16_.size()) != bins)
    histU16_.assign(static_cast<size_t>(bins), 0);
  touchedBins_.clear();

  const int r = cfg_.entropyWin / 2;
  const float area = static_cast<float>(cfg_.entropyWin * cfg_.entropyWin);
  for (int dy = -r; dy <= r; ++dy)
  {
    const int yy = cv::borderInterpolate(p.y + dy, u16.rows, cv::BORDER_REFLECT_101);
    const uint16_t* row = u16.ptr<uint16_t>(yy);
    for (int dx = -r; dx <= r; ++dx)
    {
      const int xx = cv::borderInterpolate(p.x + dx, u16.cols, cv::BORDER_REFLECT_101);
      const int bin = row[xx] >> shift;
      if (histU16_[bin]++ == 0)
        touchedBins_.push_back(bin);
    }
  }
  const float entropy = entropyFromTouchedBins(histU16_, touchedBins_, area);
  for (int bin : touchedBins_)
    histU16_[bin] = 0;
  return entropy;
}

float EWGEstimator::computeModalityWeight(const std::vector<float>& weights)
{
  double sum = 0.0;
  int n = 0;
  for (float w : weights)
  {
    if (w > 0.0f && std::isfinite(w))
    {
      sum += w;
      ++n;
    }
  }
  return n > 0 ? static_cast<float>(sum / n) : 0.0f;
}

void EWGEstimator::normalizeWeightMap(cv::Mat& weightMap) const
{
  if (!cfg_.normalizeWeights || weightMap.empty())
    return;
  double minv = 0.0;
  double maxv = 0.0;
  cv::minMaxLoc(weightMap, &minv, &maxv);
  if (maxv > 1e-9)
    weightMap.convertTo(weightMap, CV_32F, 1.0 / maxv);
}

EWGResult EWGEstimator::compute(const cv::Mat& rgbBgr8, const cv::Mat& thmMono16)
{
  CV_Assert(!rgbBgr8.empty() && !thmMono16.empty());
  CV_Assert((rgbBgr8.type() == CV_8UC3 || rgbBgr8.type() == CV_8U) && "RGB image must be CV_8UC3 or CV_8U.");
  CV_Assert(thmMono16.type() == CV_16U && "Thermal image must be raw CV_16U.");

  cv::Mat rgbInput = rgbBgr8;
  if (rgbInput.type() == CV_8U)
    cv::cvtColor(rgbInput, rgbInput, cv::COLOR_GRAY2BGR);

  cv::Mat rgbGray = toGray01(rgbInput);
  cv::Mat thmGray = toGray01(thmMono16);
  cv::Mat gradRgb = gradMagnitude01(rgbGray, true);
  cv::Mat gradThm = gradMagnitude01(thmGray, true);

  gradRgb *= std::exp2(cfg_.gradScalePow2Rgb);
  gradThm *= std::exp2(cfg_.gradScalePow2Thm);

  const double meanG_rgb = cv::mean(gradRgb)[0];
  const double meanG_thm = cv::mean(gradThm)[0];
  const float thrRgb = static_cast<float>(cfg_.gradThrRatio * meanG_rgb);
  const float thrThm = static_cast<float>(cfg_.gradThrRatio * meanG_thm);

  EWGResult out;
  out.rgb.sampledPoints = sampleHighGradPoints(gradRgb);
  out.thermal.sampledPoints = sampleHighGradPoints(gradThm);

  out.rgb.hnr = haarNoiseRatio(rgbGray, cfg_.hnrSensorBitsRgb);
  out.thermal.hnr = haarNoiseRatio(thmGray, cfg_.hnrSensorBitsThm);
  out.rgb.meanGradient = meanG_rgb;
  out.thermal.meanGradient = meanG_thm;

  cv::Mat rgbGrayU8;
  cv::cvtColor(rgbInput, rgbGrayU8, cv::COLOR_BGR2GRAY);

  EntropyScratch& scratch = scratchPool(1)[0];

  out.rgb.weights.reserve(out.rgb.sampledPoints.size());
  for (const cv::Point& p : out.rgb.sampledPoints)
  {
    const float g = gradRgb.at<float>(p);
    const float H = entropyAtPointU8(rgbGrayU8, p, scratch);
    float w = (g >= thrRgb ? g : 0.0f) - ((H <= cfg_.satThreshBits) ? static_cast<float>(meanG_rgb) : 0.0f);
    w *= out.rgb.hnr;
    if (cfg_.clampNegativeToZero && w < 0.0f)
      w = 0.0f;
    out.rgb.weights.push_back(w);
  }

  out.thermal.weights.reserve(out.thermal.sampledPoints.size());
  for (const cv::Point& p : out.thermal.sampledPoints)
  {
    const float g = gradThm.at<float>(p);
    const float H = entropyAtPointU16Q(thmMono16, p, scratch);
    float w = (g >= thrThm ? g : 0.0f) - ((H <= cfg_.satThreshBits) ? static_cast<float>(meanG_thm) : 0.0f);
    w *= out.thermal.hnr;
    if (cfg_.clampNegativeToZero && w < 0.0f)
      w = 0.0f;
    out.thermal.weights.push_back(w);
  }

  if (cfg_.normalizeWeights)
  {
    auto normalize = [](std::vector<float>& ws) {
      if (ws.empty())
        return;
      const auto it = std::max_element(ws.begin(), ws.end());
      if (it != ws.end() && *it > 1e-9f)
      {
        const float inv = 1.0f / *it;
        for (float& w : ws)
          w *= inv;
      }
    };
    normalize(out.rgb.weights);
    normalize(out.thermal.weights);
  }

  out.rgb.modalityWeight = computeModalityWeight(out.rgb.weights);
  out.thermal.modalityWeight = computeModalityWeight(out.thermal.weights);
  out.valid = true;
  return out;
}

cv::Mat EWGEstimator::computeRgbWeightMap(const cv::Mat& rgbBgr8)
{
  CV_Assert(!rgbBgr8.empty());
  CV_Assert(rgbBgr8.type() == CV_8UC3 || rgbBgr8.type() == CV_8U);

  cv::Mat rgbInput = rgbBgr8;
  if (rgbInput.type() == CV_8U)
    cv::cvtColor(rgbInput, rgbInput, cv::COLOR_GRAY2BGR);

  cv::Mat gray01 = toGray01(rgbInput);
  cv::Mat grad = gradMagnitude01(gray01, true);
  grad *= std::exp2(cfg_.gradScalePow2Rgb);

  const double meanG = cv::mean(grad)[0];
  const float thr = static_cast<float>(cfg_.gradThrRatio * meanG);
  const float hnr = haarNoiseRatio(gray01, cfg_.hnrSensorBitsRgb);

  cv::Mat grayU8;
  cv::cvtColor(rgbInput, grayU8, cv::COLOR_BGR2GRAY);

  EntropyScratch& scratch = scratchPool(1)[0];
  cv::Mat weightMap(grad.size(), CV_32F);
  for (int y = 0; y < grad.rows; ++y)
  {
    const float* gRow = grad.ptr<float>(y);
    float* wRow = weightMap.ptr<float>(y);
    for (int x = 0; x < grad.cols; ++x)
    {
      const float g = gRow[x];
      const float H = entropyAtPointU8(grayU8, cv::Point(x, y), scratch);
      float w = (g >= thr ? g : 0.0f) - ((H <= cfg_.satThreshBits) ? static_cast<float>(meanG) : 0.0f);
      w *= hnr;
      if (cfg_.clampNegativeToZero && w < 0.0f)
        w = 0.0f;
      wRow[x] = std::isfinite(w) ? w : 0.0f;
    }
  }

  normalizeWeightMap(weightMap);
  return weightMap;
}

cv::Mat EWGEstimator::computeThmWeightMap(const cv::Mat& thmMono16)
{
  CV_Assert(!thmMono16.empty() && thmMono16.type() == CV_16U);

  cv::Mat gray01 = toGray01(thmMono16);
  cv::Mat grad = gradMagnitude01(gray01, true);
  grad *= std::exp2(cfg_.gradScalePow2Thm);

  const double meanG = cv::mean(grad)[0];
  const float thr = static_cast<float>(cfg_.gradThrRatio * meanG);
  const float hnr = haarNoiseRatio(gray01, cfg_.hnrSensorBitsThm);

  EntropyScratch& scratch = scratchPool(1)[0];
  cv::Mat weightMap(grad.size(), CV_32F);
  for (int y = 0; y < grad.rows; ++y)
  {
    const float* gRow = grad.ptr<float>(y);
    float* wRow = weightMap.ptr<float>(y);
    for (int x = 0; x < grad.cols; ++x)
    {
      const float g = gRow[x];
      const float H = entropyAtPointU16Q(thmMono16, cv::Point(x, y), scratch);
      float w = (g >= thr ? g : 0.0f) - ((H <= cfg_.satThreshBits) ? static_cast<float>(meanG) : 0.0f);
      w *= hnr;
      if (cfg_.clampNegativeToZero && w < 0.0f)
        w = 0.0f;
      wRow[x] = std::isfinite(w) ? w : 0.0f;
    }
  }

  normalizeWeightMap(weightMap);
  return weightMap;
}

// Frame-level preparation, independent of the points.
EWGEstimator::ModalityPreprocess EWGEstimator::prepareRgb(const cv::Mat& rgbBgr8)
{
  CV_Assert(!rgbBgr8.empty());
  CV_Assert(rgbBgr8.type() == CV_8UC3 || rgbBgr8.type() == CV_8U);
  cv::Mat rgbInput = rgbBgr8;
  if (rgbInput.type() == CV_8U)
    cv::cvtColor(rgbInput, rgbInput, cv::COLOR_GRAY2BGR);

  cv::Mat gray01 = toGray01(rgbInput);

  ModalityPreprocess prep;
  prep.gradient = gradMagnitude01(gray01, true);
  prep.gradient *= std::exp2(cfg_.gradScalePow2Rgb);
  prep.meanGradient = cv::mean(prep.gradient)[0];
  prep.gradientThreshold = static_cast<float>(cfg_.gradThrRatio * prep.meanGradient);
  prep.hnr = haarNoiseRatio(gray01, cfg_.hnrSensorBitsRgb);
  cv::cvtColor(rgbInput, prep.entropySource, cv::COLOR_BGR2GRAY);
  prep.valid = true;
  return prep;
}

std::vector<float> EWGEstimator::computeRgbWeights(const ModalityPreprocess& prep,
                                                   const std::vector<cv::Point>& points)
{
  CV_Assert(prep.valid && prep.entropySource.type() == CV_8U);
  const cv::Mat& grad = prep.gradient;
  const cv::Mat& grayU8 = prep.entropySource;
  const double meanG = prep.meanGradient;
  const float thr = prep.gradientThreshold;
  const float hnr = prep.hnr;

  // Iterations are independent (per-thread entropy scratch), so results do not depend on thread count.
  const int numPoints = static_cast<int>(points.size());
  std::vector<float> weights(points.size(), 0.0f);
  const int threads = weightLoopThreads(points.size());
  std::vector<EntropyScratch>& pool = scratchPool(threads);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
  for (int i = 0; i < numPoints; ++i)
  {
    const cv::Point& p = points[i];
    if (p.x < 0 || p.y < 0 || p.x >= grad.cols || p.y >= grad.rows)
      continue;  // weights[i] is pre-filled with 0.
    const float g = grad.at<float>(p);
    const float H = entropyAtPointU8(grayU8, p, pool[currentThreadIndex()]);
    float w = (g >= thr ? g : 0.0f) - ((H <= cfg_.satThreshBits) ? static_cast<float>(meanG) : 0.0f);
    w *= hnr;
    if (cfg_.clampNegativeToZero && w < 0.0f)
      w = 0.0f;
    weights[i] = w;
  }
  return weights;
}

EWGEstimator::ModalityPreprocess EWGEstimator::prepareThm(const cv::Mat& thmMono16)
{
  CV_Assert(!thmMono16.empty() && thmMono16.type() == CV_16U);
  cv::Mat gray01 = toGray01(thmMono16);

  ModalityPreprocess prep;
  prep.gradient = gradMagnitude01(gray01, true);
  prep.gradient *= std::exp2(cfg_.gradScalePow2Thm);
  prep.meanGradient = cv::mean(prep.gradient)[0];
  prep.gradientThreshold = static_cast<float>(cfg_.gradThrRatio * prep.meanGradient);
  prep.hnr = haarNoiseRatio(gray01, cfg_.hnrSensorBitsThm);
  // Entropy window reads the raw 14-bit counts (shared, read-only).
  prep.entropySource = thmMono16;
  prep.valid = true;
  return prep;
}

std::vector<float> EWGEstimator::computeThmWeights(const ModalityPreprocess& prep,
                                                   const std::vector<cv::Point>& points)
{
  CV_Assert(prep.valid && prep.entropySource.type() == CV_16U);
  const cv::Mat& grad = prep.gradient;
  const cv::Mat& thmMono16 = prep.entropySource;
  const double meanG = prep.meanGradient;
  const float thr = prep.gradientThreshold;
  const float hnr = prep.hnr;

  // Independent per point, as in computeRgbWeights().
  const int numPoints = static_cast<int>(points.size());
  std::vector<float> weights(points.size(), 0.0f);
  const int threads = weightLoopThreads(points.size());
  std::vector<EntropyScratch>& pool = scratchPool(threads);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
  for (int i = 0; i < numPoints; ++i)
  {
    const cv::Point& p = points[i];
    if (p.x < 0 || p.y < 0 || p.x >= grad.cols || p.y >= grad.rows)
      continue;  // weights[i] is pre-filled with 0.
    const float g = grad.at<float>(p);
    const float H = entropyAtPointU16Q(thmMono16, p, pool[currentThreadIndex()]);
    float w = (g >= thr ? g : 0.0f) - ((H <= cfg_.satThreshBits) ? static_cast<float>(meanG) : 0.0f);
    w *= hnr;
    if (cfg_.clampNegativeToZero && w < 0.0f)
      w = 0.0f;
    weights[i] = w;
  }
  return weights;
}

}  // namespace dso

