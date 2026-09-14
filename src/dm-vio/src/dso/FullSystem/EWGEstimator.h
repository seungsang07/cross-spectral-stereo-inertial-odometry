#pragma once

#include <opencv2/opencv.hpp>

#include <vector>

namespace dso
{

// Per-point entropy-weighted gradient (EWG); SpectralWeightPipeline turns the weights into SRW.
struct ModalityWeightResult
{
  std::vector<cv::Point> sampledPoints;
  std::vector<float> weights;
  float hnr = 0.0f;
  double meanGradient = 0.0;
  float modalityWeight = 0.0f;
};

struct EWGResult
{
  ModalityWeightResult rgb;
  ModalityWeightResult thermal;
  bool valid = false;
};

struct EWGEstimatorConfig
{
  int numSamples = 200;
  float percentile = 0.90f;
  int border = 2;
  int cell = 8;
  int minDistPx = 16;

  float satThreshBits = 0.01f;
  float gradThrRatio = 0.01f;
  int entropyWin = 9;
  // Quantization bits of the local entropy histogram, independent of the sensor bit depth.
  int entropyQbitsRgb = 8;
  int entropyQbitsThm = 14;
  // Sensor bit depth B of Eq. (3): 8 for RGB, 14 for raw thermal.
  int hnrSensorBitsRgb = 8;
  int hnrSensorBitsThm = 14;
  // kappa of Eq. (3).
  float hnrKappa = 1.0f;
  float gradScalePow2Rgb = 0.0f;
  // Default matches setting_ewgGradScalePow2Thm.
  float gradScalePow2Thm = 1.4f;

  bool clampNegativeToZero = true;
  bool normalizeWeights = false;

  // Threads for the per-point weight loops; affects speed only, never the weights.
  int weightThreads = 8;
};

class EWGEstimator
{
 public:
  explicit EWGEstimator(const EWGEstimatorConfig& config = EWGEstimatorConfig());

  EWGResult compute(const cv::Mat& rgbBgr8, const cv::Mat& thmMono16);

  // Per-frame preprocessing of one modality, shared by all per-point weights and the HNR.
  struct ModalityPreprocess
  {
    // Already scaled by 2^gradScalePow2 of this modality.
    cv::Mat gradient;
    // CV_8U gray for RGB, raw CV_16U for thermal (shares the frame buffer, read-only).
    cv::Mat entropySource;
    double meanGradient = 0.0;
    float gradientThreshold = 0.0f;
    float hnr = 0.0f;
    bool valid = false;
  };

  ModalityPreprocess prepareRgb(const cv::Mat& rgbBgr8);
  ModalityPreprocess prepareThm(const cv::Mat& thmMono16);

  std::vector<float> computeRgbWeights(const ModalityPreprocess& prep,
                                       const std::vector<cv::Point>& points);
  std::vector<float> computeThmWeights(const ModalityPreprocess& prep,
                                       const std::vector<cv::Point>& points);
  cv::Mat computeRgbWeightMap(const cv::Mat& rgbBgr8);
  cv::Mat computeThmWeightMap(const cv::Mat& thmMono16);

 private:
  // Per-thread entropy scratch; cache-line aligned to avoid false sharing.
  struct alignas(64) EntropyScratch
  {
    std::vector<int> histU8;
    std::vector<int> histU16;
    std::vector<int> touchedBins;
  };

  static cv::Mat toGray01(const cv::Mat& img);
  static void haarLevel(const cv::Mat& src32f, cv::Mat& LL, cv::Mat& LH, cv::Mat& HL, cv::Mat& HH);
  float haarNoiseRatio(const cv::Mat& gray01, int sensorBits);

  static cv::Mat gradMagnitude01(const cv::Mat& img01GrayOrInput, bool isAlreadyGray01 = false);
  float percentileThreshold(const cv::Mat& mag, float perc);
  std::vector<cv::Point> sampleHighGradPoints(const cv::Mat& mag);

  float entropyAtPointU8(const cv::Mat& u8, cv::Point p, EntropyScratch& scratch) const;
  float entropyAtPointU16Q(const cv::Mat& u16, cv::Point p, EntropyScratch& scratch) const;

  // Allocated once and reused across frames.
  std::vector<EntropyScratch>& scratchPool(int threads);
  int weightLoopThreads(size_t numPoints) const;

  static float computeModalityWeight(const std::vector<float>& weights);
  void normalizeWeightMap(cv::Mat& weightMap) const;

 private:
  EWGEstimatorConfig cfg_;
  std::vector<float> percentileBuffer_;
  std::vector<EntropyScratch> scratchPool_;
};

}  // namespace dso

