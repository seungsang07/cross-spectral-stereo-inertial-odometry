#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "FullSystem/CrossSpectralMatchSelector.h"

namespace dso
{

struct FrameHessian;
class CalibHessian;

struct StereoJob
{
    int frameId;          // fh->shell->id
    double timestamp;
    cv::Mat rgbMono8;     // rectified RGB (mono8)
    cv::Mat thmMono8;     // rectified THM (mono8)
    std::string model;
};

// Triangulated matches for one frame; isPrior marks anchor-grade depths. Depths are positive +z in metres.
struct StereoResult
{
    int frameId;
    std::vector<cv::Point2f> ptsRgb;
    std::vector<cv::Point2f> ptsThm;
    std::vector<float> zRgb;          // +z (m)
    std::vector<float> zThm;          // +z (m)
    std::vector<char>  isPrior;       // 1: priorOk, 0: seedOk only
    std::vector<float> conf;          // matcher confidence, -1 when unavailable
};

// Runs the RoMa RGB/thermal matcher on a worker thread; only the newest pending job is kept.
class CrossSpectralStereoMatcher
{
public:
    explicit CrossSpectralStereoMatcher(CalibHessian* HCalib);
    ~CrossSpectralStereoMatcher();

    CrossSpectralStereoMatcher(const CrossSpectralStereoMatcher&) = delete;
    CrossSpectralStereoMatcher& operator=(const CrossSpectralStereoMatcher&) = delete;

    void start();
    void stop();

    void configure(const RectifiedStereoConfig& cfg) { cfg_ = cfg; }

    // Also used directly by the synchronous matching path.
    CrossSpectralMatchSelector& selector() { return *selector_; }

    /// Queue one frame for matching, replacing any job that has not started yet.
    void enqueue(StereoJob&& job);

    /// Take the result for `frameId` if it is ready, leaving results for other frames queued.
    bool popResultForFrame(int frameId, StereoResult& out);

    // Take the oldest result for any frame; false when the queue is empty.
    bool popAnyResult(StereoResult& out);

    // Call the RoMa service directly.
    std::vector<CrossSpectralMatch> match(const cv::Mat& rgbMono8, const cv::Mat& thmMono8, const std::string& model);

private:
    void workerLoop();

    CalibHessian* HCalib_ = nullptr;
    CrossSpectralMatchSelector* selector_ = nullptr;
    RectifiedStereoConfig cfg_;

    std::thread thread_;
    std::atomic<bool> running_{false};

    std::mutex jobMtx_;
    std::condition_variable jobCv_;
    std::queue<StereoJob> jobs_;

    std::mutex resMtx_;
    std::queue<StereoResult> results_;
};

}
