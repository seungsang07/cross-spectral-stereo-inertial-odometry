#pragma once

#include <vector>
#include <math.h>
#include "IMUInitialization/GravityInitializer.h"

#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <cv_bridge/cv_bridge.h>

#include <sophus/sim3.hpp>
#include <Eigen/Geometry>

namespace dso
{
class CalibHessian;

// One RGB/thermal correspondence in rectified pixel coordinates.
struct CrossSpectralMatch {
    cv::Point2f p_rgb;
    cv::Point2f p_thm;
    // Matcher confidence in (0, 1); -1 if the server did not report one.
    float conf = -1.f;
};

struct RectifiedStereoConfig
{
    float fx         = 0.f;  // px
    float baseline   = 0.f;  // |Tx| (m)
    float depthMin   = 0.05f;
    float depthMax   = 100.f;
    float maxYDiffPx = 1.0f;
};

struct StereoDepthQuality
{
    float zRGB = -1.f;
    float zTHM = -1.f;

    float parallaxDeg = 0.f;
    float lineDist = 1e9f;       // |X1 - X2|
    float reprojErrRGB = 1e9f;   // px
    float reprojErrTHM = 1e9f;   // px

    bool seedOk = false;   // usable as a soft stereo seed
    bool priorOk = false;  // can be promoted to a hard depth prior (anchor)
};

struct StereoTriangulation
{
    float zRGB = -1.f;
    float zTHM = -1.f;
    float parallaxDeg = 0.f;
    float lineDist = 0.f;     // |X1 - X2|
    Eigen::Vector3f X_rgb = Eigen::Vector3f::Zero();
};

// Filters cross-spectral matches by gradient agreement and grades their triangulated depth.
class CrossSpectralMatchSelector
{
public:
    CrossSpectralMatchSelector();
    explicit CrossSpectralMatchSelector(CalibHessian* HCalib);

    // Triangulates a match by intersecting both viewing rays.
    bool triangulateMatch(
        const cv::Point2f& pRGB,
        const cv::Point2f& pTHM,
        StereoTriangulation& tri) const;

    // Grades a triangulation by parallax, ray distance and reprojection error.
    bool computeStereoQuality(
        const cv::Point2f& pRGB,
        const cv::Point2f& pTHM,
        const StereoTriangulation& tri,
        StereoDepthQuality& q) const;

    // Keeps matches whose gradients agree; desiredNumPoints <= 0 keeps all candidates.
    void selectMatches(
        const cv::Mat& imgRGB,
        const cv::Mat& imgTHM,
        const std::vector<CrossSpectralMatch>& inMatches,
        std::vector<CrossSpectralMatch>& outMatches,
        int desiredNumPoints,
        bool useGradientFilter = true) const;

private:
    struct MatchGradients
    {
        float gxRgb, gyRgb, magRgb;
        float gxThm, gyThm, magThm;
        float cosAngleAbs;
        bool  valid;
    };

    // Gradient strength times direction agreement.
    float gradientScore(const MatchGradients& g) const;

    MatchGradients computeMatchGradients(
        const cv::Mat& rgbF32,
        const cv::Mat& thmF32,
        const cv::Point2f& pRGB,
        const cv::Point2f& pTHM) const;

    CalibHessian* HCalib_ = nullptr;
};

} // namespace dso
