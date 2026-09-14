#include "ThermalNormalizer.h"

namespace oddeye
{

cv::Mat ThermalNormalizer::toU8(const cv::Mat& thm16)
{
    CV_Assert(!thm16.empty());
    CV_Assert(thm16.type() == CV_16UC1 || thm16.type() == CV_32FC1 || thm16.type() == CV_64FC1);

    cv::Mat thm16f;
    if (thm16.type() == CV_16UC1)
        thm16.convertTo(thm16f, CV_32F);
    else
        thm16.convertTo(thm16f, CV_32F);

    cv::Mat out8;

    switch (mode_)
    {
        case Mode::Fieldscale:
        {
            cv::Mat fs_out = fieldscale_.process(thm16f);
            fs_out.convertTo(out8, CV_8U);
            break;
        }

        case Mode::MinMax:
        {
            double minVal, maxVal;
            cv::minMaxLoc(thm16f, &minVal, &maxVal);
            if (maxVal - minVal < 1e-6)
                maxVal = minVal + 1.0;

            thm16f.convertTo(
                out8, CV_8U,
                255.0 / (maxVal - minVal),
                -minVal * 255.0 / (maxVal - minVal)
            );
            break;
        }

        case Mode::Fixed:
        {
            double minV = fixedMin_;
            double maxV = fixedMax_;
            if (maxV - minV < 1e-6)
                maxV = minV + 1.0;

            cv::Mat tmp;
            thm16f.convertTo(tmp, CV_32F);

            tmp = (tmp - (float)minV) * (float)(255.0 / (maxV - minV));
            cv::threshold(tmp, tmp, 255.0, 255.0, cv::THRESH_TRUNC);
            cv::threshold(tmp, tmp, 0.0,   0.0,   cv::THRESH_TOZERO);
            tmp.convertTo(out8, CV_8U);
            break;
        }

        default:
        {
            thm16f.convertTo(out8, CV_8U, 1.0 / 16.0);
            break;
        }
    }

    return out8;
}

}
