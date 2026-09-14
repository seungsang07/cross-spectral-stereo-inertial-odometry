/**
* This file is part of DSO, written by Jakob Engel.
* It has been modified by Lukas von Stumberg for the inclusion in DM-VIO (http://vision.in.tum.de/dm-vio).
*
* Copyright 2022 Lukas von Stumberg <lukas dot stumberg at tum dot de>
* Copyright 2016 Technical University of Munich and Intel.
* Developed by Jakob Engel <engelj at in dot tum dot de>,
* for more information see <http://vision.in.tum.de/dso>.
* If you use this code, please cite the respective publications as
* listed on the above website.
*
* DSO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* DSO is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with DSO. If not, see <http://www.gnu.org/licenses/>.
*/




#pragma once
#include <vector>
#include <string>

#include "util/NumType.h"
#include "util/MinimalImage.h"
#include "map"

namespace cv {
        class Mat;
}

namespace dmvio
{
class TransformDSOToIMU;

enum SystemStatus
{
    // No poses sent yet: at start, after reset, and when CoarseInitializer sets its first frame.
    VISUAL_INIT,
    // Visual-only odometry without scale; sent after visual initialization.
    VISUAL_ONLY,
    // IMU used in coarse tracking; sent just before the first publishTransformDSOToIMU.
    VISUAL_INERTIAL
};
}

namespace dso
{

class FrameHessian;
class CalibHessian;
class FrameShell;

namespace IOWrap
{
// Poses are in DSO frame (arbitrary scale); use publishTransformDSOToIMU for metric poses (pass worldToCam).

class Output3DWrapper
{
public:
        Output3DWrapper() {}
        virtual ~Output3DWrapper() {}

        // Called after each KF optimization; do not keep the passed object after returning.
        virtual void publishTransformDSOToIMU(const dmvio::TransformDSOToIMU& transformDSOToIMU) {}

        virtual void publishSystemStatus(dmvio::SystemStatus systemStatus) {}


        // connectivity per frame pair: [0] active, [1] marginalized residuals.
        virtual void publishGraph(const std::map<uint64_t,Eigen::Vector2i, std::less<uint64_t>, Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i> > > &connectivity) {}





        // final=false: all window KFs after optimization; final=true: a KF just before marginalization.
        virtual void publishKeyframes(std::vector<FrameHessian*> &frames, bool final, CalibHessian* HCalib, int camNums) {}

        virtual void publishCamPose(FrameShell* frame, CalibHessian* HCalib) {}



        virtual void setActiveCamCount(int) {}


        // Called before the frame is tracked (no pose yet).
        virtual void pushLiveFrame(FrameHessian* image) {}





        // Only called if needPushDepthImage() returned true.
        virtual void pushDepthImage(MinimalImageB3* image) {}
        virtual bool needPushDepthImage() {return false;}
        
        virtual void pushDepthImagePerCam(std::vector<MinimalImageB3*> images) {}



        // Inverse depth: <= 0 for pixels without a value.
        virtual void pushDepthImageFloat(MinimalImageF* image, FrameHessian* KF ) {}

        virtual void join() {}

        virtual void reset() {}

};

}
}
