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

#include <stdio.h>
#include <cmath>
#include "util/settings.h"

#include <pangolin/pangolin.h>
#include "KeyFrameDisplay.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/ImmaturePoint.h"
#include "util/FrameShell.h"

namespace dso
{
namespace IOWrap
{

KeyFrameDisplay::KeyFrameDisplay()
{
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		originalInputSparse[cam_id] = 0;
		numSparsePoints_cam[cam_id]=0;
	}
	numSparseBufferSize=0;

	id = 0;
	active= true;
	camToWorld = SE3();

	needRefresh=true;

	my_scaledTH =1e10;
	my_absTH = 1e10;
	my_minRelBS = 0;
	my_sparsifyFactor = 1;
	my_imgColor = true;

	numGLBufferPoints[0]=0;
	numGLBufferPoints[1]=0;
	bufferValid = false;

    hasThermalRaw_ = false;
    thermalW_ = thermalH_ = 0;
    thermalRaw_.clear();
}

void KeyFrameDisplay::setFromF(FrameShell* frame, CalibHessian* HCalib)
{
	id = frame->id;
    for(int cam_id=0; cam_id<setting_numCams && cam_id<MAX_CAM_NUM; cam_id++)
    {
        fx_[cam_id] = HCalib->fxl_cam(cam_id);
        fy_[cam_id] = HCalib->fyl_cam(cam_id);
        cx_[cam_id] = HCalib->cxl_cam(cam_id);
        cy_[cam_id] = HCalib->cyl_cam(cam_id);
        width_[cam_id]  = wG_cam[cam_id][0];
        height_[cam_id] = hG_cam[cam_id][0];
        fxi_[cam_id] = 1.0f / fx_[cam_id];
        fyi_[cam_id] = 1.0f / fy_[cam_id];
        cxi_[cam_id] = -cx_[cam_id] / fx_[cam_id];
        cyi_[cam_id] = -cy_[cam_id] / fy_[cam_id];
    }
	camToWorld = frame->camToWorld;
	needRefresh=true;
}

void KeyFrameDisplay::setFromKF(FrameHessian* fh, CalibHessian* HCalib, bool stereoStatus, int numCams)
{
	setFromF(fh->shell, HCalib);

	bool nucStatus=!stereoStatus;

    // Cache per-camera lvl0 intrinsics.
    for(int cam_id=0; cam_id<numCams && cam_id<MAX_CAM_NUM; cam_id++)
    {
        fx_[cam_id] = HCalib->fxl_cam(cam_id);
        fy_[cam_id] = HCalib->fyl_cam(cam_id);
        cx_[cam_id] = HCalib->cxl_cam(cam_id);
        cy_[cam_id] = HCalib->cyl_cam(cam_id);
        width_[cam_id]  = wG_cam[cam_id][0];
        height_[cam_id] = hG_cam[cam_id][0];
        fxi_[cam_id] = 1.0f / fx_[cam_id];
        fyi_[cam_id] = 1.0f / fy_[cam_id];
        cxi_[cam_id] = -cx_[cam_id] / fx_[cam_id];
        cyi_[cam_id] = -cy_[cam_id] / fy_[cam_id];
    }

    // Cache lvl0 thermal raw intensities.
    hasThermalRaw_ = false;
    thermalRaw_.clear();
    thermalW_ = thermalH_ = 0;
    if(numCams > THERMAL && fh != nullptr && (int)fh->dI.size() > THERMAL && fh->dI[THERMAL] != nullptr)
    {
        thermalW_ = wG_cam[THERMAL][0];
        thermalH_ = hG_cam[THERMAL][0];
        if(thermalW_ > 0 && thermalH_ > 0)
        {
            thermalRaw_.resize((size_t)thermalW_ * (size_t)thermalH_);
            Eigen::Vector3f* src = fh->dI[THERMAL];
            for(int i=0;i<thermalW_*thermalH_;i++)
                thermalRaw_[i] = src[i][0];
            hasThermalRaw_ = true;
        }
    }

	int npoints = 	fh->immaturePoints.size() +
					fh->pointHessians.size() +
					fh->pointHessiansMarginalized.size() +
					fh->pointHessiansOut.size();

	if(numSparseBufferSize < npoints)
	{
		numSparseBufferSize = npoints+100;

		for(int cam_id=0; cam_id<numCams; cam_id++)
		{
			if(originalInputSparse[cam_id] != 0)
			{ 
				delete[] originalInputSparse[cam_id];
				originalInputSparse[cam_id] = nullptr;
			}
			originalInputSparse[cam_id] = new InputPointSparse<MAX_RES_PER_POINT>[numSparseBufferSize];
		}
	}

	InputPointSparse<MAX_RES_PER_POINT>* pc_cam[numCams];
	for(int cam_id=0; cam_id<numCams; cam_id++)
	{
		pc_cam[cam_id] = originalInputSparse[cam_id];
		numSparsePoints_cam[cam_id]=0;
	}

	for(ImmaturePoint* p : fh->immaturePoints)
	{
		if(nucStatus && p->cam_id==THERMAL) continue;
		for(int i=0;i<patternNum;i++)
			pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].color[i] = p->color[i];
		
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].u = p->u;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].v = p->v;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idpeth = (p->idepth_max+p->idepth_min)*0.5f;
        pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idepth_matched = p->idepth_matched;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idepth_hessian = 1000;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].relObsBaseline = 0;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].numGoodRes = 1;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].status = 0;
		numSparsePoints_cam[p->cam_id]++;
	}

	for(PointHessian* p : fh->pointHessians)
	{
		if(nucStatus && p->cam_id==THERMAL) continue;

		for(int i=0;i<patternNum;i++)
		{
			pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].color[i] = p->color[i];
		}
		
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].u = p->u;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].v = p->v;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idpeth = p->idepth_scaled;
        pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idepth_matched = p->idepth_matched;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].relObsBaseline = p->maxRelBaseline;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idepth_hessian = p->idepth_hessian;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].numGoodRes =  0;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].status=1;
		numSparsePoints_cam[p->cam_id]++;
	}

	for(PointHessian* p : fh->pointHessiansMarginalized)
	{
		if(nucStatus && p->cam_id==THERMAL) continue;

		for(int i=0;i<patternNum;i++)
			pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].color[i] = p->color[i];
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].u = p->u;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].v = p->v;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idpeth = p->idepth_scaled;
        pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idepth_matched = p->idepth_matched;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].relObsBaseline = p->maxRelBaseline;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idepth_hessian = p->idepth_hessian;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].numGoodRes =  0;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].status=2;
		numSparsePoints_cam[p->cam_id]++;
	}

	for(PointHessian* p : fh->pointHessiansOut)
	{
		if(nucStatus && p->cam_id==THERMAL) continue;

		for(int i=0;i<patternNum;i++)
			pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].color[i] = p->color[i];

		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].u = p->u;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].v = p->v;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idpeth = p->idepth_scaled;
        pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idepth_matched = p->idepth_matched;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].relObsBaseline = p->maxRelBaseline;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].idepth_hessian = p->idepth_hessian;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].numGoodRes =  0;
		pc_cam[p->cam_id][numSparsePoints_cam[p->cam_id]].status=3;
		numSparsePoints_cam[p->cam_id]++;
	}

	camToWorld = fh->PRE_camToWorld;
	needRefresh=true;
}

KeyFrameDisplay::~KeyFrameDisplay()
{
	for(int cam_id=0; cam_id<setting_numCams; cam_id++)
	{
		if(originalInputSparse[cam_id] != 0)
		{
			delete[] originalInputSparse[cam_id];
			originalInputSparse[cam_id] = nullptr;
		}
	}
}

unsigned char pointCloudColorPerCam[MAX_CAM_NUM][3] =
{
    { 40,  90, 200}, // RGB: blue
    {220,  90,  30}, // THERMAL: orange
};

bool KeyFrameDisplay::refreshPC(bool canRefresh, float scaledTH, float absTH,
                                float minBS, int sparsity, bool imgColor, int cam_id)
{
    if(canRefresh)
    {
        needRefresh = needRefresh ||
                my_scaledTH != scaledTH ||
                my_absTH != absTH ||
                my_minRelBS != minBS ||
                my_sparsifyFactor != sparsity ||
                my_imgColor != imgColor;
    }

    if(!needRefresh) return false;
    needRefresh = false;

    my_scaledTH = scaledTH;
    my_absTH = absTH;
    my_minRelBS = minBS;
    my_sparsifyFactor = sparsity;
    my_imgColor = imgColor;

    int total_numSparsePoints = 0;
    for(int cid = 0; cid < setting_numCams; cid++)
        total_numSparsePoints += numSparsePoints_cam[cid];

    if(total_numSparsePoints == 0)
        return false;

    Vec3f* tmpVertexBuffer[setting_numCams];
    Vec3b* tmpColorBuffer[setting_numCams];
    for(int cid=0; cid<setting_numCams; cid++)
    {
        tmpVertexBuffer[cid] = new Vec3f[numSparsePoints_cam[cid]*patternNum];
        tmpColorBuffer[cid]  = new Vec3b[numSparsePoints_cam[cid]*patternNum];
    }

    int vertexBufferNumPoints[setting_numCams] = {0};

    for(int cid=0; cid<setting_numCams; cid++)
    {
        for(int i = 0; i < numSparsePoints_cam[cid]; i++)
        {
            // Only active (1) and marginalized (2) points are drawn.
            if(originalInputSparse[cid][i].status != 1 && originalInputSparse[cid][i].status != 2)
                continue;

            if(originalInputSparse[cid][i].idpeth < 0) 
                continue;
            float depth = 1.0f / originalInputSparse[cid][i].idpeth;
            float depth4 = depth*depth; 
            depth4 *= depth4;
            float var = (1.0f / (originalInputSparse[cid][i].idepth_hessian + 0.01));
            if(var * depth4 > my_scaledTH) 
                continue;
            if(var > my_absTH) 
                continue;
            if(originalInputSparse[cid][i].relObsBaseline < my_minRelBS) 
                continue;

            for(int pnt=0; pnt<patternNum; pnt++)
            {
                if(my_sparsifyFactor > 1 && rand()%my_sparsifyFactor != 0)
                    continue;

                int dx = patternP[pnt][0];
                int dy = patternP[pnt][1];

                float X = ((originalInputSparse[cid][i].u + dx)*fxi_[cid] + cxi_[cid]) * depth;
                float Y = ((originalInputSparse[cid][i].v + dy)*fyi_[cid] + cyi_[cid]) * depth;
                float Z = depth*(1 + 2*fxi_[cid] * (rand()/(float)RAND_MAX - 0.5f));

                tmpVertexBuffer[cid][vertexBufferNumPoints[cid]][0] = X;
                tmpVertexBuffer[cid][vertexBufferNumPoints[cid]][1] = Y;
                tmpVertexBuffer[cid][vertexBufferNumPoints[cid]][2] = Z;

                if(my_imgColor)
                {
                    // Both modalities are in 0..255 (thermal pre-scaled by setting_thermalScale).
                    const unsigned char c = originalInputSparse[cid][i].color[pnt];
                    tmpColorBuffer[cid][vertexBufferNumPoints[cid]][0] = c;
                    tmpColorBuffer[cid][vertexBufferNumPoints[cid]][1] = c;
                    tmpColorBuffer[cid][vertexBufferNumPoints[cid]][2] = c;
                }
                else
                {
                    tmpColorBuffer[cid][vertexBufferNumPoints[cid]][0] = pointCloudColorPerCam[cid][0];
                    tmpColorBuffer[cid][vertexBufferNumPoints[cid]][1] = pointCloudColorPerCam[cid][1];
                    tmpColorBuffer[cid][vertexBufferNumPoints[cid]][2] = pointCloudColorPerCam[cid][2];
                }

                vertexBufferNumPoints[cid]++;
            }
        }
    }

    for(int cid=0; cid<setting_numCams; cid++)
    {
        numGLBufferGoodPoints[cid] = vertexBufferNumPoints[cid];

        if(numGLBufferGoodPoints[cid] > 0)
        {
            if(numGLBufferGoodPoints[cid] > numGLBufferPoints[cid])
            {
                numGLBufferPoints[cid] = numGLBufferGoodPoints[cid] * 1.3;
                vertexBuffer[cid].Reinitialise( pangolin::GlArrayBuffer,
                                                numGLBufferPoints[cid], 
                                                GL_FLOAT, 3, GL_DYNAMIC_DRAW );
                colorBuffer[cid].Reinitialise( pangolin::GlArrayBuffer, 
                                               numGLBufferPoints[cid], 
                                               GL_UNSIGNED_BYTE, 3, GL_DYNAMIC_DRAW );
            }

            vertexBuffer[cid].Upload(tmpVertexBuffer[cid],
                    sizeof(float)*3*numGLBufferGoodPoints[cid], 0);
            colorBuffer[cid].Upload(tmpColorBuffer[cid],
                    sizeof(unsigned char)*3*numGLBufferGoodPoints[cid], 0);
        }
        else
        {
            numGLBufferPoints[cid] = 0;
        }

        delete[] tmpVertexBuffer[cid];
        delete[] tmpColorBuffer[cid];
    }

    bufferValid = true;
    return true;
}

struct PointXYZRGB {
    float x, y, z;
    uint8_t r, g, b;
};

std::vector<PointWithInfo> KeyFrameDisplay::extractCurrentPointCloud(
        float scaledTH, float absTH,
        float minBS, int sparsity, int cam_id)
{
    std::vector<PointWithInfo> output;
    if(numSparsePoints_cam[cam_id] == 0)
        return output;

    auto sampleThermalNN = [&](float uf, float vf) -> float
    {
        if(!hasThermalRaw_ || thermalW_ <= 0 || thermalH_ <= 0) return 0.0f;
        int u = (int)std::lround(uf);
        int v = (int)std::lround(vf);
        if(u < 0 || v < 0 || u >= thermalW_ || v >= thermalH_) return 0.0f;
        return thermalRaw_[(size_t)v * (size_t)thermalW_ + (size_t)u];
    };

    for(int i = 0; i < numSparsePoints_cam[cam_id]; i++)
    {
        // Same point selection as refreshPC.
        if(originalInputSparse[cam_id][i].status != 1 && originalInputSparse[cam_id][i].status != 2)
            continue;

        if(originalInputSparse[cam_id][i].idpeth <= 0)
            continue;

        float depth = 1.0f / originalInputSparse[cam_id][i].idpeth;
        float depth4 = depth*depth; 
        depth4 *= depth4;
        float var = 1.0f / (originalInputSparse[cam_id][i].idepth_hessian + 0.01f);
        if(var * depth4 > scaledTH) continue;
        if(var > absTH) continue;
        if(originalInputSparse[cam_id][i].relObsBaseline < minBS) continue;

        for(int pnt = 0; pnt < patternNum; pnt++)
        {
            if(sparsity > 1 && rand() % sparsity != 0)
                continue;

            int dx = patternP[pnt][0];
            int dy = patternP[pnt][1];
            float x = ((originalInputSparse[cam_id][i].u + dx)*fxi_[cam_id] + cxi_[cam_id])*depth;
            float y = ((originalInputSparse[cam_id][i].v + dy)*fyi_[cam_id] + cyi_[cam_id])*depth;
            float z = depth;

            PointWithInfo pc;
            pc.position = Eigen::Vector3f(x,y,z);
            pc.cam_id = (unsigned int)cam_id;

            // Intensity: 0 for RGB-only; thermal raw for thermal and RGB-THERMAL matched points.
            pc.intensity = 0.0f;
            if(hasThermalRaw_)
            {
                if(cam_id == THERMAL)
                {
                    pc.intensity = sampleThermalNN(originalInputSparse[cam_id][i].u + dx,
                                                   originalInputSparse[cam_id][i].v + dy);
                }
                else if(cam_id == RGB && std::isfinite(originalInputSparse[cam_id][i].idepth_matched) &&
                        std::fabs(originalInputSparse[cam_id][i].idepth_matched) > 0.0f)
                {
                    // RGB -> THERMAL projection using rectified intrinsics.
                    const Sophus::SE3f T_thm_rgb = T_ref_cam[THERMAL].inverse().cast<float>();
                    const Eigen::Vector3f p_rgb(x,y,z);
                    const Eigen::Vector3f p_thm = T_thm_rgb * p_rgb;
                    if(p_thm.z() > 1e-6f && fx_[THERMAL] > 1e-6f && fy_[THERMAL] > 1e-6f)
                    {
                        const float uThm = fx_[THERMAL] * (p_thm.x()/p_thm.z()) + cx_[THERMAL];
                        const float vThm = fy_[THERMAL] * (p_thm.y()/p_thm.z()) + cy_[THERMAL];
                        pc.intensity = sampleThermalNN(uThm, vThm);
                    }
                }
            }

            output.push_back(pc);
        }
    }

    return output;
}

void KeyFrameDisplay::drawCam(float lineWidth, float* color, float sizeFactor, int cam_id)
{
	if(width_[cam_id] == 0) return;

	glPushMatrix();
	Sophus::Matrix4f m;
	m=(camToWorld*T_ref_cam[cam_id]).matrix().cast<float>();
	glMultMatrixf((GLfloat*)m.data());
	
	glColor3f(color[0],color[1],color[2]);
	
	float sz=sizeFactor;
	glLineWidth(lineWidth);
	glBegin(GL_LINES);
	glVertex3f(0,0,0);
	glVertex3f(sz*(0-cx_[cam_id])/fx_[cam_id],sz*(0-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(0,0,0);
	glVertex3f(sz*(0-cx_[cam_id])/fx_[cam_id],sz*(height_[cam_id]-1-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(0,0,0);
	glVertex3f(sz*(width_[cam_id]-1-cx_[cam_id])/fx_[cam_id],sz*(height_[cam_id]-1-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(0,0,0);
	glVertex3f(sz*(width_[cam_id]-1-cx_[cam_id])/fx_[cam_id],sz*(0-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(sz*(width_[cam_id]-1-cx_[cam_id])/fx_[cam_id],sz*(0-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(sz*(width_[cam_id]-1-cx_[cam_id])/fx_[cam_id],sz*(height_[cam_id]-1-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(sz*(width_[cam_id]-1-cx_[cam_id])/fx_[cam_id],sz*(height_[cam_id]-1-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(sz*(0-cx_[cam_id])/fx_[cam_id],sz*(height_[cam_id]-1-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(sz*(0-cx_[cam_id])/fx_[cam_id],sz*(height_[cam_id]-1-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(sz*(0-cx_[cam_id])/fx_[cam_id],sz*(0-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(sz*(0-cx_[cam_id])/fx_[cam_id],sz*(0-cy_[cam_id])/fy_[cam_id],sz);
	glVertex3f(sz*(width_[cam_id]-1-cx_[cam_id])/fx_[cam_id],sz*(0-cy_[cam_id])/fy_[cam_id],sz);

	glEnd();

	glPopMatrix();
}

void KeyFrameDisplay::drawPC(float pointSize, int cam_id)
{
    if(!bufferValid || numGLBufferGoodPoints[cam_id]==0)
        return;

    glDisable(GL_LIGHTING);
	
    glPushMatrix();
	
		SE3 camToWorld_cam;
		Sophus::Matrix4f m;
		
		camToWorld_cam = camToWorld*T_ref_cam[cam_id];
		m = camToWorld_cam.matrix().cast<float>();

		glMultMatrixf((GLfloat*)m.data());
		
		glPointSize(pointSize);
		
		colorBuffer[cam_id].Bind();
		glColorPointer(colorBuffer[cam_id].count_per_element, colorBuffer[cam_id].datatype, 0, 0);
		glEnableClientState(GL_COLOR_ARRAY);

		vertexBuffer[cam_id].Bind();
		glVertexPointer(vertexBuffer[cam_id].count_per_element, vertexBuffer[cam_id].datatype, 0, 0);
		glEnableClientState(GL_VERTEX_ARRAY);
		glDrawArrays(GL_POINTS, 0, numGLBufferGoodPoints[cam_id]);
		glDisableClientState(GL_VERTEX_ARRAY);
		vertexBuffer[cam_id].Unbind();

		glDisableClientState(GL_COLOR_ARRAY);
		colorBuffer[cam_id].Unbind();

    glPopMatrix();
}

}

}
