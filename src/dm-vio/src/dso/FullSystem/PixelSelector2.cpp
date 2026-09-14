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

#include "FullSystem/PixelSelector2.h"
 
#include "util/NumType.h"
#include "IOWrapper/ImageDisplay.h"
#include "util/globalCalib.h"
#include "util/globalFuncs.h"
#include <algorithm>
#include <vector>

namespace dso
{

PixelSelector::PixelSelector(int w, int h, CalibHessian& HCalib_, int used_cam_num_)
	: HCalib(HCalib_), used_cam_num(used_cam_num_)
{
	randomPattern = new unsigned char[w*h];
	std::srand(3141592);	// want to be deterministic.
	for(int i=0;i<w*h;i++) randomPattern[i] = rand() & 0xFF;

	currentPotential=3;
    
	// Always use block size of 16.
    bW = 16;
    bH = 16;
    nbW = w / bW;
    nbH = h / bH;
    if(w != bW * nbW || h != bH * nbH)
    {
    }

	gradHist = new int[100*(1+nbW)*(1+nbH)];

	ths = new float[(nbW)*(nbH)+100];
	thsSmoothed = new float[(nbW)*(nbH)+100];

	allowFast=false;
	gradHistFrame=0;
    int gradHistCamId = -1;
}

PixelSelector::~PixelSelector()
{
	delete[] randomPattern;
	delete[] gradHist;
	delete[] ths;
	delete[] thsSmoothed;
}

int computeHistQuantil(int* hist, float below, int bin_size)
{
    int th = static_cast<int>(hist[0]*below + 0.5f);
    for (int i=0; i<bin_size; i++)
    {
        th -= hist[i+1];

        if(th < 0)
            return i;
    }

    return bin_size;
}

void PixelSelector::makePerCamHists(const FrameHessian* const fh, const int cam_id)
{
    gradHistFrame = fh;
    float * mapmax0 = fh->absSquaredGrad[cam_id][0];

    int w = wG[0];
    int h = hG[0];

    int w32 = nbW;
    int h32 = nbH;
    thsStep = w32;

    int bin_size;
    if(cam_id==THERMAL)
        bin_size = 50;
    else 
        bin_size = 50;

    for(int y=0;y<h32;y++)
        for(int x=0;x<w32;x++)
        {
            float* map0 = mapmax0+bW*x+bH*y*w;
            int* hist0 = gradHist;
            memset(hist0,0,sizeof(int)*bin_size);

            for(int j=0;j<bH;j++) 
                for(int i=0;i<bW;i++)
                {
                    int it = i+bW*x;
                    int jt = j+bH*y;
                    if(it>w-2 || jt>h-2 || it<1 || jt<1) continue;

                    float grad = sqrtf(map0[i + j*w]);
                    int g = static_cast<int>(grad);
                    if(g>=bin_size) g=bin_size-1;
                    
                    hist0[g+1]++;
                    hist0[0]++;
                }
            
            ths[x+y*w32] = computeHistQuantil(hist0, setting_minGradHistCut, bin_size) + setting_minGradHistAdd;
        }

    for(int y=0;y<h32;y++)
        for(int x=0;x<w32;x++)
        {
            float sum=0,num=0;
            if(x>0)
            {
                if(y>0)     {num++; sum+=ths[x-1+(y-1)*w32];}
                if(y<h32-1){num++; sum+=ths[x-1+(y+1)*w32];}
                num++; sum+=ths[x-1+(y)*w32];
            }

            if(x<w32-1)
            {
                if(y>0)     {num++; sum+=ths[x+1+(y-1)*w32];}
                if(y<h32-1){num++; sum+=ths[x+1+(y+1)*w32];}
                num++; sum+=ths[x+1+(y)*w32];
            }

            if(y>0)     {num++; sum+=ths[x+(y-1)*w32];}
            if(y<h32-1){num++; sum+=ths[x+(y+1)*w32];}
            num++; sum+=ths[x+y*w32];

            thsSmoothed[x+y*w32] = (sum/num) * (sum/num);
        }
}

int PixelSelector::makePerCamMaps(
    const FrameHessian* const fh,
    float* map_out,
    float density,
    int cam_id,
    bool motionGuidedSelect,
    cv::Mat& imageOut,
    Sophus::SE3d relativePose,
    int recursionsLeft,
    bool plot,
    float thFactor,
    const std::string& baseName
)
{
    if(fh != gradHistFrame)
        makePerCamHists(fh, cam_id);

    Eigen::Vector3i n;

    n = selectPerCam(fh, map_out, currentPotential, cam_id, thFactor);
    
    float numHave = n[0] + n[1] + n[2];
    float numWant = density;

    float K = numHave * (currentPotential+1) * (currentPotential+1);
    int idealPotential = std::max<int>(1, (int)(sqrtf(K/numWant) - 1.0f + 0.5f));

    float quotia = numWant / (numHave + 1e-12f); 

    if(recursionsLeft > 0 && quotia > 1.25f && currentPotential > 1)
    {
        if(idealPotential >= currentPotential)
            idealPotential = currentPotential - 1;

        currentPotential = idealPotential;
        return makePerCamMaps(fh, map_out, density,
                                cam_id, motionGuidedSelect,
                                imageOut, relativePose, recursionsLeft-1, plot, thFactor, baseName);
    }

    else if(recursionsLeft > 0 && quotia < 0.25f)
    {
        if(idealPotential <= currentPotential)
            idealPotential = currentPotential + 1;

        currentPotential = idealPotential;
        return makePerCamMaps(fh, map_out, density,
                                cam_id, motionGuidedSelect,
                                imageOut, relativePose, recursionsLeft-1, plot, thFactor, baseName);
    }

    int numHaveSub = numHave;
    if(quotia < 0.95f)
    {
        int wh = wG[0]*hG[0];
        int rn = 0;
        unsigned char charTH = 255*quotia;
        for(int i = 0; i < wh; i++)
        {
            if(map_out[i] != 0)
            {
                if(randomPattern[rn] > charTH )
                {
                    map_out[i] = 0;
                    numHaveSub--;
                }
                rn++;
            }
        }
    }

    if(false)
    {
        int w = wG[0], h = hG[0];
        cv::Mat cvDbgImg(h, w, CV_8UC3);
        for(int i=0;i<w*h;i++)
        {
            float val=0;
            if(setting_cameraMode == MODE_MONO_THERMAL || setting_cameraMode == MODE_ODD_EYE && cam_id == 1)
            {
                val = fh->thermal8bit.at<uint8_t>(i) * 0.7f;
            }
            else
            {
                val = fh->dI[cam_id][i][0] * 0.7f;
            }
        
            if(val > 255) val = 255;
            cvDbgImg.at<cv::Vec3b>(i) = cv::Vec3b(val, val, val);
        }

        for(int y=0; y<h; y++)
        {
            for(int x=0; x<w; x++)
            {
                int idx = x + w*y;
                if(map_out[idx] == 1)
                    cvDbgImg.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 255, 0);
                else if(map_out[idx] == 2)
                    cvDbgImg.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 0, 0);
                else if(map_out[idx] == 4)
                    cvDbgImg.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255);
            }
        }
        cv::imshow("Selector Debug", cvDbgImg);
        cv::waitKey(1);
    }

    // Uniform coverage: enforce a minimum number of points per grid cell.
    if (setting_enableUniformSpatialDistribution && setting_uniformSpatialMinPointsPerCell > 0)
    {
        const int w = wG[0];
        const int h = hG[0];
        const int gridRows = std::max(1, setting_uniformSpatialGridRows);
        const int gridCols = std::max(1, setting_uniformSpatialGridCols);
        const int minPerCell = setting_uniformSpatialMinPointsPerCell;
        
        const float cellW = (float)w / (float)gridCols;
        const float cellH = (float)h / (float)gridRows;
        
        for (int gy = 0; gy < gridRows; ++gy)
        {
            for (int gx = 0; gx < gridCols; ++gx)
            {
                const int x0 = (int)(gx * cellW);
                const int y0 = (int)(gy * cellH);
                const int x1 = (gx == gridCols - 1) ? w : (int)((gx + 1) * cellW);
                const int y1 = (gy == gridRows - 1) ? h : (int)((gy + 1) * cellH);
                
                int count = 0;
                for (int y = y0; y < y1; ++y)
                {
                    for (int x = x0; x < x1; ++x)
                    {
                        if (x < 4 || x >= w - 5 || y < 4 || y >= h - 4) continue;
                        if (map_out[x + y * w] != 0) ++count;
                    }
                }
                
                if (count < minPerCell)
                {
                    const int need = minPerCell - count;
                    
                    struct Candidate {
                        int idx;
                        float grad;
                    };
                    std::vector<Candidate> candidates;
                    candidates.reserve((x1 - x0) * (y1 - y0));
                    
                    Eigen::Vector3f const* const map0 = fh->dI[cam_id];
                    float* mapmax0 = fh->absSquaredGrad[cam_id][0];
                    const float gmin = setting_adaptivePointSelectionMinAbsGrad;
                    const float floor0 = gmin > 0.f ? (gmin * gmin) : 0.f;
                    
                    for (int y = y0; y < y1; ++y)
                    {
                        for (int x = x0; x < x1; ++x)
                        {
                            if (x < 4 || x >= w - 5 || y < 4 || y >= h - 4) continue;
                            const int idx = x + y * w;
                            if (map_out[idx] != 0) continue; // already selected
                            
                            const float ag0 = mapmax0[idx];
                            if (ag0 > floor0) // must pass absolute gradient floor
                            {
                                candidates.push_back({idx, ag0});
                            }
                        }
                    }
                    
                    std::sort(candidates.begin(), candidates.end(),
                              [](const Candidate& a, const Candidate& b) { return a.grad > b.grad; });
                    
                    const int nAdd = std::min(need, (int)candidates.size());
                    for (int i = 0; i < nAdd; ++i)
                    {
                        map_out[candidates[i].idx] = 1; // mark as selected (lowest priority)
                        numHaveSub++;
                    }
                }
            }
        }
    }

    currentPotential = idealPotential; 
    return numHaveSub;
}

Eigen::Vector3i PixelSelector::selectPerCam(const FrameHessian* const fh,
		float* map_out, int pot, int cam_id, float thFactor)
{
	Eigen::Vector3f const * const map0 = fh->dI[cam_id];
    
	float * mapmax0 = fh->absSquaredGrad[cam_id][0];
	float * mapmax1 = fh->absSquaredGrad[cam_id][1];
	float * mapmax2 = fh->absSquaredGrad[cam_id][2];

    int w = wG_cam[cam_id][0];
    int w1 = wG_cam[cam_id][1];
    int w2 = wG_cam[cam_id][2];
    int h = hG_cam[cam_id][0];

	const Vec2f directions[16] = {
	         Vec2f(0,    1.0000),
	         Vec2f(0.3827,    0.9239),
	         Vec2f(0.1951,    0.9808),
	         Vec2f(0.9239,    0.3827),
	         Vec2f(0.7071,    0.7071),
	         Vec2f(0.3827,   -0.9239),
	         Vec2f(0.8315,    0.5556),
	         Vec2f(0.8315,   -0.5556),
	         Vec2f(0.5556,   -0.8315),
	         Vec2f(0.9808,    0.1951),
	         Vec2f(0.9239,   -0.3827),
	         Vec2f(0.7071,   -0.7071),
	         Vec2f(0.5556,    0.8315),
	         Vec2f(0.9808,   -0.1951),
	         Vec2f(1.0000,    0.0000),
	         Vec2f(0.1951,   -0.9808)};

	memset(map_out,0,w*h*sizeof(PixelSelectorStatus));

	float dw1 = setting_gradDownweightPerLevel;
	float dw2 = dw1*dw1;

	float sigma = 1.0f;
    float tau = 0.1f; // Neighbor inclusion threshold

	int n3=0, n2=0, n4=0;
	for(int y4=0;y4<h;y4+=(4*pot)) for(int x4=0;x4<w;x4+=(4*pot))
	{	
		int my3 = std::min((4*pot), h-y4);
		int mx3 = std::min((4*pot), w-x4);
		int bestIdx4=-1; float bestVal4=0;

		Vec2f dir4 = directions[randomPattern[n2] & 0xF];

		for(int y3=0;y3<my3;y3+=(2*pot)) for(int x3=0;x3<mx3;x3+=(2*pot))
		{
			int x34 = x3+x4;
			int y34 = y3+y4;

			int my2 = std::min((2*pot), h-y34);
			int mx2 = std::min((2*pot), w-x34);
			int bestIdx3=-1; float bestVal3=0;
			Vec2f dir3 = directions[randomPattern[n2] & 0xF];  
			for(int y2=0;y2<my2;y2+=pot) for(int x2=0;x2<mx2;x2+=pot)
			{
				int x234 = x2+x34;
				int y234 = y2+y34;
				int my1 = std::min(pot, h-y234);
				int mx1 = std::min(pot, w-x234);
				int bestIdx2=-1; float bestVal2=0;
				Vec2f dir2 = directions[randomPattern[n2] & 0xF];
				for(int y1=0;y1<my1;y1+=1) for(int x1=0;x1<mx1;x1+=1)
				{
					assert(x1+x234 < w);
					assert(y1+y234 < h);
					int idx = x1+x234 + w*(y1+y234);
					int xf = x1+x234;
					int yf = y1+y234;

					if(xf<4 || xf>=w-5 || yf<4 || yf>h-4) continue;
					
					float pixelTH0 = thsSmoothed[(xf>>5) + (yf>>5) * thsStep];
					float pixelTH1 = pixelTH0*dw1;
					float pixelTH2 = pixelTH1*dw2;

                    // Absolute gradient floor against noise; mapmax* hold squared gradients.
                    const float gmin = setting_adaptivePointSelectionMinAbsGrad;
                    const float floor0 = gmin > 0.f ? (gmin * gmin) : 0.f;
                    const float floor1 = floor0 * dw1;
                    const float floor2 = floor1 * dw2;
                    const float thr0 = std::max(pixelTH0 * thFactor, floor0);
                    const float thr1 = std::max(pixelTH1 * thFactor, floor1);
                    const float thr2 = std::max(pixelTH2 * thFactor, floor2);
                    
					float ag0 = mapmax0[idx];
                    
					if(ag0 > thr0)
					{
						Vec2f ag0d = map0[idx].tail<2>();
						float dirNorm = fabsf((float)(ag0d.dot(dir2)));
						if(!setting_selectDirectionDistribution) dirNorm = ag0;
						
						if(dirNorm > bestVal2)
						{ bestVal2 = dirNorm; bestIdx2 = idx; bestIdx3 = -2; bestIdx4 = -2;}
					}
					
					if(bestIdx3==-2) continue;
                    
					float ag1 = mapmax1[(int)(xf*0.5f+0.25f) + (int)(yf*0.5f+0.25f)*w1];
					if(ag1 > thr1)
					{
						Vec2f ag0d = map0[idx].tail<2>();
						float dirNorm = fabsf((float)(ag0d.dot(dir3)));
						if(!setting_selectDirectionDistribution) dirNorm = ag1;

						if(dirNorm > bestVal3)
						{ bestVal3 = dirNorm; bestIdx3 = idx; bestIdx4 = -2;}
					}
					if(bestIdx4==-2) continue;

					float ag2 = mapmax2[(int)(xf*0.25f+0.125) + (int)(yf*0.25f+0.125)*w2];
					if(ag2 > thr2)
					{
						Vec2f ag0d = map0[idx].tail<2>();
						float dirNorm = fabsf((float)(ag0d.dot(dir4)));
						if(!setting_selectDirectionDistribution) dirNorm = ag2;
						
						if(dirNorm > bestVal4)
						{ bestVal4 = dirNorm; bestIdx4 = idx; }
					}
				}
                
				if(bestIdx2>0)
				{
					map_out[bestIdx2] = 1;
					bestVal3 = 1e10;
					n2++;
				}
			}
			if(bestIdx3>0)
			{
				map_out[bestIdx3] = 2;
				bestVal4 = 1e10;
				n3++;
			}
		}
		if(bestIdx4>0)
		{
			map_out[bestIdx4] = 4;
			n4++;
		}
	}

	return Eigen::Vector3i(n2,n3,n4);
}

struct PixelInfo
{
    int x;
    int y;
    float gradX;
    float gradY;
    float gradNorm;
    float motionX;
    float motionY;
    float motionNorm;
    float cosTheta;
    float score;
    bool isSelected;
};

}

