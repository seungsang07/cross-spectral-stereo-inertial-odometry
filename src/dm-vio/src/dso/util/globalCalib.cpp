/**
* This file is part of DSO.
*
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



#include "util/globalCalib.h"
#include "stdio.h"
#include <iostream>

namespace dso
{
	int wG[PYR_LEVELS], hG[PYR_LEVELS];
	std::vector<std::vector<int>> wG_cam;   // [cam][level]
	std::vector<std::vector<int>> hG_cam;   // [cam][level]
	
	float fxG[PYR_LEVELS], fyG[PYR_LEVELS],
		  cxG[PYR_LEVELS], cyG[PYR_LEVELS];

	float fxiG[PYR_LEVELS], fyiG[PYR_LEVELS],
		  cxiG[PYR_LEVELS], cyiG[PYR_LEVELS];

	float wBaseline;

	std::vector<std::vector<float>> fxG_cam, fyG_cam, cxG_cam, cyG_cam;
	std::vector<std::vector<float>> fxiG_cam, fyiG_cam, cxiG_cam, cyiG_cam;

	Eigen::Matrix3f KG[PYR_LEVELS], KiG[PYR_LEVELS];

	std::vector<std::vector<Eigen::Matrix3f>> KG_cam, KiG_cam;


	float wM3G;
	float hM3G;

	void setGlobalCalib(std::vector<int> &ws, std::vector<int> &hs,
			const std::vector<Eigen::Matrix3f> &K_cam, float baseline_, int camNumber)
	{
		int w = ws[0];
		int h = hs[0];
		wBaseline = baseline_;
		std::cout << "globalCalib Baseline: " << wBaseline << std::endl;
		std::cout << "cameraNumber: " << camNumber << std::endl;
		Eigen::Matrix3f K = K_cam[RGB];
		int wlvl=w;
		int hlvl=h;
		pyrLevelsUsed=1;
		while(wlvl%2==0 && hlvl%2==0 && wlvl*hlvl > 5000 && pyrLevelsUsed < PYR_LEVELS)
		{
			wlvl /=2;
			hlvl /=2;
			pyrLevelsUsed++;
		}
		printf("using pyramid levels 0 to %d. coarsest resolution: %d x %d!\n",
				pyrLevelsUsed-1, wlvl, hlvl);
		if(wlvl>100 && hlvl > 100)
		{
			printf("\n\n===============WARNING!===================\n "
					"using not enough pyramid levels.\n"
					"Consider scaling to a resolution that is a multiple of a power of 2.\n");
		}
		if(pyrLevelsUsed < 3)
		{
			printf("\n\n===============WARNING!===================\n "
					"I need higher resolution.\n"
					"I will probably segfault.\n");
		}

		wM3G = w-3;
		hM3G = h-3;

		wG[0] = w;
		hG[0] = h;
		KG[0] = K;

		fxG[0] = K(0,0);
		fyG[0] = K(1,1);
		cxG[0] = K(0,2);
		cyG[0] = K(1,2);
		KiG[0] = KG[0].inverse();
		fxiG[0] = KiG[0](0,0);
		fyiG[0] = KiG[0](1,1);
		cxiG[0] = KiG[0](0,2);
		cyiG[0] = KiG[0](1,2);

		for (int level = 1; level < pyrLevelsUsed; ++ level)
		{
			wG[level] = w >> level;
			hG[level] = h >> level;

			fxG[level] = fxG[level-1] * 0.5;
			fyG[level] = fyG[level-1] * 0.5;
			cxG[level] = (cxG[0] + 0.5) / ((int)1<<level) - 0.5;
			cyG[level] = (cyG[0] + 0.5) / ((int)1<<level) - 0.5;
			
			KG[level]  << fxG[level], 0.0, cxG[level], 0.0, fyG[level], cyG[level], 0.0, 0.0, 1.0;
			KiG[level] = KG[level].inverse();
			
			fxiG[level] = KiG[level](0,0);
			fyiG[level] = KiG[level](1,1);
			cxiG[level] = KiG[level](0,2);
			cyiG[level] = KiG[level](1,2);
		}
		std::cout << "4" << std::endl;

		wG_cam.resize(camNumber, std::vector<int>(pyrLevelsUsed, 0));
		hG_cam.resize(camNumber, std::vector<int>(pyrLevelsUsed, 0));

		fxG_cam.resize(camNumber, std::vector<float>(pyrLevelsUsed, 0.0f));
		fyG_cam.resize(camNumber, std::vector<float>(pyrLevelsUsed, 0.0f));
		cxG_cam.resize(camNumber, std::vector<float>(pyrLevelsUsed, 0.0f));
		cyG_cam.resize(camNumber, std::vector<float>(pyrLevelsUsed, 0.0f));

		fxiG_cam.resize(camNumber, std::vector<float>(pyrLevelsUsed, 0.0f));
		fyiG_cam.resize(camNumber, std::vector<float>(pyrLevelsUsed, 0.0f));
		cxiG_cam.resize(camNumber, std::vector<float>(pyrLevelsUsed, 0.0f));
		cyiG_cam.resize(camNumber, std::vector<float>(pyrLevelsUsed, 0.0f));

		KG_cam.resize(camNumber, std::vector<Eigen::Matrix3f>(pyrLevelsUsed));
		KiG_cam.resize(camNumber, std::vector<Eigen::Matrix3f>(pyrLevelsUsed));

		for(int cam_id=0; cam_id<camNumber; cam_id++)
		{
			wG_cam[cam_id][0] = ws[cam_id];
			hG_cam[cam_id][0] = hs[cam_id];

			KG_cam[cam_id][0] = K_cam[cam_id];
			fxG_cam[cam_id][0] = K_cam[cam_id](0,0);
			fyG_cam[cam_id][0] = K_cam[cam_id](1,1);
			cxG_cam[cam_id][0] = K_cam[cam_id](0,2);
			cyG_cam[cam_id][0] = K_cam[cam_id](1,2);

			KiG_cam[cam_id][0] = KG_cam[cam_id][0].inverse();

			fxiG_cam[cam_id][0] = KiG_cam[cam_id][0](0,0);
			fyiG_cam[cam_id][0] = KiG_cam[cam_id][0](1,1);
			cxiG_cam[cam_id][0] = KiG_cam[cam_id][0](0,2);
			cyiG_cam[cam_id][0] = KiG_cam[cam_id][0](1,2);

			for(int level=1; level<pyrLevelsUsed; ++level)
			{
				fxG_cam[cam_id][level] = fxG_cam[cam_id][level-1] * 0.5;
				fyG_cam[cam_id][level] = fyG_cam[cam_id][level-1] * 0.5;
				cxG_cam[cam_id][level] = (cxG_cam[cam_id][0] + 0.5) / ((int)1<<level) - 0.5;
				cyG_cam[cam_id][level] = (cyG_cam[cam_id][0] + 0.5) / ((int)1<<level) - 0.5;

				KG_cam[cam_id][level]  << fxG_cam[cam_id][level], 0.0, cxG_cam[cam_id][level], 0.0, fyG_cam[cam_id][level], cyG_cam[cam_id][level], 0.0, 0.0, 1.0;
				KiG_cam[cam_id][level] = KG_cam[cam_id][level].inverse();

				fxiG_cam[cam_id][level] = KiG_cam[cam_id][level](0,0);
				fyiG_cam[cam_id][level] = KiG_cam[cam_id][level](1,1);
				cxiG_cam[cam_id][level] = KiG_cam[cam_id][level](0,2);
				cyiG_cam[cam_id][level] = KiG_cam[cam_id][level](1,2);

				wG_cam[cam_id][level] = wG_cam[cam_id][level-1] >> 1;
				hG_cam[cam_id][level] = hG_cam[cam_id][level-1] >> 1;
			}
		}
	}
}