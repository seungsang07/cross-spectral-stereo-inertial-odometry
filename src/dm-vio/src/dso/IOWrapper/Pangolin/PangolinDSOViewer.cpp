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

#include "PangolinDSOViewer.h"
#include "KeyFrameDisplay.h"

#include "util/settings.h"
#include "util/globalCalib.h"
#include "FullSystem/HessianBlocks.h"
#include "FullSystem/FullSystem.h"
#include "FullSystem/ImmaturePoint.h"
#include <fstream>

namespace dso
{
namespace IOWrap
{

PangolinDSOViewer::PangolinDSOViewer(int w, int h, bool startRunThread, std::shared_ptr<dmvio::SettingsUtil>
        settingsUtilPassed, std::shared_ptr<double> normalizeCamSize, int numCameras)
        : HCalib(0), settingsUtil(std::move(settingsUtilPassed)), normalizeCamSize(normalizeCamSize), numCameras(numCameras)
{
	this->w = w;
	this->h = h;
	running=true;

	activeCamCount_ = std::min(2, (int)setting_numCams);
	needsLayoutUpdate_ = true;

	{
		boost::unique_lock<boost::mutex> lk(openImagesMutex);

		for(int i=0; i<setting_numCams; ++i)
		{
			internalVideoImgs.push_back(new MinimalImageB3(w,h));
			internalVideoImgs[i]->setBlack();
		}

		for(int cam_id=0; cam_id<setting_numCams; cam_id++)
		{
			internalKFImgs.push_back(new MinimalImageB3(w,h));
			internalKFImgs[cam_id]->setBlack();
		}

		internalResImg = new MinimalImageB3(w,h);
		videoImgChanged=kfImgChanged=resImgChanged=true;

		internalResImg->setBlack();
	}

	{
		currentCam = new KeyFrameDisplay();
        currentGTCam = new KeyFrameDisplay();
	}

	needReset = false;

    if(startRunThread)
        runThread = boost::thread(&PangolinDSOViewer::run, this);
}

PangolinDSOViewer::~PangolinDSOViewer()
{
	close();
	if(runThread.joinable())
        runThread.join();
}

void PangolinDSOViewer::savePointCloudPCD(const std::string& filename)
{
    boost::unique_lock<boost::mutex> lk(model3DMutex);

    std::vector<PointWithInfo> allPoints;

    float scaledTH = this->settings_scaledVarTH;
    float absTH = this->settings_absVarTH;
    float minBS = this->settings_minRelBS;
    int sparsity = this->settings_sparsity;

    for(KeyFrameDisplay* kfd : keyframes)
    {
        for(int cam_id = 0; cam_id < setting_numCams; cam_id++)
        {
            std::vector<PointWithInfo> pc 
                = kfd->extractCurrentPointCloud(scaledTH, absTH, minBS, sparsity, cam_id);

            Sophus::SE3f worldTransform = (kfd->camToWorld * T_ref_cam[cam_id]).cast<float>();
            
            for(auto &p : pc)
            {
                Eigen::Vector3f Pw = worldTransform * p.position;
                p.position = Pw; 
            }

            allPoints.insert(allPoints.end(), pc.begin(), pc.end());
        }
    }

    lk.unlock(); 

    std::ofstream ofs(filename);
    if(!ofs.is_open())
    {
        std::cerr << "savePointCloudPCD: failed to open file " << filename << std::endl;
        return;
    }

	ofs << "# .PCD v0.7 - Point Cloud Data file format\n";
	ofs << "VERSION 0.7\n";
	ofs << "FIELDS x y z intensity cam_id\n";
	ofs << "SIZE 4 4 4 4 4\n";
	ofs << "TYPE F F F F U\n";
	ofs << "COUNT 1 1 1 1 1\n";

	ofs << "WIDTH " << allPoints.size() << "\n";
	ofs << "HEIGHT 1\n";
	ofs << "VIEWPOINT 0 0 0 1 0 0 0\n";
	ofs << "POINTS " << allPoints.size() << "\n";
	ofs << "DATA ascii\n";

	for(const auto &pt : allPoints)
	{
		float x = pt.position.x();
		float y = pt.position.y();
		float z = pt.position.z();
        float intensity = pt.intensity;
		unsigned int cid = pt.cam_id;

		ofs << x << " " << y << " " << z << " " << intensity << " " << cid << "\n";
	}

    ofs.close();

    std::cout << "PCD file saved: " << filename << ", total points = " << allPoints.size() << std::endl;
}

void PangolinDSOViewer::setActiveCamCount(int n)
{
    boost::unique_lock<boost::mutex> lk(activeCamMutex_);
    n = std::max(1, std::min(n, (int)setting_numCams));
    if (n != activeCamCount_) {
        activeCamCount_ = n;
        needsLayoutUpdate_ = true; // applied to View.Show in run()
    }
}

bool PangolinDSOViewer::isPointCloudCamVisible(int cam_id) const
{
    // Mono thermal mode (camera_mode 1) keeps its only point cloud on cam0.
    if(setting_cameraMode == MODE_MONO_THERMAL) return settings_showPointsThermal;
    if(cam_id == RGB) return settings_showPointsRGB;
    if(cam_id == THERMAL) return settings_showPointsThermal;
    return true;
}

void PangolinDSOViewer::run()
{
	printf("START PANGOLIN!\n");

	pangolin::CreateWindowAndBind("Main",2*w,2*h);
	const int UI_WIDTH = 180;

	glEnable(GL_DEPTH_TEST);
	
	glClearColor(1.0, 1.0, 1.0, 1.0);

	pangolin::OpenGlRenderState Visualization3D_camera(
		pangolin::ProjectionMatrix(w,h,400,400,w/2,h/2,0.1,1000),
		pangolin::ModelViewLookAt(-0,-5,-10, 0,0,0, pangolin::AxisNegY)
		);

	pangolin::View& Visualization3D_display = pangolin::CreateDisplay()
		.SetBounds(0.0, 1.0, pangolin::Attach::Pix(UI_WIDTH), 1.0, -w/(float)h)
		.SetHandler(new pangolin::Handler3D(Visualization3D_camera));

	pangolin::View& d_residual = pangolin::Display("imgResidual")
	    .SetAspect(w/(float)h);

	std::vector<pangolin::View*> d_kfDepth;
	std::vector<pangolin::View*> d_video;
	for(int i=0;i<setting_numCams;i++)
	{
		std::stringstream ss, ss2;
		ss << "imgKFDepth" << i;
		d_kfDepth.push_back(&pangolin::Display(ss.str()).SetAspect(w/(float)h));
		
		ss2 << "imgVideo" << i;
		d_video.push_back(&pangolin::Display(ss2.str()).SetAspect(w/(float)h));
	}

	std::vector<pangolin::GlTexture> texVideos(setting_numCams);
	std::vector<pangolin::GlTexture> texKFDepths(setting_numCams);
	for(int i=0;i<setting_numCams;i++)
	{
		texVideos[i] = pangolin::GlTexture(w,h,GL_RGB,false,0,GL_RGB,GL_UNSIGNED_BYTE);
		texKFDepths[i] = pangolin::GlTexture(w,h,GL_RGB,false,0,GL_RGB,GL_UNSIGNED_BYTE);
	}

	pangolin::GlTexture texResidual(w,h,GL_RGB,false,0,GL_RGB,GL_UNSIGNED_BYTE);

	// One row: input images on the left, depth images on the right. LayoutEqualHorizontal forces a
	// single row (LayoutEqual would pick a grid), and LockBottom keeps the row on the window edge.
	pangolin::View& imageRowLayout = pangolin::CreateDisplay()
			.SetBounds(0.0, 0.40, pangolin::Attach::Pix(UI_WIDTH), 1.0)
			.SetLayout(pangolin::LayoutEqualHorizontal);

	for(int i = 0; i < setting_numCams; ++i)
		imageRowLayout.AddDisplay(d_video[i]->SetLock(pangolin::LockLeft, pangolin::LockBottom));
	for(int i = 0; i < setting_numCams; ++i)
		imageRowLayout.AddDisplay(d_kfDepth[i]->SetLock(pangolin::LockLeft, pangolin::LockBottom));

	pangolin::CreateDisplay()
		.SetBounds(0.0, 0.4, 0.6, 1.0)
		.AddDisplay(d_residual);

	pangolin::CreatePanel("ui").SetBounds(0.0, 1.0, 0.0, pangolin::Attach::Pix(UI_WIDTH));

	pangolin::Var<bool> setting_savePCDButton("ui.SavePCD", false, false);

	pangolin::Var<bool> settings_showKFCameras("ui.KFCam",false,true);
	pangolin::Var<bool> settings_showCurrentCamera("ui.CurrCam",true,true);
	pangolin::Var<bool> settings_showTrajectory("ui.Trajectory",false,true);
	pangolin::Var<bool> settings_showFullTrajectory("ui.FullTrajectory",true,true);
	pangolin::Var<bool> settings_showAllConstraints("ui.AllConst",false,true);

	pangolin::Var<bool> settings_showLiveDepth("ui.showDepth",true,true);
	// Depth image cohort toggles; visualization only.
	pangolin::Var<bool> settings_depthGradient("ui.DepthGradient", setting_depthImageShowGradient, true);
	pangolin::Var<bool> settings_depthPrior("ui.DepthPrior", setting_depthImageShowPrior, true);
	pangolin::Var<bool> settings_depthSeed("ui.DepthSeed", setting_depthImageShowSeed, true);
	pangolin::Var<bool> settings_showLiveVideo("ui.showVideo",true,true);

	pangolin::Var<int> settings_sparsity("ui.sparsity",10,1,20,false);

	pangolin::Var<bool> settings_resetButton("ui.Reset",false,false);

	pangolin::Var<int> settings_nPts("ui.activePoints",setting_desiredPointDensity, 50,5000, false);
	pangolin::Var<int> settings_nCandidates("ui.pointCandidates",setting_desiredImmatureDensity, 50,5000, false);
	pangolin::Var<int> settings_nMaxFrames("ui.maxFrames",setting_maxFrames, 4,10, false);

	pangolin::Var<double> settings_trackFps("ui.Track fps",0,0,0,false);
	pangolin::Var<double> settings_mapFps("ui.KF fps",0,0,0,false);

    pangolin::Var<double> settings_trackAvgFps("ui.TrackAvg fps",0,0,0,false);

    pangolin::Var<std::string> setting_SystemStatus("ui.Status", "");

    followCam.createPangolinSettings();

	// Fixed values for controls not exposed in the panel.
	this->settings_showPointsRGB = true;
	this->settings_showPointsThermal = false;
	this->settings_showActiveConstraints = false;
	setting_render_display3D = true;
	setting_render_displayResidual = false;
	setting_render_renderWindowFrames = false;
	setting_render_plotTrackingFull = false;
	setting_render_displayCoarseTrackingFull = false;
	this->settings_scaledVarTH = 0.001;
	this->settings_absVarTH = 0.001;
	this->settings_minRelBS = 0.1;

	while(running)
	{
		int drawCams = getActiveCamCount();

		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		if(setting_render_display3D)
		{
            double sizeFactor = 5.0;

            // model3DMutex must be locked before reading currentCam->camToWorld.
            boost::unique_lock<boost::mutex> lk3d(model3DMutex);

            auto updatedVisualization3DCam = followCam.updateVisualizationCam(currentCam->camToWorld,
                                                                         Visualization3D_camera);

            Visualization3D_display.Activate(*updatedVisualization3DCam);

            if(transformDSOToIMU && normalizeCamSize && *normalizeCamSize > 0)
            {
                sizeFactor = *normalizeCamSize / transformDSOToIMU->getScale();
            }

			int refreshed=0;

			float color_cam[3] = {1,0,0};
			float color_red[3] = {1,0,0};
			for(KeyFrameDisplay* fh : keyframes)
			{
				for(int cam_id=RGB; cam_id<drawCams; cam_id++)
				{
					refreshed += (int)(fh->refreshPC(refreshed < 10, this->settings_scaledVarTH, this->settings_absVarTH,
								this->settings_minRelBS, this->settings_sparsity,
								this->settings_pointImgColor, cam_id));
					if(!isPointCloudCamVisible(cam_id)) continue; // hidden by the "pc" panel
					fh->drawPC(1.0, cam_id);
				}
			}

			if(this->settings_showCurrentCamera)
			{
				for(int cam_id=0; cam_id<drawCams; cam_id++) currentCam->drawCam(2, color_red, 0.1*sizeFactor, cam_id);
			}

			float green[3] = {0,1,0};
            if(gtCamPoseSet)
            {
                currentGTCam->drawCam(2, green, 0.2 * sizeFactor, RGB);
            }

            drawConstraints();
			lk3d.unlock();
		}

		openImagesMutex.lock();
		if(videoImgChanged)
		{
			for(int i=0; i<drawCams; ++i)
			{
				texVideos[i].Upload(internalVideoImgs[i]->data,GL_BGR,GL_UNSIGNED_BYTE);
			}

		}

		if(kfImgChanged)
		{
			for(int i=0; i<drawCams; ++i)
			{
				texKFDepths[i].Upload(internalKFImgs[i]->data,GL_BGR,GL_UNSIGNED_BYTE);
			}
		}
		
		if(resImgChanged) 		texResidual.Upload(internalResImg->data,GL_BGR,GL_UNSIGNED_BYTE);
		videoImgChanged=kfImgChanged=resImgChanged=false;
		openImagesMutex.unlock();

		{
			openImagesMutex.lock();
			float sd=0;
			for(float d : lastNMappingMs) sd+=d;
			settings_mapFps=lastNMappingMs.size()*1000.0f / sd;
			openImagesMutex.unlock();
		}

		{
            model3DMutex.lock();
            if(trackTotalTime > 1e-9)
            {
                double avg_fps = double(trackTotalFrames) / trackTotalTime;
                settings_trackAvgFps = avg_fps; 
            }
            else
            {
                settings_trackAvgFps = 0.0;
            }
            model3DMutex.unlock();
        }

		{
			model3DMutex.lock();
			float sd=0;
			for(float d : lastNTrackingMs) sd+=d;
			settings_trackFps = lastNTrackingMs.size()*1000.0f / sd;
			model3DMutex.unlock();
		}

        {
            boost::unique_lock<boost::mutex> lk(model3DMutex);
            switch(systemStatus)
            {
                case dmvio::VISUAL_INIT:
                    setting_SystemStatus = "Visual-init";
                    break;
                case dmvio::VISUAL_ONLY:
					if(setting_cameraMode == MODE_ODD_EYE)
						setting_SystemStatus = "Stereo-only";
					else
					    setting_SystemStatus = "Visual-only";
                    break;
                case dmvio::VISUAL_INERTIAL:
                    setting_SystemStatus = "Stereo VIO";
                    break;
            }
        }

		if (setting_savePCDButton.Get())
		{
			setting_savePCDButton = false;
			savePointCloudPCD("output_pointcloud.pcd");
		}

		if(setting_render_displayVideo)
		{
			for(int i=0;i<drawCams;i++)
			{
				d_video[i]->Activate();
				glColor4f(1.0f,1.0f,1.0f,1.0f);
				texVideos[i].RenderToViewportFlipY();
			}
		}

		if(setting_render_displayDepth)
		{
			for(int i=0;i<drawCams;i++)
			{
				d_kfDepth[i]->Activate();
				glColor4f(1.0f,1.0f,1.0f,1.0f);
				texKFDepths[i].RenderToViewportFlipY();
			}
		}

		if(setting_render_displayResidual)
		{
			d_residual.Activate();
			glColor4f(1.0f,1.0f,1.0f,1.0f);
			texResidual.RenderToViewportFlipY();
		}

	    this->settings_showAllConstraints = settings_showAllConstraints.Get();
	    this->settings_showCurrentCamera = settings_showCurrentCamera.Get();
	    this->settings_showKFCameras = settings_showKFCameras.Get();
	    this->settings_showTrajectory = settings_showTrajectory.Get();
	    this->settings_showFullTrajectory = settings_showFullTrajectory.Get();

		setting_render_displayDepth = settings_showLiveDepth.Get();
		setting_render_displayVideo =  settings_showLiveVideo.Get();

	    this->settings_sparsity = settings_sparsity.Get();

	    setting_desiredPointDensity = settings_nPts.Get();
	    setting_desiredImmatureDensity = settings_nCandidates.Get();
	    setting_maxFrames = settings_nMaxFrames.Get();
	    setting_depthImageShowGradient = settings_depthGradient.Get();
	    setting_depthImageShowPrior = settings_depthPrior.Get();
	    setting_depthImageShowSeed = settings_depthSeed.Get();

        if(settings_resetButton.Get())
	    {
	    	printf("RESET!\n");
	    	settings_resetButton.Reset();
	    	setting_fullResetRequested = true;
	    }

		pangolin::FinishFrame();

	    if(needReset) reset_internalPerCam();

	    if(pangolin::ShouldQuit())
        {
	        shouldQuitVar = true;
        }
	}

	printf("QUIT Pangolin thread!\n");
	printf("So Long, and Thanks for All the Fish!\n");
}

void PangolinDSOViewer::close()
{
	running = false;
}

void PangolinDSOViewer::join()
{
    close();
    if(runThread.joinable())
        runThread.join();
	printf("JOINED Pangolin thread!\n");
}

void PangolinDSOViewer::reset()
{
	needReset = true;
}

void PangolinDSOViewer::reset_internalPerCam()
{
	model3DMutex.lock();
	for(size_t i=0; i<keyframes.size();i++) delete keyframes[i];
	keyframes.clear();
	allFramePoses.clear();
	keyframesByKFID.clear();
	connections.clear();
	model3DMutex.unlock();

	openImagesMutex.lock();

	for(int i=0; i<setting_numCams; ++i)
	{
		internalVideoImgs[i]->setBlack();
		internalKFImgs[i]->setBlack();
	}

	internalResImg->setBlack();
	videoImgChanged= kfImgChanged= resImgChanged=true;
	openImagesMutex.unlock();

	needReset = false;
}

void PangolinDSOViewer::drawConstraints()
{
	if(settings_showAllConstraints)
	{
		glLineWidth(1);
		glBegin(GL_LINES);

		glColor3f(0,1,0);
		glBegin(GL_LINES);
		for(unsigned int i=0;i<connections.size();i++)
		{
			if(connections[i].to == 0 || connections[i].from==0) continue;
			int nAct = connections[i].bwdAct + connections[i].fwdAct;
			int nMarg = connections[i].bwdMarg + connections[i].fwdMarg;
			if(nAct==0 && nMarg>0  )
			{
				Sophus::Vector3f t = connections[i].from->camToWorld.translation().cast<float>();
				glVertex3f((GLfloat) t[0],(GLfloat) t[1], (GLfloat) t[2]);
				t = connections[i].to->camToWorld.translation().cast<float>();
				glVertex3f((GLfloat) t[0],(GLfloat) t[1], (GLfloat) t[2]);
			}
		}
		glEnd();
	}

	if(settings_showActiveConstraints)
	{
		glLineWidth(3);
		glColor3f(0,0,1);
		glBegin(GL_LINES);
		for(unsigned int i=0;i<connections.size();i++)
		{
			if(connections[i].to == 0 || connections[i].from==0) continue;
			int nAct = connections[i].bwdAct + connections[i].fwdAct;

			if(nAct>0)
			{
				Sophus::Vector3f t = connections[i].from->camToWorld.translation().cast<float>();
				glVertex3f((GLfloat) t[0],(GLfloat) t[1], (GLfloat) t[2]);
				t = connections[i].to->camToWorld.translation().cast<float>();
				glVertex3f((GLfloat) t[0],(GLfloat) t[1], (GLfloat) t[2]);
			}
		}
		glEnd();
	}

	if(settings_showTrajectory)
	{
        float colorGreen[3] = {0,1,0};
		glColor3f(colorGreen[0],colorGreen[1],colorGreen[2]);
		glLineWidth(3);

		glBegin(GL_LINE_STRIP);
		for(unsigned int i=0;i<keyframes.size();i++)
		{
			glVertex3f((float)keyframes[i]->camToWorld.translation()[0],
					(float)keyframes[i]->camToWorld.translation()[1],
					(float)keyframes[i]->camToWorld.translation()[2]);
		}
		glEnd();
	}

	if(settings_showFullTrajectory)
	{
        float colorRed[3] = {1,0,0};
		glColor3f(colorRed[0],colorRed[1],colorRed[2]);
		glLineWidth(3);

		glBegin(GL_LINE_STRIP);
		for(unsigned int i=0;i<allFramePoses.size();i++)
		{
			glVertex3f((float)allFramePoses[i][0],
					(float)allFramePoses[i][1],
					(float)allFramePoses[i][2]);
		}
		glEnd();
	}
}

void PangolinDSOViewer::publishGraph(const std::map<uint64_t, Eigen::Vector2i, std::less<uint64_t>, Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i>>> &connectivity)
{
    if(!setting_render_display3D) return;
    if(disableAllDisplay) return;

	model3DMutex.lock();
    connections.resize(connectivity.size());
	int runningID=0;
	int totalActFwd=0, totalActBwd=0, totalMargFwd=0, totalMargBwd=0;
    for(std::pair<uint64_t,Eigen::Vector2i> p : connectivity)
	{
		int host = (int)(p.first >> 32);
        int target = (int)(p.first & (uint64_t)0xFFFFFFFF);

		assert(host >= 0 && target >= 0);
		if(host == target)
		{
			assert(p.second[0] == 0 && p.second[1] == 0);
			continue;
		}

		if(host > target) continue;

		connections[runningID].from = keyframesByKFID.count(host) == 0 ? 0 : keyframesByKFID[host];
		connections[runningID].to = keyframesByKFID.count(target) == 0 ? 0 : keyframesByKFID[target];
		connections[runningID].fwdAct = p.second[0];
		connections[runningID].fwdMarg = p.second[1];
		totalActFwd += p.second[0];
		totalMargFwd += p.second[1];

        uint64_t inverseKey = (((uint64_t)target) << 32) + ((uint64_t)host);
		Eigen::Vector2i st = connectivity.at(inverseKey);
		connections[runningID].bwdAct = st[0];
		connections[runningID].bwdMarg = st[1];

		totalActBwd += st[0];
		totalMargBwd += st[1];

		runningID++;
	}

	model3DMutex.unlock();
}

void PangolinDSOViewer::publishKeyframes( std::vector<FrameHessian*> &frames, bool stereoStatus, CalibHessian* HCalib, int numCams)
{
	if(!setting_render_display3D) return;
    if(disableAllDisplay) return;

	boost::unique_lock<boost::mutex> lk(model3DMutex);
	for(FrameHessian* fh : frames)
	{
		if(keyframesByKFID.find(fh->frameID) == keyframesByKFID.end())
		{
			KeyFrameDisplay* kfd = new KeyFrameDisplay();
			keyframesByKFID[fh->frameID] = kfd;
			keyframes.push_back(kfd);
		}
		keyframesByKFID[fh->frameID]->setFromKF(fh, HCalib, stereoStatus, numCams);
    }
}

int PangolinDSOViewer::getActiveCamCount() const 
{
	return activeCamCount_;
}

void PangolinDSOViewer::publishCamPose(FrameShell* frame, CalibHessian* HCalib)
{
    if(!setting_render_display3D) return;
    if(disableAllDisplay) return;

    boost::unique_lock<boost::mutex> lk(model3DMutex);

    struct timeval time_now;
    gettimeofday(&time_now, NULL);
    float track_ms = ((time_now.tv_sec - last_track.tv_sec)*1000.0f + (time_now.tv_usec - last_track.tv_usec)/1000.0f);
    lastNTrackingMs.push_back(track_ms);
    if(lastNTrackingMs.size() > 10)
        lastNTrackingMs.pop_front();
    last_track = time_now;

    if(!trackTotalStarted)
    {
        trackTotalStarted = true;
        lastTrackTimeTotal = time_now; 
        trackTotalTime = 0.0;
        trackTotalFrames = 0;
    }
    else
    {
        double dt = double(time_now.tv_sec - lastTrackTimeTotal.tv_sec) + 
                    double(time_now.tv_usec - lastTrackTimeTotal.tv_usec)/1e6;
        trackTotalTime += dt;
        lastTrackTimeTotal = time_now; 
    }
    trackTotalFrames++;

    this->HCalib = HCalib;
    currentCam->setFromF(frame, HCalib);
    allFramePoses.push_back(frame->camToWorld.translation().cast<float>());
}

void PangolinDSOViewer::pushLiveFrame(FrameHessian* image)
{
    if(!setting_render_displayVideo || disableAllDisplay) return;

    boost::unique_lock<boost::mutex> lk(openImagesMutex);

	const int drawCams = getActiveCamCount();

    for(int cam_id = 0; cam_id < drawCams; ++cam_id)
    {
        Eigen::Matrix<unsigned char,3,1>* dstPix = internalVideoImgs[cam_id]->data;
        const int viewW   = internalVideoImgs[cam_id]->w;
        const int viewH   = internalVideoImgs[cam_id]->h;
        const int viewPix = viewW * viewH;

        if(setting_cameraMode == MODE_MONO_RGB || setting_cameraMode == MODE_RGB_STEREO ||
           (setting_cameraMode == MODE_ODD_EYE && cam_id==0))
        {
            Eigen::Vector3f* src = image->dI[cam_id];
            const int wh = wG_cam[cam_id][0] * hG_cam[cam_id][0];

            for(int i = 0; i < wh; ++i)
            {
                float v  = src[i][0] * 0.8f;
                uint8_t p = (v > 255.f) ? 255 : static_cast<uint8_t>(v);
                dstPix[i][0] = dstPix[i][1] = dstPix[i][2] = p;
            }
        }

        else if(setting_cameraMode == MODE_MONO_THERMAL ||
               (setting_cameraMode == MODE_ODD_EYE && cam_id==THERMAL))
        {
            if(image->thermal8bit.empty()) continue; 

            cv::Mat dst8(viewH, viewW, CV_8U);
            cv::resize(image->thermal8bit, dst8, dst8.size(),
                       0, 0, cv::INTER_LINEAR);

            const uint8_t* ps = dst8.ptr<uint8_t>();
            for(int i = 0; i < viewPix; ++i)
            {
                uint8_t v = ps[i];
                dstPix[i][0] = dstPix[i][1] = dstPix[i][2] = v;
            }
        }
    }

    videoImgChanged = true;
}

bool PangolinDSOViewer::needPushDepthImage()
{
    return setting_render_displayDepth;
}

void PangolinDSOViewer::pushDepthImage(MinimalImageB3* image)
{
    if(!setting_render_displayDepth) return;
    if(disableAllDisplay) return;

	boost::unique_lock<boost::mutex> lk(openImagesMutex);

	struct timeval time_now;
	gettimeofday(&time_now, NULL);
	lastNMappingMs.push_back(((time_now.tv_sec-last_map.tv_sec)*1000.0f + (time_now.tv_usec-last_map.tv_usec)/1000.0f));
	if(lastNMappingMs.size() > 10) lastNMappingMs.pop_front();
	last_map = time_now;

	memcpy(internalKFImg->data, image->data, w*h*3);
	kfImgChanged=true;
}

void PangolinDSOViewer::pushDepthImagePerCam(std::vector<MinimalImageB3*> images)
{
    if (!setting_render_displayDepth) return;
    if (disableAllDisplay) return;

    boost::unique_lock<boost::mutex> lk(openImagesMutex);

    struct timeval time_now;
    gettimeofday(&time_now, NULL);
    lastNMappingMs.push_back(((time_now.tv_sec - last_map.tv_sec) * 1000.0f + 
                              (time_now.tv_usec - last_map.tv_usec) / 1000.0f));
    if (lastNMappingMs.size() > 10) 
        lastNMappingMs.pop_front();
    last_map = time_now;

	const int drawCams = getActiveCamCount();
    for (int cam_id=0; cam_id<drawCams; cam_id++)
    {
        if (images[cam_id] == nullptr) continue;

        if (internalKFImgs[cam_id] == nullptr) continue;

        if (internalKFImgs[cam_id]->w != images[cam_id]->w ||
            internalKFImgs[cam_id]->h != images[cam_id]->h)
        {
            std::cerr << "Error: Dimension mismatch for cam_id " << cam_id << ". "
                      << "Expected (" << internalKFImgs[cam_id]->w << ", " << internalKFImgs[cam_id]->h << "), "
                      << "but got (" << images[cam_id]->w << ", " << images[cam_id]->h << ")." 
                      << std::endl;
            continue;
        }

        memcpy(internalKFImgs[cam_id]->data, images[cam_id]->data, 
               internalKFImgs[cam_id]->w * internalKFImgs[cam_id]->h*3);
    }

    kfImgChanged = true;
}

void PangolinDSOViewer::publishTransformDSOToIMU(const dmvio::TransformDSOToIMU& transformDSOToIMUPassed)
{
    if(!setting_render_display3D) return;
    if(disableAllDisplay) return;

    boost::unique_lock<boost::mutex> lk(model3DMutex);
    transformDSOToIMU = std::make_unique<dmvio::TransformDSOToIMU>(transformDSOToIMUPassed, std::make_shared<bool>(false),
            std::make_shared<bool>(false), std::make_shared<bool>(false));
}

void PangolinDSOViewer::publishSystemStatus(dmvio::SystemStatus systemStatus)
{
    boost::unique_lock<boost::mutex> lk(model3DMutex);
    this->systemStatus = systemStatus;
}

bool PangolinDSOViewer::shouldQuit()
{
    return shouldQuitVar;
}

}
}
