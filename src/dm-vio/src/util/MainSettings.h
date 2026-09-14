/**
* This file is part of DM-VIO.
*
* Copyright (c) 2022 Lukas von Stumberg <lukas dot stumberg at tum dot de>.
* for more information see <http://vision.in.tum.de/dm-vio>.
* If you use this code, please cite the respective publications as
* listed on the above website.
*
* DM-VIO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* DM-VIO is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with DM-VIO. If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef DMVIO_MAINSETTINGS_H
#define DMVIO_MAINSETTINGS_H

#include <util/SettingsUtil.h>
#include <dso/util/settings.h>

namespace dmvio
{

// Parses the main commandline arguments needed for DM-VIO and forwards all other arguments to the SettingsUtil.
class MainSettings
{
public:
    // Parse all commandline arguments. Unknown arguments will be forwarded to settingsUtil.
    void parseArguments(int argc, char** argv, SettingsUtil& settingsUtil);

    // Parse a single argument. Unknown arguments will be forwarded to settingsUtil.
    void parseArgument(char* arg, dmvio::SettingsUtil& settingsUtil);

    // Register args for these settings and for global DSO settings.
    void registerArgs(dmvio::SettingsUtil& set);

    std::string vignette = "";
    std::string gammaCalib = "";
    std::string calib = "";

    // Calibration file per camera, indexed by CamId.
    std::string calib_cam[MAX_CAM_NUM];

    std::string imuCalibFile = "";

    // only relevant for datasets.
    float playbackSpeed = 0;    // 0: play as fast as possible; otherwise factor on timestamps.
    bool preload = false;

    // 0: photometric calibration available (vignette used only then), 1: none.
    int mode = 0;

    void settingsDefault(int preset);

    // Resolved by applyOptions(); negative or false means not given. A preset wins over the yaml.
    int presetOption = -1;
    int modeOption = -1;
    int useImuOption = -1;
    bool quietOption = false;
    bool noMultiThreadingOption = false;

    // Window size as an option so yaml or command line wins over the preset; negative means not given.
    int maxFramesOption = -1;

    // Resolve the options above into the global settings. Called at the end of parseArguments().
    void applyOptions();
};

}


#endif
