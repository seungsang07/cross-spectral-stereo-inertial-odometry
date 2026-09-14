/**
* This file is part of DM-VIO.
*
* Copyright (c) 2022 Lukas von Stumberg <lukas dot stumberg at tum dot de>.
* for more information see <http://vision.in.tum.de/dm-vio>.
* If you use this code, please cite the respective publications as
* listed on the above website.
*
* The methods parseArgument and settingsDefault are based on the file
* main_dso_pangolin.cpp of the project DSO written by Jakob Engel, but have been
* modified for the inclusion in DM-VIO. The original versions have the copyright
* Copyright 2016 Technical University of Munich and Intel.
* Developed by Jakob Engel <engelj at in dot tum dot de>,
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

#include "MainSettings.h"
#include "dso/util/settings.h"

using namespace dmvio;
using namespace dso;

void MainSettings::parseArguments(int argc, char** argv, SettingsUtil& settingsUtil)
{
    for(int i = 1; i < argc; i++)
        parseArgument(argv[i], settingsUtil);

    // Resolved after parsing so command line and yaml behave the same.
    applyOptions();
}


void MainSettings::parseArgument(char* arg, SettingsUtil& settingsUtil)
{
    char buf[1000];

    // Every setting can be given on the command line or in the settings yaml.
    if(1 == sscanf(arg, "settingsFile=%s", buf))
    {
        YAML::Node settings = YAML::LoadFile(buf);
        settingsUtil.tryReadFromYaml(settings);
        printf("Loading settings from yaml file: %s!\n", buf);
        return;
    }

    if(settingsUtil.tryReadFromCommandLine(arg))
    {
        return;
    }

    printf("could not parse argument \"%s\"!!!!\n", arg);
    assert(0);
}

void MainSettings::registerArgs(SettingsUtil& set)
{
    set.registerArg("vignette", vignette);
    set.registerArg("gamma", gammaCalib);
    set.registerArg("calib", calib);

    set.registerArg("calib0", calib_cam[dso::RGB]);
    set.registerArg("calib1", calib_cam[dso::THERMAL]);

    set.registerArg("imuCalib", imuCalibFile);
    set.registerArg("speed", playbackSpeed);
    set.registerArg("preload", preload);

    // Resolved in applyOptions().
    set.registerArg("nogui", disableAllDisplay);
    set.registerArg("preset", presetOption);
    set.registerArg("mode", modeOption);
    set.registerArg("useimu", useImuOption);
    set.registerArg("quiet", quietOption);
    set.registerArg("nomt", noMultiThreadingOption);

    set.registerArg("setting_minOptIterations", setting_minOptIterations);
    set.registerArg("setting_maxOptIterations", setting_maxOptIterations);
    // Via an option so it survives the preset; see MainSettings.h.
    set.registerArg("setting_maxFrames", maxFramesOption);
    set.registerArg("setting_minIdepth", setting_minIdepth);
    set.registerArg("setting_solverMode", setting_solverMode);
    set.registerArg("setting_weightZeroPriorDSOInitY", setting_weightZeroPriorDSOInitY);
    set.registerArg("setting_weightZeroPriorDSOInitX", setting_weightZeroPriorDSOInitX);
    set.registerArg("setting_forceNoKFTranslationThresh", setting_forceNoKFTranslationThresh);
    set.registerArg("setting_minFramesBetweenKeyframes", setting_minFramesBetweenKeyframes);

    // Keys must match config/ yaml files; unknown keys are silently ignored.
    set.registerArg("setting_use_depth", setting_useDepth);
    set.registerArg("setting_used_cam_num", setting_numCams);
    set.registerArg("setting_useIMU", setting_useIMU);
    set.registerArg("setting_depth_weight", setting_depthWeight);
    set.registerArg("setting_use_ewg_weight", setting_useEwgWeight);
    set.registerArg("setting_ewg_num_samples", setting_ewgNumSamples);
    set.registerArg("setting_ewg_percentile", setting_ewgPercentile);
    set.registerArg("setting_ewg_border", setting_ewgBorder);
    set.registerArg("setting_ewg_cell", setting_ewgCell);
    set.registerArg("setting_ewg_min_dist_px", setting_ewgMinDistPx);
    set.registerArg("setting_ewg_sat_thresh_bits", setting_ewgSatThreshBits);
    set.registerArg("setting_ewg_grad_thr_ratio", setting_ewgGradThrRatio);
    set.registerArg("setting_ewg_entropy_win", setting_ewgEntropyWin);
    set.registerArg("setting_ewg_entropy_qbits_rgb", setting_ewgEntropyQbitsRgb);
    set.registerArg("setting_ewg_entropy_qbits_thermal", setting_ewgEntropyQbitsThm);
    set.registerArg("setting_ewg_hnr_sensor_bits_rgb", setting_ewgHnrSensorBitsRgb);
    set.registerArg("setting_ewg_hnr_sensor_bits_thermal", setting_ewgHnrSensorBitsThm);
    set.registerArg("setting_ewg_hnr_kappa", setting_ewgHnrKappa);
    set.registerArg("setting_ewg_grad_scale_pow2_rgb", setting_ewgGradScalePow2Rgb);
    set.registerArg("setting_ewg_grad_scale_pow2_thermal", setting_ewgGradScalePow2Thm);
    set.registerArg("setting_ewg_clamp_negative", setting_ewgClampNegative);
    set.registerArg("setting_ewg_normalize_weights", setting_ewgNormalizeWeights);

    set.registerArg("setting_enable_motionIdepthHint", setting_enableMotionIdepthHint);
    set.registerArg("setting_motionIdepthHintMinBaselineOKCount", setting_motionIdepthHintMinBaselineOKCount);
    set.registerArg("setting_motionIdepthHintMinTraced", setting_motionIdepthHintMinTraced);
    set.registerArg("setting_motionIdepthHintMinQuality", setting_motionIdepthHintMinQuality);
    set.registerArg("setting_motionIdepthHintMaxRangeRatio", setting_motionIdepthHintMaxRangeRatio);

    set.registerArg("setting_enableAdaptivePointSelection", setting_enableAdaptivePointSelection);
    set.registerArg("setting_adaptivePointSelectionTargetFrac", setting_adaptivePointSelectionTargetFrac);
    set.registerArg("setting_adaptivePointSelectionMinThFactor", setting_adaptivePointSelectionMinThFactor);
    set.registerArg("setting_adaptivePointSelectionStep", setting_adaptivePointSelectionStep);
    set.registerArg("setting_adaptivePointSelectionMinAbsGrad", setting_adaptivePointSelectionMinAbsGrad);
    
    set.registerArg("setting_enableUniformSpatialDistribution", setting_enableUniformSpatialDistribution);
    set.registerArg("setting_uniformSpatialGridRows", setting_uniformSpatialGridRows);
    set.registerArg("setting_uniformSpatialGridCols", setting_uniformSpatialGridCols);
    set.registerArg("setting_uniformSpatialMinPointsPerCell", setting_uniformSpatialMinPointsPerCell);
    
}

void dmvio::MainSettings::applyOptions()
{
    // Preset first; mode only touches photometric and affine settings.
    if(presetOption >= 0)
    {
        settingsDefault(presetOption);
    }

    // After the preset, so an explicit setting_maxFrames wins.
    if(maxFramesOption >= 0)
    {
        setting_maxFrames = maxFramesOption;
        printf("Using setting_maxFrames=%d\n", setting_maxFrames);
    }

    if(modeOption >= 0)
    {
        mode = modeOption;
        if(mode == 0)
        {
            printf("PHOTOMETRIC MODE WITH CALIBRATION!\n");
        }
        if(mode == 1)
        {
            printf("PHOTOMETRIC MODE WITHOUT CALIBRATION!\n");
            setting_photometricCalibration = 0;
            setting_affineOptModeA = 0; //-1: fix. >=0: optimize (with prior, if > 0).
            setting_affineOptModeB = 0; //-1: fix. >=0: optimize (with prior, if > 0).
        }
        if(mode == 2)
        {
            printf("PHOTOMETRIC MODE WITH PERFECT IMAGES!\n");
            setting_photometricCalibration = 0;
            setting_affineOptModeA = -1; //-1: fix. >=0: optimize (with prior, if > 0).
            setting_affineOptModeB = -1; //-1: fix. >=0: optimize (with prior, if > 0).
            setting_minGradHistAdd = 3;
        }
        if(mode == 3)
        {
            // Uses vignette and response but fully optimizes brightness (no exposure times).
            printf("PHOTOMETRIC MODE WITH CALIBRATION, BUT NO OR INACCURATE EXPOSURE!\n");
            setting_affineOptModeA = 0; //-1: fix. >=0: optimize (with prior, if > 0).
            setting_affineOptModeB = 0; //-1: fix. >=0: optimize (with prior, if > 0).
        }
    }

    // Alias for setting_useIMU; only applied when given.
    if(useImuOption >= 0)
    {
        setting_useIMU = (useImuOption != 0);
        printf(setting_useIMU ? "Enabling IMU integration!\n" : "Disabling IMU integration!\n");
    }

    if(quietOption)
    {
        setting_debugout_runquiet = true;
        printf("QUIET MODE, I'll shut up!\n");
    }

    if(noMultiThreadingOption)
    {
        multiThreading = false;
        printf("NO MultiThreading!\n");
    }
}

void dmvio::MainSettings::settingsDefault(int preset)
{
    printf("\n=============== PRESET Settings: ===============\n");
    if(preset == 0 || preset == 1)
    {
        printf("DEFAULT settings:\n"
               "- %s real-time enforcing\n"
               "- 2000 active points\n"
               "- 5-7 active frames\n"
               "- 1-6 LM iteration each KF\n"
               "- original image resolution\n", preset == 0 ? "no " : "1x");

        playbackSpeed = (preset == 0 ? 0 : 1.0);
        preload = preset == 1;
        setting_desiredImmatureDensity = 1500;
        setting_desiredPointDensity = 1500;
        setting_minFrames = 5;
        setting_maxFrames = 7;
        setting_maxOptIterations = 6;
        setting_minOptIterations = 1;
    }

    if(preset == 2 || preset == 3)
    {
        // Presets are untested with DM-VIO; adjust benchmarkSetting_width / height.
        printf("FAST settings:\n"
               "- %s real-time enforcing\n"
               "- 800 active points\n"
               "- 4-6 active frames\n"
               "- 1-4 LM iteration each KF\n"
               "- 424 x 320 image resolution\n", preset == 0 ? "no " : "5x");

        playbackSpeed = (preset == 2 ? 0 : 5);
        preload = preset == 3;
        setting_desiredImmatureDensity = 600;
        setting_desiredPointDensity = 800;
        setting_minFrames = 4;
        setting_maxFrames = 6;
        setting_maxOptIterations = 4;
        setting_minOptIterations = 1;

        benchmarkSetting_width = 424;
        benchmarkSetting_height = 320;
    }

    printf("==============================================\n");
}

