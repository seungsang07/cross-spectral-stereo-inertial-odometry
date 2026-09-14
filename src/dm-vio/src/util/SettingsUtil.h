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

#ifndef DMVIO_SETTINGSUTIL_H
#define DMVIO_SETTINGSUTIL_H

#include "yaml-cpp/yaml.h"
#include <iostream>
#include <functional>
#include <assert.h>
#include <pangolin/var/var.h>

// Registered settings can be set from the command line, yaml files, or the Pangolin GUI.
namespace dmvio
{
template<typename T> void defaultCommandLineHandler(void* pointer, std::string arg)
{
    std::stringstream stream(arg);
    T* typedPointer = static_cast<T*>(pointer);
    if(!(stream >> *typedPointer))
    {
        std::cerr << "Could not convert argument: " << arg << std::endl;
        assert(0);
    }
}

template<typename T> void defaultYAMLHandler(void* pointer, const YAML::Node& node)
{
    T* typedPointer = static_cast<T*>(pointer);
    *typedPointer = node.as<T>();
}

template<typename T> void defaultPrintHandler(void* pointer, std::ostream& stream)
{
    T* typedPointer = static_cast<T*>(pointer);
    stream << *typedPointer;
}

// Class for a setting that can be set by the GUI in Pangolin.
class PangolinSettingVar
{
public:
    virtual ~PangolinSettingVar() = default;

    // Called in the Pangolin thread
    virtual void createVar() = 0;
    virtual void updateVar() = 0;
};

template<typename T> class PangolinSetting : public PangolinSettingVar
{
public:
    PangolinSetting(std::string name, T* pointer, bool toggle)
            : name(name), pointer(pointer), toggle(toggle), boolConstr(true)
    {}

    PangolinSetting(std::string name, T* pointer, double min, double max)
            : name(name), pointer(pointer), min(min), max(max), boolConstr(false)
    {}

    void createVar() override
    {
        if(boolConstr)
        {
            var.reset(new pangolin::Var<T>("ui." + name, *pointer, toggle));
        }else
        {
            var.reset(new pangolin::Var<T>("ui." + name, *pointer, min, max));
        }
    }

    void updateVar() override
    {
        *pointer = var->Get();
        assert(var);
    }

private:
    std::string name;
    std::unique_ptr<pangolin::Var<T>> var;
    T* pointer;
    bool boolConstr, toggle;
    double min, max;
};

class SettingsUtil
{
public:
    // Overwrite settings from yaml; unknown keys are not reported.
    void tryReadFromYaml(const YAML::Node& node);

    // Set from one command line argument; returns true if it existed. Command line wins over yaml.
    bool tryReadFromCommandLine(const std::string& arg);

    template<typename T>
    void registerArg(std::string name, T& arg)
    {
        if(parameters.find(name) != parameters.end())
        {
            std::cerr << "ERROR: Trying to add parameter twice! " << name << std::endl;
            assert(0);
        }
        parameters.emplace(name,
                           Parameter(static_cast<void*>(&arg), defaultCommandLineHandler<T>, defaultYAMLHandler<T>,
                                     defaultPrintHandler<T>));
    }

    // Also creates a Pangolin GUI item (toggle or slider).
    template<typename T> void registerArg(std::string name, T& arg, bool toggle)
    {
        registerArg(name, arg);
        parameters.at(name).pangolinSetting.reset(new PangolinSetting<T>(name, &arg, toggle));
    }

    template<typename T> void registerArg(std::string name, T& arg, double min, double max)
    {
        registerArg(name, arg);
        parameters.at(name).pangolinSetting.reset(new PangolinSetting<T>(name, &arg, min, max));
    }

    void printAllSettings(std::ostream& stream);

private:
    struct Parameter
    {
        Parameter(void* pointer, const std::function<void(void*, std::string)>& commandLineHandler,
                  const std::function<void(void*, const YAML::Node&)>& yamlHandler,
                  const std::function<void(void*, std::ostream&)>& printHandler);

        void* pointer;
        std::function<void(void*, std::string)> commandLineHandler;
        std::function<void(void*, const YAML::Node&)> yamlHandler;
        std::function<void(void*, std::ostream&)> printHandler;
        bool loadedFromCommandLine{
                false}; // Parameters set on the command line, not overwritten by yaml.

        std::unique_ptr<PangolinSettingVar> pangolinSetting;
    };
    std::map<std::string, Parameter> parameters;
};
}

#endif
