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

#ifndef DMVIO_POSETRANSFORMATIONFACTOR_H
#define DMVIO_POSETRANSFORMATIONFACTOR_H

#include "PoseTransformation.h"
#include <gtsam/nonlinear/NonlinearFactor.h>
#include "yaml-cpp/yaml.h"
#include "util/SettingsUtil.h"
#include "FEJValues.h"

namespace dmvio
{

// Transforms a child factor; the transform is inverse, e.g. an IMU-frame factor in a DSO graph uses TransformDSOToIMU.
// The child factor must not optimize the PoseTransformation's symbols; poses use symbol 'p'.
class PoseTransformationFactor : public gtsam::NonlinearFactor, public FactorHandlingFEJ
{
public:
    // JACOBIAN_FACTOR for JacobianFactor, JACOBIAN_BAKED_IN otherwise.
    enum ConversionType
    {
        JACOBIAN_FACTOR, JACOBIAN_BAKED_IN
    };

    // Symbols in fixedValues are fixed for the child factor.
    PoseTransformationFactor(const gtsam::NonlinearFactor::shared_ptr& factor,
                             const PoseTransformation& poseTransformation,
                             ConversionType conversionType,
                             const gtsam::Values& fixedValues = gtsam::Values{});

    PoseTransformationFactor(const PoseTransformationFactor& o);

    virtual ~PoseTransformationFactor();

    double error(const gtsam::Values& c) const override;

    size_t dim() const override;

    boost::shared_ptr<gtsam::GaussianFactor> linearize(const gtsam::Values& c) const override;

    virtual gtsam::NonlinearFactor::shared_ptr clone() const
    {
        return boost::static_pointer_cast<gtsam::NonlinearFactor>(
                gtsam::NonlinearFactor::shared_ptr(new PoseTransformationFactor(*this)));
    }

    void setFEJValues(std::shared_ptr<FEJValues> fej) override;

    gtsam::Values fixedValues;
private:
    // Result only contains symbols of the child factor or the transformation.
    gtsam::Values convertValues(const gtsam::Values& c) const;


    gtsam::NonlinearFactor::shared_ptr factor;

    mutable std::unique_ptr<PoseTransformation> poseTransformation;

    ConversionType conversionType;

    int additionalDim = 0;

    gtsam::FastVector<gtsam::Key> fixedKeys;
    std::set<gtsam::Key> fixedKeySet;

    std::shared_ptr<FEJValues> fej;
    std::shared_ptr<FEJValues> childFej;
};
std::ostream& operator<<(std::ostream& os, dmvio::PoseTransformationFactor::ConversionType& conversion);
std::istream& operator>>(std::istream& is, dmvio::PoseTransformationFactor::ConversionType& conversion);
}

namespace dmvio
{
template<>
void defaultYAMLHandler<dmvio::PoseTransformationFactor::ConversionType>(void* pointer, const YAML::Node& node);
}

#endif
