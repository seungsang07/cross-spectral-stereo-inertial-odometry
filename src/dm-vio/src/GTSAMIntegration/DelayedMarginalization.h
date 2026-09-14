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

#ifndef DMVIO_DELAYEDMARGINALIZATION_H
#define DMVIO_DELAYEDMARGINALIZATION_H

#include "GTSAMIntegration/BAGTSAMIntegration.h"
#include "GTSAMIntegration/PoseTransformation.h"
#include "GTSAMIntegration/FEJValues.h"

namespace dmvio
{

// Graph delayed by a number of marginalizations; holds factors with group <= maxGroupInGraph.
class DelayedGraph
{
public:
    DelayedGraph(int delayN, int maxGroupInGraph);

    DelayedGraph(int delayN, int maxGroupInGraph, const gtsam::NonlinearFactorGraph::shared_ptr& graph,
                 std::deque<gtsam::FastVector<gtsam::Key>> marginalizationOrder,
                 gtsam::Values delayedValues, gtsam::Values delayedCurrValues, std::shared_ptr<FEJValues> fejValues);

    DelayedGraph(const DelayedGraph& other);

    // readvance graph to have a smaller delay now.
    void readvanceGraph(int newDelay);

    // add factor if group <= maxGroupInGraph.
    void addFactor(gtsam::NonlinearFactor::shared_ptr factor, int group);

    void marginalize(const gtsam::FastVector<gtsam::Key>& keysToMarginalize, gtsam::Values::shared_ptr values,
                     gtsam::Values::shared_ptr currValues);

    void setMaxGroupInGraph(int maxGroupInGraph);

    gtsam::NonlinearFactorGraph::shared_ptr getGraph() const;
    const gtsam::Values& getDelayedCurrValues() const;
    int getMaxGroupInGraph() const;

    std::shared_ptr<FEJValues> fejValues; // FEJValues for all variables connected to a marginalization factor (incl. all DSO poses).

    void setFEJValuesForFactors(bool useFEJ);

    friend class PoseGraphBundleAdjustment;
protected:
    void readvanceUntilDelay();

    int delayN;

    int maxGroupInGraph;
    bool marginalizationPaused = false; // While true, no readvancing is performed.

    gtsam::NonlinearFactorGraph::shared_ptr graph;

    std::deque<gtsam::FastVector<gtsam::Key>> marginalizationOrder;

    // delayedValues: FEJ for DSO variables, current otherwise; delayedCurrValues: current for all.
    gtsam::Values delayedValues, delayedCurrValues;
};

// Stores factors and marginalizations in order to reconnect a DelayedGraph later (e.g. realtime PGBA thread).
class DisconnectedDelayedGraph
{
public:
    explicit DisconnectedDelayedGraph(int maxGroupInGraph);

    void addFactor(gtsam::NonlinearFactor::shared_ptr factor, int group);
    void marginalize(const gtsam::FastVector<gtsam::Key>& keysToMarginalize, gtsam::Values::shared_ptr values,
                     gtsam::Values::shared_ptr currValues);

    std::deque<gtsam::FastVector<gtsam::Key>> marginalizationOrder;
    std::vector<gtsam::NonlinearFactor::shared_ptr> addedFactors;
    gtsam::Values delayedValues, delayedCurrValues;

    int maxGroupInGraph;
};

class DelayedMarginalizationGraphs : public BAGraphs
{
public:
    DelayedMarginalizationGraphs(int mainGraphDelay, int maxGroupInMainGraph);

    std::shared_ptr<DelayedGraph> addDelayedGraph(int delayN, int maxGroupInGraph);
    void addDelayedGraph(std::shared_ptr<DelayedGraph> graph);

    std::shared_ptr<DisconnectedDelayedGraph> addDisconnectedGraph(int maxGroupInGraph);
    void removeDisconnectedGraph(const DisconnectedDelayedGraph* graph);

    void addMainGraph(std::shared_ptr<DelayedGraph> delayedGraph);
    // Like addMainGraph but deletes the old main graph; delayedGraph must not be in delayedGraphs yet.
    void replaceMainGraph(std::shared_ptr<DelayedGraph> delayedGraph);

    std::shared_ptr<DelayedGraph> getMainGraph();

    using GraphReplacementCallback = std::function<void(const std::shared_ptr<DelayedGraph>& graph)>;

    void addFactor(gtsam::NonlinearFactor::shared_ptr factor, int group) override;
    std::pair<gtsam::Matrix, gtsam::Vector> getHAndB(const gtsam::Values& values, const gtsam::Ordering& ordering,
                                                     const std::map<gtsam::Key, size_t>& keyDimMap,
                                                     gtsam::Ordering* fillAdditionalKeys) override;
    void marginalizeFrame(const gtsam::FastVector<gtsam::Key>& keysToMarginalize, gtsam::Values::shared_ptr values,
                          std::map<gtsam::Key, size_t>& keyDimMap, double currBATimestamp,
                          gtsam::Values::shared_ptr currValues) override;
    double getError(const gtsam::Values& values) override;

    void updateEvalValues(const gtsam::Values& evalValues) override;

private:
    // excludes the main graph
    std::vector<std::shared_ptr<DelayedGraph>> delayedGraphs;
    std::vector<std::shared_ptr<DisconnectedDelayedGraph>> disconnectedGraphs;
    int mainGraphInd = -1;

    std::vector<GraphReplacementCallback> mainGraphCallbacks;

};

}

#endif
