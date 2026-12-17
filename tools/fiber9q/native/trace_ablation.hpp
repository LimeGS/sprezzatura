// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "trace_aux.hpp"
#include "wf/ridge.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace f9trace {
struct Experiment {
    char variant = 0;
    int milli = 250;
    bool move() const { return variant=='C' || variant=='F' || (variant>='J' && variant<='N') || variant=='S'; }
    bool turn() const { return variant=='D' || variant=='F' || variant=='I' || variant=='O'; }
    bool link() const { return variant=='E' || variant=='F' || variant=='I' || variant=='P'; }
    bool centre() const { return variant=='H' || variant=='F' || variant=='I'; }
    bool auxiliary() const { return move() || turn() || link() || centre(); }
    float threshold() const { return float(milli)/1000.f; }
    double step() const {
        if (variant=='J') return .05;
        if (variant=='K') return .10;
        if (variant=='L') return .25;
        return .50;
    }
};

inline Experiment experiment(std::string_view kind, std::string_view code, std::string_view threshold) {
    if (code.size()!=1 || code[0]<'A' || code[0]>'H' || ((kind=="qual") != (code[0]=='G')))
        throw std::invalid_argument("invalid network for ablation");
    if (threshold.size()!=3 || threshold.find_first_not_of("0123456789")!=std::string_view::npos)
        throw std::invalid_argument("invalid threshold");
    const int m = (threshold[0]-'0')*100+(threshold[1]-'0')*10+threshold[2]-'0';
    if (m!=250 && (code[0]!='B' || (m!=150 && m!=200 && m!=300 && m!=350)))
        throw std::invalid_argument("unsupported ablation threshold");
    return {code[0],m};
}

inline Experiment refine_experiment(std::string_view kind, std::string_view code) {
    if (code.size()!=1 || code[0]<'A' || code[0]>'U' || code[0]=='B' ||
        kind!=(code[0]=='G' ? "qual" : "fiber9q"))
        throw std::invalid_argument("invalid network or refinement variant");
    return {code[0],250};
}

struct AffinitySite {
    std::array<int,3> voxel{};
    std::array<float,6> prob{};
};

struct Evidence {
    std::array<std::vector<AffinitySite>,2> sites;
    // M defers the coordinates until after linking. Preserve the exact
    // per-family node order even for samples with no transverse movement.
    std::array<std::vector<std::array<float,3>>,2> post;
    std::size_t shifted = 0, rotated = 0, centre_nodes = 0, affinity_edges = 0;

    // Input ownership is fixed by the raw ridge. Use the same voxel index
    // that was gathered inside the tile, even near half-integer ties.
    void apply(wf::flow::RidgeNode& n, const Aux& a, const Experiment& mode, int family,
               const std::array<int,3>& voxel, const std::array<int,3>& shape) {
        if (mode.link()) {
            auto& site = sites[family].emplace_back();
            site.voxel = voxel;
            std::copy_n(a.affinity,6,site.prob.begin());
        }
        if (mode.centre()) {
            n.strength *= .5f+a.centre;
            ++centre_nodes;
        }
        // The direction is axial. Project the estimate into the measured
        // sheet and blend only if its angle is within 60 degrees.
        if (mode.turn()) {
            double dot = 0, length = 0;
            for (int d=0; d<3; ++d) dot += double(a.direction[d])*n.normal[d];
            double v[3]{};
            for (int d=0; d<3; ++d) {
                v[d] = double(a.direction[d])-dot*n.normal[d];
                length += v[d]*v[d];
            }
            if (length>1e-8) {
                double agree = 0;
                for (int d=0; d<3; ++d) {
                    v[d] /= std::sqrt(length);
                    agree += v[d]*n.direction[d];
                }
                if (std::abs(agree)>=.5) {
                    // O tapers the predicted tangent's weight to zero at
                    // centre probability zero or the 60-degree gate.
                    const bool adaptive = mode.variant=='O';
                    const double w = adaptive ? .5*a.centre*std::clamp(2*std::abs(agree)-1.,0.,1.) : 1.;
                    if (w==0) return;
                    double norm2 = 0;
                    for (int d=0; d<3; ++d) {
                        const double aligned = agree<0 ? -v[d] : v[d];
                        v[d] = adaptive ? (1-w)*n.direction[d]+w*aligned : n.direction[d]+aligned;
                        norm2 += v[d]*v[d];
                    }
                    for (int d=0; d<3; ++d) n.direction[d] = float(v[d]/std::sqrt(norm2));
                    ++rotated;
                }
            }
        }
        // The target is relative to the voxel, not to the subvoxel ridge.
        // Keep the sample's axial coordinate. N gates the lateral correction
        // by centre confidence. S isolates the attraction to the voxel grid.
        if (mode.move() && (mode.variant!='N' || a.centre>=.5f)) {
            double delta[3]{}, along = 0;
            for (int d=0; d<3; ++d) {
                const double offset = mode.variant=='S' ? 0. : a.offset[d];
                delta[d] = double(voxel[d])+offset-n.position[d];
                along += delta[d]*n.direction[d];
            }
            double moved = 0;
            std::array<float,3> target{};
            for (int d=0; d<3; ++d) {
                const auto before = n.position[d];
                target[d] = std::clamp(float(before+mode.step()*(delta[d]-along*n.direction[d])),
                                       -.5f,std::nextafter(float(shape[d])-.5f,-1.f));
                moved += std::abs(target[d]-before);
            }
            if (mode.variant=='M') post[family].push_back(target);
            else std::copy_n(target.begin(),3,n.position);
            if (moved>0) ++shifted;
        }
    }

    // Training labels refer to positive axial voxel pairs at steps 1 and 4.
    // For unsupported pairs keep a neutral cost, including diagonal edges.
    // Never invent a diagonal affinity or reject an admissible edge outright.
    double penalty(int family, std::uint32_t i, std::uint32_t j) {
        const auto& a = sites[family].at(i);
        const auto& b = sites[family].at(j);
        int axis = -1, step = 0;
        for (int d=0; d<3; ++d) {
            const int s = b.voxel[d]-a.voxel[d];
            if (!s) continue;
            if (axis!=-1) return .75;
            axis=d;
            step=s;
        }
        if (std::abs(step)!=1 && std::abs(step)!=4) return .75;
        ++affinity_edges;
        const int channel = 2-axis+(std::abs(step)==4 ? 3 : 0);
        const double value = (step>0 ? a : b).prob[channel];
        return 1.5*(1.-value);
    }
};
} // namespace f9trace
