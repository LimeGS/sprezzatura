// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace f9trace {

inline void check_presence(std::span<const float> values, std::size_t voxels) {
    if (!voxels || values.size()%2 || values.size()/2!=voxels)
        throw std::runtime_error("invalid presence map size");
    for (std::size_t i=0; i<voxels; ++i) {
        const float v=values[i], h=values[i+voxels];
        if (!(v>=0 && v<=1 && h>=0 && h<=1 && v+h<=1.000001f))
            throw std::runtime_error("invalid presence probability");
    }
}

// Each view uses the original CT. A quarter turn around Z preserves the
// inclination to Z that fiber9.prepare.classify uses to assign V and H.
// Rotate samples without interpolation. Read both probability planes back
// through the same permutation, then average before detecting any ridges.
template<class Predict>
std::vector<float> average_xy(std::span<const std::uint8_t> ct, std::size_t side, Predict predict) {
    if (side<2 || side>384 || ct.size()!=side*side*side)
        throw std::invalid_argument("invalid CT rotation shape");
    const auto plane=side*side;
    auto sum=predict(ct);
    if (sum.size()!=2*ct.size()) throw std::runtime_error("invalid first view size");
    std::vector<std::uint8_t> rotated(ct.size());
    std::vector<std::size_t> to(plane);
    for (int k=1; k<=3; ++k) {
        for (std::size_t y=0; y<side; ++y) for (std::size_t x=0; x<side; ++x) {
            const auto index=y*side+x;
            if (k==1) to[index]=x*side+(side-1-y);
            if (k==2) to[index]=plane-1-index;
            if (k==3) to[index]=(side-1-x)*side+y;
        }
        for (std::size_t row=0; row<ct.size(); row+=plane)
            for (std::size_t i=0; i<plane; ++i) rotated[row+to[i]]=ct[row+i];
        const auto probabilities=predict(std::span<const std::uint8_t>(rotated));
        if (probabilities.size()!=sum.size()) throw std::runtime_error("invalid rotated view size");
        for (std::size_t row=0; row<sum.size(); row+=plane)
            for (std::size_t i=0; i<plane; ++i) sum[row+i]+=probabilities[row+to[i]];
    }
    for (auto& v : sum) v*=.25f;
    return sum;
}

} // namespace f9trace
