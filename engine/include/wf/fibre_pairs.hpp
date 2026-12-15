// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "wf/solve.hpp"

#include <cstdint>

namespace wf::flow {

// Reader of the `pairs.bin` file of the fibre stream (magic SPZPAIR1). A
// record holds two points of one fibre in source sample indices, a weight
// from 0 to 1, and a tag with the family and the lag index.
struct FibrePairOptions {
    Vec source_origin{0,0,0};   // physical XYZ of source sample (0,0,0)
    Vec source_spacing{0,0,0};  // physical XYZ step of one source sample, required
    double min_weight = 0.2;    // a pair below this weight gives no row
    std::vector<unsigned> lags{}; // lag indices to use; empty selects each lag
    const Array* support = nullptr; // optional binary ZYX mask on the destination grid
    std::size_t max_pairs = std::size_t(1) << 26; // limit on the rows
    // The caller holds the SHA-256 of the file from before this call and
    // compares it again after the call.
    bool caller_confirms = false;
};

struct FibrePairCounts {
    std::uint64_t records = 0, rows = 0;
    std::uint64_t weak = 0, lag = 0, outside = 0, unsupported = 0, coincident = 0;
};

// Each kept pair gives one row `stencil(a) - stencil(b) = 0` with weight
// `weight * pair weight`. Rows keep the record order.
Constraints fibre_pair_constraints(const Path& file, Shape shape, const Geometry& geometry,
                                   double weight, const FibrePairOptions& options = {},
                                   FibrePairCounts* counts = nullptr);

} // namespace wf::flow
