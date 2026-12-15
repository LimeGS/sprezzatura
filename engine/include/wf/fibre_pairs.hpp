// SPDX-License-Identifier: Apache-2.0
#pragma once
/// @file
/// @brief Fibre-stream pairs (`pairs.bin`) as field constraint rows.
///
/// Guide: docs/guides/field/native-fibre-pairs.md

#include "wf/solve.hpp"

#include <cstdint>

namespace wf::flow {

/// Reader of the `pairs.bin` file of the fibre stream (magic SPZPAIR1). A
/// record holds two points of one fibre in source sample indices, a weight
/// from 0 to 1, and a tag with the family and the lag index.
struct FibrePairOptions {
    Vec source_origin{0,0,0};   ///< Physical XYZ of source sample (0,0,0).
    Vec source_spacing{0,0,0};  ///< Physical XYZ step of one source sample, required.
    double min_weight = 0.2;    ///< A pair below this weight gives no row.
    std::vector<unsigned> lags{}; ///< Lag indices to use; empty selects each lag.
    const Array* support = nullptr; ///< Optional binary ZYX mask on the destination grid.
    std::size_t max_pairs = std::size_t(1) << 26; ///< Limit on the rows.
    /// True when the caller holds the SHA-256 of the file from before this call and
    /// compares it again after the call.
    bool caller_confirms = false;
};

/// Records read and the reason each dropped record gave no row.
struct FibrePairCounts {
    std::uint64_t records = 0;      ///< Records in the file.
    std::uint64_t rows = 0;         ///< Rows built.
    std::uint64_t weak = 0;         ///< Records below min_weight.
    std::uint64_t lag = 0;          ///< Records of an unselected lag.
    std::uint64_t outside = 0;      ///< Records with a point outside the grid.
    std::uint64_t unsupported = 0;  ///< Records with a point off the support mask.
    std::uint64_t coincident = 0;   ///< Records whose two stencils coincide.
};

/// Each kept pair gives one row `stencil(a) - stencil(b) = 0` with weight
/// `weight * pair weight`. Rows keep the record order.
Constraints fibre_pair_constraints(const Path& file, Shape shape, const Geometry& geometry,
                                   double weight, const FibrePairOptions& options = {},
                                   FibrePairCounts* counts = nullptr);

} // namespace wf::flow
