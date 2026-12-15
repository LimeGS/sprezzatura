#pragma once
/// @file
/// @brief Calibrate a spiral from a winding field.
///
/// Guide: docs/guides/surfaces/native-calibration.md
#include "wf/afv.hpp"
#include "wf/json.hpp"

namespace wf::flow {
/// Calibrate a native field in physical XYZ micrometres. The caller keeps
/// all inputs immutable. The result and report publish in one new directory.
std::string calibrate_spiral(const Path& config, const Path& output);

/// Read up to max_fibres chains of family H, V, HV or all from a chain array. seed selects the sample.
std::vector<FibreChain> read_chain_array(const Path& p, const std::string& family,
    std::size_t max_fibres, std::uint64_t seed);

/// Empty mask path means all finite field cells are available. The axis
/// and fibre coordinates must be in the same physical frame as the field.
Json estimate_hv_offset(const Path& field, const Path& mask, const Geometry& grid,
    const std::vector<FibreChain>& chains, const std::vector<Vec>& axis,
    double h, double sheet_step, const Json& settings);
} // namespace wf::flow
