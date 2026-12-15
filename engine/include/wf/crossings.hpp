#pragma once
/// @file
/// @brief Export winding crossings for a spiral fit.
///
/// Guide: docs/guides/surfaces/native-crossings.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// Export supported relative-winding rays from a calibrated NPY or Zarr grid.
/// A retry at the same fresh output reuses verified blocks in OUTPUT.partial.
/// Return a JSON summary. Invalid input, damaged blocks or I/O errors throw.
std::string export_spiral_crossings(const Path& config, const Path& output);
} // namespace wf::flow
