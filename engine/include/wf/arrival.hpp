#pragma once
/// @file
/// @brief Unsigned arrival time estimate.
///
/// Guide: docs/guides/models/native-arrival.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// For a crop, pass verified membership explicitly. Otherwise propagate air
/// from the lateral rim of a complete domain. Masks have shape [Z,Y,X].
Array exterior_seeds(const Array& material, const Array& observed_air,
                     const Array* verified_exterior = nullptr);

/// Publish arrival.npy and receipt.json together in a new directory.
/// The returned JSON identifies the residual and convergence status.
std::string solve_arrival(const Path& recipe, const Path& output);
}
