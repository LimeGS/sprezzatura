#pragma once
/// @file
/// @brief Streamed whole-scroll winding-surface inference.
///
/// Guide: docs/guides/field/native-winding.md

#include "wf/pipeline.hpp"

namespace wf::flow {
/// Infers the whole-scroll winding-surface window grid of a scroll plan
/// (`<output>/winding-surface/PLAN.json`, written by `scroll plan
/// --winding-inference scroll`). The host reads uint8 CT windows, skips air,
/// and streams batches to one trusted PyTorch worker per device. Each worker
/// reduces its windows to field nodes on the device and returns the tile
/// archives. The host writes them, synchronises the tile signs over the whole
/// grid, turns the grid outward and publishes `winding_tiles.json`. Completed
/// windows resume only with matching inputs and provider identity. Supply
/// RunOptions::binary_sha256 and one device per worker, separated by commas.
/// Keep all inputs immutable. A mismatch on a published grid throws without
/// replacing it. The JSON result reports READY or PAUSED.
/// A nonempty precision_profile overrides the inherited file for this call only.
std::string winding_stream(const Path& config,const Path& provider,const Path& checkpoint,
                           const std::string& devices,const RunOptions&,const Path& precision_profile = {});
} // namespace wf::flow
