#pragma once
/// @file
/// @brief Streamed Qual V2 fibre inference and tracing.
///
/// Guide: docs/guides/field/native-fibres.md

#include "wf/pipeline.hpp"

namespace wf::flow {
/// Streams uint8 CT through trusted Qual V2 workers and traces fibres from the
/// pooled probabilities while later windows are predicted. Windows, pooled maps
/// and curves stay in memory. A completed run writes `fibres.bin` and
/// `fibres.json`. The ridge tracer with nonempty pair lags also writes `pairs.bin`.
/// Give one device per worker, separated by commas.
/// The JSON result reports TRACED or STOPPED. A stopped run cannot resume.
/// A nonempty precision_profile overrides the inherited file for this call only.
std::string fibre_stream(const Path& config,const Path& provider,const Path& checkpoint,
                         const std::string& devices,const RunOptions&,const Path& precision_profile = {});
} // namespace wf::flow
