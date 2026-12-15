#pragma once
/// @file
/// @brief Publish and read UV warm-start checkpoints of a chart.
///
/// Guide: docs/guides/surfaces/native-chart-recovery.md
#include "wf/json.hpp"

namespace wf::flow {
/// A UV warm-start checkpoint of a chart.
struct ChartCheckpoint {
    Mesh mesh;    ///< Chart with the checkpoint UVs.
    Json record;  ///< Checkpoint record.
};
/// Load the checkpoint named by latest_hash after checking the identity and the original mesh.
ChartCheckpoint load_checkpoint(const Path& source,const Path& original,
                                const std::string& identity_hash,const std::string& latest_hash);
/// Run recover-tiles: continue an interrupted tile export.
std::string continue_export(const Path& config,const Path& output);
/// Run recover-chart: import a historical chart checkpoint.
std::string import_checkpoint(const Path& config,const Path& output);
}
