#pragma once
/// @file
/// @brief Correct a winding field.
///
/// Guide: docs/guides/field/native-correction.md

#include "wf/workflow.hpp"

namespace wf::flow {

/// Fit one correction on explicit physical curves, score independent held-out
/// chains, and publish a fresh sidecar. The field and all inputs are read-only.
/// If requested, corrected.npy contains W + sheet_step * c at global nodes.
std::string correct_field(const Path& config, const Path& output);

/// Apply experimental E6 recto correction to a native mesh patch.
std::string correct_mesh(const Path& config, const Path& output);
/// Correct an OBJ in CT voxel or micrometre coordinates. Volumes are ZYX arrays.
struct RectoObjOptions {
    Path mesh, forest, cache_dir;
    std::string ct, field;
    std::string units = "voxel";
    std::size_t block_size = 64;
    std::size_t max_cache_bytes = 0;
    bool online = false;
    std::string field_origin_vox, field_step;
};
/// Return a JSON receipt after publishing a new OBJ.
std::string correct_obj(const RectoObjOptions& options, const Path& output);

/// Run the experimental material midpoint mode of correct-field.
std::string correct_recto_field(const Path& config, const Path& output);

} // namespace wf::flow
