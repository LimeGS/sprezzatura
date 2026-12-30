#pragma once
/// @file
/// @brief Native multi-turn cut search, CT-guided tracking, CT surface graph, and hybrid audit.
///
/// Guide: docs/guides/surfaces/native-sheet-extract.md

#include "wf/workflow.hpp"

#include <string>

namespace wf::flow {

/// Evaluate internal turn cuts and reassemble zero-offset CT pieces on an audited joint atlas.
/// Also verifies cross-tile 3D triangle separation via audit_atlas_contacts.
void render_joint_turn_maps(const Path& manifest, const std::string& zero_layer,
                            Array (*read_layer)(const char*),
                            const std::string& mode = "positive_x");

/// Run bidirectional CT and H/V tracking (v10, with optional guard, recovery, and ordered pairs)
/// with contact-ambiguity vetoing and triangle-based H/V component validation.
void run_joint_track_3d(const Path& manifest, bool guard = true, double ct_floor_minimum = 0.0,
                        bool recovery = true, double recovery_limit = 0.02, bool paired = false);

/// Extract CT-first H/V-supported surface charts (v11) and project them onto the joint atlas.
void run_joint_ct_surfaces(const Path& manifest, double ct_floor_minimum = 0.0);

/// Combine paired v10 tracking with connected v11 CT surfaces (v12), writing both
/// validated and exploratory rasters with explicit OBSERVED/INFERRED/FORBIDDEN states.
void run_joint_hybrid(const Path& manifest, const Path& base_dir, const Path& material_dir,
                      double limit = 0.02);

/// Execute a config-driven multi-turn operation (schema `sprezzatura-multi-turn-v1`)
/// with `action` in {"turn-maps", "track-3d", "ct-surfaces", "hybrid"}, writing outputs
/// strictly inside `output` and returning the JSON summary receipt.
std::string multi_turn_operation(const Path& config, const Path& output);

} // namespace wf::flow
