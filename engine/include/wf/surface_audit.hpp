#pragma once
/// @file
/// @brief Check a rendered surface against the field and CT.
///
/// Guide: docs/guides/surfaces/native-surface-audit.md

#include "wf/workflow.hpp"

#include <cstdint>

namespace wf::flow {

/// Unified observation-mask support classification shared across audit and tracking.
enum class SupportClass : std::uint8_t {
    absent = 0,    ///< Zero observed weight in the trilinear stencil.
    partial = 1,   ///< Strictly between 0 and 1 observed stencil weight.
    complete = 2,  ///< All 8 corners of the trilinear stencil are observed (weight == 1).
};

/// Classify trilinear observation support consistently across audit and tracking.
inline SupportClass classify_support(double weight, bool all_corners_observed) noexcept {
    if (all_corners_observed && weight >= 1.0 - 1e-12) return SupportClass::complete;
    if (weight > 0.0) return SupportClass::partial;
    return SupportClass::absent;
}

/// Check a native TIFXYZ product against a field and CT. Publish a report
/// in a fresh directory only after every configured numerical check passes.
std::string audit_surface(const Path& config, const Path& output);

/// Verify that no pair of non-adjacent 3D triangles across distinct tiles of a
/// joint atlas manifest intersect or touch without sharing a raster vertex.
/// Returns a JSON report string; throws on cross-tile contact.
std::string audit_atlas_contacts(const Path& manifest_path);
} // namespace wf::flow
