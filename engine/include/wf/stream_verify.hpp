#pragma once
/// @file
/// @brief Streamed verification of a saved solve.
///
/// Guide: docs/guides/field/native-stream-verify.md

#include "wf/pipeline.hpp"
#include <stdexcept>

namespace wf::flow {

/// A read-only verification request was refused before a numerical audit.
/// The caller must recheck workspace identity before using any prior result.
struct VerificationRefused : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

/// Check a committed solve using bounded windows and return an audit report.
/// Throws on unsupported inputs, bad data, or a failing residual. The caller
/// holds the workflow lease and validates input, receipt and session identity.
std::string verify_streamed(const Recipe& recipe, const Path& workspace, std::size_t chunk);

/// Audit a sealed merge against its original, explicit global observations.
/// An intact, nonstationary merge returns global_converged=false. Incomplete
/// or inconsistent inputs, unsupported objectives and I/O failures throw.
std::string verify_scroll(const Path& root, std::size_t chunk, const std::string& binary_sha256);

} // namespace wf::flow
