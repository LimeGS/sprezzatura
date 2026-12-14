#pragma once
#include "wf/workflow.hpp"

namespace wf::flow {
// Publish a diagnostic aligned stack. Keep inputs immutable and repeat the
// same request to validate and resume completed levels. Throws on failure.
std::string export_uvw(const Path& config, const Path& output);
} // namespace wf::flow
