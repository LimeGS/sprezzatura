#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <utility>

namespace wf::flow {
// Execute one trusted assignment in the caller's private root.
// Return the JSON completion and its exit code. The CLI handles signals
// separately. An exception can follow a durable workspace change.
std::pair<std::string,int> workflow_worker(const std::filesystem::path& root,
                                         const std::filesystem::path& assignment,
                                         const std::string& binary_sha256,
                                         const std::function<bool()>& stop);
} // namespace wf::flow
