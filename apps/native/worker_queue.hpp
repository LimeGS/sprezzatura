#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <utility>

namespace wf::flow {
// Poll a private local inbox. With once=true return after one claim,
// reconciliation, or empty poll. One lease covers recovery and execution.
std::pair<std::string,int> workflow_queue(const std::filesystem::path& root,
                                         const std::filesystem::path& queue, bool once,
                                         const std::string& binary_sha256,
                                         const std::function<bool()>& stop);
} // namespace wf::flow
