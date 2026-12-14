#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <utility>

namespace wf::flow {
// Hold one queue lease through recovery and execution. If once is true,
// return the event and code for one attempt, reconciliation or empty poll.
// A stop request can end polling. Never replay an interrupted claim.
std::pair<std::string,int> workflow_queue(const std::filesystem::path& root,
                                         const std::filesystem::path& queue, bool once,
                                         const std::string& binary_sha256,
                                         const std::function<bool()>& stop);
} // namespace wf::flow
