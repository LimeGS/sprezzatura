#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <utility>

namespace wf::flow {
// Execute one trusted, locally staged attempt without spawning a subprocess.
// The returned pair is the JSON completion record and process exit code.
std::pair<std::string,int> workflow_worker(const std::filesystem::path& root,
                                         const std::filesystem::path& assignment,
                                         const std::string& binary_sha256,
                                         const std::function<bool()>& stop);
} // namespace wf::flow
