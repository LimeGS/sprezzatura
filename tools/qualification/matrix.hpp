#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace matrix {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using std::string;
using Gaps = std::vector<string>;

bool valid_multigpu(const Json& report, const string& head);
Gaps gaps(const fs::path& folder, const fs::path& deployment, const string& head, const Json& trees);
}  // namespace matrix
