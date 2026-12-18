#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace docs {
using Errors = std::vector<std::string>;

Errors examples(const std::string& text, const std::filesystem::path& cwd = ".");
Errors sources();
Errors site(const std::filesystem::path& directory);
}  // namespace docs
