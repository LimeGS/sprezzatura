#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace docs {
using Errors = std::vector<std::string>;

std::string read(const std::filesystem::path& path);
std::string unquote(std::string_view text);
Errors examples(const std::string& text, const std::filesystem::path& cwd = ".");
Errors markdown_links(const std::filesystem::path& file, const std::string& text,
                      const std::filesystem::path& root = std::filesystem::current_path());
Errors sources();
Errors site(const std::filesystem::path& directory);
}  // namespace docs
