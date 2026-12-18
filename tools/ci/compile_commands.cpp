// Normalize a CMake compilation database and emit NUL-separated label/path pairs.
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::json;
using namespace std::string_view_literals;

namespace {
// Match POSIX shlex quoting without expansion, globbing or a shell.
std::vector<std::string> split(std::string_view command) {
    std::vector<std::string> args;
    char quote = 0;
    bool started = false;
    for (std::size_t i = 0; i < command.size(); ++i) {
        char c = command[i];
        if (!quote && " \r\n\t"sv.find(c) != std::string_view::npos) {
            started = false;
            continue;
        }
        if (!started) args.emplace_back();
        started = true;
        if (quote && c == quote) {
            quote = 0;
        } else if (!quote && (c == '\'' || c == '"')) {
            quote = c;
        } else if (c == '\\' && quote != '\'') {
            if (++i == command.size()) throw std::runtime_error("trailing escape in command");
            if (quote && command[i] != '\\' && command[i] != quote) args.back() += '\\';
            args.back() += command[i];
        } else {
            args.back() += c;
        }
    }
    if (quote) throw std::runtime_error("unclosed quote in command");
    return args;
}

bool skip(std::string_view arg) {
    for (auto prefix : {"-fconcepts-diagnostics-depth", "-fdiagnostics-color",
                        "-fno-fat-lto-objects", "-fstack-clash-protection", "-fcf-protection",
                        "-fprofile-abs-path", "-fprofile-arcs", "-ftest-coverage", "--coverage",
                        "-fsanitize=", "-Werror="})
        if (arg.starts_with(prefix)) return true;
    return arg == "-coverage" || arg == "-pipe" || arg == "-Werror";
}

bool hardened(std::string_view rel) {
    for (auto prefix : {"apps/native/", "engine/src/solvers/", "engine/src/storage/", "engine/src/nn/"})
        if (rel.starts_with(prefix)) return true;
    for (auto file : {"engine/src/sampling/ct.cpp", "engine/src/workflow/json.cpp",
                      "engine/src/workflow/arrays.cpp", "engine/src/workflow/observations.cpp",
                      "engine/src/workflow/retained.cpp", "engine/src/workflow/patch_keys.cpp"})
        if (rel == file) return true;
    return false;
}

fs::path path(const std::string& value) {
    if (value.find('\0') != std::string::npos) throw std::runtime_error("NUL in path");
    return value;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 5) return 2;
    const fs::path root = argv[1];
    std::vector<fs::path> filters;
    for (int i = 5; i < argc; ++i) filters.push_back(fs::weakly_canonical(fs::absolute(argv[i])));
    auto db = Json::parse(std::ifstream(argv[2]));
    auto clean = Json::array();
    std::map<std::string, fs::path> targets;
    for (auto& entry : db.get_ref<Json::array_t&>()) {
        const auto src = fs::weakly_canonical(fs::absolute(
            path(entry.at("directory")) / path(entry.at("file"))));
        const auto rel = src.lexically_relative(root).string();
        if (src.extension() == ".cu" || !(rel.starts_with("engine/src/") || rel.starts_with("apps/native/")))
            continue;
        if (argv[4] == "hardened"sv && !hardened(rel)) continue;
        if (!filters.empty() && std::ranges::none_of(filters, [&](const fs::path& filter) {
                const auto relative = src.lexically_relative(filter);
                return !relative.empty() && *relative.begin() != "..";
            })) continue;

        auto args = entry.contains("arguments") && entry.at("arguments").is_array()
            ? entry.at("arguments").get<std::vector<std::string>>()
            : split(entry.at("command").get_ref<const std::string&>());
        if (!args.empty()) {
            auto first = path(args.front()).filename();
            if (first == "ccache" || first == "sccache") args.erase(args.begin());
        }
        std::erase_if(args, skip);
        if (args.empty()) throw std::runtime_error("empty compiler command for " + rel);
        bool sdk = false;
        for (const auto& arg : args) {
            if (arg.find('\0') != std::string::npos) throw std::runtime_error("NUL in compiler argument");
            if (arg.find("-DSPREZZATURA_SDK") != std::string::npos) sdk = true;
        }
        if (!targets.emplace(rel + (sdk ? " [SDK]" : ""), src).second) continue;
        entry.erase("command");
        entry["arguments"] = args;
        entry["file"] = src.string();
        clean.push_back(std::move(entry));
    }
    std::ofstream out(argv[3]);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << clean;
    out.close();
    for (const auto& [label, src] : targets)
        std::cout << label << '\0' << src.string() << '\0';
    return !std::cout.flush();
} catch (const std::exception& e) {
    std::cerr << "Invalid compilation database: " << e.what() << '\n';
    return 1;
}
