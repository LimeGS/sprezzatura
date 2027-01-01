// Prepare the temporary documentation source tree without changing the checkout.
#include "docs_audit.hpp"

#include <cctype>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using std::string;
const fs::path root = fs::current_path();
const fs::path archive = "migration/status-history.md";
const string repo = "https://github.com/LimeGS/sprezzatura/";
const string cli = "d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2";
// Last integrated tree before the comparison pages were removed.
const string comparisons = "96e138a5f56aa31302bd81628b1c676ce1371262";
const std::set<string> archived_guides = {
    "docs/migration/catalog.md", "docs/migration/golden-cpu.md",
    "docs/migration/operation-replay.md", "docs/migration/science-inventory.md",
    "docs/migration/validation.md", "docs/guides/operations/remote-cpu.md",
};
const string auxiliary = "c5ec3d119280508e00774d982c7fabbbadad0b45";
const std::set<string> retired = {
    "tests/unit/ci_runner_test.py", "tests/unit/gpu_launcher_test.py",
    "tests/integration/ci_workflows.py", "tools/qualification/compare_sheet_exports.py",
    "notebooks/prepared_mesh.ipynb",
};

std::map<string, string> moves() {
    std::map<string, string> paths;
    std::istringstream rows(docs::read("records/path-moves.csv"));
    string line;
    if (!std::getline(rows, line) || !std::regex_match(line, std::regex("old_path,new_path,phase\r?")))
        throw std::runtime_error("invalid path-moves.csv header");
    const std::regex row(R"csv(("([^"]+)"|([^,"]+)),("([^"]+)"|([^,"]+)),[0-9]+\r?)csv");
    while (std::getline(rows, line)) {
        std::smatch match;
        if (!std::regex_match(line, match, row) ||
            !paths.emplace(match[2].str() + match[3].str(), match[5].str() + match[6].str()).second)
            throw std::runtime_error("invalid or duplicate path move: " + line);
    }
    return paths;
}

string quote(const string& path) {
    constexpr char hex[] = "0123456789ABCDEF";
    string result;
    for (unsigned char c : path) {
        if (std::isalnum(c) || std::string_view("/-._~").find(c) != string::npos) result += c;
        else {
            result += '%';
            result += hex[c >> 4];
            result += hex[c & 15];
        }
    }
    return result;
}

string repository_path(const fs::path& target, const fs::path& source) {
    const auto relative = target.lexically_relative(root);
    if (relative.empty() || *relative.begin() == "..")
        throw std::runtime_error(source.string() + ": outside repository: " + target.string());
    return relative.generic_string();
}

string destination(const fs::path& source, const string& url, const string& revision) {
    static const std::regex external(R"(^([a-zA-Z][a-zA-Z0-9+.-]*:|//))");
    const auto path = url.substr(0, url.find_first_of("?#"));
    if (path.empty() || std::regex_search(path, external)) return url;
    const auto suffix = url.substr(path.size());
    const auto base = source == archive ? root / "records" : root / "docs" / source.parent_path();
    auto target = fs::weakly_canonical(base / docs::unquote(path));
    if (target == root / "docs/adr") {
        if (source == archive) return "../adr/README.md" + suffix;
        return path.substr(0, path.find_last_not_of('/') + 1) + "/README.md" + suffix;
    }
    if (source == "migration/STATUS.md" && target == root / "records/status-history.md")
        return "status-history.md" + suffix;

    auto relative = repository_path(target, source);
    if (source == archive && (archived_guides.contains(relative) ||
        (relative == "docs/migration/isolated-products.md" && suffix == "#hosted-cpu-dependency-cache")))
        return repo + "blob/" + comparisons + "/" + quote(relative) + suffix;
    if (relative == "docs" || relative.starts_with("docs/")) {
        if (source == archive)
            return quote(target.lexically_relative(root / "docs" / source.parent_path()).generic_string()) + suffix;
        return url;
    }
    if (source == archive && !fs::exists(target)) {
        static const auto paths = moves();
        if (relative.starts_with("components/cli/"))
            return repo + "blob/" + cli + "/" + quote(relative) + suffix;
        if (auto moved = paths.find(relative); moved != paths.end()) {
            target = fs::weakly_canonical(root / moved->second);
            relative = repository_path(target, source);
        }
        if (retired.contains(relative))
            return repo + "blob/" + auxiliary + "/" + quote(relative) + suffix;
    }
    if (!fs::exists(target))
        throw std::runtime_error(source.string() + ": missing repository path " + relative);
    return repo + (fs::is_directory(target) ? "tree/" : "blob/") + revision + "/" + quote(relative) + suffix;
}

string markdown(const fs::path& source, const string& text, const string& revision) {
    // Match code spans before links. Replace only the URL, leaving titles and delimiters intact.
    static const std::regex token(
        R"md((`+).*?\1|\\.|]\(\s*(?:<([^>]+)>|((?:[^()\s]|\([^()]*\))+))(?:\s+(?:"[^"]*"|'[^']*'))?\s*\))md");
    static const std::regex marker(R"(^\s*(`{3,}|~{3,}))");
    string result, fence;
    std::istringstream lines(text);
    for (string line; std::getline(lines, line);) {
        std::smatch match;
        size_t cursor = 0;
        if (std::regex_search(line, match, marker)) {
            if (fence.empty()) fence = match[1];
            else if (match[1].str().starts_with(fence) && line.find_first_not_of(" \t\r", match.length()) == string::npos)
                fence.clear();
        } else if (fence.empty() && !line.starts_with("    ") && !line.starts_with('\t') &&
                   line.find("](") != string::npos) {
            for (std::sregex_iterator it(line.begin(), line.end(), token), end; it != end; ++it) {
                const auto& url = (*it)[(*it)[2].matched ? 2 : 3];
                if (!url.matched) continue;
                result.append(line.cbegin() + cursor, url.first);
                result += destination(source, url.str(), revision);
                cursor = url.second - line.cbegin();
            }
        }
        result.append(line, cursor);
        if (!lines.eof()) result += '\n';
    }
    return result;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3 || !std::regex_match(argv[2], std::regex("[0-9a-f]{40}")))
        throw std::runtime_error("usage: docs-site NEW_DIRECTORY REVISION");
    const auto stage = fs::weakly_canonical(fs::absolute(argv[1]));
    const auto relative = stage.lexically_relative(root / "docs");
    if (relative.empty() || *relative.begin() != ".." || !fs::create_directory(stage))
        throw std::runtime_error("expected a new staging directory outside docs/");
    if (fs::is_symlink("docs") || fs::is_symlink("records/status-history.md") || fs::exists("docs" / archive))
        throw std::runtime_error("expected ordinary documentation sources and a separate status archive");
    auto copy = [&](const fs::path& file, const fs::path& source) {
        const auto output = stage / source;
        fs::create_directories(output.parent_path());
        if (file.extension() != ".md") {
            fs::copy_file(file, output);
            return;
        }
        std::ofstream stream;
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.open(output);
        stream << markdown(source, docs::read(file), argv[2]);
        stream.close();
    };
    for (const auto& entry : fs::recursive_directory_iterator("docs")) {
        if (entry.is_symlink()) throw std::runtime_error("symlink in docs: " + entry.path().string());
        if (entry.is_regular_file()) copy(entry.path(), entry.path().lexically_relative("docs"));
    }
    copy("records/status-history.md", archive);
} catch (const std::exception& error) {
    std::cerr << "docs-site: " << error.what() << '\n';
    return 1;
}
