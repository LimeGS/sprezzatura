// Audit the repository's shell examples and the published HTML.
#include "docs_audit.hpp"
#include "wf/json.hpp"

#include <libxml/HTMLparser.h>

#include <charconv>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace docs {
namespace fs = std::filesystem;

std::string read(const fs::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    std::string text(std::istreambuf_iterator<char>(input), {});
    if (text.find('\0') != std::string::npos || !xmlCheckUTF8(BAD_CAST text.c_str()))
        throw std::runtime_error("invalid UTF-8 text: " + path.string());
    return text;
}

namespace {
using wf::flow::Json;
using Strings = std::vector<std::string>;

std::set<std::string> executables() {
    std::set<std::string> names;
    const std::regex target(R"(^\s*add_executable\((sprezzatura[\w-]*)\s)");
    for (const auto file : {"apps/native/CMakeLists.txt", "engine/src/nn/CMakeLists.txt", "engine/src/scroll/CMakeLists.txt"}) {
        std::istringstream lines(read(file));
        for (std::string line; std::getline(lines, line);) {
            std::smatch match;
            if (std::regex_search(line, match, target)) names.insert(match[1]);
        }
    }

    // Accept the SDK's explicit script table. Fail on unsupported entries.
    std::istringstream lines(read("python/sprezzatura/pyproject.toml"));
    const std::regex table(R"(^\s*\[\s*project\s*\.\s*scripts\s*\]\s*(#.*)?$)");
    const std::regex entry(R"(^\s*(["']?)([\w.-]+)\1\s*=\s*("[^"]+"|'[^']+')\s*(#.*)?$)");
    bool scripts = false, found = false;
    for (std::string line; std::getline(lines, line);) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == line.npos || line[first] == '#') continue;
        if (line[first] == '[') {
            scripts = std::regex_match(line, table);
            if (scripts && found) throw std::runtime_error("duplicate [project.scripts]");
            found |= scripts;
            continue;
        }
        if (!scripts) continue;
        std::smatch match;
        if (!std::regex_match(line, match, entry))
            throw std::runtime_error("invalid [project.scripts] entry: " + line);
        if (!names.insert(match[2]).second)
            throw std::runtime_error("duplicate script: " + match[2].str());
    }
    if (!found) throw std::runtime_error("missing [project.scripts]");
    return names;
}

struct Catalogue {
    std::set<std::string> binaries = executables();
    std::map<Strings, std::set<std::string>> commands;
    std::set<Strings> excluded;
    Strings guides;

    Catalogue() {
        const auto data = wf::flow::read_json("apps/native/catalogue.json");
        auto key = [](const Json& row) {
            Strings words;
            for (const auto& word : row.at("command").array()) words.push_back(word.str());
            return words;
        };
        for (const auto& row : data.at("excluded").array()) excluded.insert(key(row));
        for (const auto& row : data.at("commands").array()) {
            auto [it, inserted] = commands.try_emplace(key(row));
            if (!inserted) throw std::runtime_error("duplicate catalogue command");
            auto& options = it->second;
            for (const auto& option : row.at("options").object()) options.insert(option.first);
            if (row.has("guide") && !row.at("guide").is_null() && !row.at("guide").str().empty())
                guides.push_back(row.at("guide").str());
        }
    }
};

const Catalogue& catalogue() {
    static const Catalogue data;
    return data;
}

// Split like shlex.split(comments=True), without expanding or executing shell text.
Strings split(const std::string& line) {
    Strings words;
    char quote = 0;
    bool start = true;
    for (std::size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (!quote && c == '#') break;
        if (!quote && (c == ' ' || c == '\t' || c == '\r')) {
            start = true;
            continue;
        }
        if (start) words.emplace_back();
        start = false;
        if (!quote && (c == '\'' || c == '"')) {
            quote = c;
        } else if (quote && c == quote) {
            quote = 0;
        } else if (c == '\\' && quote != '\'') {
            if (++i == line.size()) throw std::invalid_argument("No escaped character");
            if (quote && line[i] != quote && line[i] != '\\') words.back() += '\\';
            words.back() += line[i];
        } else {
            words.back() += c;
        }
    }
    if (quote) throw std::invalid_argument("No closing quotation");
    return words;
}

void command(const std::string& line, const fs::path& cwd, bool native, Errors& errors) {
    static const std::regex relevant(R"(sprezzatura|\$exe|(?:tests|tools|benchmarks)/)");
    static const std::regex assignment(R"(^\w+=)");
    static const std::regex binary(R"(sprezzatura[\w-]*)");
    static const std::regex script(R"((?:\./)?(?:tools|tests|benchmarks|python/sprezzatura|studio/tools)/.*\.(?:py|sh))");
    if (!std::regex_search(line, relevant)) return;
    Strings words;
    try {
        words = split(line);
    } catch (const std::invalid_argument& error) {
        if (line.find("sprezzatura ") != line.npos) errors.push_back(line + ": " + error.what());
        return;
    }
    auto it = words.begin();
    while (it != words.end() && std::regex_search(*it, assignment)) ++it;
    if (it == words.end()) return;
    const auto exe = fs::path(*it++).filename().string();
    const auto& data = catalogue();
    if (std::regex_match(exe, binary) && !data.binaries.contains(exe)) {
        errors.push_back("unknown executable " + exe);
        return;
    }
    if (exe == "python" || exe == "python3" || exe == "python3.12" || exe == "bash" || exe == "sh") {
        for (; it != words.end(); ++it)
            if (std::regex_match(*it, script) && !fs::is_regular_file(cwd / *it))
                errors.push_back("missing script " + *it);
        return;
    }
    if (exe != "sprezzatura" && (exe != "$exe" || native)) return;
    if (it == words.end() || *it == "--help") return;
    Strings key{*it++};
    if (it != words.end() && data.commands.contains({key.front(), *it})) key.push_back(*it++);
    if (data.excluded.contains(key)) return;
    const auto found = data.commands.find(key);
    if (found == data.commands.end()) {
        errors.push_back("unknown command: " + line);
        return;
    }
    for (; it != words.end(); ++it) {
        if (*it == "|" || *it == "&&" || *it == ";" || *it == "--") break;
        if (!it->starts_with("--")) continue;
        const auto option = it->substr(2);
        if (!found->second.contains(option.substr(0, option.find('=')))) {
            const auto name = key.size() == 2 ? key[0] + " " + key[1] : key[0];
            errors.push_back(name + ": unknown option " + *it);
        }
    }
}

struct Links {
    std::set<std::string> ids, urls;

    void collect(xmlNode* node) {
        for (; node; node = node->next) {
            if (node->type != XML_ELEMENT_NODE) continue;
            auto add = [&](const char* key, std::set<std::string>& values) {
                std::unique_ptr<xmlChar, xmlFreeFunc> value(xmlGetProp(node, BAD_CAST key), xmlFree);
                if (value && *value) values.insert(reinterpret_cast<char*>(value.get()));
            };
            add("id", ids);
            if (xmlStrEqual(node->name, BAD_CAST "a")) add("href", urls);
            if (xmlStrEqual(node->name, BAD_CAST "img")) add("src", urls);
            collect(node->children);
        }
    }
};

}  // namespace

std::string unquote(std::string_view text) {
    std::string decoded;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%' && i + 2 < text.size()) {
            const char* hex = text.data() + i + 1;
            unsigned char byte = 0;
            if (std::from_chars(hex, hex + 2, byte, 16).ptr == hex + 2) {
                if (!byte) throw std::runtime_error("NUL in site URL");
                decoded += static_cast<char>(byte);
                i += 2;
                continue;
            }
        }
        decoded += text[i];
    }
    return decoded;
}

Errors examples(const std::string& text, const fs::path& cwd) {
    static const std::regex retired(
        R"(providers/pytorch/(?:smoke\.py|sprezzatura-ai)|\bsprezzatura-ai\b)"
        R"(|\bbundled\s+PyTorch\s+(?:script|provider)\b|\bboth workers keep a node with a weak normal\b)",
        std::regex::icase);
    static const std::regex solver(R"((^|\n)exe=.*sprezzatura-native)");
    static const std::regex shell(R"(```\s*(sh|bash|shell)?\s*)");
    Errors errors;
    for (std::sregex_iterator it(text.begin(), text.end(), retired), end; it != end; ++it)
        errors.push_back(it->str());
    const bool native = std::regex_search(text, solver);
    std::istringstream lines(text.substr(0, text.find("## Historical procedure")));
    for (std::string line; std::getline(lines, line);) {
        if (!line.starts_with("```")) continue;
        const bool audit = std::regex_match(line, shell);
        Strings block;
        std::string joined;
        while (std::getline(lines, line) && !line.starts_with("```")) {
            if (!audit) continue;
            if (line.ends_with('\r')) line.pop_back();
            joined += line;
            if (line.ends_with('\\')) {
                joined.back() = ' ';
                continue;
            }
            block.push_back(joined);
            joined.clear();
        }
        if (!lines) break;  // Ignore unclosed fences.
        if (!joined.empty()) block.push_back(joined);
        for (const auto& example : block) command(example, cwd, native, errors);
    }
    return errors;
}

Errors markdown_links(const fs::path& file, const std::string& text, const fs::path& root) {
    static const std::regex token(
        R"md((`+).*?\1|\\.|]\(\s*(?:<([^>]+)>|((?:[^()\s]|\([^()]*\))+))(?:\s+(?:"[^"]*"|'[^']*'))?\s*\))md");
    static const std::regex marker(R"(^\s*(`{3,}|~{3,}))");
    static const std::regex external(R"(^([a-zA-Z][a-zA-Z0-9+.-]*:|//))");
    const auto canonical_root = fs::weakly_canonical(root);
    const auto parent = fs::weakly_canonical(file).parent_path();
    Errors errors;
    std::string fence;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        std::smatch match;
        if (std::regex_search(line, match, marker)) {
            if (fence.empty()) fence = match[1];
            else if (match[1].str().starts_with(fence) &&
                     line.find_first_not_of(" \t\r", match.length()) == std::string::npos)
                fence.clear();
            continue;
        }
        if (!fence.empty() || line.starts_with("    ") || line.starts_with('\t') ||
            line.find("](") == std::string::npos)
            continue;
        for (std::sregex_iterator it(line.begin(), line.end(), token), end; it != end; ++it) {
            const auto& url = (*it)[(*it)[2].matched ? 2 : 3];
            if (!url.matched) continue;
            const auto raw_url = url.str();
            const auto path_part = raw_url.substr(0, raw_url.find_first_of("?#"));
            if (path_part.empty() || std::regex_search(path_part, external)) continue;
            std::string decoded;
            try {
                decoded = unquote(path_part);
            } catch (const std::runtime_error& error) {
                errors.push_back(std::string("broken link ") + raw_url + " (" + error.what() + ")");
                continue;
            }
            const auto target = fs::weakly_canonical(parent / decoded);
            const auto relative = target.lexically_relative(canonical_root);
            if (relative.empty() || *relative.begin() == ".." || !fs::exists(target))
                errors.push_back("broken link " + raw_url);
        }
    }
    return errors;
}

Errors sources() {
    Errors errors;
    const fs::path docs = "docs";
    const auto index = read(docs / "README.md");
    const auto decisions = read(docs / "adr/README.md");
    std::set<std::string> records;
    for (const auto& entry : fs::directory_iterator(docs / "adr")) {
        const auto name = entry.path().filename().string();
        if (name.find_first_of("0123456789") == 0 && name.ends_with(".md")) records.insert(name);
    }
    for (const auto& name : records)
        if (decisions.find("](" + name + ")") == decisions.npos)
            errors.push_back("missing from decision index: " + name);

    auto check = [&](const fs::path& path, const std::string& name, bool check_links = false) {
        const auto text = read(path);
        const auto cwd = name == "guides/studio/runbook.md" ? "studio" : ".";
        for (const auto& error : examples(text, cwd)) errors.push_back(name + ": " + error);
        if (check_links)
            for (const auto& error : markdown_links(path, text)) errors.push_back(name + ": " + error);
    };
    for (const fs::path path : {"README.md", "notebooks/README.md", "CONTRIBUTING.md"})
        check(path, path.filename().string());

    std::set<fs::path> top_files, sections;
    for (const auto& entry : fs::directory_iterator(docs)) {
        if (entry.is_directory()) sections.insert(entry.path());
        else if (entry.is_regular_file() && entry.path().extension() == ".md") top_files.insert(entry.path());
    }
    for (const auto& path : top_files) {
        const auto name = path.lexically_relative(docs).generic_string();
        for (const auto& error : markdown_links(path, read(path))) errors.push_back(name + ": " + error);
    }
    for (const auto& section : sections) {
        std::set<fs::path> paths;
        for (const auto& entry : fs::recursive_directory_iterator(section))
            if (entry.is_regular_file() && entry.path().extension() == ".md") paths.insert(entry.path());
        if (paths.empty()) continue;
        const bool is_adr = section.filename() == "adr";
        for (const auto& path : paths) {
            const auto name = path.lexically_relative(docs).generic_string();
            if (!is_adr && index.find("](" + name + ")") == index.npos)
                errors.push_back("missing from docs/README.md: " + name);
            check(path, name, true);
        }
    }
    const fs::path status_history = "records/status-history.md";
    for (const auto& error : markdown_links(status_history, read(status_history)))
        errors.push_back(status_history.generic_string() + ": " + error);
    for (const auto& guide : catalogue().guides)
        if (!fs::is_regular_file(guide)) errors.push_back("catalogue guide missing: " + guide);
    return errors;
}

Errors site(const fs::path& directory) {
    const auto root = fs::weakly_canonical(directory);
    std::map<fs::path, Links> pages;
    if (!fs::is_directory(root)) return {"missing site index"};
    for (fs::recursive_directory_iterator it(root), end; it != end; ++it) {
        const auto& path = it->path();
        if (path == root / "reference") it.disable_recursion_pending();
        if (path.extension() != ".html") continue;
        const auto html = read(path);
        auto& page = pages[path];
        if (html.empty()) continue;
        if (html.size() > std::numeric_limits<int>::max())
            throw std::runtime_error("HTML file too large: " + path.string());
        const auto flags = HTML_PARSE_NONET | HTML_PARSE_NOERROR | HTML_PARSE_NOWARNING;
        std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> document(
            htmlReadMemory(html.data(), static_cast<int>(html.size()), nullptr, "UTF-8", flags),
            xmlFreeDoc);
        if (!document) throw std::runtime_error("cannot parse " + path.string());
        page.collect(xmlDocGetRootElement(document.get()));
    }
    Errors errors;
    if (!pages.contains(root / "index.html")) errors.push_back("missing site index");
    const std::regex external(R"(^([a-zA-Z][a-zA-Z0-9+.-]*:|//[^/?#]))");
    for (const auto& [path, page] : pages) {
        const auto name = path.lexically_relative(root).generic_string();
        for (const auto& url : page.urls) {
            if (std::regex_search(url, external)) continue;
            auto raw = unquote(url.substr(0, url.find_first_of("?#")));
            const auto hash = url.find('#');
            const auto fragment = hash == url.npos ? "" : unquote(url.substr(hash + 1));
            // Pages uses absolute navigation URLs on the 404 page.
            constexpr std::string_view prefix = "/sprezzatura/";
            auto target = raw.empty() ? path : path.parent_path() / raw;
            if (raw.starts_with(prefix)) target = root / raw.substr(prefix.size());
            if (fs::is_directory(target)) target /= "index.html";
            target = fs::weakly_canonical(target);
            const auto relative = target.lexically_relative(root);
            if (relative.empty() || *relative.begin() == ".." || !fs::is_regular_file(target))
                errors.push_back(name + ": missing " + url);
            else if (!fragment.empty() && pages.contains(target) && !pages.at(target).ids.contains(fragment))
                errors.push_back(name + ": unknown anchor " + url);
        }
    }
    return errors;
}
}  // namespace docs
