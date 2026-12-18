// Match lexical Python definitions to reviewed native routes without loading either product.
#include "../qualification/native_routes.hpp"

#include <algorithm>
#include <iostream>
#include <openssl/sha.h>
#include <regex>
#include <sstream>

namespace {
using namespace routes;
using Keys = std::vector<string>;
using Counts = std::map<string, int>;
const Keys kinds{"gap", "review", "candidate", "alternative", "helper"};
const Keys roles{"binding", "checkpoint", "constraints", "control", "dispatch", "encoding",
                 "geometry", "identity", "inference", "numerics", "resources", "sampling",
                 "storage", "validation", "verification"};
const Keys link_fields{"kind", "header", "symbol", "test", "scope"};
const string core = "components/core/src", sdk = "python/sprezzatura/src/sprezzatura";
const string map_columns = "module,definitions,kind,header,symbol,test,scope";
const string helper_columns = "module,role,comparison,definitions";

string sha(const string& data) {
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    require(SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), bytes), "SHA-256 failed");
    string result;
    constexpr char hex[] = "0123456789abcdef";
    for (auto b : bytes) {
        result += hex[b >> 4];
        result += hex[b & 15];
    }
    return result;
}

string join(const auto& words, char delimiter) {
    string result;
    for (const auto& word : words) {
        if (!result.empty()) result += delimiter;
        result += word;
    }
    return result;
}

Keys split(const string& text) {
    std::istringstream stream(text);
    return {std::istream_iterator<string>(stream), {}};
}

struct Options {
    bool csv = false, public_only = false;
    string kind, role;

    Options(int argc, char** argv) {
        for (int i = 2; i < argc; ++i) {
            const string arg = argv[i];
            if (arg == "--csv") csv = true;
            else if (arg == "--public") public_only = true;
            else {
                const auto pos = arg.find('=');
                const auto flag = arg.substr(0, pos);
                require(flag == "--kind" || flag == "--role", "unrecognized argument: " + arg);
                require(pos != string::npos || ++i < argc, "missing value for " + flag);
                const auto value = pos != string::npos ? arg.substr(pos + 1) : argv[i];
                const auto& choices = flag == "--kind" ? kinds : roles;
                require(std::ranges::find(choices, value) != choices.end(), "invalid choice for " + flag + ": " + value);
                (flag == "--kind" ? kind : role) = value;
            }
        }
    }
};

std::vector<Row> mapping(const string& file, const string& columns, const string& label) {
    const auto path = "records/inventory/" + file;
    const auto text = read(path);
    require(text.substr(0, text.find_first_of("\r\n")) == columns, "unexpected " + label + " map columns");
    return csv(path);
}

string declarations(const string& header) {
    string text = read("engine/include/wf/" + header);
    size_t i = 0;
    while ((i = text.find('/', i)) != string::npos) {
        if (text[i + 1] == '/') text.erase(i, text.find('\n', i) - i);
        else if (text[i + 1] == '*') {
            const auto end = text.find("*/", i + 2);
            require(end != string::npos, "unterminated comment in " + header);
            text.erase(i, end + 2 - i);
        } else ++i;
    }
    return text;
}

Json link(const string& kind) {
    return {{"kind", kind}, {"header", ""}, {"symbol", ""}, {"test", ""}, {"scope", ""}};
}

using Key = std::pair<string, string>;
std::map<Key, Json> read_links() {
    const std::regex header_name(R"(\w+\.h(pp)?)"), identifier(R"([a-zA-Z_]\w*)");
    const std::regex test_name(R"(([a-z0-9_-]+/)*[a-z0-9_-]+\.(cpp|py|sh))");
    std::map<Key, Json> links;
    std::map<string, string> headers;
    for (const auto& row : mapping("science-map.csv", map_columns, "science")) {
        const auto& module = row.at("module");
        const auto& kind = row.at("kind");
        const auto& header = row.at("header");
        const auto& symbol = row.at("symbol");
        const auto& test = row.at("test");
        const auto names = split(row.at("definitions"));
        require(!blank(row.at("scope")) && !names.empty(), "missing scope or definitions for " + module);
        const bool policy = kind == "ai" || kind == "reference" || kind == "control";
        if (kind == "candidate" || kind == "alternative") {
            require(std::regex_match(header, header_name), "invalid header for " + module);
            if (!headers.contains(header)) headers.emplace(header, declarations(header));
            require(std::regex_match(symbol, identifier) &&
                    std::regex_search(headers.at(header), std::regex("\\b" + symbol + R"(\s*\()")),
                    "missing declaration " + header + " " + symbol);
            require(std::regex_match(test, test_name) && fs::is_regular_file(test), "missing test for " + module + " " + symbol);
        } else {
            require((policy || kind == "gap") && header.empty() && symbol.empty() && test.empty(),
                    "invalid classification for " + module + " " + row.at("definitions"));
        }
        Json review;
        for (const auto& key : link_fields) review[key] = row.at(key);
        for (const auto& name : names) {
            require(name != "*" || policy, "blanket scientific match in " + module);
            require(links.emplace(Key{module, name}, review).second, "duplicate mapping for " + module + "." + name);
        }
    }
    return links;
}

void classify(Json& rows) {
    std::map<string, Json> comparisons;
    std::map<string, Json*> pending;
    for (auto& row : rows) {
        const auto site = row.at("site").get<string>();
        const auto& review = row.at("review");
        if (row.at("visibility") == "public-name") {
            if (review.at("kind") != "review" && review.at("kind") != "signature")
                comparisons[site.substr(0, site.find('#'))] = review;
        } else if (review.at("kind") == "review") pending[site] = &row;
    }
    for (const auto& row : mapping("science-helpers.csv", helper_columns, "helper")) {
        const auto& module = row.at("module");
        const auto& role = row.at("role");
        const auto& target = row.at("comparison");
        const auto names = split(row.at("definitions"));
        require(std::ranges::find(roles, role) != roles.end() && !names.empty(), "invalid role or definitions for " + module);
        require(comparisons.contains(target), "missing public comparison " + target);
        for (const auto& name : names) {
            const auto site = module + ":" + name;
            require(pending.contains(site), "stale or ineligible helper " + site);
            auto& entry = *pending.at(site);
            require(entry.at("helper").is_null(), "duplicate helper " + site);
            for (auto owner = name; owner.find('.') != string::npos;) {
                owner.resize(owner.rfind('.'));
                const auto enclosing = module + ":" + owner;
                if (comparisons.contains(enclosing)) {
                    require(target == enclosing, "expected " + enclosing + " for " + site);
                    break;
                }
            }
            entry["review"] = link("helper");
            entry["helper"] = {{"role", role}, {"comparison", target}, {"route", comparisons.at(target)}};
        }
    }
}

struct Inventory {
    Json paths = Json::object(), entries = Json::array();
    Counts files{{"core", 0}, {"sdk", 0}};

    explicit Inventory(const fs::path& archive) {
        const auto links = read_links();
        std::set<Key> used;
        const std::regex abi("wf_[a-z0-9_]+_v[0-9]+");
        std::map<fs::path, Json> modules;
        auto field = [] {
            string data;
            require(bool(std::getline(std::cin, data, '\0')), "incomplete AST stream");
            return data;
        };
        for (;;) {
            const fs::path path = field();
            if (path.empty()) break;
            const bool historical = path.parent_path() == archive;
            const auto name = historical ? fs::path(core) / path.filename() : path;
            require(historical || name.string().starts_with(sdk + "/"), "unexpected source " + path.string());
            paths[name.string()] = sha(field());
            require(modules.emplace(name, Json::parse(field())).second, "duplicate module");
            ++files[historical ? "core" : "sdk"];
        }
        // Path component order matches sorted(Path.rglob(...)), including subpackages.
        for (const auto& [name, definitions] : modules) {
            const bool historical = name.string().starts_with(core + "/");
            auto relative = name.lexically_relative(historical ? core : sdk).replace_extension().string();
            std::replace(relative.begin(), relative.end(), '/', '.');
            const string module = (historical ? "core." : "sdk.") + relative;
            const Key policy{module, "*"};
            const auto fallback = links.contains(policy) ? links.at(policy) : link("review");
            used.insert(policy);
            Counts counts, seen;
            for (const auto& node : definitions) ++counts[node.at("definition").get<string>()];
            for (const auto& node : definitions) {
                const auto label = node.at("definition").get<string>();
                auto site = module + ":" + label;
                if (counts.at(label) > 1) site += "#" + std::to_string(++seen[label]);
                string visibility = node.at("nested") == true ? "nested" : "public-name";
                if (node.at("form") == "lambda" || label.starts_with('_') || label.find("._") != string::npos)
                    visibility = "internal";
                std::set<string> refs;
                for (const auto& ref : node.at("references")) {
                    const auto& value = ref.get_ref<const string&>();
                    if (std::regex_match(value, abi)) refs.insert(value);
                }
                const Key key{module, label};
                Json review = link("signature");
                if (node.at("form") != "overload") {
                    used.insert(key);
                    review = links.contains(key) ? links.at(key) : fallback;
                }
                entries.push_back({{"source", name.string()}, {"definition", label}, {"site", site},
                                   {"line", node.at("line")}, {"column", node.at("column")}, {"form", node.at("form")},
                                   {"visibility", visibility}, {"abi_references", join(refs, ' ')},
                                   {"review", review}, {"helper", nullptr}});
            }
        }
        for (const auto& [key, review] : links)
            require(used.contains(key), "stale science mappings " + key.first + "." + key.second);
        classify(entries);
    }

    void filter(const Options& options) {
        auto& rows = entries.get_ref<Json::array_t&>();
        std::erase_if(rows, [&](const Json& row) {
            return (options.public_only && row.at("visibility") != "public-name") ||
                   (!options.kind.empty() && row.at("review").at("kind") != options.kind) ||
                   (!options.role.empty() && (row.at("helper").is_null() || row.at("helper").at("role") != options.role));
        });
    }

    Json summary() const {
        Counts kinds, public_names, roles, comparisons;
        std::map<string, Counts> pending;
        for (auto key : {"core", "sdk"}) pending[key] = {{"definitions", 0}, {"public_names", 0}};
        for (const auto& row : entries) {
            const auto kind = row.at("review").at("kind").get<string>();
            const bool visible = row.at("visibility") == "public-name";
            ++kinds[kind];
            if (visible) ++public_names[kind];
            const auto& helper = row.at("helper");
            if (!helper.is_null()) {
                ++roles[helper.at("role").get<string>()];
                ++comparisons[helper.at("route").at("kind").get<string>()];
            }
            if (kind == "review") {
                auto& counts = pending[row.at("source").get<string>().starts_with(core + "/") ? "core" : "sdk"];
                ++counts["definitions"];
                counts["public_names"] += visible;
            }
        }
        return {{"scope", "source inventory only"}, {"modules", paths.size()}, {"definitions", entries.size()},
                {"source_sha256", sha(paths.dump(-1, ' ', true))}, {"entries_sha256", sha(entries.dump(-1, ' ', true))},
                {"kinds", kinds}, {"public_names", public_names}, {"files", files}, {"unclassified", pending},
                {"helpers", {{"roles", roles}, {"comparisons", comparisons}}}};
    }
};

void report(const Json& entries) {
    const Keys direct{"source", "line", "column", "definition", "form", "visibility", "abi_references"};
    std::cout << join(direct, ',') << ',' << join(link_fields, ',') << ",site,role,comparison";
    for (const auto& key : link_fields) std::cout << ",comparison_" << key;
    std::cout << '\n';
    const Json empty{{"role", ""}, {"comparison", ""}, {"route", link("")}};
    for (const auto& row : entries) {
        bool first = true;
        auto emit = [&](const Json& value) {
            if (!first) std::cout << ',';
            first = false;
            const auto text = value.is_string() ? value.get<string>() : value.dump();
            if (text.find_first_of(",\"\n") == string::npos) std::cout << text;
            else {
                std::cout << '"';
                for (char c : text) {
                    if (c == '"') std::cout << '"';
                    std::cout << c;
                }
                std::cout << '"';
            }
        };
        for (const auto& key : direct) emit(row.at(key));
        for (const auto& key : link_fields) emit(row.at("review").at(key));
        emit(row.at("site"));
        const auto& helper = row.at("helper").is_null() ? empty : row.at("helper");
        emit(helper.at("role"));
        emit(helper.at("comparison"));
        for (const auto& key : link_fields) emit(helper.at("route").at(key));
        std::cout << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && string(argv[1]) == "--help") {
            std::cout << "usage: science_inventory.sh [-h] [--csv] [--kind {" << join(kinds, ',')
                      << "}] [--public] [--role {" << join(roles, ',') << "}]\n"
                      << "Index historical and SDK Python callables without importing either product.\n"
                      << "--csv     print rows instead of counts\n--public  only non-private names outside functions\n"
                      << "--role    only helpers in this role\n";
            return 0;
        }
        require(argc >= 2, "missing Core directory");
        const Options options(argc, argv);
        Inventory inventory(argv[1]);
        inventory.filter(options);
        if (options.csv) report(inventory.entries);
        else std::cout << inventory.summary().dump(2, ' ', true) << '\n';
        require(bool(std::cout), "cannot write inventory");
    } catch (const std::exception& e) {
        std::cerr << "science_inventory.sh: error: " << e.what() << '\n';
        return 2;
    }
}
