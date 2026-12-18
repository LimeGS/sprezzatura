#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace routes {
namespace fs = std::filesystem;
using std::string;
using Json = nlohmann::json;
using Row = std::map<string, string>;

inline void require(bool valid, const string& reason) {
    if (!valid) throw std::runtime_error(reason);
}

inline string read(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    require(input.is_open(), "cannot open " + path.string());
    string text(std::istreambuf_iterator<char>{input}, {});
    require(!input.bad() && text.find('\0') == string::npos, "invalid input: " + path.string());
    return text;
}

inline std::vector<Row> csv(const fs::path& path) {
    const auto text = read(path);
    std::vector<Row> rows;
    std::vector<string> header, fields;
    string field;
    bool quoted = false, closed = false;
    const auto error = "invalid CSV: " + path.string();
    for (size_t i = 0; i <= text.size(); ++i) {
        char c = i == text.size() ? '\n' : text[i];
        if (c == '\r') {
            if (i + 1 < text.size() && text[i + 1] == '\n') ++i;
            c = '\n';
        }
        if (quoted) {
            if (c != '"') field += c;
            else if (i + 1 < text.size() && text[i + 1] == '"') {
                field += '"';
                ++i;
            } else {
                quoted = false;
                closed = true;
            }
        } else if (c == ',' || c == '\n') {
            if (c == '\n' && fields.empty() && field.empty() && !closed) continue;
            fields.push_back(field);
            field.clear();
            closed = false;
            if (c == ',') continue;
            if (header.empty()) {
                header.swap(fields);
                require(std::set<string>(header.begin(), header.end()).size() == header.size(), error);
            } else {
                require(fields.size() == header.size(), error);
                Row row;
                for (size_t j = 0; j < fields.size(); ++j) row.emplace(header[j], fields[j]);
                rows.push_back(std::move(row));
                fields.clear();
            }
        } else {
            require(!closed, error);
            if (c == '"' && field.empty()) quoted = true;
            else field += c;
        }
    }
    require(!quoted && !header.empty(), error);
    return rows;
}

// Match str.strip() for UTF-8 review notes, including nonbreaking spaces.
inline bool blank(std::string_view note) {
    constexpr std::string_view spaces =
        " \t\n\r\f\v\x1c\x1d\x1e\x1f\u0085\u00a0\u1680\u2000\u2001\u2002\u2003\u2004"
        "\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000";
    while (!note.empty()) {
        size_t bytes = 1;
        while (bytes < note.size() && (note[bytes] & 0xc0) == 0x80) ++bytes;
        if (spaces.find(note.substr(0, bytes)) == string::npos) return false;
        note.remove_prefix(bytes);
    }
    return true;
}

inline Json audit(const fs::path& root) {
    const auto records = root / "records";
    // Queue order determines the order of continuation pairs, even in sorted JSON.
    const auto catalogue = nlohmann::ordered_json::parse(read(root / "apps/native/catalogue.json"));
    const auto& queue = catalogue.at("queue");
    require(queue.is_object() && catalogue.at("commands").is_array(), "invalid catalogue");
    std::set<string> native;
    for (const auto& item : catalogue.at("commands")) {
        string path;
        for (const auto& part : item.at("command").get<std::vector<string>>()) {
            require(!part.empty(), "empty command token");
            if (!path.empty()) path += ' ';
            path += part;
        }
        require(!path.empty() && native.insert(path).second, "invalid or duplicate command: " + path);
    }
    const auto checks = Json::parse(read(records / "operation-checks.json"));
    const std::set<string> retired = {"wf.sheet_atlas_build", "wf.sheet_atlas_query",
                                      "wf.sheet_atlas_verify", "wf.surface_atlas"};
    std::map<string, string> original;
    for (const auto& row : csv(records / "compatibility.csv")) {
        const auto& key = row.at("operation_id");
        require(original.emplace(key, row.at("host_path")).second, "duplicate operation: " + key);
        require(checks.contains(key), "inconsistent historical operation checks");
    }
    require(checks.size() == original.size(), "inconsistent historical operation checks");
    for (const auto& key : retired)
        require(original.contains(key), "inconsistent historical operation checks");

    Json rows = Json::object();
    std::map<string, int> counts;
    for (const auto& row : csv(records / "native-operations.csv")) {
        const auto& key = row.at("historical_id");
        const auto& path = row.at("historical_path");
        const auto& target = row.at("native_path_to_review");
        const auto& note = row.at("review_note");
        require(!rows.contains(key) && original.contains(key) && original.at(key) == path &&
                (target.empty() || native.contains(target)), "inconsistent operation: " + key);
        const bool exact = native.contains(path);
        string disposition;
        if (retired.contains(key)) {
            require(target.empty() && !exact, "retired operation is routable: " + key);
            disposition = "retired";
        } else if (target.empty()) {
            disposition = "unmapped";
        } else {
            disposition = path == target ? "same_path" : "alternative";
        }
        require((!exact || target == path) && row.at("path_match") == (exact ? "yes" : "no"),
                "incorrect path match: " + key);
        require(!blank(note), "empty review note: " + key);
        Json continuations = Json::array();
        for (const auto& [start, actions] : queue.items()) {
            require(actions.is_object(), "invalid queue: " + start);
            for (const auto& [action, command] : actions.items())
                if (command == target) continuations.push_back({start, action});
        }
        ++counts[disposition];
        rows[key] = {{"historical_path", path}, {"disposition", disposition},
                     {"candidate", target.empty() ? Json(nullptr) : Json(target)},
                     {"queue_start", queue.contains(target)}, {"continuations", continuations},
                     {"historical_check", checks.at(key)}, {"review_note", note}};
    }
    require(rows.size() == original.size(), "incomplete operation review");
    return {{"scope", "route comparison only"}, {"counts", counts}, {"operations", rows}};
}
}  // namespace routes
