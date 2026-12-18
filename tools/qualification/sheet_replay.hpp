#pragma once

#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <sqlite3.h>

#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <set>
#include <sstream>

namespace replay {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using std::string;

inline void require(bool ok, const string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

inline void regular(const fs::path& path) {
    require(fs::is_regular_file(path) && fs::canonical(path) == path && fs::file_size(path),
            "missing, empty or linked product: " + path.filename().string());
}

inline string sha(std::istream& input) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr), "SHA-256 init");
    std::array<char, 65536> block;
    while (input.read(block.data(), block.size()) || input.gcount()) {
        require(EVP_DigestUpdate(ctx.get(), block.data(), input.gcount()), "SHA-256 update");
    }
    require(input.eof() && !input.bad(), "read failure");
    unsigned char bytes[32];
    require(EVP_DigestFinal_ex(ctx.get(), bytes, nullptr), "SHA-256 final");
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (auto byte : bytes) hex << std::setw(2) << unsigned(byte);
    return hex.str();
}

inline string sha(const fs::path& path) {
    regular(path);
    std::ifstream input(path, std::ios::binary);
    return sha(input);
}

inline Json read(const fs::path& path) {
    regular(path);
    std::ifstream input(path, std::ios::binary);
    string text(std::istreambuf_iterator<char>{input}, {});
    require(!input.bad() && text.find('\0') == string::npos, "invalid JSON input");
    std::vector<std::set<string>> keys;
    using Event = Json::parse_event_t;
    return Json::parse(text, [&](int depth, Event event, Json& value) {
        require(depth <= 256, "JSON nesting limit");
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::key) require(keys.back().insert(value.get<string>()).second, "duplicate JSON key");
        if (event == Event::object_end) keys.pop_back();
        return true;
    });
}

// Existing pins use json.dumps(sort_keys=True, allow_nan=False), including spaces.
inline string canonical(const Json& value) {
    if (value.is_number_float()) {
        double number = value.get<double>();
        require(std::isfinite(number), "nonfinite number");
        const double x = std::abs(number);
        const bool scientific = x >= 1e16 || (x && x < 1e-4);
        char buffer[64];
        auto [end, error] = std::to_chars(buffer, buffer + sizeof buffer, number,
            scientific ? std::chars_format::scientific : std::chars_format::fixed);
        require(error == std::errc{}, "cannot serialize number");
        string text(buffer, end);
        if (!scientific && text.find('.') == string::npos) text += ".0";
        return text;
    }
    if (!value.is_structured()) return value.dump(-1, ' ', true);
    string result = value.is_object() ? "{" : "[";
    for (const auto& [key, child] : value.items()) {
        if (result.size() > 1) result += ", ";
        if (value.is_object()) result += Json(key).dump(-1, ' ', true) + ": ";
        result += canonical(child);
    }
    return result + (value.is_object() ? "}" : "]");
}

inline string digest(const Json& value) {
    std::istringstream input(canonical(value));
    return sha(input);
}

inline Json journal(const fs::path& dir) {
    const auto path = dir / "work.sqlite";
    regular(path);
    sqlite3* handle = nullptr;
    int status = sqlite3_open_v2(path.c_str(), &handle, SQLITE_OPEN_READONLY, nullptr);
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(handle, sqlite3_close);
    require(status == SQLITE_OK, "cannot open journal");
    sqlite3_stmt* stmt = nullptr;
    require(sqlite3_prepare_v2(handle, "SELECT name,sha,bytes FROM files", -1, &stmt, nullptr)
            == SQLITE_OK, "cannot read journal");
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> rows(stmt, sqlite3_finalize);
    Json products = Json::object();
    while ((status = sqlite3_step(stmt)) == SQLITE_ROW) {
        auto text = [&](int col) {
            require(sqlite3_column_type(stmt, col) == SQLITE_TEXT, "invalid journal column");
            const auto* raw = sqlite3_column_text(stmt, col);
            require(raw != nullptr, "journal text read failure");
            return string(reinterpret_cast<const char*>(raw), sqlite3_column_bytes(stmt, col));
        };
        auto name = text(0), expected = text(1);
        const fs::path rel(name);
        require(!rel.empty() && !rel.is_absolute() && name.find('\\') == string::npos &&
                name.find('\0') == string::npos && name.find("//") == string::npos &&
                !products.contains(name), "unsafe or duplicate journal path");
        for (const auto& part : rel)
            require(!part.empty() && part != "." && part != "..", "unsafe journal path");
        const auto file = dir / rel;
        regular(file);
        const auto size = sqlite3_column_int64(stmt, 2);
        require(sqlite3_column_type(stmt, 2) == SQLITE_INTEGER && size > 0 &&
                fs::file_size(file) == std::uintmax_t(size) && sha(file) == expected,
                "changed product: " + name);
        products[name] = {{"bytes", size}, {"sha256", expected}};
    }
    require(status == SQLITE_DONE, "journal scan failed");
    return products;
}

inline bool hash(const string& s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == string::npos;
}

inline bool present(const Json& value) {
    if (value.is_string()) return !value.get_ref<const string&>().empty();
    if (value.is_boolean()) return value.get<bool>();
    if (value.is_number()) return value != 0;
    return !value.empty();
}

inline bool numbered(const string& name, const string& prefix, size_t digits) {
    return name.starts_with(prefix) && name.size() >= prefix.size() + digits &&
           name.find_first_not_of("0123456789", prefix.size()) == string::npos;
}

inline std::uint64_t count(const Json& value) {
    require(value.is_number_unsigned(), "expected a nonnegative integer");
    return value.get<std::uint64_t>();
}

inline void component_files(const Json& component, const Json& products, bool tiled) {
    const string prefix = component.at("path");
    const auto& tif = component.at("tifxyz");
    require(numbered(prefix, "component-", 12) && prefix.size() == 22 &&
            tif.at("status") == "WRITTEN" && tif.at("partial_geometry") == false &&
            count(tif.at("surface_cells")) && tif.at("path") == prefix + "/tifxyz",
            "incomplete TIFXYZ export");
    const auto& files = tif.at("manifest").at("files");
    require(files.size() == 4, "unexpected TIFXYZ files");
    for (const auto* name : {"meta.json", "x.tif", "y.tif", "z.tif"})
        require(files.at(name) == products.at(prefix + "/tifxyz/" + name),
                "TIFXYZ manifest differs from journal");
    const auto& grid = component.at("grid");
    const auto& shape = grid.at("shape_yx");
    auto h = count(shape.at(0)), w = count(shape.at(1)), side = count(grid.at("tile_pixels"));
    require(shape.size() == 2 && h && w && side, "invalid render grid");
    for (std::uint64_t y = 0; y <= (h - 1) / side; ++y) {
        for (std::uint64_t x = 0; x <= (w - 1) / side; ++x) {
            std::ostringstream name;
            name << prefix << "/tiles/" << std::setfill('0') << std::setw(9) << y * side
                 << '-' << std::setw(9) << x * side << ".npz";
            require(products.contains(name.str()), "missing CT, XYZ or mask tile");
        }
    }
    require(products.contains(prefix + "/overview.png") &&
            (tiled || (products.contains(prefix + "/sheet.png") && products.contains(prefix + "/mask.png"))),
            "missing committed render product");
}

inline Json level_result(const fs::path& dir, const Json& sheets, const Json& bundle) {
    const string name = dir.filename().string();
    const auto identity = read(dir / "IDENTITY.json");
    const auto& settings = identity.at("settings");
    const auto& solver = settings.at("parameterizer");
    require(identity.at("implementation_sha256") == bundle.at("implementation_sha256") &&
            hash(identity.at("mesh")) && present(identity.at("ct")) &&
            identity.at("pitch_um") == sheets.at("pitch_um") && sheets.at("pitch_um").get<double>() > 0 &&
            settings.at("flattening_scope") == "sheet" && settings.at("export_tifxyz") == true &&
            settings.value("ct_texture", true) && solver.at("solver") == "cuda-slim" &&
            solver.at("backend") == "cuda-resident" && solver.at("recipe") == "cuda-resident-fp64-v1" &&
            solver.at("precision") == "float64" && present(solver.at("gpu")) &&
            hash(solver.at("source_sha256")) && present(solver.at("cudss")),
            "wrong native sheet or CUDA identity");
    const auto level = read(dir / "LEVEL.json");
    const auto& embedded = sheets.at("levels").at(name);
    for (const auto& [k, v] : level.items())
        require(embedded.at(k) == v, "inconsistent level");
    const auto& flatten = level.at("sheet_flatten");
    const auto& components = level.at("components");
    const auto coverage = level.at("coverage_fraction").get<double>();
    auto remaining = count(level.at("mapped_faces"));
    require(level.at("status") == "COMPLETE" && level.at("usable_render") == true &&
            level.at("requested_tifxyz_complete") == true && level.at("target_met") == true &&
            level.at("source_mesh_complete") == true && remaining && remaining == count(level.at("source_faces")) &&
            coverage >= 1 - 1e-12 && coverage <= 1 && flatten.at("fallback") == Json::array() &&
            flatten.at("pieces").is_array() && components.is_array() && !components.empty(), "incomplete sheet");
    for (const auto& piece : flatten.at("pieces")) {
        auto faces = count(piece.at("faces"));
        require(!count(piece.at("aside_faces")) && faces && faces <= remaining, "incomplete sheet");
        remaining -= faces;
    }
    require(!remaining, "incomplete sheet");
    const auto products = journal(dir);
    Json exact = Json::object();
    bool charts = false;
    for (const auto& [key, item] : products.items()) {
        charts |= key.starts_with("charts/") && key.ends_with(".npz");
        if (key.ends_with(".npz") || key.ends_with(".png") || key.ends_with(".tif") || key.ends_with("/meta.json"))
            exact[key] = item;
    }
    require(products.at("LEVEL.json").at("sha256") == sheets.at("level_receipts").at(name) &&
            products.contains("CT-SNAPSHOT.sqlite") && charts, "incomplete journal or level digest mismatch");
    std::set<string> seen;
    std::uint64_t observed = 0;
    for (const auto& component : components) {
        require(seen.insert(component.at("path").get<string>()).second, "duplicate component");
        auto samples = count(component.at("counts").at("observed_ct"));
        require(samples <= UINT64_MAX - observed, "CT sample overflow");
        observed += samples;
        component_files(component, products, settings.value("render_tiled", false));
    }
    require(observed, "no observed CT");
    return {{"identity_sha256", sha(dir / "IDENTITY.json")}, {"components_sha256", digest(components)},
            {"faces", level.at("mapped_faces")}, {"level", embedded.at("level_value")},
            {"observed_ct", observed}, {"files", exact.size()}, {"products_sha256", digest(exact)}};
}

inline Json inspect(const fs::path& input) {
    for (const auto& part : input) require(part != "..", "parent traversal in export path");
    const auto root = fs::absolute(input).lexically_normal();
    const auto sheets = read(root / "SHEETS.json"), bundle = read(root / "EXPORT.json");
    const auto& names = sheets.at("levels");
    const auto& receipts = sheets.at("level_receipts");
    require(sheets.at("schema") == "export-sheets-native-v1" && sheets.at("schema") == bundle.at("schema") &&
            sheets.at("route") == "native-sheet" && sheets.at("route") == bundle.at("route") &&
            sheets.at("status") == "SHEETS_READY" && sheets.at("identity_sha256") == sha(root / "EXPORT.json") &&
            hash(bundle.at("implementation_sha256")) && names.is_object() && !names.empty() &&
            names.size() == receipts.size(), "expected a completed native bundle export");
    for (const auto& f : fs::directory_iterator(root)) {
        const string name = f.path().filename().string();
        if (name.starts_with("level-") && fs::exists(f.path() / "LEVEL.json"))
            require(names.contains(name), "unlisted level");
    }
    Json levels = Json::object();
    for (const auto& [name, entry] : names.items()) {
        require(numbered(name, "level-", 4) && receipts.contains(name), "unexpected level");
        levels[name] = level_result(root / name, sheets, bundle);
    }
    return {{"export_sha256", sheets.at("identity_sha256")}, {"levels", levels}};
}

inline Json compare(const fs::path& reference, const fs::path& candidate, const string& expected) {
    require(!fs::equivalent(reference / "SHEETS.json", candidate / "SHEETS.json"),
            "reference and candidate must be separate exports");
    auto prior = inspect(reference);
    require(digest(prior) == expected, "frozen reference changed");
    auto result = inspect(candidate);
    require(result == prior, "native replay changed identity, coverage, UV, CT or TIFXYZ");
    return result;
}
}  // namespace replay
