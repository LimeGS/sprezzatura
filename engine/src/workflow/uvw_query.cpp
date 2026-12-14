#include "wf/uvw_query.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "transactions.hpp"
#include "uvw_batch.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using transaction::require;

void keys(const Json& value, std::initializer_list<std::string_view> allowed) {
    for (const auto& [name, _] : value.object())
        require(std::ranges::find(allowed, name) != allowed.end(), "unknown UVW query key");
}

Vec triple(const Json& value) {
    const auto& a = value.array();
    require(a.size() == 3, "expected UVW query triple");
    return {a[0].number(), a[1].number(), a[2].number()};
}

Json encode(Vec value) {
    Json::List out;
    for (double x : value) {
        char buf[64];
        require(std::isfinite(x), "invalid UVW result");
        auto [end, ec] = std::to_chars(buf, buf + sizeof buf, x);
        require(ec == std::errc{}, "cannot encode UVW result");
        out.emplace_back(Json::Number{std::string(buf, end)});
    }
    return Json(std::move(out));
}

Json number(std::size_t n) { return Json(Json::Number{std::to_string(n)}); }
} // namespace

std::string query_uvw(const Path& config, const Path& output) {
    require(!output.empty() && !fs::is_symlink(output), "invalid UVW output");
    auto root = fs::weakly_canonical(fs::absolute(output));
    require(!fs::exists(root), "UVW query output already exists");
    require(fs::is_regular_file(config) && !fs::is_symlink(config), "invalid UVW config");
    auto hash = artifact_hash(config);
    auto cfg = read_json(config);
    keys(cfg, {"field", "mask", "grid", "reference", "direction", "points", "band"});
    const auto& direction = cfg.at("direction").str();
    require(direction == "uvw_to_xyz" || direction == "xyz_to_uvw", "invalid UVW direction");
    const auto& ref = cfg.at("reference");
    keys(ref, {"mesh", "w"});
    double w = ref.at("w").number();
    std::array<double, 2> band{std::numeric_limits<double>::lowest(), std::numeric_limits<double>::max()};
    if (cfg.has("band")) {
        const auto& a = cfg.at("band").array();
        require(a.size() == 2, "expected a pair of UVW limits");
        band = {a[0].number(), a[1].number()};
        require(band[0] <= w && w <= band[1], "reference outside UVW band");
    }
    const auto& grid = cfg.at("grid");
    keys(grid, {"origin_xyz", "spacing_xyz"});
    Geometry geometry{triple(grid.at("origin_xyz")), triple(grid.at("spacing_xyz"))};
    for (auto h : geometry.spacing) require(h > 0, "invalid UVW spacing");
    const auto& raw = cfg.at("points").array();
    require(!raw.empty() && raw.size() <= 4096, "expected 1..4096 UVW queries");
    std::vector<Vec> points;
    for (const auto& item : raw) points.push_back(triple(item));

    Json::Object digests{{"config", Json(hash)}};
    std::map<Path, std::string> inputs{{config, hash}};
    auto source = [&](const Json& parent, const std::string& key) {
        const auto& spec = parent.at(key);
        if (spec.is_object()) keys(spec, {"path", "sha256"});
        auto name = spec.is_object() ? spec.at("path").str() : spec.str();
        require(!name.empty() && name.find('\0') == std::string::npos, "invalid UVW path");
        auto path = config.parent_path() / name;
        require(!fs::is_symlink(path), "symlink UVW input");
        path = fs::canonical(path);
        auto relative = root.lexically_relative(path);
        require(!relative.empty() && *relative.begin() == "..", "UVW output inside input");
        auto digest = artifact_hash(path);
        if (spec.is_object()) require(digest == spec.at("sha256").str(), "UVW input digest mismatch");
        inputs.emplace(path, digest);
        digests.emplace(key, Json(digest));
        return path;
    };
    auto field = source(cfg, "field");
    auto mask = cfg.has("mask") ? source(cfg, "mask") : Path{};
    auto mesh = read_obj(source(ref, "mesh"));
    auto result = uvw_detail::resolve(field, mask, geometry, mesh, w, band, direction == "xyz_to_uvw", points);
    Json::List rows;
    std::size_t valid = 0;
    for (const auto& item : result) {
        bool ok = item.cause == "valid";
        valid += ok;
        rows.emplace_back(Json::Object{
            {"cause", Json(item.cause)},
            {"coordinates", ok ? encode(item.coordinates) : Json()},
            {"face", ok ? number(item.face) : Json()},
            {"barycentric", ok ? encode(item.barycentric) : Json()}});
    }
    Json summary(Json::Object{{"direction", Json(direction)}, {"valid", number(valid)},
                              {"total", number(rows.size())}});
    Json report(Json::Object{{"schema", Json(std::string("native-uvw-query-v1"))},
                             {"summary", summary}, {"inputs_sha256", Json(std::move(digests))},
                             {"queries", Json(std::move(rows))}});
    for (const auto& [path, digest] : inputs)
        require(artifact_hash(path) == digest, "UVW query input changed");
    fs::create_directories(root.parent_path());
    transaction::Staging stage(root.parent_path());
    transaction::save_json(stage.path() / "QUERIES.json", report.dump());
    stage.publish(root);
    return summary.dump();
}
} // namespace wf::flow
