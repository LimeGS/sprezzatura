#include "wf/multi_turn.hpp"
#include "wf/multi_turn/turn_cut.hpp"
#include "wf/multi_turn/turn_maps.hpp"
#include "wf/multi_turn/track_3d.hpp"
#include "wf/multi_turn/ct_surfaces.hpp"
#include "wf/multi_turn/ct_raster.hpp"
#include "wf/multi_turn/hybrid.hpp"
#include "wf/render.hpp"
#include "render_detail.hpp"
#include "transactions.hpp"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;

Array read_tifxyz_layer_plane(const char* layer_path) {
    const Path p(layer_path);
    const Path tifxyz_dir = p.parent_path().parent_path();
    const std::string stem = p.stem().string();
    std::size_t layer_index = 0;
    const auto [ptr, ec] = std::from_chars(stem.data(), stem.data() + stem.size(), layer_index);
    if (ec != std::errc{} || ptr != stem.data() + stem.size()) {
        throw std::invalid_argument("multi-turn: invalid TIFF layer filename: " + stem);
    }
    const Grid g = read_tifxyz(tifxyz_dir);
    const std::vector<float> plane = render_detail::intensity(tifxyz_dir, g, layer_index);
    const std::size_t h = g.mask.shape.at(0);
    const std::size_t w = g.mask.shape.at(1);
    std::vector<double> values(plane.size());
    for (std::size_t i = 0; i < plane.size(); ++i) values[i] = static_cast<double>(plane[i]);
    return Array{{1, h, w}, std::move(values)};
}

struct ScopedCwd {
    Path previous;
    explicit ScopedCwd(const Path& target) : previous(fs::current_path()) {
        fs::current_path(target);
    }
    ~ScopedCwd() {
        std::error_code ignored;
        fs::current_path(previous, ignored);
    }
    ScopedCwd(const ScopedCwd&) = delete;
    ScopedCwd& operator=(const ScopedCwd&) = delete;
};

struct CaptureCout {
    std::ostringstream buffer;
    std::streambuf* previous = nullptr;
    CaptureCout() : previous(std::cout.rdbuf(buffer.rdbuf())) {}
    ~CaptureCout() { std::cout.rdbuf(previous); }
    CaptureCout(const CaptureCout&) = delete;
    CaptureCout& operator=(const CaptureCout&) = delete;
};

void check_mt_keys(const Json& cfg, const std::set<std::string>& allowed) {
    for (const auto& [k, v] : cfg.object()) {
        (void)v;
        if (!allowed.contains(k)) throw std::invalid_argument("multi-turn: unexpected key: " + k);
    }
}

Path resolve_mt_path(const Path& base, const std::string& raw, const char* label) {
    if (raw.empty() || raw.find('\0') != std::string::npos)
        throw std::invalid_argument(std::string("multi-turn: invalid ") + label);
    return fs::canonical(Path(raw).is_relative() ? (base / raw) : Path(raw));
}

} // namespace

void render_joint_turn_maps(const Path& manifest, const std::string& zero_layer,
                            Array (*read_layer)(const char*), const std::string& mode) {
    turn_maps::render(manifest, zero_layer, read_layer, mode);
}

void run_joint_track_3d(const Path& manifest, bool guard, double ct_floor_minimum,
                        bool recovery, double recovery_limit, bool paired) {
    track_3d::track(manifest, guard, ct_floor_minimum, recovery, recovery_limit, paired);
}

void run_joint_ct_surfaces(const Path& manifest, double ct_floor_minimum) {
    ct_surfaces::run(manifest, ct_floor_minimum);
}

void run_joint_hybrid(const Path& manifest, const Path& base_dir, const Path& material_dir,
                      double limit) {
    hybrid::run(manifest, base_dir, material_dir, limit);
}

std::string multi_turn_operation(const Path& config, const Path& output) {
    if (!output.has_filename() || output.filename() == "." || output.filename() == "..")
        throw std::invalid_argument("multi-turn: expected a named output directory");
    const Path abs_cfg = fs::canonical(config);
    const Path base = abs_cfg.parent_path();
    const Json cfg = read_json(abs_cfg);
    if (cfg.at("schema").str() != "sprezzatura-multi-turn-v1")
        throw std::invalid_argument("multi-turn: schema must be sprezzatura-multi-turn-v1");
    const std::string action = cfg.at("action").str();
    const Path manifest = resolve_mt_path(base, cfg.at("manifest").str(), "manifest");

    const Path abs_out = fs::absolute(output);
    if (fs::exists(fs::symlink_status(abs_out)))
        throw std::invalid_argument("multi-turn: output directory already exists");
    fs::create_directory(abs_out);

    std::string receipt;
    if (action == "turn-maps") {
        check_mt_keys(cfg, {"schema", "action", "manifest", "zero_layer", "mode", "audits_dir"});
        const std::string zero_layer = cfg.has("zero_layer") ? cfg.at("zero_layer").str() : "0000";
        if (zero_layer.empty() || zero_layer.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("multi-turn: zero_layer must be numeric (e.g. 0000)");
        const std::string mode = cfg.has("mode") ? cfg.at("mode").str() : "positive_x";
        if (mode != "positive_x" && mode != "auto")
            throw std::invalid_argument("multi-turn: mode must be positive_x or auto");
        const Path audits_root = cfg.has("audits_dir")
                                     ? resolve_mt_path(base, cfg.at("audits_dir").str(), "audits_dir")
                                     : manifest.parent_path();
        const Json m = read_json(manifest);
        for (const auto& tile : m.at("sheets").array()) {
            const std::string tag = tile.at("tag").str();
            if (tag.empty() || tag == "." || tag == ".." || tag.find('/') != std::string::npos ||
                tag.find('\\') != std::string::npos)
                throw std::invalid_argument("multi-turn: unsafe tile tag in manifest: " + tag);
            const Path src_dir = fs::canonical(audits_root / tag);
            const Path dst_dir = abs_out / tag;
            fs::create_directories(dst_dir);
            for (const char* fname :
                 {"AUDIT.json", "turn_index.npy", "seam_error_px.npy", "support.npy",
                  "distortion.npy", "field_error.npy"}) {
                const Path src = src_dir / fname;
                if (!fs::is_regular_file(fs::symlink_status(src)))
                    throw std::invalid_argument("multi-turn: missing tile audit file: " + src.string());
                fs::copy_file(src, dst_dir / fname);
            }
        }
        {
            ScopedCwd cwd(abs_out);
            CaptureCout cap;
            render_joint_turn_maps(manifest, zero_layer, read_tifxyz_layer_plane, mode);
            receipt = cap.buffer.str();
        }
        if (receipt.find('{') == std::string::npos && fs::is_regular_file(abs_out / "turn_maps.json")) {
            receipt = read_json(abs_out / "turn_maps.json").dump();
        }
    } else if (action == "track-3d") {
        check_mt_keys(cfg, {"schema", "action", "manifest", "guard", "ct_floor_minimum",
                            "recovery", "recovery_limit", "paired"});
        const bool guard = !cfg.has("guard") || cfg.at("guard").boolean();
        const double ct_floor = cfg.has("ct_floor_minimum") ? cfg.at("ct_floor_minimum").number() : 0.0;
        const bool recovery = !cfg.has("recovery") || cfg.at("recovery").boolean();
        const double recovery_limit = cfg.has("recovery_limit") ? cfg.at("recovery_limit").number() : 0.02;
        const bool paired = cfg.has("paired") && cfg.at("paired").boolean();
        if (!std::isfinite(ct_floor) || ct_floor < 0.0)
            throw std::invalid_argument("multi-turn: ct_floor_minimum must be finite and >= 0");
        if (!std::isfinite(recovery_limit) || recovery_limit <= 0.0 || recovery_limit >= 1.0)
            throw std::invalid_argument("multi-turn: recovery_limit must be in (0, 1)");
        {
            ScopedCwd cwd(abs_out);
            CaptureCout cap;
            run_joint_track_3d(manifest, guard, ct_floor, recovery, recovery_limit, paired);
            receipt = cap.buffer.str();
        }
        const Json parsed = parse_json(receipt);
        transaction::save_json(abs_out / "tracking.json", parsed.dump());
        receipt = parsed.dump();
    } else if (action == "ct-surfaces") {
        check_mt_keys(cfg, {"schema", "action", "manifest", "ct_floor_minimum"});
        const double ct_floor = cfg.has("ct_floor_minimum") ? cfg.at("ct_floor_minimum").number() : 0.0;
        if (!std::isfinite(ct_floor) || ct_floor < 0.0)
            throw std::invalid_argument("multi-turn: ct_floor_minimum must be finite and >= 0");
        {
            ScopedCwd cwd(abs_out);
            CaptureCout cap;
            run_joint_ct_surfaces(manifest, ct_floor);
            receipt = cap.buffer.str();
        }
        const Json parsed = parse_json(receipt);
        transaction::save_json(abs_out / "report.json", parsed.dump());
        receipt = parsed.dump();
    } else if (action == "hybrid") {
        check_mt_keys(cfg, {"schema", "action", "manifest", "base_dir", "material_dir", "limit"});
        const Path base_dir = resolve_mt_path(base, cfg.at("base_dir").str(), "base_dir");
        const Path material_dir = resolve_mt_path(base, cfg.at("material_dir").str(), "material_dir");
        const double limit = cfg.has("limit") ? cfg.at("limit").number() : 0.02;
        if (!std::isfinite(limit) || (limit != 0.02 && limit != 0.06))
            throw std::invalid_argument("multi-turn: limit must be 0.02 or 0.06");
        {
            ScopedCwd cwd(abs_out);
            CaptureCout cap;
            run_joint_hybrid(manifest, base_dir, material_dir, limit);
            receipt = cap.buffer.str();
        }
        const Json parsed = parse_json(receipt);
        transaction::save_json(abs_out / "report.json", parsed.dump());
        receipt = parsed.dump();
    } else {
        throw std::invalid_argument("multi-turn: action must be turn-maps, track-3d, ct-surfaces, or hybrid");
    }
    const Json parsed = parse_json(receipt);
    transaction::save_json(abs_out / "MULTI-TURN.json", parsed.dump());
    transaction::sync_path(abs_out);
    return parsed.dump();
}

} // namespace wf::flow
