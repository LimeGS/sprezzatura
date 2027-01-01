#include "wf/reconstruct.hpp"
#include "wf/arrays.hpp"
#include "wf/calibration.hpp"
#include "wf/events.hpp"
#include "wf/fibre_stream.hpp"
#include "wf/prepare_grid.hpp"
#include "wf/render.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/sheets.hpp"
#include "wf/spiral_quality.hpp"
#include "wf/surface_audit.hpp"
#include "wf/sweeps.hpp"
#include "wf/winding_stream.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using Object = Json::Object;
using List = Json::List;

constexpr const char* kFibreV2Pin = "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967";
constexpr const char* kWsmV3Pin = "f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9";

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("reconstruct: " + message);
}

bool valid_sha256(const std::string& text) {
    return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos;
}

bool present(const Path& p) {
    return fs::exists(fs::symlink_status(p));
}

bool contains(const Path& parent, const Path& p) {
    const auto rel = p.lexically_relative(parent);
    return !rel.empty() && *rel.begin() != "..";
}

Json num(double v) {
    require(std::isfinite(v), "nonfinite numeric parameter");
    char buf[64]{};
    (void)std::snprintf(buf, sizeof buf, "%.17g", v);
    return Json(Json::Number{buf});
}

Json whole(std::size_t v) {
    return Json(Json::Number{std::to_string(v)});
}

Json vec3(const Vec& v) {
    return Json(List{num(v[0]), num(v[1]), num(v[2])});
}

Json triple(const std::array<std::size_t, 3>& v) {
    return Json(List{whole(v[0]), whole(v[1]), whole(v[2])});
}

Json pin_entry(const Path& path, const std::string& digest) {
    return Json(Object{{"path", Json(path.string())}, {"sha256", Json(digest)}});
}

std::string read_text(const Path& path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot read " + path.string());
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

void write_immutable_json(const Path& configs_dir, const std::string& name, const Json& doc) {
    fs::create_directories(configs_dir);
    const auto path = configs_dir / name;
    const auto text = doc.dump() + "\n";
    if (present(path)) {
        require(fs::is_regular_file(fs::symlink_status(path)), "invalid config path: " + path.string());
        require(read_text(path) == text,
                "reconstruct config changed (" + name + "); use a new output directory");
        return;
    }
    const auto tmp = configs_dir / ("." + name + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << text;
    }
    transaction::sync_path(tmp);
    fs::rename(tmp, path);
    transaction::sync_path(configs_dir);
}

void publish_receipt(const Path& path, const Json& doc) {
    const auto tmp = path.parent_path() / ("." + path.filename().string() + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << doc.dump() << '\n';
    }
    transaction::sync_path(tmp);
    fs::rename(tmp, path);
    transaction::sync_path(path.parent_path());
}

std::string resolve_pin(const std::string& explicit_pin, const char* alias_name, const char* alias_sha,
                        bool allow_env) {
    if (explicit_pin == alias_name) return alias_sha;
    if (!explicit_pin.empty()) {
        require(valid_sha256(explicit_pin), "invalid 64-hex checkpoint digest: " + explicit_pin);
        return explicit_pin;
    }
    if (allow_env) {
        if (const char* env = std::getenv("SPREZZATURA_NN_CHECKPOINT_SHA256"); env && *env) {
            const std::string text(env);
            require(valid_sha256(text), "invalid SPREZZATURA_NN_CHECKPOINT_SHA256");
            return text;
        }
    }
    return alias_sha;
}

bool uses_cpu_only(const std::string& devices) {
    return devices == "cpu";
}

// Compute 1D window start coordinates covering [lo, hi) with step <= win,
// window size = min(win, hi - lo), and every start aligned to `lo mod ratio`.
std::vector<std::array<std::size_t, 2>> tile_axis(std::size_t lo, std::size_t hi,
                                                  std::size_t win, std::size_t overlap,
                                                  std::size_t ratio) {
    const std::size_t extent = hi - lo;
    require(extent >= 2 * ratio, "selected axis smaller than two field nodes for WSM");
    const std::size_t size = std::min(win, extent);
    require(size >= 2 * ratio && size <= 1024, "WSM window size out of range");
    if (size == extent) return {{lo, size}};
    require(overlap < size, "WSM overlap must be smaller than the window size");
    const std::size_t raw_stride = size - overlap;
    const std::size_t aligned_stride = std::max(ratio, (raw_stride / ratio) * ratio);
    std::vector<std::array<std::size_t, 2>> out;
    for (std::size_t offset = 0;;) {
        const std::size_t start = lo + offset;
        if (offset + size >= extent) {
            // Align last window start downward to a multiple of ratio while covering hi.
            // If that would exceed 1024 (e.g. win == 1024), step forward by one ratio.
            std::size_t last_off = ((extent - size) / ratio) * ratio;
            if (extent - last_off > 1024) last_off += ratio;
            const std::size_t last_start = lo + last_off;
            const std::size_t last_size = hi - last_start;
            require(last_size >= 2 * ratio && last_size <= 1024, "trailing WSM window out of range");
            if (out.empty() || out.back()[0] != last_start || out.back()[1] != last_size)
                out.push_back({last_start, last_size});
            break;
        }
        out.push_back({start, size});
        offset += aligned_stride;
    }
    return out;
}

double median_observed_field(const Path& field_path, const Path& mask_path) {
    const auto field = load_array(field_path);
    const auto mask = mask_path.empty() ? Array{} : load_array(mask_path);
    if (!mask_path.empty())
        require(mask.shape == field.shape, "field and mask shapes differ");
    std::vector<double> values;
    values.reserve(field.data.size());
    for (std::size_t i = 0; i < field.data.size(); ++i) {
        const double v = field.data[i];
        if (!std::isfinite(v)) continue;
        if (!mask.data.empty() && !(mask.data[i] > 0)) continue;
        values.push_back(v);
    }
    require(!values.empty(), "no finite observed field values to select level");
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
    return values[mid];
}

Path resolve_input_file(const Path& input, const Path& root, const char* label) {
    require(!input.empty(), std::string("missing ") + label);
    const auto abs = fs::canonical(input);
    require(!contains(root, abs) && !contains(abs, root),
            std::string(label) + " overlaps output directory");
    return abs;
}

std::string make_format_id(std::size_t z, std::size_t y, std::size_t x) {
    char buf[96]{};
    (void)std::snprintf(buf, sizeof buf, "w%05zu_%05zu_%05zu", z, y, x);
    return buf;
}

std::string format_sheet_dir(std::size_t index) {
    char buf[32]{};
    (void)std::snprintf(buf, sizeof buf, "sheet-%04zu", index);
    return buf;
}

} // namespace

std::string reconstruct(const ReconstructOptions& o, const RunOptions& run) {
    require(run.output.has_filename() && run.output.filename() != "." && run.output.filename() != "..",
            "expected a named output directory");
    require(valid_sha256(run.binary_sha256), "invalid executable SHA-256 identity");
    require(std::isfinite(o.voxel_um) && o.voxel_um > 0, "voxel_um must be positive and finite");
    require(std::isfinite(o.sheet_step) && o.sheet_step > 0, "sheet_step must be positive and finite");
    require(o.guards == "off" || o.guards == "safe", "guards must be off or safe");
    require(o.tracer == "ridge" || o.tracer == "qual", "tracer must be ridge or qual");
    require(o.flattening == "lscm" || o.flattening == "slim" || o.flattening == "cuda-slim" ||
                o.flattening == "fibre-slim" || o.flattening == "turn-slim" || o.flattening == "isospiral",
            "flattening must be lscm, slim, cuda-slim, fibre-slim, turn-slim or isospiral");
    require(o.surface_side == "mid" || o.surface_side == "recto" || o.surface_side == "verso",
            "surface_side must be mid, recto or verso");
    require(o.tiff_compression_level >= 1 && o.tiff_compression_level <= 9,
            "tiff_compression_level must be in [1, 9]");
    require(o.recto_edges.empty() || o.recto_edges == "pair" || o.recto_edges == "guarded",
            "recto_edges must be pair or guarded");
    require(!o.recto_threshold || !o.recto_edges.empty(), "recto_threshold requires recto_edges");
    require(!o.turn_metric_limit || (std::isfinite(*o.turn_metric_limit) &&
                                     *o.turn_metric_limit > 0.0 && *o.turn_metric_limit < 1.0),
            "turn_metric_limit must be in (0, 1)");
    require(!(o.z_range && o.crop), "specify at most one of z_range and crop");
    require(!(!o.fibres_model.empty() && !o.fibres_afv.empty()),
            "specify at most one of fibres_model and fibres_afv");
    require(!(!o.fibres_geometry.empty() && o.fibres_afv.empty()),
            "fibres_geometry requires fibres_afv");
    const int level_specs =
        (o.level ? 1 : 0) + (!o.levels.empty() ? 1 : 0) + (o.level_range ? 1 : 0);
    require(level_specs <= 1, "specify at most one of level, levels and level_range");
    require(!(o.level && o.spiral), "cannot combine level with spiral");
    require(!(o.spiral && o.pitch_um), "spiral projection does not accept --pitch-um");
    require(!(o.spiral && o.flattening == "cuda-slim"), "spiral projection does not use --cudss");
    require(!(o.spiral && o.flattening == "fibre-slim"), "spiral projection cannot be combined with fibre-slim");
    const bool use_extract_sheet =
        (o.flattening == "turn-slim" || o.flattening == "isospiral" || o.level_range.has_value() ||
         o.batch_size > 0 || !o.write_npy || !o.recto_edges.empty() ||
         o.turn_metric_limit.has_value() || o.turn_metric_strict);
    if (use_extract_sheet) {
        require(!o.stitch, "extract-sheet flattening options cannot be combined with --stitch");
        if (o.flattening == "turn-slim" || o.flattening == "isospiral")
            require(o.spiral || !o.umbilicus.empty(),
                    "turn-slim and isospiral require --spiral or --umbilicus with --handedness");
    }
    require(!o.handedness || (*o.handedness == 1 || *o.handedness == -1),
            "handedness must be +1 or -1");
    require(o.columns >= 20, "columns must be at least 20");
    require(o.turns >= 1, "turns must be at least 1");
    require(std::isfinite(o.stitch_tolerance_um) && o.stitch_tolerance_um > 0,
            "stitch_tolerance_um must be positive");
    if (o.stitch)
        require(o.spiral || o.levels.size() >= 2, "stitch requires spiral or at least two levels");
    if (o.spiral && o.stitch && o.levels.empty() && o.turns < 2)
        require(false, "stitch with spiral requires at least two turns");
    if (o.flattening == "cuda-slim")
        require(!o.cudss.empty() || !o.surface_cuda.empty(), "cuda-slim requires --cudss or --surface-cuda");
    else if (o.flattening != "fibre-slim" && o.flattening != "turn-slim")
        require(o.cudss.empty(), "--cudss applies only to cuda-slim, fibre-slim or turn-slim");
    require(o.surface_precision == "auto" || o.surface_precision == "fp64" ||
                o.surface_precision == "mixed",
            "surface_precision must be auto, fp64 or mixed");
    require(!o.offsets_um.empty(), "offsets_um must not be empty");
    static const std::set<std::string> stages{"", "fibres", "winding", "field", "calibrate", "surfaces", "audit"};
    require(stages.contains(run.until),
            "until must be fibres, winding, field, calibrate, surfaces or audit");

    const Path parent = fs::canonical(fs::absolute(run.output).parent_path());
    const Path root = parent / run.output.filename();
    const Path ct_abs = resolve_input_file(o.ct, root, "ct");
    const auto ct_dims = array_shape(ct_abs);
    require(ct_dims.size() == 3, "ct must be a rank-3 ZYX array");
    const std::array<std::size_t, 3> ct_shape{ct_dims[0], ct_dims[1], ct_dims[2]};

    std::array<std::size_t, 3> lo{0, 0, 0};
    std::array<std::size_t, 3> hi = ct_shape;
    if (o.z_range) {
        lo[0] = (*o.z_range)[0];
        hi[0] = (*o.z_range)[1];
    } else if (o.crop) {
        const auto& c = *o.crop;
        lo = {c[0], c[2], c[4]};
        hi = {c[1], c[3], c[5]};
    }
    const bool cropped = (lo != std::array<std::size_t, 3>{0, 0, 0}) || (hi != ct_shape);
    for (std::size_t d = 0; d < 3; ++d) {
        require(lo[d] < hi[d] && hi[d] <= ct_shape[d], "selected region outside CT bounds");
        require(hi[d] - lo[d] >= 2, "selected region extent must be at least 2 on every axis");
    }

    const bool use_fibres_model = !o.fibres_model.empty();
    const bool use_wsm = !o.wsm.empty();
    const bool safe = (o.guards == "safe");
    const Path fibres_model_abs = use_fibres_model ? resolve_input_file(o.fibres_model, root, "fibres_model") : Path{};
    const Path wsm_abs = use_wsm ? resolve_input_file(o.wsm, root, "wsm") : Path{};
    const Path afv_abs = !o.fibres_afv.empty() ? resolve_input_file(o.fibres_afv, root, "fibres_afv") : Path{};
    const Path afv_geo_abs = !o.fibres_geometry.empty()
                                 ? resolve_input_file(o.fibres_geometry, root, "fibres_geometry")
                                 : Path{};
    const Path cudss_abs = !o.cudss.empty() ? resolve_input_file(o.cudss, root, "cudss") : Path{};
    const Path surface_cuda_abs =
        !o.surface_cuda.empty() ? resolve_input_file(o.surface_cuda, root, "surface_cuda") : Path{};
    if (o.spiral && !o.levels.empty() && (o.audit || run.until == "audit")) {
        for (double lv : o.levels)
            require(std::isfinite(lv) && std::floor(lv) == lv,
                    "spiral --levels must be integers when --audit is enabled");
    }
    if (use_fibres_model || use_wsm) {
        require(!o.provider.empty(), "missing model worker provider");
        require(o.provider.is_absolute() && fs::is_regular_file(o.provider) &&
                    ::access(o.provider.c_str(), X_OK) == 0,
                "provider must be an absolute executable path");
    }
    const std::string cal_label = o.calibration.empty()
                                      ? ("isotropic voxel spacing " + std::to_string(o.voxel_um) + " um")
                                      : o.calibration;
    const std::string fibres_pin = use_fibres_model
                                       ? resolve_pin(o.fibres_sha256, "fibre-v2", kFibreV2Pin, !use_wsm)
                                       : std::string{};
    const std::string wsm_pin = use_wsm
                                    ? resolve_pin(o.wsm_sha256, "wsm-v3", kWsmV3Pin, !use_fibres_model)
                                    : std::string{};

    if (!present(root)) fs::create_directory(root);
    require(fs::is_directory(fs::symlink_status(root)), "output path is not a directory");
    transaction::Lease lock(root, false);
    const Path configs = root / "configs";
    fs::create_directories(configs);

    Object stages_summary;
    events::log_info("reconstruct", "starting reconstruction pipeline",
                     Json(Object{
                         {"ct", Json(ct_abs.string())},
                         {"ct_shape_zyx", triple(ct_shape)},
                         {"lo_zyx", triple(lo)},
                         {"hi_zyx", triple(hi)},
                         {"voxel_um", num(o.voxel_um)},
                         {"sheet_step", num(o.sheet_step)},
                         {"guards", Json(o.guards)},
                         {"device", Json(o.device)},
                         {"solver_device", Json(o.solver_device)},
                         {"use_wsm", Json(use_wsm)},
                         {"use_fibres_model", Json(use_fibres_model)},
                         {"spiral", Json(o.spiral)},
                         {"flattening", Json(o.flattening)},
                         {"until", Json(run.until)},
                     }).dump());
    const auto finish = [&](const std::string& status, const std::string& stopped_at,
                            const Object& extra = {}) -> std::string {
        Object receipt{
            {"schema", Json(std::string("sprezzatura-reconstruct-receipt-v1"))},
            {"status", Json(status)},
            {"physical_review", Json(std::string("unassessed"))},
            {"ct", Json(ct_abs.string())},
            {"lo_zyx", triple(lo)},
            {"hi_zyx", triple(hi)},
            {"guards", Json(o.guards)},
            {"stages", Json(stages_summary)},
        };
        if (!stopped_at.empty()) receipt["stage"] = Json(stopped_at);
        for (const auto& [k, v] : extra) receipt[k] = v;
        if (status == "COMPLETE") publish_receipt(root / "RECONSTRUCT.json", Json(receipt));
        events::log(status == "COMPLETE" ? events::Level::info : events::Level::warn,
                    "reconstruct", "reconstruction finished status=" + status +
                    (stopped_at.empty() ? std::string() : " stage=" + stopped_at),
                    Json(stages_summary).dump());
        return Json(std::move(receipt)).dump();
    };

    // --- Stage 1: Fibre presence & tracing ------------------------------------
    Path pairs_path;
    if (use_fibres_model) {
        const std::size_t max_axis = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
        const std::size_t fwin = o.fibres_window ? o.fibres_window : (max_axis <= 64 ? 64 : 128);
        const std::size_t fbatch = o.fibres_batch ? o.fibres_batch : (uses_cpu_only(o.device) ? 1 : 4);
        const std::string fprec = !o.fibres_precision.empty()
                                      ? o.fibres_precision
                                      : (uses_cpu_only(o.device) ? "fp32" : "bf16");
        Object fcfg{
            {"schema", Json(std::string("sprezzatura-fibres-v1"))},
            {"ct", cropped ? Json(Object{{"path", Json(ct_abs.string())},
                                         {"lo", triple(lo)},
                                         {"hi", triple(hi)}})
                           : Json(ct_abs.string())},
            {"spacing_xyz", Json(List{num(o.voxel_um), num(o.voxel_um), num(o.voxel_um)})},
            {"window", whole(fwin)},
            {"border", whole(o.fibres_border)},
            {"batch", whole(fbatch)},
            {"precision", Json(fprec)},
            {"tracer", Json(o.tracer)},
            {"sheet_lock", Json(true)},
        };
        if (o.sheet_spacing_um) fcfg["sheet_spacing_um"] = num(*o.sheet_spacing_um);
        if (!o.pair_lags_um.empty()) {
            List lags;
            for (double lag : o.pair_lags_um) lags.push_back(num(lag));
            fcfg["pair_lags_um"] = Json(std::move(lags));
        }
        const Path cfg_path = configs / "fibres.json";
        write_immutable_json(configs, "fibres.json", Json(std::move(fcfg)));
        const Path fibres_dir = root / "fibres";
        Json fres;
        if (present(fibres_dir / "fibres.json")) {
            events::log_info("reconstruct.fibres", "reusing existing fibres output",
                             R"({"output":)" + quote_json(fibres_dir.string()) + "}");
            fres = read_json(fibres_dir / "fibres.json");
            require(fres.at("status").str() == "TRACED" &&
                    fres.at("config_sha256").str() == file_hash(cfg_path) &&
                    fres.at("checkpoint_sha256").str() == fibres_pin,
                    "existing fibres output does not match current configuration");
        } else {
            RunOptions fopt = run;
            fopt.output = fibres_dir;
            fopt.until.clear();
            fopt.iterations.reset();
            fopt.checkpoint_sha256 = fibres_pin;
            fres = parse_json(fibre_stream(cfg_path, o.provider, fibres_model_abs, o.device, fopt));
        }
        if (fres.at("status").str() != "TRACED") return finish("PAUSED", "fibres");
        const auto freceipt = read_json(fibres_dir / "fibres.json");
        require(freceipt.at("checkpoint_sha256").str() == fibres_pin,
                "fibres checkpoint SHA-256 mismatch");
        stages_summary["fibres"] = Json(Object{
            {"status", Json(std::string("TRACED"))},
            {"checkpoint_sha256", Json(fibres_pin)},
            {"tracer", Json(o.tracer)},
            {"output", Json(fibres_dir.string())},
        });
        const Path candidate_pairs = fibres_dir / "pairs.bin";
        if (o.tracer == "ridge" && present(candidate_pairs) && fs::file_size(candidate_pairs) > 8)
            pairs_path = candidate_pairs;
        if (run.until == "fibres") return finish("COMPLETE", "fibres");
    } else if (run.until == "fibres") {
        require(false, "until=fibres requires --fibres-model");
    }

    // --- Stage 2: WSM inference -----------------------------------------------
    std::size_t ratio = o.wsm_ratio;
    if (o.field_spacing_um) {
        const double raw = *o.field_spacing_um / o.voxel_um;
        const double rounded = std::round(raw);
        require(rounded >= 1.0 && rounded <= 64.0 && std::abs(raw - rounded) <= 1e-6 * rounded,
                "field_spacing_um must be an integer multiple (1..64) of voxel_um");
        ratio = static_cast<std::size_t>(rounded);
    }
    if (use_wsm) require(ratio >= 1 && ratio <= 64, "wsm_ratio must be in [1, 64]");
    Path winding_manifest;
    if (use_wsm) {
        require(file_hash(wsm_abs) == wsm_pin, "WSM checkpoint SHA-256 mismatch");
        const auto az = tile_axis(lo[0], hi[0], o.wsm_window, o.wsm_overlap, ratio);
        const auto ay = tile_axis(lo[1], hi[1], o.wsm_window, o.wsm_overlap, ratio);
        const auto ax = tile_axis(lo[2], hi[2], o.wsm_window, o.wsm_overlap, ratio);
        List windows;
        for (std::size_t iz = 0; iz < az.size(); ++iz)
            for (std::size_t iy = 0; iy < ay.size(); ++iy)
                for (std::size_t ix = 0; ix < ax.size(); ++ix) {
                    const auto [wz, dz] = az[iz];
                    const auto [wy, dy] = ay[iy];
                    const auto [wx, dx] = ax[ix];
                    windows.push_back(Json(Object{
                        {"id", Json(make_format_id(iz, iy, ix))},
                        {"lo_zyx", triple({wz, wy, wx})},
                        {"shape_zyx", triple({dz, dy, dx})},
                    }));
                }
        Object plan_doc{
            {"schema", Json(std::string("winding-surface-scroll-v1"))},
            {"recipe", Json(std::string("atlas-winding-scroll-reduced-v1"))},
            {"ratio", whole(ratio)},
            {"batch", whole(o.wsm_batch)},
            {"voxel_spacing_um", num(o.voxel_um)},
            {"origin_xyz", vec3(o.origin_xyz)},
            {"frame", Json(o.frame)},
            {"windows", Json(std::move(windows))},
        };
        if (o.wsm_air_max) {
            require(std::isfinite(*o.wsm_air_max), "wsm_air_max must be finite");
            if (*o.wsm_air_max >= 0.0) plan_doc["air_max"] = num(*o.wsm_air_max);
        }
        const Path winding_dir = root / "winding";
        const Path plan_dir = winding_dir / "winding-surface";
        fs::create_directories(plan_dir);
        write_immutable_json(plan_dir, "PLAN.json", Json(std::move(plan_doc)));

        Object wcfg{
            {"schema", Json(std::string("sprezzatura-winding-v1"))},
            {"ct", Json(ct_abs.string())},
            {"batch", whole(o.wsm_batch)},
        };
        if (safe) wcfg["robust_sync"] = Json(true);
        const Path wcfg_path = configs / "winding.json";
        write_immutable_json(configs, "winding.json", Json(std::move(wcfg)));

        RunOptions wopt = run;
        wopt.output = winding_dir;
        wopt.until.clear();
        wopt.iterations.reset();
        wopt.checkpoint_sha256 = wsm_pin;
        const auto wres = parse_json(winding_stream(wcfg_path, o.provider, wsm_abs, o.device, wopt));
        if (wres.at("status").str() != "READY") return finish("PAUSED", "winding");
        const Path wreceipt = plan_dir / "winding_receipt.json";
        if (present(wreceipt)) {
            const auto rdoc = read_json(wreceipt);
            require(!rdoc.has("checkpoint_sha256") || rdoc.at("checkpoint_sha256").str() == wsm_pin,
                    "existing winding receipt checkpoint SHA-256 mismatch");
        }
        winding_manifest = Path(wres.at("manifest").str());
        stages_summary["winding"] = Json(Object{
            {"status", Json(std::string("READY"))},
            {"checkpoint_sha256", Json(wsm_pin)},
            {"windows", wres.at("windows")},
            {"manifest", Json(winding_manifest.string())},
        });
        if (run.until == "winding") return finish("COMPLETE", "winding");
    } else if (run.until == "winding") {
        require(false, "until=winding requires --wsm");
    }

    // --- Stage 3: Field build (prepare + Schwarz solve) -----------------------
    const double field_spacing = use_wsm ? static_cast<double>(ratio) * o.voxel_um : o.voxel_um;
    const Vec field_origin{
        o.origin_xyz[0] + static_cast<double>(lo[2]) * o.voxel_um,
        o.origin_xyz[1] + static_cast<double>(lo[1]) * o.voxel_um,
        o.origin_xyz[2] + static_cast<double>(lo[0]) * o.voxel_um,
    };
    const std::array<std::size_t, 3> field_shape = use_wsm
        ? std::array<std::size_t, 3>{
              (hi[0] - lo[0] + ratio - 1) / ratio,
              (hi[1] - lo[1] + ratio - 1) / ratio,
              (hi[2] - lo[2] + ratio - 1) / ratio,
          }
        : std::array<std::size_t, 3>{hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    const Json grid_json(Object{
        {"shape_zyx", triple(field_shape)},
        {"origin_xyz", vec3(field_origin)},
        {"spacing_xyz", Json(List{num(field_spacing), num(field_spacing), num(field_spacing)})},
    });

    Object source_doc{
        {"schema", Json(std::string("sprezzatura-native-v1"))},
        {"frame", Json(o.frame)},
        {"calibration", Json(cal_label)},
        {"sheet_step", num(o.sheet_step)},
        {"grid", grid_json},
    };
    if (use_wsm) {
        source_doc["winding_manifest"] = Json(winding_manifest.string());
        if (safe) {
            source_doc["winding_confidence_weights"] = Json(true);
            source_doc["winding_robust_sync"] = Json(true);
        }
        if (o.unobserved_weight) source_doc["unobserved_weight"] = num(*o.unobserved_weight);
        else if (safe) source_doc["unobserved_weight"] = num(1e-4);
    } else {
        Path ct_for_field = ct_abs;
        if (cropped) {
            const Path inputs_dir = root / "inputs";
            fs::create_directories(inputs_dir);
            ct_for_field = inputs_dir / "ct_crop.npy";
            if (!present(ct_for_field)) {
                const auto crop_data = load_crop(ct_abs, {lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]});
                const std::string out_dtype = crop_data.dtype.ends_with("u1") ? "|u1" : "<f8";
                save_array(ct_for_field, crop_data, out_dtype);
            }
        }
        source_doc["ct"] = Json(ct_for_field.string());
        if (o.threshold) source_doc["threshold"] = num(*o.threshold);
    }

    if (!pairs_path.empty()) {
        Object fibres_obj{
            {"fibre_pairs", Json(pairs_path.string())},
            {"origin_um", vec3(o.origin_xyz)},
            {"spacing_um", Json(List{num(o.voxel_um), num(o.voxel_um), num(o.voxel_um)})},
        };
        if (use_wsm) {
            fibres_obj["winding_cuts"] = Json(true);
            if (safe) fibres_obj["path_cuts"] = Json(true);
        }
        source_doc["fibres"] = Json(std::move(fibres_obj));
    } else if (!afv_abs.empty()) {
        Object fibres_obj{{"afv", Json(afv_abs.string())}};
        if (!afv_geo_abs.empty()) fibres_obj["geometry"] = Json(afv_geo_abs.string());
        if (use_wsm) fibres_obj["winding_cuts"] = Json(true);
        source_doc["fibres"] = Json(std::move(fibres_obj));
    }

    Object solver_obj{
        {"method", Json(std::string("schwarz"))},
        {"device", Json(o.solver_device)},
    };
    const std::size_t max_field = std::max({field_shape[0], field_shape[1], field_shape[2]});
    const std::size_t eff_chunk = o.chunk ? o.chunk : std::min<std::size_t>(std::max<std::size_t>(max_field, 16), 64);
    solver_obj["chunk"] = whole(eff_chunk);
    if (o.halo) solver_obj["halo"] = whole(o.halo);
    if (!o.preconditioner.empty()) solver_obj["preconditioner"] = Json(o.preconditioner);
    if (o.rtol) solver_obj["rtol"] = num(*o.rtol);
    else solver_obj["rtol"] = num(1e-8);
    if (o.maxiter) solver_obj["maxiter"] = whole(*o.maxiter);
    if (o.local_rtol) solver_obj["local_rtol"] = num(*o.local_rtol);
    if (o.local_maxiter) solver_obj["local_maxiter"] = whole(*o.local_maxiter);
    if (o.spill_rows) solver_obj["spill_rows"] = Json(true);
    if (o.robust_delta) solver_obj["robust_delta"] = num(*o.robust_delta);
    else if (safe) solver_obj["robust_delta"] = num(0.25);
    if (o.min_normal_rate) solver_obj["min_normal_rate"] = num(*o.min_normal_rate);
    else if (safe) solver_obj["min_normal_rate"] = num(0.1);
    source_doc["solver"] = Json(std::move(solver_obj));

    const Path source_path = configs / "source.json";
    write_immutable_json(configs, "source.json", Json(std::move(source_doc)));

    const Path prep_dir = root / "prepare";
    RunOptions child = run;
    child.until.clear();
    child.checkpoint_sha256.clear();
    child.output = prep_dir;
    child.iterations.reset();
    const auto prep_res = parse_json(scroll_prepare(source_path, child));
    if (prep_res.at("status").str() != "COMPLETE") return finish("PAUSED", "prepare");

    const Path solve_config = prep_dir / "complete" / "solve.json";
    const Path solve_dir = root / "solve";
    child.output = solve_dir;
    child.iterations = run.iterations;
    const auto solved = parse_json(scroll_solve(solve_config, child));
    if (solved.at("status").str() != "COMPLETE") return finish("PAUSED", "solve");
    require(solved.at("global_converged").boolean(), "field solve did not reach global convergence");
    const Path field_path = solve_dir / solved.at("field").str();
    const std::string field_sha = solved.at("field_sha256").str();
    const auto solve_doc = read_json(solve_config);
    const auto& obs_mask_spec = solve_doc.at("observations").at("observed");
    const Path mask_path = fs::canonical(solve_config.parent_path() /
                                         (obs_mask_spec.is_string() ? obs_mask_spec.str()
                                                                    : obs_mask_spec.at("path").str()));
    const std::string mask_sha = artifact_hash(mask_path);
    const auto& obs_target_spec = solve_doc.at("observations").at("target");
    const Path target_path = fs::canonical(solve_config.parent_path() /
                                           (obs_target_spec.is_string() ? obs_target_spec.str()
                                                                        : obs_target_spec.at("path").str()));
    const std::string target_sha = artifact_hash(target_path);

    stages_summary["field"] = Json(Object{
        {"status", Json(std::string("COMPLETE"))},
        {"global_converged", Json(true)},
        {"relative", solved.at("relative")},
        {"field", Json(field_path.string())},
        {"field_sha256", Json(field_sha)},
        {"pair_rows", solved.at("pair_rows")},
        {"stencil_rows", solved.at("stencil_rows")},
    });
    if (run.until == "field") return finish("COMPLETE", "field");

    // --- Stage 4: Spiral calibration (when --spiral) --------------------------
    std::vector<Vec> axis = o.umbilicus;
    std::optional<int> eff_h = o.handedness;
    double eff_phase = o.phase.value_or(0.5);
    if (o.spiral) {
        if (axis.empty() || !eff_h.has_value()) {
            Object cal_doc{
                {"field", Json(field_path.string())},
                {"mask", Json(mask_path.string())},
                {"origin_xyz_um", vec3(field_origin)},
                {"spacing_xyz_um", Json(List{num(field_spacing), num(field_spacing), num(field_spacing)})},
                {"geometry_sheet_step", num(o.sheet_step)},
                {"ct", Json(ct_abs.string())},
                {"ct_origin_xyz_um", vec3(o.origin_xyz)},
                {"ct_spacing_xyz_um", Json(List{num(o.voxel_um), num(o.voxel_um), num(o.voxel_um)})},
                {"apply_estimates", Json(true)},
            };
            if (!axis.empty()) {
                List pts;
                for (const auto& p : axis) pts.push_back(vec3(p));
                cal_doc["umbilicus"] = Json(std::move(pts));
            }
            if (eff_h) cal_doc["h"] = num(*eff_h);
            if (o.phase) cal_doc["phase"] = num(*o.phase);
            if (!afv_abs.empty()) {
                cal_doc["fibres_afv"] = Json(afv_abs.string());
                if (!afv_geo_abs.empty()) cal_doc["fibres_geometry"] = Json(afv_geo_abs.string());
            }
            const Path cal_cfg = configs / "calibration.json";
            write_immutable_json(configs, "calibration.json", Json(std::move(cal_doc)));
            const Path cal_dir = root / "calibration";
            if (present(cal_dir / "SPIRAL-CALIBRATION.json")) {
                events::log_info("reconstruct.calibration", "reusing existing spiral calibration",
                                 R"({"output":)" + quote_json(cal_dir.string()) + "}");
                const auto saved_cal = read_json(cal_dir / "SPIRAL-CALIBRATION.json");
                require(saved_cal.at("config_sha256").str() == file_hash(cal_cfg),
                        "existing calibration output does not match current configuration");
            } else {
                events::Stage watched("calibration");
                (void)calibrate_spiral(cal_cfg, cal_dir);
                watched.done("ok");
            }
            const auto cal_recipe = read_json(cal_dir / "recipe.json");
            if (axis.empty()) {
                for (const auto& pt : cal_recipe.at("umbilicus").array()) {
                    const auto& arr = pt.array();
                    axis.push_back({arr[0].number(), arr[1].number(), arr[2].number()});
                }
            }
            if (!eff_h) {
                if (present(cal_dir / "turn.json")) {
                    const auto turn_doc = read_json(cal_dir / "turn.json");
                    eff_h = static_cast<int>(std::llround(turn_doc.at("h").number()));
                    if (!o.phase && turn_doc.has("phase")) eff_phase = turn_doc.at("phase").number();
                } else {
                    require(false,
                            "spiral calibration did not determine handedness; pass --handedness 1 or -1");
                }
            }
            stages_summary["calibration"] = Json(Object{
                {"status", Json(std::string("COMPLETE"))},
                {"output", Json(cal_dir.string())},
                {"h", num(*eff_h)},
                {"phase", num(eff_phase)},
            });
        } else {
            stages_summary["calibration"] = Json(Object{
                {"status", Json(std::string("SUPPLIED"))},
                {"h", num(*eff_h)},
                {"phase", num(eff_phase)},
            });
        }
        if (run.until == "calibrate") return finish("COMPLETE", "calibrate");
    } else if (run.until == "calibrate") {
        require(false, "until=calibrate requires --spiral");
    }

    // --- Stage 5: Surface extraction, flattening & rendering ------------------
    struct ScopedEnv {
        std::string key;
        std::optional<std::string> prev;
        bool active = false;
        ScopedEnv(const char* k, const Path& val) : key(k) {
            if (val.empty()) return;
            if (const char* old = std::getenv(k)) prev = std::string(old);
            ::setenv(k, val.c_str(), 1);
            active = true;
        }
        ~ScopedEnv() {
            if (!active) return;
            if (prev) ::setenv(key.c_str(), prev->c_str(), 1);
            else ::unsetenv(key.c_str());
        }
        ScopedEnv(const ScopedEnv&) = delete;
        ScopedEnv& operator=(const ScopedEnv&) = delete;
    };
    std::vector<double> eff_levels = o.levels;
    std::optional<double> eff_level = o.level;
    const bool need_ct_grid = cropped || use_wsm || (ct_shape != field_shape);
    const double eff_pitch = o.pitch_um.value_or((o.sheet_lock || use_extract_sheet) ? o.voxel_um : field_spacing);
    const Path products_dir = root / "products";
    Path tifxyz_dir;
    bool batch = !eff_levels.empty() || o.level_range.has_value();

    if (use_extract_sheet) {
        if (!o.level_range && !eff_level && eff_levels.empty()) {
            eff_level = std::round(median_observed_field(field_path, mask_path));
        }
        const std::string es_flat =
            (o.flattening == "turn-slim" || o.flattening == "isospiral" || o.flattening == "fibre-slim")
                ? o.flattening
                : (o.spiral ? std::string("turn-slim") : std::string("fibre-slim"));
        Object es_cfg{
            {"schema", Json(std::string("sprezzatura-sheet-extract-v1"))},
            {"frame", Json(o.frame)},
            {"calibration", Json(cal_label)},
            {"field", pin_entry(field_path, field_sha)},
            {"mask", pin_entry(mask_path, mask_sha)},
            {"ct", pin_entry(ct_abs, artifact_hash(ct_abs))},
            {"grid", Json(Object{
                {"origin_xyz", vec3(field_origin)},
                {"spacing_xyz", Json(List{num(field_spacing), num(field_spacing), num(field_spacing)})},
            })},
            {"sheet_step", num(o.sheet_step)},
            {"flattening", Json(es_flat)},
            {"pitch_um", num(eff_pitch)},
            {"write_npy", Json(o.write_npy)},
            {"tiff_compression_level", whole(static_cast<std::size_t>(o.tiff_compression_level))},
        };
        if (need_ct_grid) {
            es_cfg["ct_grid"] = Json(Object{
                {"origin_xyz", vec3(o.origin_xyz)},
                {"spacing_xyz", Json(List{num(o.voxel_um), num(o.voxel_um), num(o.voxel_um)})},
            });
        }
        if (o.level_range) {
            es_cfg["level_range"] = Json(List{
                Json(Json::Number{std::to_string((*o.level_range)[0])}),
                Json(Json::Number{std::to_string((*o.level_range)[1])}),
            });
            batch = true;
        } else if (!eff_levels.empty()) {
            List lv;
            for (double v : eff_levels) lv.push_back(num(v));
            es_cfg["levels"] = Json(std::move(lv));
            batch = true;
        } else {
            es_cfg["level"] = num(*eff_level);
            batch = false;
        }
        if (o.batch_size > 0) es_cfg["batch_size"] = whole(o.batch_size);
        {
            List offs;
            for (double d : o.offsets_um) offs.push_back(num(d));
            es_cfg["offsets_um"] = Json(std::move(offs));
        }
        if (o.jump_guard_turns) es_cfg["jump_guard_turns"] = num(*o.jump_guard_turns);
        else if (safe) es_cfg["jump_guard_turns"] = num(0.5);
        if (!axis.empty() && eff_h.has_value()) {
            List axis_json;
            for (const auto& p : axis) axis_json.push_back(vec3(p));
            es_cfg["turn"] = Json(Object{
                {"umbilicus", Json(std::move(axis_json))},
                {"h", num(*eff_h)},
                {"phase", num(eff_phase)},
            });
        }
        if (o.sheet_lock || o.pixel_lock || o.surface_side != "mid" || !o.recto_edges.empty()) {
            Object sl{
                {"enabled", Json(true)},
                {"surface_side", Json(o.surface_side)},
                {"pixel_lock", Json(o.pixel_lock)},
            };
            if (!o.recto_edges.empty()) sl["recto_edges"] = Json(o.recto_edges);
            if (o.recto_threshold) sl["recto_threshold"] = num(*o.recto_threshold);
            es_cfg["sheet_lock"] = Json(std::move(sl));
        }
        if (o.turn_metric_limit || o.turn_metric_strict) {
            Object tm;
            if (o.turn_metric_limit) tm["limit"] = num(*o.turn_metric_limit);
            if (o.turn_metric_strict) tm["strict"] = Json(true);
            es_cfg["turn_metric"] = Json(std::move(tm));
        }
        if (!cudss_abs.empty()) es_cfg["cudss"] = Json(file_hash(cudss_abs));
        if (!surface_cuda_abs.empty()) {
            es_cfg["surface_cuda"] = Json(file_hash(surface_cuda_abs));
            if (o.surface_precision != "auto") es_cfg["surface_precision"] = Json(o.surface_precision);
        }
        const Path es_cfg_path = configs / "extract_sheet.json";
        write_immutable_json(configs, "extract_sheet.json", Json(std::move(es_cfg)));
        ScopedEnv env_cudss("WF_SLIM_LIBRARY", cudss_abs);
        ScopedEnv env_surface_cuda("WF_SURFACE_CUDA_LIBRARY", surface_cuda_abs);
        if (!present(products_dir / "SHEET-EXTRACT.json")) {
            events::Stage watched("surfaces");
            (void)extract_sheet(es_cfg_path, products_dir);
            watched.done("ok");
        }
        tifxyz_dir = batch ? (products_dir / format_sheet_dir(0) / "tifxyz") : (products_dir / "tifxyz");
        stages_summary["surfaces"] = Json(Object{
            {"status", Json(std::string("COMPLETE"))},
            {"flattening", Json(es_flat)},
            {"output", Json(products_dir.string())},
            {"tifxyz", Json(tifxyz_dir.string())},
        });
        if (run.until == "surfaces") return finish("COMPLETE", "surfaces");
    } else {
    if (o.spiral && eff_levels.empty()) {
        const double med = median_observed_field(field_path, mask_path);
        const double center = std::round(med);
        const std::size_t half = o.turns / 2;
        for (std::size_t i = 0; i < o.turns; ++i)
            eff_levels.push_back(center - static_cast<double>(half) + static_cast<double>(i));
    } else if (!o.spiral && !eff_level && eff_levels.empty()) {
        eff_level = median_observed_field(field_path, mask_path);
    }
    batch = !eff_levels.empty();

    Object surf_obj;
    if (batch) {
        List lv;
        for (double v : eff_levels) lv.push_back(num(v));
        surf_obj["levels"] = Json(std::move(lv));
    } else {
        surf_obj["level"] = num(*eff_level);
    }
    if (!o.sheet_lock || o.slab_cells) {
        const std::size_t default_slab = std::min<std::size_t>(field_shape[0] - 1, 32);
        surf_obj["slab_cells"] = whole(o.slab_cells.value_or(default_slab));
    }
    if (o.sheet_lock) {
        surf_obj["extractor"] = Json(std::string("surface-nets"));
        surf_obj["unmasked_guide"] = Json(true);
        if (o.surface_side != "mid" || o.pixel_lock) {
            surf_obj["sheet_lock"] = Json(Object{
                {"enabled", Json(true)},
                {"surface_side", Json(o.surface_side)},
                {"pixel_lock", Json(o.pixel_lock)},
            });
        } else {
            surf_obj["sheet_lock"] = Json(true);
        }
    }
    const std::string eff_flattening = o.spiral ? std::string("spiral") : o.flattening;
    surf_obj["flattening"] = Json(eff_flattening);
    if ((eff_flattening == "cuda-slim" || eff_flattening == "fibre-slim") && !cudss_abs.empty()) {
        const std::string cudss_sha = file_hash(cudss_abs);
        surf_obj["cudss"] = Json(cudss_sha);
    }
    if (!surface_cuda_abs.empty()) {
        surf_obj["surface_cuda"] = Json(file_hash(surface_cuda_abs));
        if (o.surface_precision != "auto") surf_obj["surface_precision"] = Json(o.surface_precision);
    }
    if (o.tiff_compression_level != 6) {
        surf_obj["tiff_compression_level"] = whole(static_cast<std::size_t>(o.tiff_compression_level));
    }
    if (!o.spiral && (o.pitch_um || o.sheet_lock || o.audit || run.until == "audit"))
        surf_obj["pitch_um"] = num(eff_pitch);
    {
        List offs;
        for (double d : o.offsets_um) offs.push_back(num(d));
        surf_obj["offsets_um"] = Json(std::move(offs));
    }
    if (o.jump_guard_turns) surf_obj["jump_guard_turns"] = num(*o.jump_guard_turns);
    else if (safe) surf_obj["jump_guard_turns"] = num(0.5);
    if (o.min_target_cosine) {
        surf_obj["min_target_cosine"] = num(*o.min_target_cosine);
        surf_obj["target"] = pin_entry(target_path, target_sha);
    } else if (safe) {
        surf_obj["min_target_cosine"] = num(0.5);
        surf_obj["target"] = pin_entry(target_path, target_sha);
    }
    if (o.max_sheet_fraction) surf_obj["max_sheet_fraction"] = num(*o.max_sheet_fraction);
    else if (safe) surf_obj["max_sheet_fraction"] = num(0.45);

    if (o.spiral) {
        List axis_json;
        for (const auto& p : axis) axis_json.push_back(vec3(p));
        surf_obj["turn"] = Json(Object{
            {"umbilicus", Json(axis_json)},
            {"h", num(*eff_h)},
            {"phase", num(eff_phase)},
        });
        surf_obj["spiral"] = Json(Object{
            {"umbilicus", Json(std::move(axis_json))},
            {"columns", whole(o.columns)},
            {"rows", whole(field_shape[0])},
            {"z_start", num(field_origin[2])},
            {"z_step", num(field_spacing)},
            {"smoothing_um", num(0)},
        });
    }

    Object surf_recipe{
        {"schema", Json(std::string("sprezzatura-native-v1"))},
        {"frame", Json(o.frame)},
        {"calibration", Json(cal_label)},
        {"sheet_step", num(o.sheet_step)},
        {"grid", grid_json},
        {"field", pin_entry(field_path, field_sha)},
        {"mask", pin_entry(mask_path, mask_sha)},
        {"ct", pin_entry(ct_abs, artifact_hash(ct_abs))},
        {"surface", Json(std::move(surf_obj))},
    };
    if (need_ct_grid) {
        surf_recipe["ct_grid"] = Json(Object{
            {"origin_xyz", vec3(o.origin_xyz)},
            {"spacing_xyz", Json(List{num(o.voxel_um), num(o.voxel_um), num(o.voxel_um)})},
        });
    }
    if (o.stitch) surf_recipe["stitch"] = Json(Object{{"tolerance_um", num(o.stitch_tolerance_um)}});

    const Path surf_cfg = configs / "surfaces.json";
    const Json surf_recipe_json(std::move(surf_recipe));
    write_immutable_json(configs, "surfaces.json", surf_recipe_json);
    ScopedEnv env_cudss("WF_SLIM_LIBRARY", cudss_abs);
    ScopedEnv env_surface_cuda("WF_SURFACE_CUDA_LIBRARY", surface_cuda_abs);
    child.output = products_dir;
    child.iterations.reset();
    Json prod_res;
    if (batch) {
        prod_res = parse_json(run_sheets(surf_cfg, child));
    } else {
        const auto r = read_recipe(surf_recipe_json, configs);
        if (!present(products_dir)) prod_res = parse_json(wf::flow::run(r, child));
        else prod_res = parse_json(present(products_dir / "render") ? verify(child) : resume(child));
    }
    if (prod_res.at("status").str() != "COMPLETE") return finish("PAUSED", "surfaces");

    if (o.stitch) {
        tifxyz_dir = products_dir / "complete" / "stitched" / "tifxyz";
        verify_tifxyz(tifxyz_dir);
    } else if (batch) {
        for (std::size_t i = 0; i < eff_levels.size(); ++i)
            verify_tifxyz(products_dir / format_sheet_dir(i) / "render" / "data" / "tifxyz");
        tifxyz_dir = products_dir / format_sheet_dir(0) / "render" / "data" / "tifxyz";
    } else {
        tifxyz_dir = products_dir / "render" / "data" / "tifxyz";
        verify_tifxyz(tifxyz_dir);
    }
    stages_summary["surfaces"] = Json(Object{
        {"status", Json(std::string("COMPLETE"))},
        {"flattening", Json(eff_flattening)},
        {"output", Json(products_dir.string())},
        {"tifxyz", Json(tifxyz_dir.string())},
    });
    if (run.until == "surfaces") return finish("COMPLETE", "surfaces");
    }

    // --- Stage 6: Audit / spiral quality --------------------------------------
    if (o.audit || run.until == "audit") {
        if (o.spiral) {
            List turns_json;
            if (use_extract_sheet) {
                if (o.level_range) {
                    const std::int64_t lo_i = (*o.level_range)[0];
                    const std::int64_t hi_i = (*o.level_range)[1];
                    const std::uint64_t span = (hi_i >= lo_i)
                        ? (static_cast<std::uint64_t>(hi_i) - static_cast<std::uint64_t>(lo_i))
                        : (static_cast<std::uint64_t>(lo_i) - static_cast<std::uint64_t>(hi_i));
                    for (std::uint64_t k = 0; k <= span; ++k) {
                        const std::int64_t val = (hi_i >= lo_i)
                            ? (lo_i + static_cast<std::int64_t>(k))
                            : (lo_i - static_cast<std::int64_t>(k));
                        turns_json.push_back(Json(Object{
                            {"turn", Json(Json::Number{std::to_string(val)})},
                            {"tifxyz", Json((products_dir / format_sheet_dir(static_cast<std::size_t>(k)) / "tifxyz").string())},
                        }));
                    }
                } else if (!eff_levels.empty()) {
                    for (std::size_t i = 0; i < eff_levels.size(); ++i) {
                        const auto turn_i = static_cast<std::int64_t>(std::llround(eff_levels[i]));
                        turns_json.push_back(Json(Object{
                            {"turn", Json(Json::Number{std::to_string(turn_i)})},
                            {"tifxyz", Json((products_dir / format_sheet_dir(i) / "tifxyz").string())},
                        }));
                    }
                } else {
                    const auto turn_i = static_cast<std::int64_t>(std::llround(*eff_level));
                    turns_json.push_back(Json(Object{
                        {"turn", Json(Json::Number{std::to_string(turn_i)})},
                        {"tifxyz", Json((products_dir / "tifxyz").string())},
                    }));
                }
            } else {
                for (std::size_t i = 0; i < eff_levels.size(); ++i) {
                    turns_json.push_back(Json(Object{
                        {"turn", num(eff_levels[i])},
                        {"tifxyz", Json((products_dir / format_sheet_dir(i) / "render" / "data" / "tifxyz").string())},
                    }));
                }
            }
            List axis_json;
            for (const auto& p : axis) axis_json.push_back(vec3(p));
            const Json sq_doc(Object{
                {"schema", Json(std::string("sprezzatura-spiral-quality-v1"))},
                {"umbilicus", Json(std::move(axis_json))},
                {"z_step_um", num(field_spacing)},
                {"turns", Json(std::move(turns_json))},
            });
            const Path sq_cfg = configs / "spiral_quality.json";
            write_immutable_json(configs, "spiral_quality.json", sq_doc);
            const Path sq_dir = root / "spiral_quality";
            if (present(sq_dir / "SPIRAL-QUALITY.json")) {
                events::log_info("reconstruct.audit", "reusing existing spiral quality audit",
                                 R"({"output":)" + quote_json(sq_dir.string()) + "}");
                const auto saved_sq = read_json(sq_dir / "SPIRAL-QUALITY.json");
                require(saved_sq.at("config_sha256").str() == file_hash(sq_cfg),
                        "existing spiral quality output does not match current configuration");
            } else {
                events::Stage watched("audit");
                (void)spiral_quality(sq_cfg, sq_dir);
                watched.done("ok");
            }
            stages_summary["audit"] = Json(Object{
                {"kind", Json(std::string("spiral-quality"))},
                {"status", Json(std::string("COMPLETE"))},
                {"output", Json(sq_dir.string())},
            });
        } else if (!batch) {
            const Json audit_doc(Object{
                {"schema", Json(std::string("sprezzatura-surface-audit-v1"))},
                {"tifxyz", Json(tifxyz_dir.string())},
                {"ct", Json(ct_abs.string())},
                {"field", Json(field_path.string())},
                {"mask", Json(mask_path.string())},
                {"grid", Json(Object{
                    {"origin_xyz", vec3(field_origin)},
                    {"spacing_xyz", Json(List{num(field_spacing), num(field_spacing), num(field_spacing)})},
                })},
                {"level", num(*eff_level)},
                {"sheet_step", num(o.sheet_step)},
                {"pitch_um", num(eff_pitch)},
                {"max_error_sheets", num(o.max_error_sheets.value_or(0.05))},
                {"max_stretch", num(o.max_stretch.value_or(1.5))},
            });
            const Path audit_cfg = configs / "audit.json";
            write_immutable_json(configs, "audit.json", audit_doc);
            const Path audit_dir = root / "audit";
            if (present(audit_dir / "AUDIT.json")) {
                events::log_info("reconstruct.audit", "reusing existing surface audit",
                                 R"({"output":)" + quote_json(audit_dir.string()) + "}");
                const auto saved = read_json(audit_dir / "AUDIT.json");
                require(saved.at("config_sha256").str() == file_hash(audit_cfg),
                        "existing audit output does not match current configuration");
            } else {
                events::Stage watched("audit");
                (void)audit_surface(audit_cfg, audit_dir);
                watched.done("ok");
            }
            stages_summary["audit"] = Json(Object{
                {"kind", Json(std::string("audit-surface"))},
                {"status", Json(std::string("NUMERICAL_CHECKS_PASSED"))},
                {"output", Json(audit_dir.string())},
            });
        } else {
            stages_summary["audit"] = Json(Object{
                {"kind", Json(std::string("verify-tifxyz"))},
                {"status", Json(std::string("PASS"))},
            });
        }
    }

    return finish("COMPLETE", {});
}

} // namespace wf::flow
