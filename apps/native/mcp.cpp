#include "host_budget.hpp"
#include "safe_io.hpp"
#include "stream_devices.hpp"
#include "worker.hpp"
#include "wf/benchmark.hpp"
#include "wf/evaluation.hpp"
#include "wf/events.hpp"
#include "wf/handles.hpp"
#include "wf/pipeline.hpp"
#include "wf/prepare_grid.hpp"
#include "wf/pyramid.hpp"
#include "wf/reconstruct.hpp"
#include "wf/recovery.hpp"
#include "wf/scroll.hpp"
#include "wf/sheets.hpp"
#include "wf/stream_verify.hpp"
#include "wf/sweeps.hpp"
#include "wf/volume.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using Error = std::invalid_argument;
using Names = std::set<std::string>;

void require(bool condition, const char* reason) {
    if (!condition) throw Error(reason);
}

struct ScopedMcpEnv {
    std::string key;
    std::optional<std::string> prev;
    ScopedMcpEnv(const char* k, const char* v) : key(k) {
        if (const char* old = std::getenv(k)) prev = std::string(old);
        ::setenv(k, v, 1);
    }
    ~ScopedMcpEnv() {
        if (prev) ::setenv(key.c_str(), prev->c_str(), 1);
        else ::unsetenv(key.c_str());
    }
    ScopedMcpEnv(const ScopedMcpEnv&) = delete;
    ScopedMcpEnv& operator=(const ScopedMcpEnv&) = delete;
};

// Check lexical containment before touching any file named by the client.
// The root and all its ancestors must remain under trusted, exclusive control.
void check_components(const Path& path) {
    Path current;
    for (const auto& part : path) {
        current /= part;
        require(!fs::is_symlink(fs::symlink_status(current)), "symlink in local path");
    }
}

Path normalize(const Path& path) {
    require(!path.empty() && path.native().find('\0') == std::string::npos &&
            std::find(path.begin(), path.end(), "..") == path.end(), "invalid local path");
    auto result = fs::absolute(path).lexically_normal();
    if (!result.has_filename()) result = result.parent_path();
    return result;
}

class Local {
    Path root_;

    void input(const Path& path) const {
        const auto p = inside(path);
        safe_io::walk_confined_tree(root_, p, false, {});
    }

    // read_recipe and project operations hash their sources, so validate *before* calling them.
    // Only local offline CPU recipes may cross this boundary. No external plugins or network URLs.
    void preflight(const Json& node, const Path& base) const {
        static const Names sources{
            "ct","mesh","tifxyz","field","mask","target","weights","observed","probability",
            "validity","grad_mag","nx","ny","cos","winding_manifest","prediction_receipt",
            "normal","phase","embedding","feather","prior","phase_weights","fixed","constraints","lower","afv",
            "geometry","qual","support","pairs","fibre_pairs","reference","reference_weight","initial",
            "surface_prob","fibres","manifest","audits_dir","base_dir","material_dir","source","original",
            "input","inputs","component","renders","rows","grid","xyz","store","index","levels","map",
            "directors","seeds","material","observed_air","verified_exterior","charts","normals","density",
            "surface_phase","tangents","corrected_field","chains","fibres_afv","fibres_geometry",
            "verified_patches","support_mask","recovered"
        };
        if (node.is_object()) {
            require(!node.has("url"), "MCP is offline and cannot fetch remote URLs");
            for (const auto& [key, value] : node.object()) {
                if ((key=="phase" || key=="grad_mag" || key=="cos" || key=="c_parallel" || key=="c_perp") &&
                    value.is_number()) continue;
                if (key == "online") {
                    require(!value.boolean(), "MCP is offline and cannot enable online fetch");
                    continue;
                }
                if (key == "cache_dir") {
                    const auto& cd = value.str();
                    require(!cd.empty() && Path(cd).is_relative(), "cache_dir must be relative inside MCP root");
                    (void)inside(base / cd);
                    continue;
                }
                if (key == "device" || key == "solver_device") {
                    require(value.str() == "cpu", "MCP requires CPU recipes");
                } else if (key == "cudss" || key == "surface_cuda" ||
                           ((key == "flattening" || key == "flatten") && value.is_string() && value.str() == "cuda-slim")) {
                    throw Error("MCP cannot load CUDA libraries");
                } else if (key == "provider" || key == "cuda_solver") {
                    throw Error("MCP cannot invoke external executables");
                } else if (sources.contains(key) || (key=="presence" && node.has("grad_mag") && !value.is_number())) {
                    if (value.is_string()) {
                        const auto& name = value.str();
                        require(!name.empty(), "missing local input");
                        input(base / name);
                    } else if (value.is_object() && value.has("path")) {
                        const auto& name = value.at("path").str();
                        require(!name.empty(), "missing local input");
                        input(base / name);
                    } else if (value.is_array()) {
                        for (const auto& item : value.array()) {
                            if (item.is_string()) {
                                require(!item.str().empty(), "missing local input");
                                input(base / item.str());
                            } else if (item.is_object() && item.has("path")) {
                                require(!item.at("path").str().empty(), "missing local input");
                                input(base / item.at("path").str());
                            } else {
                                preflight(item, base);
                            }
                        }
                    } else {
                        preflight(value, base);
                    }
                } else {
                    preflight(value, base);
                }
            }
        } else if (node.is_array()) {
            for (const auto& item : node.array()) preflight(item, base);
        }
    }

    Recipe recipe(const Json& doc, const Path& base) const {
        preflight(doc, base);
        auto result = read_recipe(doc, base);
        for (const auto& item : result.inputs) inside(item.first);
        return result;
    }

public:
    explicit Local(const Path& root) : root_(normalize(root)) {
        require(root_ != root_.root_path(), "select a dedicated MCP root");
        check_components(root_);
        require(fs::is_directory(root_) && fs::canonical(root_) == root_, "invalid MCP root");
        (void)safe_io::open_dir_confined(root_, root_);
    }

    Path inside(const Path& path) const {
        const auto p = normalize(path);
        auto parts = p.lexically_relative(root_);
        require(!parts.empty() && *parts.begin() != "..", "path outside MCP root");
        check_components(p);
        return p;
    }

    Path existing_input(const std::string& name) const {
        const auto p = inside(root_ / name);
        input(p);
        return p;
    }

    std::pair<Path, Json> config_json(const std::string& name) const {
        const auto path = inside(root_ / name);
        const auto doc = safe_io::read_confined_json(root_, path);
        preflight(doc, path.parent_path());
        return {path, doc};
    }

    Recipe configuration(const std::string& name) const {
        const auto [path, doc] = config_json(name);
        return recipe(expand_inline(doc, path.parent_path()), path.parent_path());
    }

    Path log_file(const Json& args) const {
        const bool has_log = args.has("log"), has_output = args.has("output");
        require(has_log != has_output, "expected exactly one of output and log");
        if (has_log) return existing_input(args.at("log").str());
        const auto out = inside(root_ / args.at("output").str());
        const auto log = events::log_path(out);
        require(!log.empty(), "event log is disabled; pass log");
        return existing_input(log.lexically_relative(root_).string());
    }

    Path output(const std::string& name, bool create, bool verify_run_manifest = true) const {
        auto path = inside(root_ / name);
        require(path != root_ && fs::is_directory(path.parent_path()), "invalid output directory");
        (void)safe_io::open_dir_confined(root_, path.parent_path());
        if (!create) {
            input(path);
            if (verify_run_manifest && fs::exists(fs::symlink_status(path / "RUN.json"))) {
                const auto run = safe_io::read_confined_json(root_, path / "RUN.json");
                const Path base = run.at("base").str();
                require(base.is_absolute() && inside(base) == base && fs::is_directory(base), "invalid run base");
                (void)safe_io::open_dir_confined(root_, base);
                preflight(run.at("recipe"), base);
            }
        }
        return path;
    }
};

enum class ToolKind {
    doctor,
    resources_inspect,
    plan,
    run,
    resume,
    verify,
    status,
    logs,
    monitor,
    report,
    source_inspect,
    demo,
    scroll_plan,
    scroll_prepare,
    scroll_sweep,
    scroll_tiles,
    scroll_verify,
    scroll_merge,
    sheets,
    prepared_build,
    prepared_resume,
    prepared_verify,
    reconstruct_op,
    benchmark_op,
    decimate_obj,
    cut_handles,
    build_pyramid,
    recover_field,
    consensus,
    geometry,
    project_config
};

struct Tool {
    std::string name;
    std::string cli_name;
    std::string description;
    ToolKind kind;

    std::string schema() const {
        std::string fields, required;
        auto add = [&](const std::string& key, bool mandatory, const char* type = R"({"type":"string","minLength":1})") {
            if (!fields.empty()) fields += ',';
            fields += quote_json(key) + ":" + type;
            if (mandatory) {
                if (!required.empty()) required += ',';
                required += quote_json(key);
            }
        };
        switch (kind) {
            case ToolKind::doctor:
            case ToolKind::resources_inspect:
                break;
            case ToolKind::plan:
            case ToolKind::scroll_plan:
                add("config", true);
                break;
            case ToolKind::run:
                add("config", true);
                add("output", true);
                add("until", false, R"({"type":"string","enum":["prepare","field","mesh","flatten","render"]})");
                add("iterations", false, R"({"type":"integer","minimum":0})");
                break;
            case ToolKind::resume:
            case ToolKind::prepared_resume:
                add("output", true);
                add("until", false, R"({"type":"string","enum":["prepare","field","mesh","flatten","render"]})");
                add("iterations", false, R"({"type":"integer","minimum":0})");
                break;
            case ToolKind::verify:
            case ToolKind::prepared_verify:
                add("output", true);
                add("chunk", false, R"({"type":"integer","minimum":1,"maximum":65536})");
                break;
            case ToolKind::status:
            case ToolKind::demo:
                add("output", true);
                break;
            case ToolKind::logs:
                add("output", false);
                add("log", false);
                add("level", false, R"({"type":"string","enum":["DEBUG","INFO","WARN","ERROR","CRITICAL"]})");
                add("attempt", false);
                add("stage", false);
                add("component", false);
                add("json", false, R"({"type":"boolean"})");
                add("heartbeats", false, R"({"type":"boolean"})");
                break;
            case ToolKind::monitor:
            case ToolKind::report:
                add("output", false);
                add("log", false);
                break;
            case ToolKind::source_inspect:
                add("source", true);
                break;
            case ToolKind::scroll_prepare:
            case ToolKind::scroll_merge:
            case ToolKind::recover_field:
            case ToolKind::consensus:
            case ToolKind::geometry:
            case ToolKind::project_config:
                add("config", true);
                add("output", true);
                break;
            case ToolKind::scroll_sweep:
                add("config", true);
                add("output", true);
                add("sweeps", false, R"({"type":"integer","minimum":0})");
                add("keep_sweeps", false, R"({"type":"integer","minimum":1})");
                break;
            case ToolKind::scroll_tiles:
            case ToolKind::sheets:
            case ToolKind::prepared_build:
                add("config", true);
                add("output", true);
                add("iterations", false, R"({"type":"integer","minimum":0})");
                break;
            case ToolKind::scroll_verify:
                add("output", true);
                add("config", false);
                add("chunk", false, R"({"type":"integer","minimum":1,"maximum":65536})");
                break;
            case ToolKind::reconstruct_op:
                add("ct", true);
                add("voxel_um", true, R"({"type":"number","exclusiveMinimum":0})");
                add("output", true);
                add("guards", false, R"({"type":"string","enum":["off","safe"]})");
                add("flatten", false, R"({"type":"string","enum":["lscm","slim","fibre-slim","turn-slim","isospiral"]})");
                add("sheet_lock", false, R"({"type":"boolean"})");
                add("spiral", false, R"({"type":"boolean"})");
                add("audit", false, R"({"type":"boolean"})");
                add("level", false, R"({"type":"number"})");
                add("pitch_um", false, R"({"type":"number","exclusiveMinimum":0})");
                add("tiff_compression_level", false, R"({"type":"integer","minimum":1,"maximum":9})");
                add("write_npy", false, R"({"type":"boolean"})");
                add("until", false, R"({"type":"string","enum":["field","calibrate","surfaces","audit"]})");
                break;
            case ToolKind::benchmark_op:
                add("output", true);
                add("mode", false, R"({"type":"string","enum":["synthetic","real"]})");
                add("ct", false);
                add("seconds", false, R"({"type":"number","exclusiveMinimum":0,"maximum":600})");
                add("mesh_nodes", false, R"({"type":"integer","minimum":4})");
                add("sheet_lock", false, R"({"type":"boolean"})");
                add("keep", false, R"({"type":"boolean"})");
                break;
            case ToolKind::decimate_obj:
                add("input", true);
                add("factor", true, R"({"type":"integer","minimum":1})");
                add("output", true);
                break;
            case ToolKind::cut_handles:
                add("input", true);
                add("output", true);
                add("collar", false, R"({"type":"number","exclusiveMinimum":0})");
                break;
            case ToolKind::build_pyramid:
                add("component", true);
                add("output", true);
                break;
        }
        return R"({"name":)" + quote_json(name) + R"(,"description":)" + quote_json(description)
            + R"(,"inputSchema":{"type":"object","properties":{)" + fields + R"(},"required":[)"
            + required + R"(],"additionalProperties":false}})";
    }

    std::string call(const Json& args, const Local& local, const std::string& binary) const {
        ScopedMcpEnv confined_plugins("WF_CONFINED_PLUGINS", "1");
        ScopedMcpEnv explicit_plugins("WF_REQUIRE_EXPLICIT_PLUGINS", "1");
        auto check_keys = [&](std::initializer_list<const char*> allowed) {
            for (const auto& [key, _] : args.object()) {
                bool ok = false;
                for (const char* a : allowed) if (key == a) { ok = true; break; }
                require(ok, "invalid tool argument");
            }
        };
        RunOptions options;
        options.binary_sha256 = binary;
        switch (kind) {
            case ToolKind::doctor:
                check_keys({});
                return R"({"engine":"C++20","python_required":false,"device":"cpu","binary_sha256":)"
                     + quote_json(binary) + "}";
            case ToolKind::resources_inspect:
                check_keys({});
                return host::describe(host::inspect(), host::discover());
            case ToolKind::plan:
                check_keys({"config"});
                return plan(local.configuration(args.at("config").str()));
            case ToolKind::run:
                check_keys({"config", "output", "until", "iterations"});
                options.output = local.output(args.at("output").str(), true);
                if (args.has("iterations")) options.iterations = args.at("iterations").size_value();
                if (args.has("until") && !args.at("until").str().empty()) options.until = args.at("until").str();
                return run(local.configuration(args.at("config").str()), options);
            case ToolKind::resume:
            case ToolKind::prepared_resume:
                check_keys({"output", "until", "iterations"});
                options.output = local.output(args.at("output").str(), false);
                if (args.has("iterations")) options.iterations = args.at("iterations").size_value();
                if (args.has("until") && !args.at("until").str().empty()) options.until = args.at("until").str();
                return resume(options);
            case ToolKind::verify:
            case ToolKind::prepared_verify: {
                check_keys({"output", "chunk"});
                options.output = local.output(args.at("output").str(), false);
                std::size_t chunk = 0;
                if (args.has("chunk")) {
                    chunk = args.at("chunk").size_value();
                    require(chunk >= 1 && chunk <= 65536, "invalid verification chunk");
                }
                return verify(options, chunk);
            }
            case ToolKind::status:
                check_keys({"output"});
                return wf::flow::status(local.output(args.at("output").str(), false));
            case ToolKind::logs: {
                check_keys({"output", "log", "level", "attempt", "stage", "component", "json", "heartbeats"});
                const Path log = local.log_file(args);
                events::LogFilter filter;
                if (args.has("level")) filter.min_level = events::parse_level(args.at("level").str());
                if (args.has("attempt")) {
                    const auto& raw = args.at("attempt").str();
                    if (raw == "all") filter.attempt = 0;
                    else {
                        const auto n = parse_json(raw).size_value();
                        require(n > 0, "attempt must be >= 1 or 'all'");
                        filter.attempt = n;
                    }
                }
                if (args.has("stage")) filter.stage = args.at("stage").str();
                if (args.has("component")) filter.component = args.at("component").str();
                if (args.has("json")) filter.json = args.at("json").boolean();
                if (args.has("heartbeats")) filter.include_heartbeats = args.at("heartbeats").boolean();
                const std::string text = events::format_logs(log, filter);
                return Json(Json::Object{{"logs", Json(text)}}).dump();
            }
            case ToolKind::monitor:
                check_keys({"output", "log"});
                return events::snapshot(local.log_file(args));
            case ToolKind::report:
                check_keys({"output", "log"});
                return events::report(local.log_file(args));
            case ToolKind::source_inspect:
                check_keys({"source"});
                return inspect_source(cli_name, local.existing_input(args.at("source").str()));
            case ToolKind::demo:
                check_keys({"output"});
                return project_operation("demo", Json(Json::Object{}), {}, local.output(args.at("output").str(), true), binary);
            case ToolKind::scroll_plan: {
                check_keys({"config"});
                const auto [cfg, doc] = local.config_json(args.at("config").str());
                (void)doc;
                return scroll_plan(cfg);
            }
            case ToolKind::scroll_prepare: {
                check_keys({"config", "output"});
                const auto [cfg, doc] = local.config_json(args.at("config").str());
                (void)doc;
                options.output = local.output(args.at("output").str(), true, false);
                return scroll_prepare(cfg, options);
            }
            case ToolKind::scroll_sweep: {
                check_keys({"config", "output", "sweeps", "keep_sweeps"});
                const auto [cfg, doc] = local.config_json(args.at("config").str());
                if (cli_name == "scroll run" && doc.has("source")) {
                    const auto src_rel = (cfg.parent_path() / doc.at("source").str()).lexically_relative(local.inside(cfg).parent_path());
                    (void)src_rel;
                    const auto src_path = local.inside(cfg.parent_path() / doc.at("source").str());
                    (void)local.config_json(src_path.string());
                }
                options.output = local.output(args.at("output").str(), true, false);
                if (args.has("sweeps")) options.iterations = args.at("sweeps").size_value();
                if (args.has("keep_sweeps")) {
                    options.keep_sweeps = args.at("keep_sweeps").size_value();
                    require(*options.keep_sweeps > 0, "keep_sweeps must be positive");
                }
                return cli_name == "scroll solve" ? scroll_solve(cfg, options) : scroll_run(cfg, options);
            }
            case ToolKind::scroll_tiles:
            case ToolKind::sheets: {
                check_keys({"config", "output", "iterations"});
                const auto [cfg, doc] = local.config_json(args.at("config").str());
                (void)doc;
                options.output = local.output(args.at("output").str(), true, false);
                if (args.has("iterations")) options.iterations = args.at("iterations").size_value();
                return kind == ToolKind::sheets ? run_sheets(cfg, options) : scroll_tiles(cfg, options);
            }
            case ToolKind::scroll_verify: {
                check_keys({"output", "config", "chunk"});
                options.output = local.output(args.at("output").str(), false, false);
                if (args.has("config")) {
                    const auto [cfg, doc] = local.config_json(args.at("config").str());
                    (void)doc;
                    return verify_sweeps(cfg, options.output, binary);
                }
                std::size_t chunk = 32;
                if (args.has("chunk")) {
                    chunk = args.at("chunk").size_value();
                    require(chunk >= 1 && chunk <= 65536, "invalid verification chunk");
                }
                return verify_scroll(options.output, chunk, binary);
            }
            case ToolKind::scroll_merge: {
                check_keys({"config", "output"});
                const auto r = local.configuration(args.at("config").str());
                require(!r.tiles.empty(), "scroll merge requires a merge recipe");
                options.output = local.output(args.at("output").str(), true);
                options.until = "field";
                return run(r, options);
            }
            case ToolKind::prepared_build: {
                check_keys({"config", "output", "iterations"});
                const auto r = local.configuration(args.at("config").str());
                require(bool(r.target), "prepared build requires observations");
                options.output = local.output(args.at("output").str(), true);
                options.until = "field";
                if (args.has("iterations")) options.iterations = args.at("iterations").size_value();
                return run(r, options);
            }
            case ToolKind::reconstruct_op: {
                check_keys({"ct","voxel_um","output","guards","flatten","sheet_lock","spiral",
                            "audit","level","pitch_um","tiff_compression_level","write_npy","until"});
                ReconstructOptions r;
                r.ct = local.existing_input(args.at("ct").str());
                r.voxel_um = args.at("voxel_um").number();
                r.device = "cpu";
                r.solver_device = "cpu";
                if (args.has("guards")) r.guards = args.at("guards").str();
                if (args.has("flatten")) r.flattening = args.at("flatten").str();
                if (args.has("sheet_lock")) r.sheet_lock = args.at("sheet_lock").boolean();
                if (args.has("spiral")) r.spiral = args.at("spiral").boolean();
                if (args.has("audit")) r.audit = args.at("audit").boolean();
                if (args.has("level")) r.level = args.at("level").number();
                if (args.has("pitch_um")) r.pitch_um = args.at("pitch_um").number();
                if (args.has("tiff_compression_level"))
                    r.tiff_compression_level = static_cast<int>(args.at("tiff_compression_level").size_value());
                if (args.has("write_npy")) r.write_npy = args.at("write_npy").boolean();
                if (args.has("until")) options.until = args.at("until").str();
                options.output = local.output(args.at("output").str(), true, false);
                return reconstruct(r, options);
            }
            case ToolKind::benchmark_op: {
                check_keys({"output","mode","ct","seconds","mesh_nodes","sheet_lock","keep"});
                BenchmarkOptions b;
                b.device = "cpu";
                b.solver_device = "cpu";
                b.cuda_solver = "none";
                if (args.has("mode")) b.mode = args.at("mode").str();
                if (args.has("ct")) b.ct = local.existing_input(args.at("ct").str());
                if (args.has("seconds")) b.seconds = args.at("seconds").number();
                if (args.has("mesh_nodes")) b.mesh_nodes = args.at("mesh_nodes").size_value();
                if (args.has("sheet_lock")) b.sheet_lock = args.at("sheet_lock").boolean();
                if (args.has("keep")) b.keep = args.at("keep").boolean();
                options.output = local.output(args.at("output").str(), true, false);
                return benchmark(b, options);
            }
            case ToolKind::decimate_obj:
                check_keys({"input", "factor", "output"});
                return decimate_obj(local.existing_input(args.at("input").str()),
                                    local.output(args.at("output").str(), true, false),
                                    args.at("factor").size_value());
            case ToolKind::cut_handles:
                check_keys({"input", "output", "collar"});
                return prepare_handles(local.existing_input(args.at("input").str()),
                                       local.output(args.at("output").str(), true, false),
                                       args.has("collar") ? args.at("collar").number() : 0.25);
            case ToolKind::build_pyramid:
                check_keys({"component", "output"});
                return build_pyramid(local.existing_input(args.at("component").str()),
                                     local.output(args.at("output").str(), true, false));
            case ToolKind::recover_field: {
                check_keys({"config", "output"});
                const auto [cfg, doc] = local.config_json(args.at("config").str());
                (void)doc;
                return recover_field(cfg, local.output(args.at("output").str(), true, false), binary);
            }
            case ToolKind::consensus: {
                check_keys({"config", "output"});
                const auto [cfg, doc] = local.config_json(args.at("config").str());
                (void)doc;
                return evaluate_consensus(cfg, local.output(args.at("output").str(), true, false));
            }
            case ToolKind::geometry: {
                check_keys({"config", "output"});
                const auto [cfg, doc] = local.config_json(args.at("config").str());
                return evaluate_geometry(cli_name, doc, cfg.parent_path(),
                                         local.output(args.at("output").str(), true, false));
            }
            case ToolKind::project_config: {
                check_keys({"config", "output"});
                const auto [cfg, doc] = local.config_json(args.at("config").str());
                return project_operation(cli_name, doc, cfg,
                                         local.output(args.at("output").str(), true, false), binary);
            }
        }
        throw Error("unknown tool");
    }
};

const std::vector<Tool>& available_tools() {
    static const std::vector<Tool> items{
        // Original 6 core tools (preserved names & schemas)
        {"doctor", "doctor", "Report native runtime identity.", ToolKind::doctor},
        {"plan", "plan", "Read a local recipe and list workflow stages.", ToolKind::plan},
        {"run", "run", "Run a local recipe into a new directory.", ToolKind::run},
        {"resume", "resume", "Continue an existing workflow. Session iteration limits are absolute.", ToolKind::resume},
        {"verify", "verify", "Check the workflow and numerical results.", ToolKind::verify},
        {"status", "status", "Read the stage history.", ToolKind::status},
        // Diagnostics, host inspection & observability
        {"resources-inspect", "resources inspect", "Inspect local CPU, memory, and device resources.", ToolKind::resources_inspect},
        {"logs", "logs", "Read filtered timestamped log records from a local event log.", ToolKind::logs},
        {"monitor", "monitor", "Read one status snapshot from a local event log.", ToolKind::monitor},
        {"report", "report", "Summarise a local event log.", ToolKind::report},
        {"hash", "hash", "Compute SHA-256 of a local file or directory.", ToolKind::source_inspect},
        {"inspect", "inspect", "Report the shape of a local array.", ToolKind::source_inspect},
        {"verify-tifxyz", "verify-tifxyz", "Verify a local TIFXYZ directory.", ToolKind::source_inspect},
        {"demo", "demo", "Run the synthetic planar self-test into a new directory.", ToolKind::demo},
        // Scroll, prepared, sheets, reconstruct & benchmark workflows
        {"scroll-plan", "scroll plan", "Plan a whole-scroll sweep grid without running.", ToolKind::scroll_plan},
        {"scroll-prepare", "scroll prepare", "Prepare a whole-scroll grid.", ToolKind::scroll_prepare},
        {"scroll-solve", "scroll solve", "Run whole-scroll Schwarz sweeps.", ToolKind::scroll_sweep},
        {"scroll-run", "scroll run", "Prepare, solve and project a whole scroll.", ToolKind::scroll_sweep},
        {"scroll-tiles", "scroll tiles", "Run tiled scroll solves.", ToolKind::scroll_tiles},
        {"scroll-verify", "scroll verify", "Verify a scroll merge or sweep run.", ToolKind::scroll_verify},
        {"scroll-merge", "scroll merge", "Merge solved tiles into a single field.", ToolKind::scroll_merge},
        {"sheets", "sheets", "Extract multiple surface sheets from one recipe.", ToolKind::sheets},
        {"prepared-build", "prepared build", "Build a prepared CPU session from observations.", ToolKind::prepared_build},
        {"prepared-resume", "prepared resume", "Resume a prepared CPU session.", ToolKind::prepared_resume},
        {"prepared-verify", "prepared verify", "Verify a prepared CPU session.", ToolKind::prepared_verify},
        {"reconstruct", "reconstruct", "Run a CPU flag-driven reconstruction pipeline.", ToolKind::reconstruct_op},
        {"benchmark", "benchmark", "Run a local CPU multi-stage performance benchmark.", ToolKind::benchmark_op},
        // Standalone mesh / pyramid / field utilities
        {"consensus", "consensus", "Evaluate consensus residual against constraints.", ToolKind::consensus},
        {"decimate-obj", "decimate-obj", "Decimate an OBJ mesh.", ToolKind::decimate_obj},
        {"cut-handles", "cut-handles", "Cut mesh handles.", ToolKind::cut_handles},
        {"build-pyramid", "build-pyramid", "Build a Deep Zoom image pyramid.", ToolKind::build_pyramid},
        {"recover-field", "recover-field", "Recover a field from checkpoints.", ToolKind::recover_field},
        // Geometry operations
        {"orient-grid", "orient-grid", "Reorder a surface grid and column ranges.", ToolKind::geometry},
        {"classify-predicates", "classify-predicates", "Classify CPU geometry predicates.", ToolKind::geometry},
        {"assemble-patches", "assemble-patches", "Assemble flattened mesh charts.", ToolKind::geometry},
        {"scroll-site", "scroll site", "Build a static scroll viewer site.", ToolKind::geometry},
        {"micrometre-mesh", "micrometre-mesh", "Scale mesh positions to micrometres.", ToolKind::geometry},
        {"mesh-ct-chunks", "mesh-ct-chunks", "List CT chunks intersecting mesh triangles.", ToolKind::geometry},
        {"choose-human-seed", "choose-human-seed", "Select an interior human seed.", ToolKind::geometry},
        {"save-cuts", "save-cuts", "Record chart cuts from face ownership.", ToolKind::geometry},
        {"materialize-predictions", "materialize-predictions", "Assemble supported probability tiles.", ToolKind::geometry},
        {"mesh-store", "mesh-store", "Join keyed mesh tiles into a verified store.", ToolKind::geometry},
        {"stream-triangles", "stream-triangles", "Export ordered XYZ batches from a mesh store.", ToolKind::geometry},
        {"build-ranges", "build-ranges", "Index supported extrema of field chunks.", ToolKind::geometry},
        {"query-ranges", "query-ranges", "Query indexed chunk bounds for a crop.", ToolKind::geometry},
        // Local scientific config-driven operations
        {"extract-sheet", "extract-sheet", "Extract a sheet-locked, fibre-aligned surface mesh and CT raster.", ToolKind::project_config},
        {"multi-turn", "multi-turn", "Run joint multi-turn maps, CT/HV tracking, CT surfaces, or hybrid fusion.", ToolKind::project_config},
        {"calibrate-spiral", "calibrate-spiral", "Calibrate spiral umbilicus, handedness and phase.", ToolKind::project_config},
        {"correct-field", "correct-field", "Apply spiral field correction.", ToolKind::project_config},
        {"export-spiral-crossings", "export-spiral-crossings", "Export spiral ray crossings.", ToolKind::project_config},
        {"export-uvw", "export-uvw", "Export UVW reference maps.", ToolKind::project_config},
        {"spiral-quality", "spiral-quality", "Evaluate spiral turn quality metrics.", ToolKind::project_config},
        {"audit-surface", "audit-surface", "Audit an extracted TIFXYZ surface against field and CT.", ToolKind::project_config},
        {"extract-range", "extract-range", "Extract an isosurface over a field level range.", ToolKind::project_config},
        {"join-ranges", "join-ranges", "Join extracted level range meshes.", ToolKind::project_config},
        {"cut-range", "cut-range", "Cut a level range mesh into pieces.", ToolKind::project_config},
        {"prepare-chart", "prepare-chart", "Prepare a mesh chart for flattening.", ToolKind::project_config},
        {"export-lasagna", "export-lasagna", "Export lasagna OME-Zarr layers.", ToolKind::project_config},
        {"tifxyz-guide", "tifxyz-guide", "Project a TIFXYZ guide surface.", ToolKind::project_config},
        {"field-topology", "field-topology", "Compute field topology charts.", ToolKind::project_config},
        {"split-charts", "split-charts", "Split a mesh into connected charts.", ToolKind::project_config},
        {"recover-chart", "recover-chart", "Recover a flattened chart checkpoint.", ToolKind::project_config},
        {"recover-tiles", "recover-tiles", "Recover tiled render exports.", ToolKind::project_config},
        {"solve-arrival", "solve-arrival", "Solve arrival times on a sheet domain.", ToolKind::project_config},
        {"query-uvw", "query-uvw", "Query UVW coordinates against a reference mesh.", ToolKind::project_config},
        {"split-afv", "split-afv", "Split an AFV fibre archive.", ToolKind::project_config},
        {"export-afv", "export-afv", "Export an AFV fibre archive.", ToolKind::project_config},
        {"split-fibres", "split-fibres", "Split fibre traces into partitions.", ToolKind::project_config},
        {"split-geometry", "split-geometry", "Split geometry definitions.", ToolKind::project_config},
        {"splice-turns", "splice-turns", "Splice consecutive spiral turns.", ToolKind::project_config},
    };
    return items;
}

std::string list_tools() {
    std::string result;
    for (const auto& tool : available_tools()) {
        if (!result.empty()) result += ',';
        result += tool.schema();
    }
    return R"({"tools":[)" + result + "]}";
}

std::string envelope(const std::string& id, const std::string& result) {
    return R"({"jsonrpc":"2.0","id":)" + id + "," + result + "}";
}

std::string error(const std::string& id, int code, const std::string& message) {
    return envelope(id, R"("error":{"code":)" + std::to_string(code)
                       + R"(,"message":)" + quote_json(message) + "}");
}

class Server {
    Local local_;
    std::string binary_;
    enum class Phase { start, initialized, ready } phase_ = Phase::start;

    std::string initialize(const Json& params) {
        static const Names versions{"2024-11-05","2025-03-26","2025-06-18","2025-11-25"};
        const auto& requested = params.at("protocolVersion").str();
        const auto version = versions.contains(requested) ? requested : "2025-11-25";
        phase_ = Phase::initialized;
        return R"({"protocolVersion":)" + quote_json(version)
             + R"(,"capabilities":{"tools":{}},"serverInfo":{"name":"sprezzatura","version":"1.0"}})";
    }

    std::string execute(const Json& params) const {
        const auto& name = params.at("name").str();
        const Json empty(Json::Object{});
        const auto& args = params.has("arguments") ? params.at("arguments") : empty;
        require(args.is_object(), "expected tool arguments");
        for (const auto& tool : available_tools()) if (tool.name == name) {
            std::string text;
            bool failed = false;
            try {
                text = parse_json(tool.call(args, local_, binary_)).dump();
            } catch (const std::exception& e) {
                failed = true;
                text = e.what();
            }
            return R"({"content":[{"type":"text","text":)" + quote_json(text)
                + R"(}],"isError":)" + (failed ? "true" : "false") + "}";
        }
        throw Error("unknown tool");
    }

public:
    Server(const Path& root, const std::string& binary) : local_(root), binary_(binary) {}

    std::string reply(std::string_view line) {
        Json request;
        try { request = parse_json(line); }
        catch (const std::exception&) { return error("null", -32700, "Parse error"); }
        std::string id = "null";
        try {
            if (request.at("jsonrpc").str() != "2.0") throw Error("invalid JSON-RPC version");
            const auto& method = request.at("method").str();
            if (!request.has("id")) {
                if (method == "notifications/initialized" && phase_ == Phase::initialized) phase_ = Phase::ready;
                return {}; // Notifications never execute tools.
            }
            const auto& identifier = request.at("id");
            if (!identifier.is_string()) (void)identifier.integer();
            id = identifier.dump();
            const Json empty(Json::Object{});
            const auto& params = request.has("params") ? request.at("params") : empty;
            require(params.is_object(), "expected params object");
            std::string result;
            if (method == "ping") result = "{}";
            else if (method == "initialize" && phase_ == Phase::start) result = initialize(params);
            else if (phase_ != Phase::ready) return error(id, -32600, "Initialize first");
            else if (method == "tools/list") result = list_tools();
            else if (method == "tools/call") result = execute(params);
            else return error(id, -32601, "Method not found");
            return envelope(id, R"("result":)" + result);
        } catch (const std::exception&) {
            return id == "null" ? error(id, -32600, "Invalid Request") : error(id, -32602, "Invalid params");
        }
    }
};

} // namespace

int workflow_mcp(const std::filesystem::path& sandbox, const std::string& binary_sha256) {
    Server server(sandbox, binary_sha256);
    constexpr std::size_t max_line = 1U << 20;
    std::vector<char> line(max_line + 1);
    for (;;) {
        std::cin.getline(line.data(), static_cast<std::streamsize>(line.size()));
        if (std::cin.bad()) throw std::runtime_error("MCP input failed");
        if (std::cin.eof() && !std::cin.gcount()) break;
        std::string reply;
        if (std::cin.fail()) {
            std::cin.clear();
            std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            reply = error("null", -32700, "Message too large");
        } else {
            const auto n = static_cast<std::size_t>(std::cin.gcount()) - (std::cin.eof() ? 0 : 1);
            reply = server.reply({line.data(), n});
        }
        if (!reply.empty() && !(std::cout << reply << '\n' << std::flush))
            throw std::runtime_error("MCP output failed");
    }
    return 0;
}
} // namespace wf::flow
