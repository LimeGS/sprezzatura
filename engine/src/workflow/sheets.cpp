#include "projection.hpp"
#include "sheet_pool.hpp"
#include "system_error.hpp"
#include "wf/sheets.hpp"
#include "wf/events.hpp"
#include "wf/prepared.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/render.hpp"
#include "wf/stitch.hpp"
#include "wf/slabs.hpp"

#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>

namespace wf::flow {
void initialize_workspace(const Recipe&,const RunOptions&);
std::string run_initialized(const Recipe&,const RunOptions&);
namespace {
namespace fs = std::filesystem;
using Object = Json::Object;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string("sheets: ") + message);
}

bool present(const Path& path) {
    return fs::exists(fs::symlink_status(path));
}

bool inside(const Path& candidate, const Path& parent) {
    auto relative = candidate.lexically_relative(parent);
    return !relative.empty() && *relative.begin() != "..";
}

struct Lease {
    int fd;
    explicit Lease(const Path& root)
        : fd(open(root.c_str(), O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC)) {
        wf::sys::require_io(fd >= 0, "expected private output directory");
        if (flock(fd, LOCK_EX|LOCK_NB)) {
            close(fd);
            throw std::runtime_error("sheets: output directory is busy");
        }
    }
    ~Lease() { close(fd); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
};

void sync(const Path& path) {
    int fd = open(path.c_str(), O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
    wf::sys::require_io(fd >= 0, "cannot open for sync",path);
    const int result = fsync(fd);
    wf::sys::require_io(!close(fd) && !result, "sync failed",path);
}

// Commit the batch identity before the first run and the terminal receipt
// only after every child succeeds. An interruption never publishes half a file.
using Producer = std::function<void(const Path&,Json::Object&)>;
Json publish(const Path& dir, const char* filename, Json data, const Producer& prepare={}) {
    auto tmp = (dir.parent_path() / ".sheets-XXXXXX").string();
    wf::sys::require_io(mkdtemp(tmp.data()), "cannot stage manifest");
    const Path stage(tmp);
    try {
        if (prepare) {
            auto doc=data.object();
            prepare(stage, doc);
            data=Json(std::move(doc));
        }
        const auto path = stage / filename;
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << data.dump() << '\n';
        out.close();
        require(read_json(path).dump() == data.dump(), "manifest readback differed");
        sync(path);
        sync(stage);
#ifdef __linux__
        wf::sys::require_io(!renameat2(AT_FDCWD, stage.c_str(), AT_FDCWD, dir.c_str(), RENAME_NOREPLACE),
                "cannot publish without replacing data");
#elif defined(__APPLE__)
        wf::sys::require_io(!renamex_np(stage.c_str(), dir.c_str(), RENAME_EXCL),
                "cannot publish without replacing data");
#else
        throw std::runtime_error("sheets: atomic publication unavailable");
#endif
    } catch (...) {
        std::error_code ec;
        fs::remove_all(stage, ec);
        throw;
    }
    sync(dir.parent_path());
    return data;
}

Json record(const Path& root, const char* filename) {
    auto path = root / filename;
    require(fs::is_directory(fs::symlink_status(root)) &&
            fs::is_regular_file(fs::symlink_status(path)) && fs::hard_link_count(path) == 1,
            "missing or linked manifest");
    return read_json(path);
}

Json advance(const Recipe& recipe, const RunOptions& o, bool sealed) {
    // Resume also binds the executable and source identities. Bind the
    // *expected* recipe here so a different valid sheet cannot be substituted.
    if (!present(o.output)) {
        require(!sealed, "missing workspace from finished batch");
        return parse_json(run(recipe, o));
    }
    require(record(o.output, "RUN.json").at("recipe_sha256").str() == recipe.digest &&
            record(o.output, "PLAN.json").dump() == parse_json(plan(recipe)).dump(),
            "workspace recipe changed or sheets exchanged");
    return parse_json(sealed ? verify(o) : resume(o));
}

Json pinned(const Path& path) {
    return Json(Object{{"path", Json(path.string())}, {"sha256", Json(artifact_hash(path))}});
}

std::string name(std::size_t index) {
    const auto digits = std::to_string(index);
    return "sheet-" + std::string(digits.size() < 4 ? 4-digits.size() : 0, '0') + digits;
}

void validate_layout(const Path& root, std::size_t count, bool sealed) {
    std::set<std::string> children;
    for (const auto& item : fs::directory_iterator(root)) {
        const auto key = item.path().filename().string();
        if (!key.starts_with("sheet-")) continue;
        require(fs::is_directory(item.symlink_status()), "invalid sheet workspace");
        children.insert(key);
    }
    require(children.size() <= count && (!sealed || children.size() == count),
            "unexpected number of sheet workspaces");
    if (!children.empty()) require(present(root/"source"), "sheet workspace without a source");
    for (std::size_t i = 0; i < children.size(); ++i)
        require(children.contains(name(i)), "non-contiguous sheet workspaces");
}

std::string paused(const std::string& workspace, const Json& progress, bool sealed) {
    require(!sealed, "finished batch contains an incomplete workspace");
    return R"({"status":"PAUSED","workspace":)" + quote_json(workspace)
        + R"(,"progress":)" + progress.dump() + "}";
}
} // namespace

void projection::validate_levels(const Json::List& levels) {
    require(!levels.empty() && levels.size() <= 32768, "expected 1 to 32768 explicit levels");
    bool ascending = true;
    double previous = 0;
    for (std::size_t i = 0; i < levels.size(); ++i) {
        const auto x = levels[i].number();
        require(std::isfinite(x), "nonfinite level");
        if (i == 1) ascending = x > previous;
        if (i) require(ascending ? x > previous : x < previous,
                       "levels must be strictly increasing or decreasing");
        previous = x;
    }
}

double projection::validate_stitch(const Recipe& checked,const Json& input,const Json::List& levels) {
    if (checked.surface.turn)
        for (const auto& level:levels) (void)turn_level(level.number(),*checked.surface.turn);
    double tolerance=0;
    if (input.has("stitch")) {
        const auto& spec=input.at("stitch");
        tolerance=spec.at("tolerance_um").number();
        const auto& s=checked.surface;
        require(spec.object().size()==1 && std::isfinite(tolerance) && tolerance>0 &&
                s.turn && s.spiral && !s.cut_tolerance && levels.size()>1,
                "stitch needs multiple open turns, spiral and positive tolerance_um");
        for (std::size_t i=1;i<levels.size();++i)
            require(std::abs(levels[i].number()-levels[i-1].number())==1,"nonconsecutive turns");
        const auto& p=*s.spiral;
        validate_cut_geometry(checked.shape,checked.geometry,*s.turn,p);
        require(p.columns>=20 && p.rows>=2 && p.columns<=65536/levels.size() &&
                p.rows<=16777216/(levels.size()*p.columns),"unsupported joined raster size");
    }
    return tolerance;
}

std::string run_sheets(const Path& config, const RunOptions& options) {
    require(!options.keep_sweeps,"sheet runs have no sweep retention");
    require(options.until.empty() && options.binary_sha256.size() == 64,
            "expected a full run and an executable identity");
    require(options.output.has_filename() && options.output.filename() != "." &&
            options.output.filename() != "..", "choose a batch directory");
    const auto root = fs::canonical(fs::absolute(options.output).parent_path()) / options.output.filename();
    const auto file = fs::canonical(config);
    const auto base = file.parent_path();
    const auto input_hash = file_hash(file);
    const auto input = read_json(file);
    require(input.at("schema").str() == "sprezzatura-native-v1" && input.has("ct") &&
            !input.has("mesh") && !input.has("tifxyz"), "expected a field or reconstruction with CT");
    require(input.at("grid").has("origin_xyz") && input.at("grid").has("spacing_xyz"),
            "explicit field origin and spacing required");
    const auto& surface = input.at("surface");
    require(!surface.has("level"), "surface.level conflicts with surface.levels");
    const auto& levels = surface.at("levels").array();
    projection::validate_levels(levels);

    // Validate every surface option before starting a possibly expensive solve.
    auto projection = surface.object();
    projection.erase("levels");
    projection["level"] = levels.front();
    auto request = input.object();
    request.erase("stitch");
    request["surface"] = Json(projection);
    auto checked = read_recipe(Json(request), base);
    const auto tolerance=projection::validate_stitch(checked,input,levels);
    request.erase("surface");
    if (!checked.needs_solve() || checked.target || checked.presence || checked.grad_mag || !checked.predictions.empty()) {
        request.erase("ct");
        request.erase("ct_grid");
    }
    const bool direct=checked.field && checked.surface.slab_cells;
    auto shared = direct ? checked : read_recipe(Json(std::move(request)), base);
    if (options.iterations)
        require(shared.persistent && *options.iterations <= wf::iteration_limit,
                "absolute iteration budget requires a CPU session within its limit");
    require(!inside(file,root), "configuration inside batch");
    for (const auto& [path, hash] : checked.inputs)
        require(!inside(root,path) && !inside(path,root), "input and output overlap");
    require(file_hash(file) == input_hash, "configuration changed while planning");

    const Json identity(Object{
        {"schema", Json(std::string("sprezzatura-sheets-v1"))},
        {"config_sha256", Json(input_hash)}, {"executable_sha256", Json(options.binary_sha256)},
        {"ct_sha256", Json(checked.ct.digest)},
        {"source_recipe_sha256", Json(shared.digest)}, {"first_recipe_sha256", Json(checked.digest)},
        {"levels", Json(levels)}
    });
    if (!present(root)) publish(root, "SHEETS.json", identity);
    Lease lease(root);
    require(record(root, "SHEETS.json").dump() == identity.dump(),
            "configuration, sources or executable changed");

    const auto terminal = root / "complete";
    const bool sealed = present(terminal);
    validate_layout(root, levels.size(), sealed);
    const auto expected = sealed ? record(terminal, "receipt.json") : Json{};
    RunOptions child = options;
    child.stop = [&] { return (options.stop && options.stop()) || present(root/"STOP"); };
    child.output = root / "source";
    const auto source = [&] {
        if (!direct) return advance(shared, child, sealed);
        const Json binding(Object{{"recipe_sha256",Json(checked.digest)},
                                  {"field_sha256",Json(checked.field.digest)},
                                  {"mask_sha256",Json(checked.mask.digest)}});
        if (!present(child.output) && !sealed) publish(child.output,"receipt.json",binding);
        require(record(child.output,"receipt.json").dump()==binding.dump(),"external field changed");
        return Json(Object{{"status",Json(std::string("COMPLETE"))},{"last_stage",Json(std::string("field"))},
                           {"receipt_sha256",Json(file_hash(child.output/"receipt.json"))}});
    }();
    if (source.at("status").str() != "COMPLETE") return paused("source", source, sealed);
    require(source.at("last_stage").str() == "field", "expected a shared field");
    child.iterations.reset();

    // Each child imports the same pinned field and support. No solver,
    // observation preparation or tile assembly is repeated per level.
    Object sheet;
    for (auto key : {"schema","frame","calibration","sheet_step","grid","ct","ct_grid"})
        if (input.has(key)) sheet.emplace(key, input.at(key));
    const auto field = child.output / "field/data";
    const auto field_file=direct ? checked.field.path : field/"field.npy";
    const auto mask_file=direct ? checked.mask.path : field/"observed.npy";
    const Path target_file=checked.surface.target ? checked.surface.target.path :
        (checked.surface.min_target_cosine && !direct ? (child.output/"prepare/data/target.npy") : Path{});
    sheet["field"] = pinned(field_file);
    if (!mask_file.empty()) sheet["mask"] = pinned(mask_file);
    if (checked.surface.min_target_cosine && !checked.surface.target && !direct)
        projection["target"] = pinned(target_file);
    if (input.has("map_grid") && !input.has("ct_grid")) {
        auto ct_grid=input.at("map_grid").object();
        ct_grid.erase("shape_zyx");
        sheet["ct_grid"]=Json(std::move(ct_grid));
    }
    const char* setting = std::getenv("SPREZZATURA_SHEET_WORKERS");
    const bool gpu = !checked.surface.cudss.empty();
    const auto concurrency = [&]() -> std::size_t {
        if (sealed || (setting && std::string_view(setting)=="1") || levels.size()==1) return 1;
        // Advisory working set for the grid, geometry and raster. Keep
        // half the free host budget for the CT, libraries and shared state.
        std::size_t bytes = 64;
        for (auto n : checked.shape) {
            if (n > std::numeric_limits<std::size_t>::max()/bytes) return 1;
            bytes *= n;
        }
        return host::sheet_workers(setting ? setting : "auto",host::inspect(),levels.size(),
            std::max<std::size_t>(bytes,256u<<20),gpu ? host::discover().devices.size() : levels.size());
    }();
    Json::List results(levels.size());
    std::vector<std::unique_ptr<Recipe>> recipes(levels.size());
    std::vector<unsigned char> fresh(levels.size());
    std::vector<std::string> pauses(levels.size());
    std::mutex stop_mutex;
    std::atomic<std::size_t> sheets_done{0};
    events::log_info("sheets", "extracting surface batch",
                     R"({"levels":)" + std::to_string(levels.size()) +
                     R"(,"concurrency":)" + std::to_string(concurrency) +
                     R"(,"stitch":)" + (tolerance > 0 ? "true" : "false") +
                     R"(,"sealed":)" + (sealed ? "true" : "false") + "}");
    auto prepare = [&](std::size_t i) {
        const auto workspace = name(i);
        auto task = child;
        task.output = root / workspace;
        projection["level"] = levels[i];
        sheet["surface"] = Json(projection);
        auto recipe = read_recipe(Json(sheet), base);
        require(recipe.ct.digest == checked.ct.digest && recipe.ct.path == checked.ct.path,
                "CT changed during batch");
        if (concurrency>1 && !sealed && !present(task.output)) {
            initialize_workspace(recipe,task);
            fresh[i] = 1;
        }
        recipes[i] = std::make_unique<Recipe>(std::move(recipe));
    };
    auto execute = [&](std::size_t i) {
        const auto workspace = name(i);
        auto task = child;
        task.output = root / workspace;
        task.stop = [&] { std::lock_guard lock(stop_mutex); return child.stop(); };
        const auto result = fresh[i] ? parse_json(run_initialized(*recipes[i],task)) :
                                       advance(*recipes[i],task,sealed);
        recipes[i].reset();
        if (result.at("status").str() != "COMPLETE") {
            pauses[i] = paused(workspace,result,sealed);
            return false;
        }
        require(result.at("last_stage").str() == "render", "expected a rendered sheet");
        results[i] = Json(Object{{"level", levels[i]}, {"workspace", Json(workspace)},
                                  {"receipt_sha256", result.at("receipt_sha256")}});
        const auto finished = sheets_done.fetch_add(1, std::memory_order_relaxed) + 1;
        events::progress("sheets", finished, levels.size());
        return true;
    };
    host::sheet_pool(levels.size(),concurrency,gpu && concurrency>1,prepare,execute);
    for (const auto& pause:pauses) if (!pause.empty()) return pause;
    confirm_sources(checked);
    require(file_hash(file) == input_hash, "configuration changed during batch");
    const Json report(Object{
        {"schema", Json(std::string("sprezzatura-sheets-receipt-v1"))},
        {"status", Json(std::string("COMPLETE"))},
        {"physical_review", Json(std::string("unassessed"))},
        {"manifest_sha256", Json(file_hash(root/"SHEETS.json"))},
        {"source_receipt_sha256", source.at("receipt_sha256")},
        {"sheets", Json(std::move(results))}
    });
    if (sealed) {
        auto observed=report.object();
        if (tolerance) {
            const auto product=terminal/"stitched";
            require(expected.at("stitched_sha256").str()==artifact_hash(product),
                    "stitched artifacts changed");
            verify_tifxyz(product/"tifxyz");
            const auto stats=record(product,"stitch.json");
            observed.emplace("stitched_sha256",expected.at("stitched_sha256"));
            observed.emplace("stitch",stats);
        }
        require(expected.dump()==Json(std::move(observed)).dump(),"finished batch receipt mismatch");
        return expected.dump();
    }
    if (!tolerance) return publish(terminal,"receipt.json",report).dump();
    struct StitchPaused {};
    try {
        return publish(terminal,"receipt.json",report,[&](const Path& stage,Object& doc) {
            std::vector<Grid> grids;
            std::vector<double> turns;
            for (std::size_t i=0;i<levels.size();++i) {
                if (child.stop()) throw StitchPaused{};
                const auto dir=root/name(i)/"flatten/data";
                grids.push_back({load_array(dir/"xyz.npy"),load_array(dir/"normals.npy"),
                                 load_array(dir/"mask.npy")});
                turns.push_back(levels[i].number());
            }
            const auto& s=checked.surface;
            const SlabGuardOptions guard{s.jump_guard_turns*std::abs(checked.sheet_step),
                                         target_file,s.min_target_cosine};
            Array res_field, res_mask;
            auto joined=[&] {
                if (s.slab_cells)
                    return stitch_turns(std::move(grids),turns,field_file,mask_file,checked.geometry,
                                        checked.sheet_step,*s.turn,*s.spiral,tolerance,guard);
                res_field=load_array(field_file);
                res_mask=mask_file.empty()?Array{}:load_array(mask_file);
                Array guarded=res_mask;
                if (guard.active()) {
                    const Array tgt=s.min_target_cosine
                        ? (checked.surface.target ? checked.surface.target.read() : load_array(target_file))
                        : Array{};
                    guarded=guard_surface_cells(res_field,res_mask,checked.geometry,guard.max_cell_span,
                                                tgt,guard.min_target_cosine);
                }
                return stitch_turns(std::move(grids),turns,res_field,guarded,checked.geometry,
                                    checked.sheet_step,*s.turn,*s.spiral,tolerance);
            }();
            std::optional<std::size_t> cleared;
            if (s.max_sheet_fraction>0)
                cleared=s.slab_cells
                    ? clear_render_offsets(joined.grid,field_file,mask_file,checked.geometry,
                                           checked.sheet_step,s.offsets_um,s.max_sheet_fraction,s.slab_cells)
                    : clear_render_offsets(joined.grid,res_field,res_mask,checked.geometry,
                                           checked.sheet_step,s.offsets_um,s.max_sheet_fraction);
            const auto product=stage/"stitched";
            require(fs::create_directory(product),"could not stage joined sheet");
            write_obj(product/"mesh.obj",joined.mesh);
            const auto target=product/"tifxyz";
            if (checked.ct.key.empty() && checked.ct.lo.empty())
                export_tifxyz(target,joined.grid,checked.ct_geometry,checked.ct.path,s.offsets_um);
            else export_tifxyz(target,joined.grid,checked.ct_geometry,checked.ct.read(),s.offsets_um);
            verify_tifxyz(target);
            auto integer=[](std::size_t i){ return Json(Json::Number{std::to_string(i)}); };
            Object stats_obj{{"recovered_nodes",integer(joined.recovered_nodes)},
                             {"seam_faces",integer(joined.seam_faces)},
                             {"vertices",integer(joined.mesh.vertices.size())},
                             {"faces",integer(joined.mesh.faces.size())}};
            if (cleared) stats_obj.emplace("cleared_pixels",integer(*cleared));
            Json stats(std::move(stats_obj));
            std::ofstream out(product/"stitch.json");
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out << stats.dump() << '\n';
            out.close();
            for (const auto& item:fs::recursive_directory_iterator(product)) sync(item.path());
            sync(product);
            doc.emplace("stitch",std::move(stats));
            doc.emplace("stitched_sha256",Json(artifact_hash(product)));
            confirm_sources(checked);
            require(file_hash(file)==input_hash,"configuration changed");
            if (child.stop()) throw StitchPaused{};
        }).dump();
    } catch (const StitchPaused&) {
        return paused("stitch",Json(Object{{"status",Json(std::string("PAUSED"))}}),false);
    }
}
} // namespace wf::flow
