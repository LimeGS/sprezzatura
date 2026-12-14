#include "wf/sheets.hpp"
#include "wf/prepared.hpp"

#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>

namespace wf::flow {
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
        require(fd >= 0, "expected private output directory");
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
    require(fd >= 0, "cannot open for sync");
    const int result = fsync(fd);
    require(!close(fd) && !result, "sync failed");
}

// Commit the batch identity before the first run and the terminal receipt
// only after every child succeeds. An interruption never publishes half a file.
void publish(const Path& dir, const char* filename, const Json& data) {
    auto tmp = (dir.parent_path() / ".sheets-XXXXXX").string();
    require(mkdtemp(tmp.data()), "cannot stage manifest");
    const Path stage(tmp);
    try {
        const auto path = stage / filename;
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << data.dump() << '\n';
        out.close();
        require(read_json(path).dump() == data.dump(), "manifest readback differed");
        sync(path);
        sync(stage);
#ifdef __linux__
        require(!renameat2(AT_FDCWD, stage.c_str(), AT_FDCWD, dir.c_str(), RENAME_NOREPLACE),
                "cannot publish without replacing data");
#elif defined(__APPLE__)
        require(!renamex_np(stage.c_str(), dir.c_str(), RENAME_EXCL),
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
    return Json(Object{{"path", Json(path.string())}, {"sha256", Json(file_hash(path))}});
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

void validate_levels(const Json::List& levels) {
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

std::string paused(const std::string& workspace, const Json& progress, bool sealed) {
    require(!sealed, "finished batch contains an incomplete workspace");
    return R"({"status":"PAUSED","workspace":)" + quote_json(workspace)
        + R"(,"progress":)" + progress.dump() + "}";
}
} // namespace

std::string run_sheets(const Path& config, const RunOptions& options) {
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
    require(!surface.has("level"), "supply surface.levels only");
    const auto& levels = surface.at("levels").array();
    validate_levels(levels);

    // Validate every surface option before starting a possibly expensive solve.
    auto projection = surface.object();
    projection.erase("levels");
    projection["level"] = levels.front();
    auto request = input.object();
    request["surface"] = Json(projection);
    auto checked = read_recipe(Json(request), base);
    request.erase("surface");
    if (!checked.needs_solve() || checked.target || !checked.predictions.empty()) {
        request.erase("ct");
        request.erase("ct_grid");
    }
    auto shared = read_recipe(Json(std::move(request)), base);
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
    const auto source = advance(shared, child, sealed);
    if (source.at("status").str() != "COMPLETE") return paused("source", source, sealed);
    require(source.at("last_stage").str() == "field", "expected a shared field");
    child.iterations.reset();

    // Each child imports the same pinned field and support. No solver,
    // observation preparation or tile assembly is repeated per level.
    Object sheet;
    for (auto key : {"schema","frame","calibration","sheet_step","grid","ct","ct_grid"})
        if (input.has(key)) sheet.emplace(key, input.at(key));
    const auto field = child.output / "field/data";
    sheet["field"] = pinned(field/"field.npy");
    sheet["mask"] = pinned(field/"observed.npy");
    Json::List results;
    for (std::size_t i = 0; i < levels.size(); ++i) {
        const auto workspace = name(i);
        child.output = root / workspace;
        projection["level"] = levels[i];
        sheet["surface"] = Json(projection);
        auto recipe = read_recipe(Json(sheet), base);
        require(recipe.ct.digest == checked.ct.digest && recipe.ct.path == checked.ct.path,
                "CT changed during batch");
        const auto result = advance(recipe, child, sealed);
        if (result.at("status").str() != "COMPLETE") return paused(workspace, result, sealed);
        require(result.at("last_stage").str() == "render", "expected a rendered sheet");
        results.emplace_back(Object{{"level", levels[i]}, {"workspace", Json(workspace)},
                                    {"receipt_sha256", result.at("receipt_sha256")}});
    }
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
    if (!sealed) publish(terminal, "receipt.json", report);
    else require(expected.dump() == report.dump(), "finished batch receipt mismatch");
    return report.dump();
}
} // namespace wf::flow
