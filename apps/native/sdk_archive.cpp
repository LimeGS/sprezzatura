#include "sdk_console.hpp"
#include "sdk_arrays.hpp"
#include "wf/checkpoint.h"
#include "wf/plan.h"
#include "wf/session.hpp"

#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/fs.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <system_error>

namespace sdk {
namespace {
namespace fs = std::filesystem;
using Path = fs::path;
using Index = std::int64_t;
using View = std::string_view;
using Error = std::runtime_error;
constexpr auto schema = "sprezzatura-block-migration-v1";
constexpr std::size_t json_limit = 16 << 20;

void require(bool ok, const char* message) {
    if (!ok) throw Error(message);
}

void checked(int result, const char* action) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), action);
}

bool hex(View s) {
    return !s.empty() && s.find_first_not_of("0123456789abcdef") == View::npos;
}

bool digest(View s) { return s.size() == 64 && hex(s); }

struct File {
    int fd;
    explicit File(const Path& path, int flags = O_RDONLY)
        : fd(open(path.c_str(), flags | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600)) {
        checked(fd, "open checkpoint member");
    }
    ~File() { close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    struct stat info() const {
        struct stat s{};
        checked(fstat(fd, &s), "stat checkpoint member");
        require(S_ISREG(s.st_mode) && s.st_size >= 0, "checkpoint member must be a regular file");
        return s;
    }
    void sync() const { checked(fsync(fd), "sync checkpoint"); }
    std::size_t read_some(char* buffer, std::size_t size) const {
        ssize_t n;
        do {
            n = read(fd, buffer, std::min<std::size_t>(size, 1 << 20));
        } while (n < 0 && errno == EINTR);
        if (n < 0) checked(-1, "read checkpoint member");
        return static_cast<std::size_t>(n);
    }
    void write_all(View raw) const {
        while (!raw.empty()) {
            const auto n = write(fd, raw.data(), std::min<std::size_t>(raw.size(), 1 << 20));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) checked(-1, "write checkpoint member");
            require(n != 0, "short checkpoint write");
            raw.remove_prefix(static_cast<std::size_t>(n));
        }
    }
};

std::string load(const Path& path, std::size_t limit = json_limit, bool exact = false) {
    File file(path);
    const auto size = static_cast<std::size_t>(file.info().st_size);
    require(size <= limit && (!exact || size == limit), "checkpoint member size differs");
    std::string raw(size, '\0');
    for (std::size_t pos = 0; pos < size;) {
        const auto n = file.read_some(raw.data() + pos, size - pos);
        require(n != 0, "short checkpoint member");
        pos += n;
    }
    char extra;
    require(!file.read_some(&extra, 1), "checkpoint member grew");
    return raw;
}

void save(const Path& path, View raw) {
    File file(path, O_WRONLY | O_CREAT | O_EXCL);
    file.write_all(raw);
    file.sync();
}

bool present(const Path& path) { return fs::exists(fs::symlink_status(path)); }

struct Lease {
    Path writer, supervisor;
    std::optional<File> first, second;
    explicit Lease(const Path& root)
        : writer(root / ".writer.lock"), supervisor(root / ".supervisor.lock") {
        auto lock = [](File& file) {
            file.info();
            require(flock(file.fd, LOCK_SH | LOCK_NB) == 0, "checkpoint is in use");
        };
        if (present(supervisor)) lock(first.emplace(supervisor));
        lock(second.emplace(writer));
        check();
    }
    void check() const {
        auto same = [](const File& file, const Path& path) {
            struct stat entry{};
            const auto held = file.info();
            return lstat(path.c_str(), &entry) == 0 && entry.st_dev == held.st_dev && entry.st_ino == held.st_ino;
        };
        require(same(*second, writer) && (first ? same(*first, supervisor) : !present(supervisor)),
                "checkpoint lock changed");
    }
};

struct Stage {
    Path path;
    explicit Stage(const Path& parent, bool archive) {
        auto name = (parent / (archive ? ".archive-XXXXXX" : ".rollback-XXXXXX")).string();
        if (!mkdtemp(name.data())) checked(-1, "stage checkpoint");
        path = name;
    }
    ~Stage() {
        std::error_code ignored;
        if (!path.empty()) fs::remove_all(path, ignored);
    }
    void publish(const Path& target, const Lease& lease) {
        File(path, O_DIRECTORY).sync();
        File parent(target.parent_path(), O_DIRECTORY);
        checked(flock(parent.fd, LOCK_EX | LOCK_NB), "lock checkpoint parent");
        require(!present(target), "checkpoint destination exists");
        lease.check();
#ifdef __linux__
        if (syscall(SYS_renameat2, AT_FDCWD, path.c_str(), AT_FDCWD, target.c_str(), RENAME_NOREPLACE) < 0)
            checked(-1, "publish checkpoint");
#elif defined(__APPLE__)
        checked(renamex_np(path.c_str(), target.c_str(), RENAME_EXCL), "publish checkpoint");
#else
        checked(rename(path.c_str(), target.c_str()), "publish checkpoint");
#endif
        path.clear();
        parent.sync();
    }
};

void coarse_file(const Path& root, const Path& dest, const std::string& name, const std::string& pin) {
    require(digest(pin), "invalid coarse digest");
    File src(root / name);
    src.info();
    File dst(dest / name, O_CREAT | O_EXCL | O_RDWR);
    std::array<char, 65536> buffer{};
    while (auto n = src.read_some(buffer.data(), buffer.size())) dst.write_all({buffer.data(), n});
    dst.sync();
    require(lseek(dst.fd, 0, SEEK_SET) == 0, "cannot rewind coarse file");
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "coarse digest unavailable");
    while (auto n = dst.read_some(buffer.data(), buffer.size()))
        require(EVP_DigestUpdate(ctx.get(), buffer.data(), n) == 1, "cannot hash coarse file");
    unsigned char hash[32]{};
    require(EVP_DigestFinal_ex(ctx.get(), hash, nullptr) == 1, "cannot hash coarse file");
    constexpr View digits = "0123456789abcdef";
    std::string actual;
    for (auto b : hash) {
        actual += digits[b >> 4];
        actual += digits[b & 15];
    }
    require(actual == pin, "coarse digest differs");
}

void coarse(const Path& root, const Path& dest, const Json& progress) {
    if (progress.has("coarse_operator"))
        coarse_file(root, dest, "COARSE_OPERATOR.npz", progress.at("coarse_operator").at("sha256").str());
    if (!progress.has("coarse")) return;
    const auto& state = progress.at("coarse");
    const auto& pin = state.at("correction_sha256").str();
    std::string name = "COARSE_CORRECTION.npy";
    require(progress.has("coarse_operator"), "missing coarse operator");
    if (state.has("correction_file")) {
        name = "COARSE_CORRECTION." + pin + ".npy";
        require(state.at("correction_file").str() == name, "invalid coarse correction generation");
    }
    coarse_file(root, dest, name, pin);
}

// Identity distinguishes JSON integers from floats; calibration compares values.
bool equal(const Json& a, const Json& b, bool identity) {
    if (a.is_object() && b.is_object()) {
        if (a.object().size() != b.object().size()) return false;
        for (const auto& [key, value] : a.object())
            if (!b.has(key) || !equal(value, b.at(key), identity)) return false;
        return true;
    }
    if (a.is_array() && b.is_array()) {
        return std::equal(a.array().begin(), a.array().end(), b.array().begin(), b.array().end(),
                          [identity](const Json& x, const Json& y) { return equal(x, y, identity); });
    }
    if (a.is_number() && b.is_number()) {
        const auto x = a.dump(), y = b.dump();
        const bool ix = x.find_first_of(".eE") == View::npos, iy = y.find_first_of(".eE") == View::npos;
        if (ix && iy) return x == y || ((x == "-0" || x == "0") && (y == "-0" || y == "0"));
        if (identity && ix != iy) return false;
        if (ix != iy) {
            const auto f = (ix ? b : a).number();
            return f >= -0x1p63 && f < 0x1p63 && std::trunc(f) == f
                   && static_cast<Index>(f) == (ix ? a : b).integer();
        }
        return a.number() == b.number() && (!identity || std::signbit(a.number()) == std::signbit(b.number()));
    }
    return a.dump() == b.dump();
}

void conflicts(const Json& record, const Json::Object& geometry) {
    for (const auto& [key, value] : record.object()) {
        auto it = geometry.find(key == "shape" ? "shape_zyx" : key);
        require(it == geometry.end() || equal(value, it->second, false), "conflicting checkpoint geometry");
        if (key == "identity" || key == "grid" || key == "geometry" || key == "source_identity")
            conflicts(value, geometry);
    }
}

Shape geometry(const Json& manifest, const Json& run, Index chunk) {
    const auto& id = manifest.at("identity");
    const auto& source = id.at("source_identity");
    require(equal(run.at("identity"), source, true), "run identity differs");
    auto grid = source.at("grid").object();
    for (auto key : {"frame", "voxel_um", "sheet_step"}) grid[key] = source.at(key);
    require(id.at("schema").str() == "winding-block-solve-v1" && !grid.at("frame").str().empty()
            && id.at("chunk").integer() == chunk && chunk > 0 && grid.contains("shape_zyx")
            && equal(id.at("shape"), manifest.at("shape"), true), "inconsistent checkpoint geometry");
    for (auto key : {"origin_xyz", "spacing_xyz"}) {
        const auto& values = grid.at(key).array();
        require(values.size() == 3, "invalid checkpoint calibration");
        for (const auto& x : values)
            require(std::isfinite(x.number()) && (View(key) == "origin_xyz" || x.number() > 0),
                    "invalid checkpoint calibration");
    }
    require(grid.at("voxel_um").number() > 0 && grid.at("sheet_step").number() > 0,
            "invalid checkpoint calibration");
    conflicts(manifest, grid);
    conflicts(run, grid);
    const auto& dims = manifest.at("shape").array();
    require(dims.size() == 3, "invalid checkpoint shape");
    Shape shape{};
    Index count = 1;
    for (std::size_t d = 0; d < 3; ++d) {
        shape[d] = dims[d].integer();
        require(shape[d] > 0 && shape[d] <= INT64_MAX / count, "invalid checkpoint shape");
        count *= shape[d];
    }
    return shape;
}

Index traversal(const Json& manifest, const Shape& shape, Index chunk, const Shape& grid,
                Index cells, bool partial, const std::optional<std::string>& order) {
    require(cells <= 1 << 20, "checkpoint inventory exceeds traversal limit");
    const auto& id = manifest.at("identity");
    const auto& progress = manifest.at("progress");
    const auto total = static_cast<std::size_t>(cells);
    std::vector<Index> keys;
    auto matches = [&] {
        return wf::sha256({reinterpret_cast<const char*>(keys.data()), keys.size() * sizeof(Index)})
               == id.at("order_sha256").str();
    };
    if (order) keys = decode_order(load(*order, 10012 + total * 24), total);
    else {
        require(!partial, "partial checkpoint inventory requires the original order");
        keys.reserve(3 * total);
        for (Index z = 0; z < grid[0]; ++z)
            for (Index y = 0; y < grid[1]; ++y)
                for (Index x = 0; x < grid[2]; ++x) keys.insert(keys.end(), {z, y, x});
        if (!matches())
            for (std::size_t i = 0; i < total / 2; ++i)
                for (std::size_t d = 0; d < 3; ++d) std::swap(keys[3*i+d], keys[3*(total-1-i)+d]);
    }
    require(matches(), "checkpoint inventory requires the original order");
    const auto colours = id.has("colours") ? id.at("colours").integer() : 0;
    require(colours == 0 || colours == 8, "invalid colour setting");
    const auto blocks = static_cast<Index>(keys.size() / 3);
    std::vector<Index> ordered(keys.size()), visit(total);
    wf_plan_v1* raw = nullptr;
    char error[256]{};
    if (wf_plan_create_v1(shape.data(), chunk, id.at("halo").integer(), keys.data(), blocks,
                          partial, static_cast<int>(colours), ordered.data(), visit.data(), total, &raw, error))
        throw Error(error);
    std::unique_ptr<wf_plan_v1, decltype(&wf_plan_destroy_v1)> plan(raw, wf_plan_destroy_v1);
    const auto sweep = progress.at("sweep").integer(), cursor = progress.at("next_block").integer();
    if (wf_plan_cursor_v1(raw, id.at("sweeps").integer(), sweep, cursor, error)) throw Error(error);
    const auto visited = static_cast<std::size_t>(sweep == 1 ? cursor : blocks);
    for (std::size_t i = 0; i < visited; ++i) {
        const auto* k = ordered.data() + 3*i;
        const auto label = std::to_string(k[0]) + "-" + std::to_string(k[1]) + "-" + std::to_string(k[2]);
        require(manifest.at("chunks").has(label), "checkpoint inventory differs from visit order");
    }
    return blocks;
}

void inventory(const Json& manifest, const Shape& shape, Index chunk, const std::optional<std::string>& order) {
    const auto& p = manifest.at("progress");
    const auto& id = manifest.at("identity");
    if (!p.has("next_block") && !p.has("completed_sweeps") && !id.has("order_sha256")) return;
    Shape grid{};
    Index total = 1;
    for (std::size_t d = 0; d < 3; ++d) {
        grid[d] = (shape[d] - 1) / chunk + 1;
        total *= grid[d];
    }
    const auto sweep = p.has("sweep") ? p.at("sweep").integer() : 1;
    const auto cursor = p.has("next_block") ? p.at("next_block").integer() : 0;
    const bool partial = id.has("order_scope") && id.at("order_scope").str() == "partial";
    require(sweep >= 1 && cursor >= 0 && cursor <= total, "inconsistent checkpoint inventory");
    if (id.has("sweeps"))
        require(sweep <= id.at("sweeps").integer(), "checkpoint cursor exceeds run budget");
    const auto colours = id.has("colours") ? id.at("colours").integer() : 0;
    require(colours == 0 || colours == 8, "invalid colour setting");
    if (order || partial || ((sweep == 1 || colours) && cursor && cursor != total))
        total = traversal(manifest, shape, chunk, grid, total, partial, order);
    Index completed = 0;
    if (p.has("completed_sweeps"))
        for (const auto& record : p.at("completed_sweeps").array())
            require(record.at("sweep").integer() == ++completed && record.at("cores").integer() == total,
                    "invalid checkpoint sweep history");
    require(cursor <= total && completed == sweep - (cursor < total)
            && manifest.at("chunks").object().size() == static_cast<std::size_t>(sweep == 1 ? cursor : total),
            "inconsistent checkpoint inventory");
}

Shape dimensions(View label, View name, const Shape& shape, Index chunk) {
    constexpr auto invalid = "invalid generation path";
    require(name.starts_with(label), invalid);
    name.remove_prefix(label.size());
    require(name.size() > 6 && name.starts_with(".g") && name.ends_with(".npz")
            && hex(name.substr(2, name.size() - 6)), invalid);
    Shape dims{};
    for (std::size_t d = 0; d < 3; ++d) {
        Index k{};
        const auto [end, ec] = std::from_chars(label.data(), label.data() + label.size(), k);
        require(ec == std::errc{} && label.front() >= '0' && label.front() <= '9'
                && (label.front() != '0' || end == label.data() + 1) && k <= (shape[d] - 1) / chunk, invalid);
        dims[d] = std::min(chunk, shape[d] - k * chunk);
        label.remove_prefix(static_cast<std::size_t>(end - label.data()));
        if (d < 2) {
            require(label.starts_with('-'), invalid);
            label.remove_prefix(1);
        }
    }
    require(label.empty(), invalid);
    return dims;
}

void copy_generation(const Path& root, const Path& dest, const std::string& snapshot,
                     const std::string& run, const std::optional<std::string>& order) {
    const auto manifest = wf::flow::parse_json(snapshot);
    const auto chunk = manifest.at("chunk").integer();
    const auto shape = geometry(manifest, wf::flow::parse_json(run), chunk);
    const auto& chunks = manifest.at("chunks").object();
    inventory(manifest, shape, chunk, order);
    coarse(root, dest, manifest.at("progress"));
    save(dest / "RUN.json", run);
    save(dest / "CHECKPOINT.json", snapshot);
    // Only the private copy gets a writer. All source descriptors are read-only.
    wf_checkpoint_writer_v1* writer = nullptr;
    char error[256]{};
    if (wf_checkpoint_open_v1(dest.c_str(), 1, &writer, error)) throw Error(error);
    std::unique_ptr<wf_checkpoint_writer_v1, decltype(&wf_checkpoint_close_v1)> guard(writer, wf_checkpoint_close_v1);
    auto readback = [&](const char* name, const char* pin, const std::size_t* expected, auto inspect) {
        void* bytes = nullptr;
        std::size_t length{};
        if (wf_checkpoint_read_v1(writer, name, pin, expected, &bytes, &length, error)) throw Error(error);
        std::unique_ptr<void, decltype(&wf_checkpoint_free_v1)> owner(bytes, wf_checkpoint_free_v1);
        inspect(View(static_cast<const char*>(bytes), length));
    };
    for (const auto& [label, entry] : chunks) {
        const auto& name = entry.at("path").str();
        const auto dims = dimensions(label, name, shape, chunk);
        const auto count = static_cast<std::size_t>(dims[0] * dims[1] * dims[2]);
        const auto size = entry.at("bytes").size_value();
        const auto& pin = entry.at("sha256").str();
        require(size && (count > (SIZE_MAX - 65536) / 9 || size <= 9 * count + 65536)
                && entry.at("quantization_max").number() >= 0 && digest(pin), "invalid checkpoint chunk record");
        {
            const auto raw = load(root / name, size, true);
            require(wf::sha256(raw) == pin, "source chunk digest differs");
            save(dest / name, raw);
        }
        readback(name.c_str(), pin.c_str(), &size, [&](View raw) { validate_chunk(raw, dims); });
    }
    readback("CHECKPOINT.json", nullptr, nullptr, [&](View raw) {
        require(raw == snapshot && load(dest / "RUN.json") == run, "copied generation metadata differs");
    });
    guard.reset();
    require(load(root / "CHECKPOINT.json") == snapshot && load(root / "RUN.json") == run,
            "source generation changed");
    File(dest, O_DIRECTORY).sync();
}
} // namespace

Json transfer_generation(const Options& args) {
    const bool archive = args.command == "archive";
    require(digest(args.checkpoint.value()) && (args.run ? !args.trust && digest(*args.run) : !archive && args.trust),
            "expected independent checkpoint and run digests");
    Path source(args.paths.at(0)), target(args.paths.at(1));
    while (!source.empty() && source != source.root_path() && (source.filename().empty() || source.filename() == "."))
        source = source.parent_path();
    require(fs::is_directory(fs::symlink_status(source)), "expected a local checkpoint directory");
    require(!target.empty() && !present(target), "checkpoint destination exists");
    source = fs::canonical(source);
    target = fs::weakly_canonical(fs::absolute(target));
    if (target.filename().empty()) target = target.parent_path();
    const auto relative = target.lexically_relative(source);
    require(!relative.empty() && *relative.begin() == ".." && !present(target),
            "source and destination must be disjoint");
    fs::create_directories(target.parent_path());
    const auto root = archive ? source : source / "rollback";
    require(fs::is_directory(fs::symlink_status(root)), "expected a private rollback directory");
    Lease lease(root);
    const auto snapshot = load(root / "CHECKPOINT.json"), run = load(root / "RUN.json");
    const auto run_pin = wf::sha256(run);
    require(wf::sha256(snapshot) == *args.checkpoint && (!args.run || *args.run == run_pin),
            archive ? "archive digest differs" : "rollback digest or run identity differs");
    Json pins(Json::Object{{"checkpoint_sha256", Json(*args.checkpoint)}, {"run_sha256", Json(run_pin)}});
    Json report(Json::Object{{"schema", Json(std::string(schema))}, {"mode", Json(std::string("archive-only"))},
                             {"source", pins}});
    if (!archive) {
        const auto old = wf::flow::parse_json(load(source / "MIGRATION.json"));
        require(old.at("schema").str() == schema && old.at("source").at("checkpoint_sha256").str() == *args.checkpoint
                && old.at("source").at("run_sha256").str() == run_pin
                && (!old.has("mode") || (!args.trust && old.at("mode").str() == "archive-only")),
                "rollback digest or run identity differs");
    }
    Stage stage(target.parent_path(), archive);
    const auto dest = archive ? stage.path / "rollback" : stage.path;
    if (archive) checked(mkdir(dest.c_str(), 0700), "create private rollback directory");
    copy_generation(root, dest, snapshot, run, args.order);
    if (archive) save(stage.path / "MIGRATION.json", report.dump());
    stage.publish(target, lease);
    return archive ? report : pins;
}
} // namespace sdk
