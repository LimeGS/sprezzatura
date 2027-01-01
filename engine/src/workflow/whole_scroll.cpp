#include "wf/whole_scroll.hpp"

#include "wf/arrays.hpp"
#include "wf/events.hpp"
#include "wf/json.hpp"
#include "wf/render.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/surface_audit.hpp"
#include "wf/winding_stream.hpp"
#include "transactions.hpp"
#include "winding_pages.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <poll.h>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using Object = Json::Object;
using List = Json::List;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("whole-scroll: " + message);
}

bool valid_sha256(std::string_view text) {
    return text.size() == 64 &&
           text.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

bool valid_devices_csv(std::string_view csv) {
    if (csv.empty()) return false;
    std::size_t start = 0;
    for (;;) {
        const std::size_t comma = csv.find(',', start);
        const std::string_view tok =
            (comma == std::string_view::npos) ? csv.substr(start) : csv.substr(start, comma - start);
        if (tok.empty()) return false;
        for (char c : tok) {
            if (c < '0' || c > '9') return false;
        }
        unsigned long ord = 0;
        const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), ord);
        if (ec != std::errc{} || ptr != tok.data() + tok.size() || ord > 1024UL) return false;
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return true;
}

std::string trim_ascii(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

double parse_finite_double(const std::string& raw, const char* label) {
    const std::string trimmed = trim_ascii(raw);
    require(!trimmed.empty(), std::string("empty numeric value for ") + label);
    char* end = nullptr;
    errno = 0;
    const double val = std::strtod(trimmed.c_str(), &end);
    require(errno == 0 && end == trimmed.c_str() + trimmed.size() && std::isfinite(val),
            std::string("invalid number for ") + label + ": " + raw);
    return val;
}

std::size_t parse_positive_auto_count(std::string_view spec) {
    require(!spec.empty() && spec.front() >= '1' && spec.front() <= '9',
            "invalid auto:N spec");
    for (char c : spec) {
        require(c >= '0' && c <= '9', "invalid auto:N spec");
    }
    std::size_t count = 0;
    const auto [ptr, ec] = std::from_chars(spec.data(), spec.data() + spec.size(), count);
    require(ec == std::errc{} && ptr == spec.data() + spec.size() && count >= 1 && count <= 10000,
            "invalid auto:N spec");
    return count;
}

std::string format_double(double v) {
    require(std::isfinite(v), "nonfinite numeric value");
    char buf[64]{};
    const auto res = std::to_chars(buf, buf + sizeof buf, v);
    require(res.ec == std::errc{}, "cannot format numeric value");
    return std::string(buf, static_cast<std::size_t>(res.ptr - buf));
}

Json num(double v) {
    return Json(Json::Number{format_double(v)});
}

Json whole(std::size_t v) {
    return Json(Json::Number{std::to_string(v)});
}

Json vec3_json(const Vec& v) {
    return Json(List{num(v[0]), num(v[1]), num(v[2])});
}

Json shape_json(const std::vector<std::size_t>& s) {
    List out;
    out.reserve(s.size());
    for (std::size_t d : s) out.push_back(whole(d));
    return Json(std::move(out));
}

Json shape3_json(std::size_t z, std::size_t y, std::size_t x) {
    return Json(List{whole(z), whole(y), whole(x)});
}

void atomic_write_json(const Path& path, const Json& doc) {
    const Path parent = path.parent_path();
    fs::create_directories(parent);
    const Path tmp = parent / ("." + path.filename().string() + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << doc.dump() << '\n';
    }
    transaction::sync_path(tmp);
    fs::rename(tmp, path);
    transaction::sync_path(parent);
}

bool contains_path(const Path& parent, const Path& child) {
    const auto rel = child.lexically_relative(parent);
    return !rel.empty() && *rel.begin() != "..";
}

void require_named_output(const Path& output) {
    require(!output.empty() && output.has_filename() &&
            output.filename() != "." && output.filename() != "..",
            "expected a named output directory");
}

Path require_executable(const Path& p, const char* label) {
    require(!p.empty(), std::string("missing ") + label);
    std::error_code ec;
    const Path abs = fs::canonical(p, ec);
    require(!ec && fs::is_regular_file(abs, ec) && ::access(abs.c_str(), X_OK) == 0,
            std::string("missing or non-executable ") + label + ": " + p.string());
    return abs;
}

Path require_existing_file(const Path& p, const char* label) {
    require(!p.empty(), std::string("missing ") + label);
    std::error_code ec;
    const Path abs = fs::canonical(p, ec);
    require(!ec && fs::is_regular_file(abs, ec),
            std::string("missing ") + label + ": " + p.string());
    return abs;
}

Path require_existing_path(const Path& p, const char* label) {
    require(!p.empty(), std::string("missing ") + label);
    std::error_code ec;
    const Path abs = fs::canonical(p, ec);
    require(!ec, std::string("missing ") + label + ": " + p.string());
    return abs;
}

std::string resolve_checkpoint_sha256(const std::string& opt_pin, const std::string& run_pin) {
    std::string pin = opt_pin;
    if (pin.empty()) pin = run_pin;
    if (pin.empty()) {
        if (const char* env = std::getenv("SPREZZATURA_NN_CHECKPOINT_SHA256"); env && *env) {
            pin = env;
        }
    }
    require(!pin.empty(),
            "checkpoint-sha256 (or SPREZZATURA_NN_CHECKPOINT_SHA256) is required with --plan");
    require(valid_sha256(pin), "invalid 64-hex checkpoint SHA-256: " + pin);
    return pin;
}

std::string prefix_cuda_devices(const std::string& csv) {
    std::string out;
    std::size_t start = 0;
    for (;;) {
        const std::size_t comma = csv.find(',', start);
        const std::string tok = (comma == std::string::npos) ? csv.substr(start) : csv.substr(start, comma - start);
        if (!out.empty()) out += ',';
        out += "cuda:";
        out += tok;
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

std::string tail_text(const std::string& text, std::size_t limit) {
    if (text.size() <= limit) return text;
    return text.substr(text.size() - limit);
}

void run_cuda_solver(const Path& exe, const std::vector<std::string>& args,
                     const std::function<bool()>& stop) {
    constexpr std::size_t kMaxCaptureBytes = 1024ULL * 1024ULL;
    int pipefd[2]{-1, -1};
#if defined(__linux__)
    require(::pipe2(pipefd, O_CLOEXEC) == 0, "pipe2() failed for CUDA solver");
#else
    require(::pipe(pipefd) == 0, "pipe() failed for CUDA solver");
    (void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);
#endif
    const int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) (void)::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    std::string exe_s = exe.string();
    std::vector<std::string> owned;
    owned.reserve(args.size() + 1);
    owned.push_back(exe_s);
    for (const auto& a : args) owned.push_back(a);
    std::vector<char*> argv;
    argv.reserve(owned.size() + 1);
    for (auto& s : owned) argv.push_back(s.data());
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    int rc = ::posix_spawn_file_actions_init(&actions);
    if (rc != 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        throw std::runtime_error("whole-scroll: posix_spawn_file_actions_init() failed");
    }
    pid_t pid = -1;
    if (!rc && pipefd[1] != STDOUT_FILENO) rc = ::posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    if (!rc && pipefd[1] != STDERR_FILENO) rc = ::posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
    if (!rc && pipefd[1] != STDOUT_FILENO && pipefd[1] != STDERR_FILENO) {
        rc = ::posix_spawn_file_actions_addclose(&actions, pipefd[1]);
    }
    if (!rc && pipefd[0] != STDIN_FILENO) rc = ::posix_spawn_file_actions_addclose(&actions, pipefd[0]);
    if (!rc) rc = ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (!rc) rc = ::posix_spawn(&pid, exe_s.c_str(), &actions, nullptr, argv.data(), environ);
    ::posix_spawn_file_actions_destroy(&actions);
    ::close(pipefd[1]);
    if (rc != 0) {
        ::close(pipefd[0]);
        throw std::runtime_error("whole-scroll: posix_spawn() failed for " + exe_s);
    }

    std::string output;
    std::string pending;
    char buf[4096];
    bool eof = false;
    bool cancelled = false;

    const auto flush_lines = [&](bool final_chunk) {
        std::size_t pos = 0;
        while (pos < pending.size()) {
            const std::size_t nl = pending.find('\n', pos);
            if (nl == std::string::npos) break;
            if (nl > pos) events::log_subprocess_line("whole-scroll.cuda", pending.substr(pos, nl - pos), false);
            pos = nl + 1;
        }
        if (pos > 0) pending.erase(0, pos);
        if (final_chunk && !pending.empty()) {
            events::log_subprocess_line("whole-scroll.cuda", pending, false);
            pending.clear();
        }
    };

    while (!eof) {
        if (stop && stop()) {
            cancelled = true;
            (void)::kill(pid, SIGTERM);
            for (int i = 0; i < 10; ++i) {
                int st = 0;
                pid_t w = -1;
                do {
                    w = ::waitpid(pid, &st, WNOHANG);
                } while (w < 0 && errno == EINTR);
                if (w == pid || w < 0) {
                    pid = -1;
                    break;
                }
                ::poll(nullptr, 0, 20);
            }
            if (pid > 0) {
                (void)::kill(pid, SIGKILL);
                while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
                pid = -1;
            }
            break;
        }
        pollfd pfd{pipefd[0], POLLIN, 0};
        const int prc = ::poll(&pfd, 1, 100);
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (prc == 0) continue;
        for (;;) {
            const ssize_t n = ::read(pipefd[0], buf, sizeof buf);
            if (n > 0) {
                const auto count = static_cast<std::size_t>(n);
                pending.append(buf, count);
                flush_lines(false);
                if (output.size() < kMaxCaptureBytes) {
                    const std::size_t keep = std::min(count, kMaxCaptureBytes - output.size());
                    output.append(buf, keep);
                } else {
                    const std::size_t keep = std::min(count, kMaxCaptureBytes);
                    output.erase(0, keep);
                    output.append(buf + (count - keep), keep);
                }
            } else if (n == 0) {
                eof = true;
                break;
            } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            } else if (errno != EINTR) {
                eof = true;
                break;
            }
        }
    }
    ::close(pipefd[0]);
    flush_lines(true);
    if (cancelled) {
        throw std::runtime_error("whole-scroll: cancelled");
    }

    int status = 0;
    pid_t w = -1;
    do {
        w = ::waitpid(pid, &status, 0);
    } while (w < 0 && errno == EINTR);
    int exit_code = -1;
    if (w == pid) {
        if (WIFEXITED(status)) exit_code = WEXITSTATUS(status);
        else if (WIFSIGNALED(status)) exit_code = 128 + WTERMSIG(status);
    }
    if (exit_code != 0) {
        events::log_warn("whole-scroll.cuda", "CUDA solver exited with code " + std::to_string(exit_code));
        const std::string detail = trim_ascii(tail_text(output, 2048));
        throw std::runtime_error("whole-scroll: CUDA solver failed (exit=" + std::to_string(exit_code) + ")" +
                                 (detail.empty() ? "" : ": " + detail));
    }
}

struct BgPack {
    std::thread worker;
    std::atomic<bool> abort_pack{false};
    std::exception_ptr error;

    BgPack() = default;
    BgPack(const BgPack&) = delete;
    BgPack& operator=(const BgPack&) = delete;

    ~BgPack() {
        abort_pack.store(true);
        if (worker.joinable()) worker.join();
    }

    void start(std::function<void(const std::atomic<bool>&)> fn) {
        wait();
        abort_pack.store(false);
        error = nullptr;
        worker = std::thread([this, task = std::move(fn)] {
            try {
                task(abort_pack);
            } catch (...) {
                error = std::current_exception();
            }
        });
    }

    void wait() {
        if (worker.joinable()) {
            worker.join();
        }
        if (error) {
            auto ex = error;
            error = nullptr;
            std::rethrow_exception(ex);
        }
    }

    void abort_and_join() {
        abort_pack.store(true);
        if (worker.joinable()) {
            worker.join();
        }
        error = nullptr;
    }
};

struct LatticeMeta {
    std::size_t ratio = 1;
    double voxel_um = 1.0;
    double field_sp = 1.0;
    std::string frame;
    Vec ct_origin_xyz{0.0, 0.0, 0.0};
    std::array<std::size_t, 3> min_lo_zyx{0, 0, 0};
    std::array<std::size_t, 3> full_zyx{0, 0, 0};
    Vec grid_origin_xyz{0.0, 0.0, 0.0};
};

std::array<std::size_t, 3> read_zyx(const Json& j, const char* label) {
    const auto& a = j.array();
    require(a.size() == 3, std::string("expected 3 ZYX elements for ") + label);
    return {a[0].size_value(), a[1].size_value(), a[2].size_value()};
}

Vec read_xyz(const Json& j, const char* label) {
    const auto& a = j.array();
    require(a.size() == 3, std::string("expected 3 XYZ elements for ") + label);
    Vec out{};
    for (std::size_t d = 0; d < 3; ++d) {
        out[d] = a[d].number();
        require(std::isfinite(out[d]), std::string("nonfinite value in ") + label);
    }
    return out;
}

LatticeMeta compute_plan_lattice(const Json& plan, const List& windows) {
    require(plan.at("schema").str() == "winding-surface-scroll-v1",
            "expected winding-surface-scroll-v1 plan, got " + plan.at("schema").str());
    LatticeMeta m;
    m.ratio = plan.at("ratio").size_value();
    require(m.ratio >= 1 && m.ratio <= 64, "plan ratio must be in 1..64");
    m.voxel_um = plan.at("voxel_spacing_um").number();
    require(std::isfinite(m.voxel_um) && m.voxel_um > 0.0, "invalid plan voxel_spacing_um");
    m.field_sp = m.voxel_um * static_cast<double>(m.ratio);
    m.frame = plan.at("frame").str();
    m.ct_origin_xyz = read_xyz(plan.at("origin_xyz"), "origin_xyz");
    require(!windows.empty(), "plan has no windows");

    m.min_lo_zyx = {std::numeric_limits<std::size_t>::max(),
                    std::numeric_limits<std::size_t>::max(),
                    std::numeric_limits<std::size_t>::max()};
    for (const auto& w : windows) {
        const auto lo = read_zyx(w.at("lo_zyx"), "window.lo_zyx");
        for (std::size_t d = 0; d < 3; ++d) m.min_lo_zyx[d] = std::min(m.min_lo_zyx[d], lo[d]);
    }
    for (const auto& w : windows) {
        const auto lo = read_zyx(w.at("lo_zyx"), "window.lo_zyx");
        const auto sh = read_zyx(w.at("shape_zyx"), "window.shape_zyx");
        for (std::size_t d = 0; d < 3; ++d) {
            require(sh[d] >= 1, "window shape must be positive");
            const std::size_t extent = ((lo[d] - m.min_lo_zyx[d]) / m.ratio) +
                                       ((sh[d] + m.ratio - 1) / m.ratio);
            m.full_zyx[d] = std::max(m.full_zyx[d], extent);
        }
    }
    m.grid_origin_xyz = {
        m.ct_origin_xyz[0] + static_cast<double>(m.min_lo_zyx[2]) * m.voxel_um,
        m.ct_origin_xyz[1] + static_cast<double>(m.min_lo_zyx[1]) * m.voxel_um,
        m.ct_origin_xyz[2] + static_cast<double>(m.min_lo_zyx[0]) * m.voxel_um,
    };
    return m;
}

std::size_t manifest_nz_from_tiles(const std::vector<std::pair<double, std::size_t>>& tiles, double m_sp) {
    require(!tiles.empty(), "winding manifest has no tiles");
    require(std::isfinite(m_sp) && m_sp > 0.0, "invalid winding manifest voxel_um");
    double min_oz = std::numeric_limits<double>::infinity();
    for (const auto& [oz, sz] : tiles) {
        (void)sz;
        require(std::isfinite(oz), "nonfinite tile origin_xyz[2]");
        min_oz = std::min(min_oz, oz);
    }
    std::size_t m_nz = 0;
    for (const auto& [oz, sz] : tiles) {
        const long long off = std::llround((oz - min_oz) / m_sp);
        require(off >= 0 && sz >= 1, "invalid winding tile Z offset or extent");
        m_nz = std::max(m_nz, static_cast<std::size_t>(off) + sz);
    }
    require(m_nz >= 2, "winding manifest Z extent must be >= 2");
    return m_nz;
}

std::size_t compute_manifest_nz(const Path& manifest_path, const Json& manifest, double m_sp) {
    const std::string schema = manifest.at("schema").str();
    std::vector<std::pair<double, std::size_t>> z_tiles;
    if (schema == "winding-tiles-v1") {
        for (const auto& t : manifest.at("tiles").array()) {
            const auto org = read_xyz(t.at("origin_xyz"), "tile.origin_xyz");
            const auto sh = read_zyx(t.at("shape_zyx"), "tile.shape_zyx");
            z_tiles.emplace_back(org[2], sh[0]);
        }
        return manifest_nz_from_tiles(z_tiles, m_sp);
    }
    if (schema == "winding-tiles-paged-v1") {
        const auto& pages = manifest.at("pages").array();
        require(!pages.empty(), "empty paged winding manifest: " + manifest_path.string());
        const Path mdir = manifest_path.parent_path();
        for (std::size_t pi = 0; pi < pages.size(); ++pi) {
            const Path pf = mdir / ("signed-tiles-" + std::to_string(pi) + ".json");
            require(fs::is_regular_file(fs::symlink_status(pf)) && fs::file_size(pf) <= (16U << 20),
                    "missing or invalid signed tile page: " + pf.string());
            const Json page = read_json(pf);
            for (const auto& entry : page.array()) {
                const auto& pair_arr = entry.array();
                require(!pair_arr.empty(), "invalid entry in signed tile page: " + pf.string());
                const Json& t = pair_arr[0];
                const auto org = read_xyz(t.at("origin_xyz"), "tile.origin_xyz");
                const auto sh = read_zyx(t.at("shape_zyx"), "tile.shape_zyx");
                z_tiles.emplace_back(org[2], sh[0]);
            }
        }
        return manifest_nz_from_tiles(z_tiles, m_sp);
    }
    throw std::runtime_error("whole-scroll: unsupported winding manifest schema: " + schema);
}

std::vector<double> resolve_levels(const std::string& spec, const Json& receipt) {
    require(!spec.empty(), "levels is required (csv or auto:N)");
    std::vector<double> out;
    if (spec.starts_with("auto:")) {
        const std::size_t n_auto = parse_positive_auto_count(std::string_view(spec).substr(5));
        const Json& fr = receipt.at("field_range");
        const double lo = fr.has("p05") && !fr.at("p05").is_null()
            ? fr.at("p05").number()
            : fr.at("min").number();
        const double hi = fr.has("p95") && !fr.at("p95").is_null()
            ? fr.at("p95").number()
            : fr.at("max").number();
        require(std::isfinite(lo) && std::isfinite(hi), "nonfinite field_range bounds");
        out.reserve(n_auto);
        for (std::size_t k = 1; k <= n_auto; ++k) {
            out.push_back(lo + (static_cast<double>(k) * (hi - lo) / static_cast<double>(n_auto + 1)));
        }
    } else {
        std::size_t start = 0;
        for (;;) {
            const std::size_t comma = spec.find(',', start);
            const std::string raw =
                (comma == std::string::npos) ? spec.substr(start) : spec.substr(start, comma - start);
            const std::string tok = trim_ascii(raw);
            if (!tok.empty()) {
                out.push_back(parse_finite_double(tok, "levels"));
            } else {
                require(comma == std::string::npos && !out.empty(), "empty level entry in --levels");
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    require(!out.empty(), "no target levels resolved");
    return out;
}

std::vector<std::string> base_pack_args(bool prob_peaks) {
    std::vector<std::string> args{"--confidence-weights", "1", "--unobserved-weight", "1e-4"};
    if (prob_peaks) args.push_back("--prob-peaks");
    return args;
}

Json winding_config_json(const Path& ct, std::size_t batch, std::size_t readers, std::size_t writers) {
    return Json(Object{
        {"schema", Json(std::string("sprezzatura-winding-v1"))},
        {"ct", Json(ct.string())},
        {"batch", whole(batch)},
        {"readers", whole(readers)},
        {"writers", whole(writers)},
        {"engine", Json(std::string("eager"))},
        {"robust_sync", Json(true)},
        {"fast_fsync", Json(true)},
        {"sparse_air", Json(true)},
    });
}

void remove_raw_tiles(const Path& ws_dir) {
    std::error_code ec;
    fs::remove_all(ws_dir / "tiles", ec);
}

} // namespace

Json compute_observed_field_range(const Path& field_path, const Path& mask_path) {
    ArrayReader field_reader(field_path);
    const auto& dims = field_reader.shape();
    require(dims.size() == 3 && dims[0] > 0 && dims[1] > 0 && dims[2] > 0,
            "expected non-empty ZYX field");
    const bool has_mask = !mask_path.empty();
    std::unique_ptr<ArrayReader> mask_reader;
    if (has_mask) {
        mask_reader = std::make_unique<ArrayReader>(mask_path);
        require(mask_reader->shape() == dims, "mask shape differs from field");
    }
    const std::size_t nz = dims[0];
    const std::size_t ny = dims[1];
    const std::size_t nx = dims[2];
    const std::size_t step_z = std::max<std::size_t>(1, nz / 64);
    const std::size_t plane = ny * nx;
    const std::size_t approx_planes = (nz + step_z - 1) / step_z;
    const std::size_t approx_total = approx_planes * plane;
    const std::size_t stride = std::max<std::size_t>(1, approx_total / 1048576ULL);

    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    std::size_t sampled_planes = 0;
    std::size_t count = 0;
    std::vector<double> samples;
    samples.reserve(std::min<std::size_t>(approx_total, 1048576ULL));

    for (std::size_t z = 0; z < nz; z += step_z) {
        const Array f = field_reader.crop(Shape{z, 0, 0}, Shape{z + 1, ny, nx});
        Array m;
        if (has_mask) m = mask_reader->crop(Shape{z, 0, 0}, Shape{z + 1, ny, nx});
        for (std::size_t i = 0; i < f.data.size(); ++i) {
            if (has_mask && m.data[i] == 0.0) continue;
            const double v = f.data[i];
            if (!std::isfinite(v)) continue;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            if (count % stride == 0) samples.push_back(v);
            ++count;
        }
        ++sampled_planes;
    }
    require(count > 0 && !samples.empty(), "no finite observed values in field");
    std::sort(samples.begin(), samples.end());
    const auto quantile = [&](double p) -> double {
        const std::size_t idx = std::min(
            samples.size() - 1,
            static_cast<std::size_t>(p * static_cast<double>(samples.size() - 1)));
        return samples[idx];
    };
    return Json(Object{
        {"shape", shape3_json(nz, ny, nx)},
        {"sampled_planes", whole(sampled_planes)},
        {"count", whole(count)},
        {"min", num(lo)},
        {"p05", num(quantile(0.05))},
        {"p50", num(quantile(0.50))},
        {"p95", num(quantile(0.95))},
        {"max", num(hi)},
        {"span", num(hi - lo)},
    });
}

std::string whole_scroll_solve(const WholeScrollSolveOptions& o, const RunOptions& run) {
    require_named_output(run.output);
    require(valid_sha256(run.binary_sha256), "invalid executable SHA-256 identity");
    const int src_count = (!o.plan.empty() ? 1 : 0) +
                          (!o.winding_manifest.empty() ? 1 : 0) +
                          (!o.compact_dir.empty() ? 1 : 0);
    require(src_count == 1, "provide exactly one of --plan, --winding-manifest, or --compact-dir");
    require(valid_devices_csv(o.devices),
            "invalid --devices (expected comma-separated GPU ordinals like 0,1): " + o.devices);
    require(o.out_dtype == "fp32" || o.out_dtype == "fp64",
            "invalid --out-dtype: " + o.out_dtype);
    const double rtol = o.rtol.has_value() ? *o.rtol : (o.out_dtype == "fp32" ? 1e-6 : 1e-8);
    require(std::isfinite(rtol) && rtol > 0.0 && rtol < 1.0, "invalid --rtol");
    require(std::isfinite(o.vram_util) && o.vram_util > 0.1 && o.vram_util <= 0.95,
            "invalid --vram-util");
    require(o.precision == "bf16" || o.precision == "fp32",
            "invalid --precision: " + o.precision);
    require(o.layout == "first" || o.layout == "last",
            "invalid --layout: " + o.layout);
    require(o.algorithms == "heuristic" || o.algorithms == "shared",
            "invalid --algorithms: " + o.algorithms);
    require(o.max_lag <= 255, "invalid --max-lag (expected 0..255)");
    require(o.irls_steps >= 1, "invalid --irls-steps (expected >= 1)");
    require(o.inpaint_passes <= 100000, "invalid --inpaint-passes");
    require(o.schwarz_sweeps >= 1, "invalid --schwarz-sweeps (expected >= 1)");
    require(o.batch >= 1 && o.batch <= 64, "invalid --batch (expected 1..64)");
    require(o.readers >= 1 && o.readers <= 64, "invalid --readers (expected 1..64)");
    require(o.writers >= 1 && o.writers <= 16, "invalid --writers (expected 1..16)");
    require(std::isfinite(o.min_pair_weight) && o.min_pair_weight >= 0.0,
            "invalid --min-pair-weight");
    require(std::isfinite(o.huber_wsm) && o.huber_wsm >= 0.0, "invalid --huber-wsm");
    require(std::isfinite(o.huber_pairs) && o.huber_pairs >= 0.0, "invalid --huber-pairs");
    const double alpha_fib = o.alpha_fib.has_value()
        ? *o.alpha_fib
        : (o.pairs.empty() ? 0.0 : 50.0);
    require(std::isfinite(alpha_fib) && alpha_fib >= 0.0, "invalid --alpha-fib");

    Path pairs_abs;
    if (!o.pairs.empty()) pairs_abs = require_existing_file(o.pairs, "--pairs");
    const Path cuda_solver = require_executable(o.cuda_solver, "sprezzatura-scroll-cuda");
    const Path ct_abs = require_existing_path(o.ct, "--ct");
    const auto ct_shape = array_shape(ct_abs);
    require(ct_shape.size() == 3 && ct_shape[0] > 0 && ct_shape[1] > 0 && ct_shape[2] > 0,
            "expected non-empty rank-3 ZYX CT volume");
    const std::string ct_sha = artifact_hash(ct_abs);

    fs::create_directories(run.output);
    const Path out = fs::canonical(run.output);
    Path compact_dir;
    if (!o.compact_dir.empty()) {
        std::error_code ec;
        compact_dir = fs::canonical(o.compact_dir, ec);
        require(!ec && fs::is_directory(compact_dir),
                "missing --compact-dir: " + o.compact_dir.string());
    } else {
        compact_dir = out / "compact_obs";
        fs::create_directories(compact_dir);
    }
    const Path schwarz_dir = out / ("schwarz_" + o.out_dtype);
    fs::create_directories(schwarz_dir);
    const Path field_path = schwarz_dir / "field.npy";
    const Path mask_path = schwarz_dir / "observed.npy";

    const auto pack_common = base_pack_args(o.prob_peaks);
    const std::string infer_devices = prefix_cuda_devices(o.devices);

    double ct_voxel_um = 0.0;
    Vec ct_origin_xyz = o.ct_origin_xyz;
    std::string frame;

    if (!o.plan.empty()) {
        const Path plan_abs = require_existing_file(o.plan, "--plan");
        const Path ckpt_abs = require_existing_file(o.checkpoint, "--checkpoint");
        const Path provider_abs = require_executable(o.provider, "--provider");
        const std::string ckpt_sha = resolve_checkpoint_sha256(o.checkpoint_sha256, run.checkpoint_sha256);

        List streamed_windows;
        const bool large_plan = fs::file_size(plan_abs) > (16U << 20);
        const Json plan = large_plan
            ? winding_pages::legacy(plan_abs, [&](const Json& w) { streamed_windows.push_back(w); })
            : read_json(plan_abs);
        const List& all_windows = large_plan ? streamed_windows : plan.at("windows").array();
        const LatticeMeta meta = compute_plan_lattice(plan, all_windows);
        ct_voxel_um = meta.voxel_um;
        ct_origin_xyz = meta.ct_origin_xyz;
        frame = meta.frame;

        const std::size_t full_nz = meta.full_zyx[0];
        const std::size_t full_ny = meta.full_zyx[1];
        const std::size_t full_nx = meta.full_zyx[2];
        require(full_nz >= 2, "plan global Z extent must be >= 2");

        std::map<std::string, std::string> worker_env{
            {"SPREZZATURA_NN_PRECISION", o.precision},
            {"SPREZZATURA_NN_LAYOUT", o.layout},
            {"SPREZZATURA_NN_GRAD_FP32", o.grad_fp32 ? "1" : "0"},
            {"SPREZZATURA_NN_ALGORITHMS", o.algorithms},
        };

        if (o.superband_z == 0 || o.superband_z >= full_nz) {
            const Path inf_root = out / "inference";
            const Path ws_dir = inf_root / "winding-surface";
            fs::create_directories(ws_dir);
            const Path plan_dst = ws_dir / "PLAN.json";
            if (fs::weakly_canonical(plan_dst) != plan_abs) {
                fs::copy_file(plan_abs, plan_dst, fs::copy_options::overwrite_existing);
            }
            const Path winding_cfg = out / "winding.json";
            atomic_write_json(winding_cfg, winding_config_json(ct_abs, o.batch, o.readers, o.writers));
            events::log_info("whole-scroll",
                             "monolithic WSM inference on " + infer_devices +
                             " (grid=" + std::to_string(full_nz) + "x" + std::to_string(full_ny) +
                             "x" + std::to_string(full_nx) + " sp=" + format_double(meta.field_sp) + "um)");
            RunOptions w_run;
            w_run.output = inf_root;
            w_run.binary_sha256 = run.binary_sha256;
            w_run.stop = run.stop;
            w_run.checkpoint_sha256 = ckpt_sha;
            w_run.worker_env = worker_env;
            const Json w_res = parse_json(winding_stream(winding_cfg, provider_abs, ckpt_abs, infer_devices, w_run));
            const std::string status = w_res.at("status").str();
            if (status == "PAUSED") throw std::runtime_error("whole-scroll: cancelled");
            require(status == "READY", "winding inference did not finish READY: " + status);

            std::vector<std::string> pack_args{
                "--from-winding", (ws_dir / "winding_tiles.json").string(),
                "0", std::to_string(full_nz),
                "--pack-compact", compact_dir.string(),
            };
            pack_args.insert(pack_args.end(), pack_common.begin(), pack_common.end());
            run_cuda_solver(cuda_solver, pack_args, run.stop);
            if (o.delete_raw_npz) remove_raw_tiles(ws_dir);
        } else {
            const std::size_t min_halo = o.prob_peaks
                ? (static_cast<std::size_t>(std::ceil(
                       std::min(500.0 / meta.field_sp, static_cast<double>(full_nz)))) + 32)
                : 32;
            std::size_t halo = o.superband_halo;
            if (halo < min_halo) {
                events::log_info("whole-scroll",
                                 "raising superband-halo from " + std::to_string(halo) +
                                 " to " + std::to_string(min_halo));
                halo = min_halo;
            }
            std::size_t resume_cov_end = 0;
            const Path cm_existing = compact_dir / "compact_manifest.json";
            if (o.resume && fs::is_regular_file(cm_existing)) {
                const Json cm = read_json(cm_existing);
                if (cm.has("slabs") && cm.at("slabs").is_array()) {
                    for (const auto& slab : cm.at("slabs").array()) {
                        resume_cov_end = std::max(resume_cov_end, slab.at("z1").size_value());
                    }
                }
            }

            BgPack bg_pack;
            std::size_t emit0 = 0;
            std::size_t sb_idx = 0;
            while (emit0 < full_nz) {
                if (run.stop && run.stop()) {
                    bg_pack.abort_and_join();
                    throw std::runtime_error("whole-scroll: cancelled");
                }
                std::size_t emit1 = std::min(full_nz, emit0 + o.superband_z);
                if (emit1 < full_nz && (full_nz - emit1) < 64) emit1 = full_nz;

                if (o.resume && resume_cov_end >= emit1) {
                    events::log_info("whole-scroll",
                                     "resume: skipping super-band " + std::to_string(sb_idx) +
                                     " global z=[" + std::to_string(emit0) + "," + std::to_string(emit1) +
                                     ") covered to " + std::to_string(resume_cov_end));
                    emit0 = emit1;
                    ++sb_idx;
                    continue;
                }

                const std::size_t want0 = (emit0 > halo) ? (emit0 - halo) : 0;
                const std::size_t want1 = (halo >= full_nz - emit1) ? full_nz : (emit1 + halo);
                List sb_windows;
                std::size_t min_sb_lo_z = std::numeric_limits<std::size_t>::max();
                for (const auto& w : all_windows) {
                    const auto lo = read_zyx(w.at("lo_zyx"), "window.lo_zyx");
                    const auto sh = read_zyx(w.at("shape_zyx"), "window.shape_zyx");
                    const std::size_t fz0 = (lo[0] - meta.min_lo_zyx[0]) / meta.ratio;
                    const std::size_t fz1 = fz0 + ((sh[0] + meta.ratio - 1) / meta.ratio);
                    if (fz1 > want0 && fz0 < want1) {
                        sb_windows.push_back(w);
                        min_sb_lo_z = std::min(min_sb_lo_z, lo[0]);
                    }
                }
                require(!sb_windows.empty(),
                        "super-band " + std::to_string(sb_idx) + " produced zero windows");

                const Path sb_root = out / "superbands" / ("sb_" + std::to_string(sb_idx));
                const Path sb_ws = sb_root / "winding-surface";
                fs::create_directories(sb_ws);
                Object sb_plan = plan.object();
                sb_plan["windows"] = Json(std::move(sb_windows));
                atomic_write_json(sb_ws / "PLAN.json", Json(std::move(sb_plan)));
                const Path sb_cfg = sb_root / "winding.json";
                atomic_write_json(sb_cfg, winding_config_json(ct_abs, o.batch, o.readers, o.writers));

                events::log_info("whole-scroll",
                                 "super-band " + std::to_string(sb_idx) +
                                 ": global emit=[" + std::to_string(emit0) + "," + std::to_string(emit1) +
                                 ") halo=[" + std::to_string(want0) + "," + std::to_string(want1) + ")");
                RunOptions w_run;
                w_run.output = sb_root;
                w_run.binary_sha256 = run.binary_sha256;
                w_run.stop = run.stop;
                w_run.checkpoint_sha256 = ckpt_sha;
                w_run.worker_env = worker_env;
                std::string raw_res;
                try {
                    raw_res = winding_stream(sb_cfg, provider_abs, ckpt_abs, infer_devices, w_run);
                } catch (...) {
                    bg_pack.abort_and_join();
                    throw;
                }
                const Json w_res = parse_json(raw_res);
                const std::string status = w_res.at("status").str();
                if (status == "PAUSED") {
                    bg_pack.abort_and_join();
                    throw std::runtime_error("whole-scroll: cancelled");
                }
                if (status != "READY") {
                    bg_pack.abort_and_join();
                    require(false, "super-band winding inference did not finish READY: " + status);
                }

                const Path sb_manifest = sb_ws / "winding_tiles.json";
                const std::size_t sb_dz = (min_sb_lo_z - meta.min_lo_zyx[0]) / meta.ratio;
                std::size_t req_gz0 = emit0;
                if (sb_idx > 0) {
                    const std::size_t ov_start = (emit0 > 32) ? (emit0 - 32) : 0;
                    req_gz0 = std::max(ov_start, sb_dz);
                }
                require(req_gz0 >= sb_dz && emit1 >= sb_dz,
                        "super-band local Z range underflow for sb_" + std::to_string(sb_idx));
                const std::size_t loc_z0 = req_gz0 - sb_dz;
                const std::size_t loc_z1 = emit1 - sb_dz;
                require(loc_z1 >= loc_z0 + 2,
                        "invalid local pack range for sb_" + std::to_string(sb_idx));

                // Wait for previous super-band pack before launching this pack so --align-sign
                // and compact_manifest.json updates stay strictly sequential.
                bg_pack.wait();

                std::vector<std::string> pack_args{
                    "--from-winding", sb_manifest.string(),
                    std::to_string(loc_z0), std::to_string(loc_z1),
                    "--pack-compact", compact_dir.string(),
                    "--compact-grid",
                    std::to_string(full_nz), std::to_string(full_ny), std::to_string(full_nx),
                    format_double(meta.grid_origin_xyz[0]),
                    format_double(meta.grid_origin_xyz[1]),
                    format_double(meta.grid_origin_xyz[2]),
                    "--align-sign",
                };
                pack_args.insert(pack_args.end(), pack_common.begin(), pack_common.end());

                if (o.overlap_pack && emit1 < full_nz) {
                    const bool del_raw = o.delete_raw_npz;
                    const auto parent_stop = run.stop;
                    bg_pack.start([cuda_solver, pack_args, sb_ws, del_raw, parent_stop](
                                      const std::atomic<bool>& abort_flag) {
                        const auto stop_fn = [&abort_flag, &parent_stop] {
                            return abort_flag.load() || (parent_stop && parent_stop());
                        };
                        run_cuda_solver(cuda_solver, pack_args, stop_fn);
                        if (del_raw) remove_raw_tiles(sb_ws);
                    });
                } else {
                    run_cuda_solver(cuda_solver, pack_args, run.stop);
                    if (o.delete_raw_npz) remove_raw_tiles(sb_ws);
                }

                emit0 = emit1;
                ++sb_idx;
            }
            bg_pack.wait();
        }
    } else if (!o.compact_dir.empty()) {
        require(o.ct_voxel_um.has_value() && std::isfinite(*o.ct_voxel_um) && *o.ct_voxel_um > 0.0,
                "--ct-voxel-um is required and must be positive with --compact-dir");
        for (double c : ct_origin_xyz) require(std::isfinite(c), "nonfinite --ct-origin-xyz");
        ct_voxel_um = *o.ct_voxel_um;
        frame = "compact";
    } else {
        const Path manifest_abs = require_existing_file(o.winding_manifest, "--winding-manifest");
        require(o.ct_voxel_um.has_value() && std::isfinite(*o.ct_voxel_um) && *o.ct_voxel_um > 0.0,
                "--ct-voxel-um is required and must be positive with --winding-manifest");
        for (double c : ct_origin_xyz) require(std::isfinite(c), "nonfinite --ct-origin-xyz");
        ct_voxel_um = *o.ct_voxel_um;
        const Json manifest = read_json(manifest_abs);
        const double m_sp = manifest.at("voxel_um").number();
        frame = manifest.has("frame") && !manifest.at("frame").is_null()
            ? manifest.at("frame").str()
            : std::string("imported");
        const std::size_t m_nz = compute_manifest_nz(manifest_abs, manifest, m_sp);
        std::vector<std::string> pack_args{
            "--from-winding", manifest_abs.string(),
            "0", std::to_string(m_nz),
            "--pack-compact", compact_dir.string(),
        };
        pack_args.insert(pack_args.end(), pack_common.begin(), pack_common.end());
        run_cuda_solver(cuda_solver, pack_args, run.stop);
    }

    const Path cm_path = compact_dir / "compact_manifest.json";
    require(fs::is_regular_file(cm_path), "missing compact_manifest.json after packing");
    const Json cm = read_json(cm_path);
    const std::size_t cm_nz = cm.at("full_nz").size_value();
    const std::size_t cm_ny = cm.at("full_ny").size_value();
    const std::size_t cm_nx = cm.at("full_nx").size_value();
    const double cm_sp = cm.at("sp").number();
    const double cm_ox = cm.at("ox").number();
    const double cm_oy = cm.at("oy").number();
    const double cm_oz = cm.at("oz").number();

    if (!o.frame.empty()) frame = o.frame;

    events::log_info("whole-scroll",
                     "multi-GPU 2-level Schwarz solve on devices=" + o.devices +
                     " grid=" + std::to_string(cm_nz) + "x" + std::to_string(cm_ny) +
                     "x" + std::to_string(cm_nx) + " dtype=" + o.out_dtype +
                     " rtol=" + format_double(rtol) + " vram_util=" + format_double(o.vram_util));

    std::vector<std::string> schwarz_args{
        "--from-compact", compact_dir.string(), "0", std::to_string(cm_nz),
        "--schwarz-bands", schwarz_dir.string(),
        "--devices", o.devices,
        "--schwarz-sweeps", std::to_string(o.schwarz_sweeps),
        "--coarse-ds", std::to_string(o.coarse_ds),
        "--coarsen", "arith",
        "--fmg", "1",
        "--inpaint-passes", std::to_string(o.inpaint_passes),
        "--vram-util", format_double(o.vram_util),
        "--rtol", format_double(rtol),
        "--maxiter", "800",
        "--out-dtype", o.out_dtype,
        "--stitch-out", field_path.string(),
        "--stitch-mask", mask_path.string(),
        "--cleanup-bands",
    };
    std::string pairs_sha;
    const bool need_pos = (o.huber_wsm > 0.0) || (o.huber_pairs > 0.0) || (o.irls_steps > 1);
    if (!pairs_abs.empty()) {
        pairs_sha = file_hash(pairs_abs);
        schwarz_args.insert(schwarz_args.end(), {
            "--pairs-file", pairs_abs.string(),
            "--src-sp", format_double(ct_voxel_um),
            "--src-origin", format_double(ct_origin_xyz[0]),
            format_double(ct_origin_xyz[1]), format_double(ct_origin_xyz[2]),
            format_double(alpha_fib),
            format_double(o.min_pair_weight),
            format_double(o.huber_wsm),
            std::to_string(o.irls_steps),
            std::to_string(o.inpaint_passes),
            std::to_string(o.max_lag),
            format_double(o.huber_pairs),
        });
    } else if (need_pos) {
        schwarz_args.insert(schwarz_args.end(), {
            "--pairs-file", "none",
            "--src-sp", format_double(ct_voxel_um),
            "--src-origin", format_double(ct_origin_xyz[0]),
            format_double(ct_origin_xyz[1]), format_double(ct_origin_xyz[2]),
            "0.0",
            format_double(o.min_pair_weight),
            format_double(o.huber_wsm),
            std::to_string(o.irls_steps),
            std::to_string(o.inpaint_passes),
            std::to_string(o.max_lag),
            format_double(o.huber_pairs),
        });
    }

    run_cuda_solver(cuda_solver, schwarz_args, run.stop);

    require(fs::is_regular_file(field_path), "missing stitched field: " + field_path.string());
    require(fs::is_regular_file(mask_path), "missing stitched mask: " + mask_path.string());
    const std::string field_sha = file_hash(field_path);
    const std::string mask_sha = file_hash(mask_path);
    const Json range_json = compute_observed_field_range(field_path, mask_path);
    atomic_write_json(out / "field_range.json", range_json);

    Object receipt{
        {"schema", Json(std::string("sprezzatura-whole-scroll-phase-a-v1"))},
        {"frame", Json(frame)},
        {"ct", Json(Object{
            {"path", Json(ct_abs.string())},
            {"sha256", Json(ct_sha)},
            {"shape_zyx", shape_json(ct_shape)},
        })},
        {"ct_grid", Json(Object{
            {"origin_xyz", vec3_json(ct_origin_xyz)},
            {"spacing_xyz", vec3_json({ct_voxel_um, ct_voxel_um, ct_voxel_um})},
        })},
        {"grid", Json(Object{
            {"shape_zyx", shape3_json(cm_nz, cm_ny, cm_nx)},
            {"origin_xyz", vec3_json({cm_ox, cm_oy, cm_oz})},
            {"spacing_xyz", vec3_json({cm_sp, cm_sp, cm_sp})},
        })},
        {"field", Json(Object{
            {"path", Json(field_path.string())},
            {"sha256", Json(field_sha)},
        })},
        {"mask", Json(Object{
            {"path", Json(mask_path.string())},
            {"sha256", Json(mask_sha)},
        })},
        {"compact_dir", Json(compact_dir.string())},
        {"schwarz_dir", Json(schwarz_dir.string())},
        {"field_range", range_json},
        {"physical_acceptance", Json(false)},
        {"physical_review", Json(std::string("unassessed"))},
    };
    if (!pairs_abs.empty()) {
        receipt["pairs"] = Json(Object{
            {"path", Json(pairs_abs.string())},
            {"sha256", Json(pairs_sha)},
            {"alpha_fib", num(alpha_fib)},
        });
    }
    const Json receipt_doc(std::move(receipt));
    atomic_write_json(out / "PHASE_A_RECEIPT.json", receipt_doc);
    return receipt_doc.dump();
}

std::string whole_scroll_extract(const WholeScrollExtractOptions& o, const RunOptions& run) {
    require_named_output(run.output);
    require(!o.run_dir.empty(), "--run is required");
    std::error_code ec;
    const Path run_dir = fs::canonical(o.run_dir, ec);
    require(!ec && fs::is_directory(run_dir), "missing --run directory: " + o.run_dir.string());
    const Path out_norm = fs::weakly_canonical(run.output);
    require(out_norm != run_dir && !contains_path(out_norm, run_dir),
            "--output must not equal or contain --run");

    const Path receipt_path = run_dir / "PHASE_A_RECEIPT.json";
    require(fs::is_regular_file(receipt_path),
            "missing PHASE_A_RECEIPT.json in " + run_dir.string());
    const Json receipt = read_json(receipt_path);

    const double pitch_um = o.pitch_um.has_value()
        ? *o.pitch_um
        : receipt.at("ct_grid").at("spacing_xyz").array()[0].number();
    require(std::isfinite(pitch_um) && pitch_um > 0.0, "invalid --pitch-um");
    std::vector<double> offsets = o.offsets_um;
    if (offsets.empty()) offsets = {-pitch_um, 0.0, pitch_um};
    for (double off : offsets) require(std::isfinite(off), "nonfinite value in --offsets-um");
    require(std::isfinite(o.sheet_step) && o.sheet_step > 0.0, "invalid --sheet-step");
    require(std::isfinite(o.max_error_sheets) && o.max_error_sheets > 0.0,
            "invalid --max-error-sheets");
    require(std::isfinite(o.max_stretch) && o.max_stretch >= 1.0, "invalid --max-stretch");
    if (o.z_band_planes > 0) {
        require(o.z_overlap_planes < o.z_band_planes,
                "--z-overlap-planes must be smaller than --z-band-planes");
    }

    const std::vector<double> levels = resolve_levels(o.levels, receipt);
    fs::create_directories(out_norm);
    const Path sheets_dir = fs::canonical(out_norm);

    List offset_list;
    for (double off : offsets) offset_list.push_back(num(off));
    const Json offsets_json(std::move(offset_list));

    const Json ct_ref(Object{
        {"path", receipt.at("ct").at("path")},
        {"sha256", receipt.at("ct").at("sha256")},
    });
    const Json grid_ref(Object{
        {"origin_xyz", receipt.at("grid").at("origin_xyz")},
        {"spacing_xyz", receipt.at("grid").at("spacing_xyz")},
    });

    List sheets;
    std::size_t audit_failures = 0;
    for (std::size_t idx = 0; idx < levels.size(); ++idx) {
        if (run.stop && run.stop()) throw std::runtime_error("whole-scroll: cancelled");
        const double lvl = levels[idx];
        const Path sdir = sheets_dir / ("level_" + std::to_string(idx));
        const Path cfg_file = sheets_dir / ("extract_" + std::to_string(idx) + ".json");

        Object cfg{
            {"schema", Json(std::string("sprezzatura-sheet-extract-v1"))},
            {"field", receipt.at("field")},
            {"mask", receipt.at("mask")},
            {"ct", ct_ref},
            {"ct_grid", receipt.at("ct_grid")},
            {"grid", grid_ref},
            {"sheet_step", num(o.sheet_step)},
            {"level", num(lvl)},
            {"pitch_um", num(pitch_um)},
            {"offsets_um", offsets_json},
            {"fibre_align", Json(Object{{"solver", Json(std::string("auto"))}})},
            {"sheet_lock", o.sheet_lock
                ? Json(Object{
                    {"enabled", Json(true)},
                    {"mesh_max_stretch", num(1.45)},
                    {"pixel_max_stretch", num(1.45)},
                  })
                : Json(false)},
        };
        if (o.z_band_planes > 0) {
            cfg["z_band_planes"] = whole(o.z_band_planes);
            cfg["z_overlap_planes"] = whole(o.z_overlap_planes);
        }
        atomic_write_json(cfg_file, Json(std::move(cfg)));

        fs::remove_all(sdir);
        events::log_info("whole-scroll",
                         "extracting level[" + std::to_string(idx) + "]=" + format_double(lvl) +
                         " -> " + sdir.string());
        (void)extract_sheet(cfg_file, sdir);

        std::vector<Path> tdirs;
        if (fs::is_directory(sdir / "tifxyz")) {
            tdirs.push_back(sdir / "tifxyz");
        } else if (fs::is_directory(sdir / "tiles")) {
            for (const auto& entry : fs::directory_iterator(sdir / "tiles")) {
                const Path cand = entry.path() / "tifxyz";
                if (entry.is_directory() && fs::is_directory(cand)) tdirs.push_back(cand);
            }
            std::sort(tdirs.begin(), tdirs.end());
        }
        require(!tdirs.empty(), "no tifxyz generated for level " + format_double(lvl));

        for (const auto& td : tdirs) {
            std::string tag = "level_" + std::to_string(idx);
            if (td != sdir / "tifxyz") {
                tag += "_" + td.parent_path().filename().string();
            }
            std::string v_status = "SKIPPED";
            std::string a_status = "SKIPPED";
            Json a_err;
            Json a_st;

            if (o.audit) {
                verify_tifxyz(td);
                v_status = "PASS";
                const Path acfg = sheets_dir / ("audit_" + tag + ".json");
                const Path aout = sheets_dir / ("audit_" + tag + "_out");
                fs::remove_all(aout);
                const Json audit_doc(Object{
                    {"schema", Json(std::string("sprezzatura-surface-audit-v1"))},
                    {"field", receipt.at("field")},
                    {"mask", receipt.at("mask")},
                    {"ct", ct_ref},
                    {"grid", grid_ref},
                    {"tifxyz", Json(td.string())},
                    {"sheet_step", num(o.sheet_step)},
                    {"level", num(lvl)},
                    {"pitch_um", num(pitch_um)},
                    {"max_error_sheets", num(o.max_error_sheets)},
                    {"max_stretch", num(o.max_stretch)},
                });
                atomic_write_json(acfg, audit_doc);
                std::string ares;
                try {
                    ares = audit_surface(acfg, aout);
                } catch (const std::exception& e) {
                    events::log_warn("whole-scroll",
                                     "audit_surface threw for " + tag + ": " + e.what());
                }
                const Path audit_json_path = aout / "AUDIT.json";
                if (fs::is_regular_file(audit_json_path)) {
                    const Json aj = read_json(audit_json_path);
                    a_status = aj.has("status") && !aj.at("status").is_null()
                        ? aj.at("status").str()
                        : std::string("FAILED");
                    if (aj.has("max_error_sheets")) a_err = aj.at("max_error_sheets");
                    if (aj.has("max_stretch")) a_st = aj.at("max_stretch");
                    const bool ok = (a_status == "NUMERICAL_CHECKS_PASSED") &&
                                    aj.has("support_checked") && aj.at("support_checked").boolean() &&
                                    aj.has("physical_acceptance") && !aj.at("physical_acceptance").boolean();
                    if (!ok) ++audit_failures;
                } else {
                    if (!ares.empty()) {
                        try {
                            const Json aj = parse_json(ares);
                            if (aj.has("status") && !aj.at("status").is_null()) {
                                a_status = aj.at("status").str();
                            } else {
                                a_status = "FAILED";
                            }
                        } catch (...) {
                            a_status = "FAILED";
                        }
                    } else {
                        a_status = "FAILED";
                    }
                    ++audit_failures;
                }
            }

            sheets.push_back(Json(Object{
                {"tag", Json(tag)},
                {"level", num(lvl)},
                {"tifxyz", Json(td.string())},
                {"verify", Json(v_status)},
                {"audit", Json(a_status)},
                {"max_error_sheets", std::move(a_err)},
                {"max_stretch", std::move(a_st)},
            }));
        }
    }

    const Json summary(Object{
        {"schema", Json(std::string("sprezzatura-whole-scroll-phase-b-v1"))},
        {"count", whole(sheets.size())},
        {"audit_failures", whole(audit_failures)},
        {"physical_acceptance", Json(false)},
        {"physical_review", Json(std::string("unassessed"))},
        {"sheets", Json(std::move(sheets))},
    });
    const Path summary_path = sheets_dir / "EXTRACT_SUMMARY.json";
    atomic_write_json(summary_path, summary);
    if (o.audit && audit_failures > 0) {
        throw std::runtime_error("whole-scroll: " + std::to_string(audit_failures) +
                                 " sheet audit(s) failed; see " + summary_path.string());
    }
    return summary.dump();
}

} // namespace wf::flow
