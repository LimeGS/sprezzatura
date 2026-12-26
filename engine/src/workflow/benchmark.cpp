#include "wf/benchmark.hpp"

#include "wf/arrays.hpp"
#include "wf/events.hpp"
#include "wf/fibre_stream.hpp"
#include "wf/mesh.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/slim_cpu.hpp"
#include "wf/solve.hpp"
#include "wf/winding_stream.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <poll.h>
#include <set>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Object = Json::Object;
using List = Json::List;

constexpr const char* kFibreV2Pin = "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967";
constexpr const char* kWsmV3Pin = "f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9";
constexpr double kPi = std::numbers::pi;

std::size_t default_scroll_iterations(const std::string& precond) {
    if (precond == "jacobi") return 5000;
    if (precond == "schwarz-cuda") return 300;
    if (precond == "schwarz") return 16;
    if (precond == "geometric") return 40;
    return 60;  // amg
}

std::optional<int> parse_cuda_ordinal(const std::string& dev) {
    if (dev == "cpu") return std::nullopt;
    if (dev.rfind("cuda:", 0) == 0 && dev.size() > 5) {
        const std::string digits = dev.substr(5);
        if ((digits.size() == 1 || digits.front() != '0') &&
            digits.find_first_not_of("0123456789") == std::string::npos) {
            int v = -1;
            const auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), v);
            if (ec == std::errc{} && ptr == digits.data() + digits.size() && v >= 0 && v <= 1024) {
                return v;
            }
        }
    }
    throw std::invalid_argument("benchmark: solver_device must be cpu or cuda:<ordinal>");
}

bool has_usable_cuda_solver(const BenchmarkOptions& o) {
    if (o.cuda_solver.empty() || o.cuda_solver == "none") return false;
    std::error_code ec;
    return fs::is_regular_file(o.cuda_solver, ec) && !ec && ::access(o.cuda_solver.c_str(), X_OK) == 0;
}

std::string resolve_preconditioner(const BenchmarkOptions& o) {
    if (!o.preconditioner.empty()) return o.preconditioner;
    if (o.solver_device.rfind("cuda:", 0) == 0) {
        return has_usable_cuda_solver(o) ? "schwarz-cuda" : "geometric";
    }
    return "amg";
}

struct ExecResult {
    std::string output;
    int exit_code = -1;
    bool cancelled = false;
};

ExecResult run_exec_capture(const Path& exe, const std::vector<std::string>& argv_str,
                            const std::function<bool()>& stop) {
    constexpr std::size_t kMaxCaptureBytes = 1024ULL * 1024ULL;
    int pipefd[2]{-1, -1};
#if defined(__linux__)
    if (::pipe2(pipefd, O_CLOEXEC) != 0) throw std::runtime_error("benchmark: pipe2() failed");
#else
    if (::pipe(pipefd) != 0) throw std::runtime_error("benchmark: pipe() failed");
    (void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);
#endif
    const int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) (void)::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    std::string exe_s = exe.string();
    std::vector<std::string> owned;
    owned.reserve(argv_str.size() + 1);
    owned.push_back(exe_s);
    for (const auto& s : argv_str) owned.push_back(s);
    std::vector<char*> argv;
    argv.reserve(owned.size() + 1);
    for (auto& s : owned) argv.push_back(s.data());
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    int rc = ::posix_spawn_file_actions_init(&actions);
    if (rc != 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        throw std::runtime_error("benchmark: posix_spawn_file_actions_init() failed");
    }
    pid_t pid = -1;
    if (!rc) rc = ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (!rc) rc = ::posix_spawn_file_actions_addclose(&actions, pipefd[0]);
    if (!rc && pipefd[1] != STDOUT_FILENO) rc = ::posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    if (!rc && pipefd[1] != STDERR_FILENO) rc = ::posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
    if (!rc && pipefd[1] != STDOUT_FILENO && pipefd[1] != STDERR_FILENO) {
        rc = ::posix_spawn_file_actions_addclose(&actions, pipefd[1]);
    }
    if (!rc) rc = ::posix_spawn(&pid, exe_s.c_str(), &actions, nullptr, argv.data(), environ);
    ::posix_spawn_file_actions_destroy(&actions);
    ::close(pipefd[1]);
    if (rc != 0) {
        ::close(pipefd[0]);
        throw std::runtime_error("benchmark: posix_spawn() failed for " + exe_s);
    }

    ExecResult res;
    char buf[4096];
    bool eof = false;
    while (!eof) {
        if (stop && stop()) {
            res.cancelled = true;
            (void)::kill(pid, SIGTERM);
            for (int i = 0; i < 10; ++i) {
                int st = 0;
                const pid_t w = ::waitpid(pid, &st, WNOHANG);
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
            ::close(pipefd[0]);
            return res;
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
                if (res.output.size() < kMaxCaptureBytes) {
                    const std::size_t keep = std::min<std::size_t>(static_cast<std::size_t>(n),
                                                                   kMaxCaptureBytes - res.output.size());
                    res.output.append(buf, keep);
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
    int status = 0;
    pid_t w = -1;
    do {
        w = ::waitpid(pid, &status, 0);
    } while (w < 0 && errno == EINTR);
    if (w != pid) {
        res.exit_code = -1;
    } else if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        res.exit_code = 128 + WTERMSIG(status);
    } else {
        res.exit_code = -1;
    }
    if (!res.output.empty()) {
        std::istringstream lines(res.output);
        std::string line;
        while (std::getline(lines, line)) {
            if (!line.empty()) events::log_subprocess_line("benchmark.exec", line, false);
        }
    }
    if (res.exit_code != 0) {
        events::log_warn("benchmark.exec", "subprocess exited with code " + std::to_string(res.exit_code),
                         R"({"exe":)" + quote_json(exe_s) + R"(,"exit_code":)" + std::to_string(res.exit_code) + "}");
    }
    return res;
}

bool parse_bench_kv(const std::string& line, const std::string& key, double& value) {
    std::size_t search_from = 0;
    const auto dq = line.find("device=\"");
    if (dq != std::string::npos) {
        const auto endq = line.find('"', dq + 8);
        if (endq != std::string::npos) search_from = endq + 1;
    }
    const std::string needle = " " + key + "=";
    const auto pos = line.find(needle, search_from);
    if (pos == std::string::npos) return false;
    const auto start = pos + needle.size();
    const auto end = line.find_first_of(" \t\r\n", start);
    const std::size_t len = (end == std::string::npos) ? (line.size() - start) : (end - start);
    if (len == 0) return false;
    double v = 0.0;
    const char* first = line.data() + start;
    const char* last = first + len;
    const auto [ptr, ec] = std::from_chars(first, last, v);
    if (ec != std::errc{} || ptr != last || !std::isfinite(v)) return false;
    value = v;
    return true;
}

struct CleanupGuard {
    Path path;
    bool active = false;
    ~CleanupGuard() {
        if (active && !path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
    CleanupGuard() = default;
    CleanupGuard(Path p, bool enable) : path(std::move(p)), active(enable) {}
    CleanupGuard(const CleanupGuard&) = delete;
    CleanupGuard& operator=(const CleanupGuard&) = delete;
};

// Measured occupancy band across 39 public open-data masked Herculaneum scrolls (level 5).
struct OccupancyBand {
    double min_v = 0.029;
    double p10 = 0.130;
    double mean = 0.243;
    double p90 = 0.330;
    double max_v = 0.574;
    std::string source = "measured_39_open_data_scrolls";
};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument("benchmark: " + message);
}

void check_runtime(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("benchmark: " + message);
}

bool valid_sha256(const std::string& text) {
    return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos;
}

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

Json num(double v, int digits = 6) {
    if (!std::isfinite(v)) return Json();
    char buf[64]{};
    const double scale = std::pow(10.0, digits);
    const double r = (std::abs(v) < 1e12 && scale > 0.0) ? std::round(v * scale) / scale : v;
    (void)std::snprintf(buf, sizeof buf, "%.12g", r == 0.0 ? 0.0 : r);
    return Json(Json::Number{buf});
}

Json whole(std::uint64_t v) {
    return Json(Json::Number{std::to_string(v)});
}

Json triple_sz(const std::array<std::size_t, 3>& a) {
    return Json(List{whole(a[0]), whole(a[1]), whole(a[2])});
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

std::string utc_now() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&now, &tm);
    char buf[32]{};
    (void)std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::string trim(std::string s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string read_cmd_stdout(const char* cmd) {
    std::string out;
    FILE* pipe = ::popen(cmd, "r");
    if (!pipe) return out;
    char buf[512];
    while (std::fgets(buf, sizeof buf, pipe)) out += buf;
    (void)::pclose(pipe);
    return trim(out);
}

Object collect_host_info() {
    Object host;
    struct utsname u{};
    if (::uname(&u) == 0) {
        host["hostname"] = Json(std::string(u.nodename));
        host["kernel"] = Json(std::string(u.release));
        host["arch"] = Json(std::string(u.machine));
    }
    const long nproc = ::sysconf(_SC_NPROCESSORS_ONLN);
    host["threads"] = whole(static_cast<std::uint64_t>(nproc > 0 ? nproc : 1));

    std::string cpu_model;
    if (std::ifstream f("/proc/cpuinfo"); f) {
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("model name", 0) == 0) {
                const auto p = line.find(':');
                if (p != std::string::npos) {
                    cpu_model = trim(line.substr(p + 1));
                    break;
                }
            }
        }
    }
    if (!cpu_model.empty()) host["cpu"] = Json(cpu_model);

    if (std::ifstream f("/proc/meminfo"); f) {
        std::string key;
        double kib = 0.0;
        if (f >> key >> kib) host["ram_gib"] = num(kib / (1024.0 * 1024.0), 1);
    }

    List gpus;
    const std::string smi = read_cmd_stdout(
        "nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current "
        "--format=csv,noheader 2>/dev/null");
    if (!smi.empty()) {
        std::istringstream iss(smi);
        std::string line;
        while (std::getline(iss, line)) {
            const auto t = trim(line);
            if (!t.empty()) gpus.push_back(Json(t));
        }
    }
    host["gpus"] = Json(std::move(gpus));
    return host;
}

std::uint64_t grid_windows(const std::array<std::size_t, 3>& shape, std::size_t stride, std::size_t overlap = 0) {
    require(stride > 0, "stride must be positive");
    std::uint64_t total = 1;
    for (std::size_t n : shape) {
        const std::uint64_t eff = (n > overlap) ? static_cast<std::uint64_t>(n - overlap) : 1ULL;
        const std::uint64_t c = 1ULL + (eff - 1ULL) / stride;
        check_runtime(total <= std::numeric_limits<std::uint64_t>::max() / c, "window count overflow");
        total *= c;
    }
    return total;
}

Json banded_json(double base, const OccupancyBand& occ, int digits = 1) {
    return Json(Object{
        {"min", num(base * occ.min_v, digits)},
        {"p10", num(base * occ.p10, digits)},
        {"mean", num(base * occ.mean, digits)},
        {"p90", num(base * occ.p90, digits)},
        {"max", num(base * occ.max_v, digits)},
    });
}

Json occupancy_json(const OccupancyBand& occ) {
    return Json(Object{
        {"source", Json(occ.source)},
        {"min", num(occ.min_v, 4)},
        {"p10", num(occ.p10, 4)},
        {"mean", num(occ.mean, 4)},
        {"p90", num(occ.p90, 4)},
        {"max", num(occ.max_v, 4)},
    });
}

// Estimate triangle count per full turn for a target Herculaneum scroll.
// Uses mean spiral radius = 0.275 * min(Y, X) * voxel_um (diameter ~ 0.55 * box width),
// full height = Z * voxel_um, and 2 triangles per field_spacing_um^2 dual cell.
double estimate_faces_per_turn(const std::array<std::size_t, 3>& scroll_shape,
                               double voxel_um, double field_sp_um) {
    const double height_um = static_cast<double>(scroll_shape[0]) * voxel_um;
    const double diam_um = 0.55 * static_cast<double>(std::min(scroll_shape[1], scroll_shape[2])) * voxel_um;
    const double area_um2 = kPi * diam_um * height_um;
    return 2.0 * area_um2 / (field_sp_um * field_sp_um);
}

// Stream a synthetic uint8 spiral CT volume directly as NPY v1.0 using O(ny * nx) memory.
void write_synthetic_spiral_ct(const Path& path, const std::array<std::size_t, 3>& shape) {
    const std::size_t nz = shape[0], ny = shape[1], nx = shape[2];
    const std::size_t pl = ny * nx;
    std::vector<std::uint8_t> slice(pl, 0);
    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    const double r_max = 0.44 * static_cast<double>(std::min(ny, nx));
    const double r_min = 0.08 * static_cast<double>(std::min(ny, nx));
    constexpr double kPitchVox = 16.0;  // ~138 um sheet pitch at 8.64 um/vox
    for (std::size_t y = 0; y < ny; ++y) {
        const double dy = static_cast<double>(y) - cy;
        for (std::size_t x = 0; x < nx; ++x) {
            const double dx = static_cast<double>(x) - cx;
            const double r = std::hypot(dx, dy);
            std::uint8_t v = 0;
            if (r >= r_min && r <= r_max) {
                const double theta = std::atan2(dy, dx);
                const double phase = r / kPitchVox + theta / (2.0 * kPi);
                const double val = std::round(40.0 + 185.0 * (0.5 + 0.5 * std::cos(2.0 * kPi * phase)));
                v = static_cast<std::uint8_t>(std::clamp(val, 0.0, 255.0));
            }
            slice[y * nx + x] = v;
        }
    }

    std::ostringstream hdr;
    hdr << "{'descr': '|u1', 'fortran_order': False, 'shape': (" << nz << ", " << ny << ", " << nx << "), }";
    std::string header = hdr.str();
    const std::size_t pad = (64 - ((10 + header.size() + 1) % 64)) % 64;
    header.append(pad, ' ');
    header.push_back('\n');
    check_runtime(header.size() <= 65535, "NPY header length overflow");
    const std::uint16_t hlen = static_cast<std::uint16_t>(header.size());

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
    const unsigned char len_le[2] = {
        static_cast<unsigned char>(hlen & 0xffU),
        static_cast<unsigned char>((hlen >> 8U) & 0xffU),
    };
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(len_le), 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (std::size_t z = 0; z < nz; ++z) {
        out.write(reinterpret_cast<const char*>(slice.data()), static_cast<std::streamsize>(pl));
    }
}

// Build a synthetic cylindrical spiral winding field + mask + matching CT for field/mesh/SLIM benchmarks.
struct SyntheticScrollField {
    Array field;
    Array mask;
    Array ct;
    Observations obs;
    Geometry geom;
    Geometry ct_geom;
    double mid_level = 0.0;
};

SyntheticScrollField make_synthetic_scroll_field(std::size_t nz, std::size_t ny, std::size_t nx,
                                                 double field_sp_um, bool with_ct) {
    SyntheticScrollField s;
    const std::size_t pl = ny * nx;
    const std::size_t n = nz * pl;
    s.field = Array{{nz, ny, nx}, std::vector<double>(n, 0.0)};
    s.mask = Array{{nz, ny, nx}, std::vector<double>(n, 0.0)};
    s.obs.target = Array{{nz, ny, nx, 3}, std::vector<double>(3 * n, 0.0)};
    s.obs.weights = Array{{nz, ny, nx}, std::vector<double>(n, 1e-4)};
    s.obs.mask = Array{{nz, ny, nx}, std::vector<double>(n, 0.0)};
    if (with_ct) s.ct = Array{{nz, ny, nx}, std::vector<double>(n, 0.0)};

    s.geom = Geometry{{0.0, 0.0, 0.0}, {field_sp_um, field_sp_um, field_sp_um}};
    s.ct_geom = s.geom;

    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    const double r_min = std::max(3.0, 0.14 * static_cast<double>(std::min(ny, nx)));
    const double r_max = 0.44 * static_cast<double>(std::min(ny, nx));
    const double pitch_cells = std::clamp(140.0 / field_sp_um, 3.0,
                                          std::max(3.0, 0.25 * static_cast<double>(std::min(ny, nx))));
    const double pitch_um = pitch_cells * field_sp_um;

    for (std::size_t z = 0; z < nz; ++z) {
        const double z_drift = 0.002 * static_cast<double>(z);
        for (std::size_t y = 0; y < ny; ++y) {
            const double dy = static_cast<double>(y) - cy;
            for (std::size_t x = 0; x < nx; ++x) {
                const double dx = static_cast<double>(x) - cx;
                const double r = std::hypot(dx, dy);
                const double r_safe = std::max(r, 1e-6);
                const double idx_f = r / pitch_cells + z_drift;
                const std::size_t i = z * pl + y * nx + x;
                s.field.data[i] = idx_f;
                const bool obs_v = (r >= r_min && r <= r_max);
                s.mask.data[i] = obs_v ? 1.0 : 0.0;
                s.obs.mask.data[i] = obs_v ? 1.0 : 0.0;
                s.obs.weights.data[i] = obs_v ? 1.0 : 1e-4;
                if (obs_v) {
                    s.obs.target.data[3 * i + 0] = (dx / r_safe) / pitch_um;
                    s.obs.target.data[3 * i + 1] = (dy / r_safe) / pitch_um;
                    s.obs.target.data[3 * i + 2] = 0.002 / field_sp_um;
                }
                if (with_ct) {
                    const double v = obs_v ? std::round(40.0 + 185.0 * (0.5 + 0.5 * std::cos(2.0 * kPi * idx_f))) : 0.0;
                    s.ct.data[i] = v;
                }
            }
        }
    }
    s.mid_level = 0.5 * (r_min + r_max) / pitch_cells;
    return s;
}

std::pair<std::array<std::size_t, 3>, std::array<std::size_t, 3>> select_crop(
    const std::array<std::size_t, 3>& shape, const std::array<std::size_t, 3>& want,
    const std::optional<std::array<std::size_t, 3>>& at) {
    std::array<std::size_t, 3> lo{}, hi{};
    for (std::size_t d = 0; d < 3; ++d) {
        const std::size_t span = std::min(shape[d], want[d]);
        const std::size_t center = at ? (*at)[d] : (shape[d] / 2);
        const std::size_t half = span / 2;
        lo[d] = (center > half) ? std::min(center - half, shape[d] - span) : 0;
        hi[d] = lo[d] + span;
    }
    return {lo, hi};
}

void write_json_atomic(const Path& path, const Json& doc) {
    const Path tmp = path.parent_path() / ("." + path.filename().string() + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << doc.dump() << '\n';
    }
    transaction::sync_path(tmp);
    fs::rename(tmp, path);
    transaction::sync_path(path.parent_path());
}

void write_text_file(const Path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << content;
}

Json bench_winding(const BenchmarkOptions& o, const RunOptions& run, const Path& stage_dir,
                   const Path& ct_path, const std::array<std::size_t, 3>& ct_shape,
                   const std::array<std::size_t, 3>& scroll_shape, const OccupancyBand& occ,
                   const std::string& wsm_pin) {
    if (o.wsm.empty()) {
        return Json(Object{
            {"status", Json(std::string("SKIPPED"))},
            {"reason", Json(std::string("no --wsm checkpoint provided"))},
        });
    }
    fs::create_directories(stage_dir);
    CleanupGuard cleanup_stage(stage_dir, !o.keep);
    const std::size_t win = o.wsm_window;
    const std::size_t stride = o.wsm_stride;
    const std::size_t overlap = (win > stride) ? (win - stride) : 0;

    // Determine max windows per axis that fit in ct_shape.
    std::array<std::size_t, 3> max_grid{};
    for (std::size_t d = 0; d < 3; ++d) {
        require(ct_shape[d] >= win, "CT axis smaller than wsm_window");
        max_grid[d] = 1 + (ct_shape[d] - win) / stride;
    }

    const auto t_stage0 = Clock::now();
    std::uint64_t total_inferred = 0;
    std::uint64_t total_air = 0;
    std::uint64_t total_bytes = 0;
    double total_steady_s = 0.0;
    double total_load_s = 0.0;
    double total_sync_s = 0.0;
    double total_write_s = 0.0;
    double total_wall_s = 0.0;
    std::size_t passes = 0;

    // Start with a small 2x2x2 calibration pass, then scale up to approach o.seconds.
    std::array<std::size_t, 3> cur_grid{
        std::min<std::size_t>(2, max_grid[0]),
        std::min<std::size_t>(2, max_grid[1]),
        std::min<std::size_t>(2, max_grid[2]),
    };

    for (;;) {
        if (run.stop && run.stop()) break;
        const Path pass_dir = stage_dir / ("pass_" + std::to_string(passes));
        const Path plan_dir = pass_dir / "winding-surface";
        fs::create_directories(plan_dir);

        std::array<std::size_t, 3> need_ct{};
        for (std::size_t d = 0; d < 3; ++d) need_ct[d] = win + (cur_grid[d] - 1) * stride;
        const auto [lo, hi] = select_crop(ct_shape, need_ct, o.at);

        List windows;
        for (std::size_t iz = 0; iz < cur_grid[0]; ++iz) {
            for (std::size_t iy = 0; iy < cur_grid[1]; ++iy) {
                for (std::size_t ix = 0; ix < cur_grid[2]; ++ix) {
                    char id[64]{};
                    (void)std::snprintf(id, sizeof id, "w%04zu_%04zu_%04zu", iz, iy, ix);
                    windows.push_back(Json(Object{
                        {"id", Json(std::string(id))},
                        {"lo_zyx", triple_sz({lo[0] + iz * stride, lo[1] + iy * stride, lo[2] + ix * stride})},
                        {"shape_zyx", triple_sz({win, win, win})},
                    }));
                }
            }
        }
        Object plan_doc{
            {"schema", Json(std::string("winding-surface-scroll-v1"))},
            {"recipe", Json(std::string("atlas-winding-scroll-reduced-v1"))},
            {"ratio", whole(o.wsm_ratio)},
            {"voxel_spacing_um", num(o.voxel_um, 6)},
            {"origin_xyz", Json(List{num(0.0), num(0.0), num(0.0)})},
            {"frame", Json(std::string("benchmark"))},
            {"invalid_value", Json()},
            {"air_max", o.air >= 0 ? num(static_cast<double>(o.air), 3) : Json()},
            {"batch", whole(o.wsm_batch)},
            {"compile", Json(false)},
            {"windows", Json(std::move(windows))},
        };
        write_text_file(plan_dir / "PLAN.json", Json(std::move(plan_doc)).dump() + "\n");

        Object wcfg{
            {"schema", Json(std::string("sprezzatura-winding-v1"))},
            {"ct", Json(ct_path.string())},
            {"batch", whole(o.wsm_batch)},
            {"readers", whole(8)},
            {"writers", whole(4)},
            {"engine", Json(std::string("eager"))},
            {"robust_sync", Json(true)},
            {"fast_fsync", Json(true)},
            {"sparse_air", Json(true)},
        };
        const Path cfg_path = pass_dir / "winding.json";
        write_text_file(cfg_path, Json(std::move(wcfg)).dump() + "\n");

        RunOptions wopt = run;
        wopt.output = pass_dir;
        wopt.until.clear();
        wopt.iterations.reset();
        wopt.checkpoint_sha256 = wsm_pin;

        const auto tp0 = Clock::now();
        const Json res = parse_json(winding_stream(cfg_path, o.provider, o.wsm, o.device, wopt));
        const double pass_wall = seconds_since(tp0);
        const std::string wstatus = res.at("status").str();
        if (wstatus == "PAUSED" && run.stop && run.stop()) break;
        check_runtime(wstatus == "READY", "winding stage did not reach READY (got " + wstatus + ")");

        const auto& timing = res.at("timing");
        const double load_s = timing.at("model_load_seconds").number();
        const double infer_s = timing.at("inference_seconds").number();
        const double steady_s = std::max(0.0, infer_s - load_s);
        const std::uint64_t inferred = res.at("windows_inferred").size_value();
        const std::uint64_t air_w = res.at("air_windows").size_value();

        std::uint64_t pass_bytes = 0;
        const Path tiles_dir = plan_dir / "tiles";
        if (fs::is_directory(tiles_dir)) {
            for (const auto& entry : fs::recursive_directory_iterator(tiles_dir)) {
                if (entry.is_regular_file() && entry.path().extension() == ".npz")
                    pass_bytes += entry.file_size();
            }
        }
        if (!o.keep) {
            std::error_code ec;
            fs::remove_all(tiles_dir, ec);
        }

        total_inferred += inferred;
        total_air += air_w;
        total_bytes += pass_bytes;
        total_load_s += load_s;
        total_steady_s += steady_s;
        total_sync_s += timing.at("sync_seconds").number();
        total_write_s += timing.at("write_seconds").number();
        total_wall_s += pass_wall;
        ++passes;

        const double elapsed = seconds_since(t_stage0);
        if (elapsed >= o.seconds || passes >= 256) break;

        // Adapt next block size to finish close to o.seconds.
        const std::uint64_t non_air = (inferred > air_w) ? (inferred - air_w) : 1ULL;
        const double rate = (steady_s > 0.05) ? (static_cast<double>(non_air) / steady_s) : 1.0;
        const double rem = std::max(1.0, o.seconds - elapsed);
        const std::uint64_t target_w = std::clamp<std::uint64_t>(
            static_cast<std::uint64_t>(std::ceil(rem * rate)), 8ULL, 256ULL);
        const std::size_t side = static_cast<std::size_t>(std::ceil(std::cbrt(static_cast<double>(target_w))));
        cur_grid = {
            std::clamp<std::size_t>(side, 1, max_grid[0]),
            std::clamp<std::size_t>(side, 1, max_grid[1]),
            std::clamp<std::size_t>(side, 1, max_grid[2]),
        };
    }

    if (passes == 0) {
        return Json(Object{
            {"status", Json(std::string("CANCELLED"))},
            {"reason", Json(std::string("cancelled before completing a pass"))},
        });
    }
    const std::uint64_t non_air = (total_inferred > total_air) ? (total_inferred - total_air) : 0ULL;
    const double win_per_s = (total_steady_s > 0.0 && non_air > 0)
                                 ? (static_cast<double>(non_air) / total_steady_s)
                                 : 0.0;
    const double bytes_per_win = (non_air > 0) ? (static_cast<double>(total_bytes) / static_cast<double>(non_air)) : 0.0;
    const std::uint64_t full_win = grid_windows(scroll_shape, stride, overlap);
    const double full_sec_base = (win_per_s > 0.0) ? (static_cast<double>(full_win) / win_per_s) : 0.0;
    const double full_npz_gb_base = (static_cast<double>(full_win) * bytes_per_win) / 1e9;

    Object out{
        {"status", Json(std::string("OK"))},
        {"device", Json(o.device)},
        {"passes", whole(passes)},
        {"window_size", whole(win)},
        {"stride", whole(stride)},
        {"ratio", whole(o.wsm_ratio)},
        {"batch", whole(o.wsm_batch)},
        {"windows_inferred", whole(total_inferred)},
        {"non_air_windows", whole(non_air)},
        {"air_windows", whole(total_air)},
        {"model_load_seconds", num(total_load_s, 3)},
        {"steady_seconds", num(total_steady_s, 3)},
        {"sync_seconds", num(total_sync_s, 3)},
        {"write_seconds", num(total_write_s, 3)},
        {"wall_seconds", num(total_wall_s, 3)},
        {"windows_per_second", num(win_per_s, 3)},
        {"archive_bytes_per_non_air_window", num(bytes_per_win, 0)},
        {"scroll_windows", banded_json(static_cast<double>(full_win), occ, 0)},
        {"scroll_seconds", win_per_s > 0.0 ? banded_json(full_sec_base, occ, 1) : Json()},
        {"scroll_raw_npz_gb", bytes_per_win > 0.0 ? banded_json(full_npz_gb_base, occ, 1) : Json()},
    };
    if (non_air == 0) {
        out["warning"] = Json(std::string("all sampled windows were air; pass --at Z,Y,X over papyrus"));
    }
    return Json(std::move(out));
}

Json bench_fibres(const BenchmarkOptions& o, const RunOptions& run, const Path& stage_dir,
                  const Path& ct_path, const std::array<std::size_t, 3>& ct_shape,
                  const std::array<std::size_t, 3>& scroll_shape, const OccupancyBand& occ,
                  const std::string& fibres_pin) {
    if (o.fibres_model.empty()) {
        return Json(Object{
            {"status", Json(std::string("SKIPPED"))},
            {"reason", Json(std::string("no --fibres-model checkpoint provided"))},
        });
    }
    fs::create_directories(stage_dir);
    CleanupGuard cleanup_stage(stage_dir, !o.keep);
    const std::size_t side = std::min({o.fibres_crop, ct_shape[0], ct_shape[1], ct_shape[2]});
    const std::size_t fwin = o.fibres_window;
    const std::string fprec = !o.fibres_precision.empty()
                                  ? o.fibres_precision
                                  : (o.device == "cpu" ? "fp32" : "bf16");
    const std::size_t fbatch = (o.device == "cpu" && o.fibres_batch > 1) ? 1 : o.fibres_batch;
    const int fibre_air = (o.air < 0) ? 0 : std::min(o.air, 254);
    const auto [lo, hi] = select_crop(ct_shape, {side, side, side}, o.at);

    const auto t_stage0 = Clock::now();
    std::uint64_t total_pred = 0;
    std::uint64_t total_blocks = 0;
    std::uint64_t total_tracers = 0;
    std::uint64_t trace_block_side = 0;
    std::uint64_t peak_rss = 0;
    double total_load_s = 0.0;
    double total_wall_stream_s = 0.0;
    double total_worker_s = 0.0;
    double total_trace_thread_s = 0.0;
    double total_read_s = 0.0;
    double total_proc_s = 0.0;
    std::size_t passes = 0;

    for (;;) {
        if (run.stop && run.stop()) break;
        const Path pass_dir = stage_dir / ("pass_" + std::to_string(passes));
        fs::create_directories(pass_dir);
        Object fcfg{
            {"schema", Json(std::string("sprezzatura-fibres-v1"))},
            {"ct", Json(Object{{"path", Json(ct_path.string())},
                               {"lo", triple_sz(lo)},
                               {"hi", triple_sz(hi)}})},
            {"spacing_xyz", Json(List{num(o.voxel_um, 6), num(o.voxel_um, 6), num(o.voxel_um, 6)})},
            {"window", whole(fwin)},
            {"border", whole(o.fibres_border)},
            {"batch", whole(fbatch)},
            {"precision", Json(fprec)},
            {"tracer", Json(o.tracer)},
            {"air", whole(static_cast<std::uint64_t>(fibre_air))},
            {"sheet_lock", Json(true)},
        };
        const Path cfg_path = pass_dir / "fibres.json";
        write_text_file(cfg_path, Json(std::move(fcfg)).dump() + "\n");

        RunOptions fopt = run;
        fopt.output = pass_dir / "out";
        fopt.until.clear();
        fopt.iterations.reset();
        fopt.checkpoint_sha256 = fibres_pin;

        const auto tp0 = Clock::now();
        const Json res = parse_json(fibre_stream(cfg_path, o.provider, o.fibres_model, o.device, fopt));
        const double proc_s = seconds_since(tp0);
        const std::string fstatus = res.at("status").str();
        if ((fstatus == "STOPPED" || fstatus == "PAUSED") && run.stop && run.stop()) break;
        check_runtime(fstatus == "TRACED", "fibres stage did not reach TRACED (got " + fstatus + ")");

        const Json rec = read_json(fopt.output / "fibres.json");
        const auto& t = rec.at("timing");
        const auto& w = rec.at("windows");
        total_pred += w.at("predicted").size_value();
        total_blocks += rec.at("trace_blocks").size_value();
        total_tracers = rec.at("tracers").size_value();
        trace_block_side = rec.at("trace_block").size_value();
        peak_rss = std::max<std::uint64_t>(peak_rss, rec.at("peak_resident_bytes").size_value());
        total_load_s += rec.at("model_load_seconds").number();
        total_wall_stream_s += t.at("wall_seconds").number();
        total_worker_s += t.at("worker_seconds").number();
        total_trace_thread_s += t.at("trace_thread_seconds").number();
        total_read_s += t.at("read_seconds").number();
        total_proc_s += proc_s;
        ++passes;

        if (!o.keep) {
            std::error_code ec;
            fs::remove_all(fopt.output, ec);
        }
        if (seconds_since(t_stage0) >= o.seconds || passes >= 256) break;
    }

    if (passes == 0) {
        return Json(Object{
            {"status", Json(std::string("CANCELLED"))},
            {"reason", Json(std::string("cancelled before completing a pass"))},
        });
    }
    const std::size_t core_stride = (fwin > 2 * o.fibres_border) ? (fwin - 2 * o.fibres_border) : fwin;
    const double stream_rate = (total_wall_stream_s > 0.0 && total_pred > 0)
                                   ? (static_cast<double>(total_pred) / total_wall_stream_s)
                                   : 0.0;
    const double presence_rate = (total_worker_s > 0.0 && total_pred > 0)
                                     ? (static_cast<double>(total_pred) / total_worker_s)
                                     : 0.0;
    const double trace_s_per_block = (total_blocks > 0)
                                         ? (total_trace_thread_s / static_cast<double>(total_blocks))
                                         : 0.0;
    const std::uint64_t full_win = grid_windows(scroll_shape, core_stride, 0);
    const std::uint64_t full_blocks = (trace_block_side > 0)
                                          ? grid_windows(scroll_shape, 2 * trace_block_side, 0)
                                          : 0ULL;
    const double stream_base = (stream_rate > 0.0) ? (static_cast<double>(full_win) / stream_rate) : 0.0;
    const double trace_floor_base = (total_tracers > 0 && full_blocks > 0)
                                        ? (static_cast<double>(full_blocks) * trace_s_per_block /
                                           static_cast<double>(total_tracers))
                                        : 0.0;
    const double eta_base = std::max(stream_base, trace_floor_base);

    Object out{
        {"status", Json(std::string("OK"))},
        {"device", Json(o.device)},
        {"tracer", Json(o.tracer)},
        {"precision", Json(fprec)},
        {"passes", whole(passes)},
        {"crop_zyx", triple_sz({side, side, side})},
        {"window_size", whole(fwin)},
        {"border", whole(o.fibres_border)},
        {"batch", whole(fbatch)},
        {"air", whole(static_cast<std::uint64_t>(fibre_air))},
        {"windows_predicted", whole(total_pred)},
        {"trace_blocks", whole(total_blocks)},
        {"trace_block", whole(trace_block_side)},
        {"tracers", whole(total_tracers)},
        {"model_load_seconds", num(total_load_s, 3)},
        {"presence_worker_seconds", num(total_worker_s, 3)},
        {"trace_thread_seconds", num(total_trace_thread_s, 3)},
        {"stream_seconds", num(total_wall_stream_s, 3)},
        {"read_seconds", num(total_read_s, 3)},
        {"wall_seconds", num(total_proc_s, 3)},
        {"peak_resident_bytes", whole(peak_rss)},
        {"presence_windows_per_second", num(presence_rate, 3)},
        {"stream_windows_per_second", num(stream_rate, 3)},
        {"trace_seconds_per_block_thread", num(trace_s_per_block, 4)},
        {"scroll_windows", banded_json(static_cast<double>(full_win), occ, 0)},
        {"scroll_seconds_presence_stream", stream_rate > 0.0 ? banded_json(stream_base, occ, 1) : Json()},
        {"scroll_seconds_trace_floor", trace_floor_base > 0.0 ? banded_json(trace_floor_base, occ, 1) : Json()},
        {"scroll_seconds", eta_base > 0.0 ? banded_json(eta_base, occ, 1) : Json()},
    };
    if (total_pred == 0) {
        out["warning"] = Json(std::string("all sampled windows were air; pass --at Z,Y,X over papyrus"));
    }
    return Json(std::move(out));
}

Json bench_field_paris4_cuda(const BenchmarkOptions& o, const RunOptions& run, int cuda_ordinal,
                             const std::array<std::size_t, 3>& scroll_shape, double field_sp_um) {
    const std::size_t ny = o.field_nodes ? *o.field_nodes : 512;
    const std::size_t nx = ny;
    const std::size_t nz = std::clamp<std::size_t>(ny / 2, 16, 64);
    const std::size_t nodes = nz * ny * nx;
    const std::size_t pass_maxiter = 40;
    constexpr double kBenchRtol = 1e-12;

    const auto t_stage0 = Clock::now();
    double setup_total_s = 0.0;
    double pcg_total_s = 0.0;
    double wall_total_s = 0.0;
    std::uint64_t total_iters = 0;
    std::size_t passes = 0;
    double last_rel = 0.0;
    double last_vram_gb = 0.0;
    double stream_gbps_sum = 0.0;
    double eff_gbps_sum = 0.0;

    const std::vector<std::string> args{
        "--benchmark",
        std::to_string(nz),
        std::to_string(ny),
        std::to_string(nx),
        "--device",
        std::to_string(cuda_ordinal),
        "--precision",
        "mixed",
        "--smoother",
        "rbgs",
        "--cuda-graph",
        "1",
        "--fmg",
        "0",
        "--maxiter",
        std::to_string(pass_maxiter),
        "--rtol",
        "1e-12",
    };

    for (;;) {
        if (run.stop && run.stop()) break;
        const auto tp0 = Clock::now();
        const ExecResult exec = run_exec_capture(o.cuda_solver, args, run.stop);
        const double pass_wall = seconds_since(tp0);
        if (exec.cancelled) break;
        if (exec.exit_code != 0) {
            throw std::runtime_error("paris4_wsm_ridge_global_cuda --benchmark exited with status " +
                                     std::to_string(exec.exit_code) + ": " + trim(exec.output));
        }

        std::string bench_line;
        std::istringstream iss(exec.output);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.rfind("BENCH ", 0) == 0) bench_line = line;
        }
        check_runtime(!bench_line.empty(), "missing BENCH summary line from paris4_wsm_ridge_global_cuda");

        double p_nodes = 0.0, p_iters = 0.0, p_rel = 0.0, p_setup = 0.0, p_pcg = 0.0;
        double p_vram = 0.0, p_stream = 0.0, p_eff = 0.0;
        check_runtime(parse_bench_kv(bench_line, "nodes", p_nodes) &&
                          parse_bench_kv(bench_line, "iters", p_iters) &&
                          parse_bench_kv(bench_line, "true_rel", p_rel) &&
                          parse_bench_kv(bench_line, "setup_s", p_setup) &&
                          parse_bench_kv(bench_line, "pcg_s", p_pcg) &&
                          parse_bench_kv(bench_line, "vram_gb", p_vram) &&
                          parse_bench_kv(bench_line, "stream_gbps", p_stream) &&
                          parse_bench_kv(bench_line, "est_eff_gbps", p_eff),
                      "malformed BENCH line from paris4_wsm_ridge_global_cuda: " + bench_line);
        check_runtime(p_nodes == static_cast<double>(nodes) && p_iters >= 1.0 && p_iters <= 1e9 &&
                          p_pcg > 0.0 && p_setup >= 0.0 && p_rel >= 0.0 &&
                          p_vram >= 0.0 && p_stream >= 0.0 && p_eff >= 0.0,
                      "invalid BENCH counters from paris4_wsm_ridge_global_cuda");

        setup_total_s += p_setup;
        pcg_total_s += p_pcg;
        wall_total_s += pass_wall;
        total_iters += static_cast<std::uint64_t>(std::llround(p_iters));
        last_rel = p_rel;
        last_vram_gb = p_vram;
        stream_gbps_sum += p_stream;
        eff_gbps_sum += p_eff;
        ++passes;

        if (seconds_since(t_stage0) >= o.seconds || passes >= 256) break;
    }

    if (passes == 0) {
        return Json(Object{
            {"status", Json(std::string("CANCELLED"))},
            {"reason", Json(std::string("cancelled before completing a pass"))},
        });
    }

    const std::size_t assumed_iters = o.scroll_iterations
                                          ? *o.scroll_iterations
                                          : default_scroll_iterations("schwarz-cuda");
    const double total_nodes_setup = static_cast<double>(nodes) * static_cast<double>(passes);
    const double setup_nps = (setup_total_s > 0.0) ? (total_nodes_setup / setup_total_s) : 0.0;
    const double sec_per_iter = (total_iters > 0) ? (pcg_total_s / static_cast<double>(total_iters)) : 0.0;
    const double avg_iters_pass = static_cast<double>(total_iters) / static_cast<double>(passes);
    const double node_iters_per_s = (pcg_total_s > 0.0)
                                        ? (static_cast<double>(nodes) * static_cast<double>(total_iters) / pcg_total_s)
                                        : 0.0;

    const double ratio = field_sp_um / o.voxel_um;
    const double scroll_nodes = (static_cast<double>(scroll_shape[0]) / ratio) *
                                (static_cast<double>(scroll_shape[1]) / ratio) *
                                (static_cast<double>(scroll_shape[2]) / ratio);
    const double scroll_prep_s = (setup_nps > 0.0) ? (scroll_nodes / setup_nps) : 0.0;
    const double scroll_solve_s = (node_iters_per_s > 0.0)
                                      ? (scroll_nodes * static_cast<double>(assumed_iters) / node_iters_per_s)
                                      : 0.0;

    return Json(Object{
        {"status", Json(std::string("OK"))},
        {"solver_backend", Json(std::string("paris4_cuda_mg_pcg"))},
        {"cuda_solver", Json(o.cuda_solver.string())},
        {"device", Json(o.solver_device)},
        {"preconditioner", Json(std::string("schwarz-cuda"))},
        {"grid_zyx", triple_sz({nz, ny, nx})},
        {"nodes", whole(nodes)},
        {"passes", whole(passes)},
        {"iterations_total", whole(total_iters)},
        {"avg_iterations_per_pass", num(avg_iters_pass, 2)},
        {"last_converged", Json(last_rel <= kBenchRtol)},
        {"last_relative_residual", num(last_rel, 10)},
        {"prepare_seconds", num(setup_total_s, 3)},
        {"solve_seconds", num(pcg_total_s, 3)},
        {"wall_seconds", num(wall_total_s, 3)},
        {"seconds_per_iteration", num(sec_per_iter, 6)},
        {"prepare_nodes_per_second", num(setup_nps, 0)},
        {"node_iterations_per_second", num(node_iters_per_s, 0)},
        {"vram_gb", num(last_vram_gb, 3)},
        {"stream_gbps", num(stream_gbps_sum / static_cast<double>(passes), 1)},
        {"effective_gbps", num(eff_gbps_sum / static_cast<double>(passes), 1)},
        {"scroll_nodes", num(scroll_nodes, 0)},
        {"scroll_iterations_assumed", whole(assumed_iters)},
        {"scroll_seconds_prepare", num(scroll_prep_s, 1)},
        {"scroll_seconds_solve", num(scroll_solve_s, 1)},
        {"scroll_seconds", num(scroll_prep_s + scroll_solve_s, 1)},
    });
}

Json bench_field(const BenchmarkOptions& o, const RunOptions& run,
                 const std::array<std::size_t, 3>& scroll_shape, double field_sp_um) {
    const std::string precond = resolve_preconditioner(o);
    const auto cuda_ord = parse_cuda_ordinal(o.solver_device);
    if (precond == "schwarz-cuda") {
        check_runtime(cuda_ord.has_value(), "schwarz-cuda requires a CUDA solver_device");
        return bench_field_paris4_cuda(o, run, *cuda_ord, scroll_shape, field_sp_um);
    }

    const bool is_cuda = cuda_ord.has_value();
    const std::size_t ny = o.field_nodes ? *o.field_nodes : (is_cuda ? 128 : 64);
    const std::size_t nx = ny;
    const std::size_t nz = std::clamp<std::size_t>(ny / 2, 16, 64);
    const std::size_t nodes = nz * ny * nx;

    // Build synthetic problem once outside the solve loop so CPU fixture synthesis is
    // not extrapolated as production whole-scroll preparation time.
    auto syn = make_synthetic_scroll_field(nz, ny, nx, field_sp_um, false);
    Constraints c;
    c.fixed = Array{{nz, ny, nx}, std::vector<double>(nodes, std::numeric_limits<double>::quiet_NaN())};
    c.fixed.data[0] = syn.field.data[0];

    SolveOptions opt;
    opt.device = o.solver_device;
    opt.rtol = 1e-12;
    opt.maxiter = (precond == "schwarz") ? 12 : (precond == "jacobi" ? 250 : 60);
    opt.local_rtol = 1e-10;
    opt.chunk = 32;
    opt.halo = 2;
    opt.preconditioner = (precond == "schwarz") ? "amg" : precond;

    const auto t_stage0 = Clock::now();
    double solve_total_s = 0.0;
    std::uint64_t total_iters = 0;
    std::size_t passes = 0;
    bool last_converged = false;
    double last_rel = 0.0;

    for (;;) {
        if (run.stop && run.stop()) break;
        const auto ts0 = Clock::now();
        Solution sol = (precond == "schwarz")
                           ? solve_schwarz(syn.obs, syn.geom, opt, c)
                           : solve(syn.obs, syn.geom, opt, c);
        const double solve_s = seconds_since(ts0);

        solve_total_s += solve_s;
        total_iters += std::max<std::size_t>(1, sol.iterations);
        last_converged = sol.converged;
        last_rel = (sol.scale > 0.0) ? (sol.residual / sol.scale) : sol.residual;
        ++passes;

        if (seconds_since(t_stage0) >= o.seconds) break;
    }

    if (passes == 0) {
        return Json(Object{
            {"status", Json(std::string("CANCELLED"))},
            {"reason", Json(std::string("cancelled before completing a pass"))},
        });
    }

    const std::size_t assumed_iters = o.scroll_iterations
                                          ? *o.scroll_iterations
                                          : default_scroll_iterations(precond);
    const double sec_per_iter = (total_iters > 0) ? (solve_total_s / static_cast<double>(total_iters)) : 0.0;
    const double avg_iters_pass = (passes > 0) ? (static_cast<double>(total_iters) / static_cast<double>(passes)) : 0.0;
    const double node_iters_per_s = (solve_total_s > 0.0)
                                        ? (static_cast<double>(nodes) * static_cast<double>(total_iters) / solve_total_s)
                                        : 0.0;

    const double ratio = field_sp_um / o.voxel_um;
    const double scroll_nodes = (static_cast<double>(scroll_shape[0]) / ratio) *
                                (static_cast<double>(scroll_shape[1]) / ratio) *
                                (static_cast<double>(scroll_shape[2]) / ratio);
    const double scroll_solve_s = (node_iters_per_s > 0.0)
                                      ? (scroll_nodes * static_cast<double>(assumed_iters) / node_iters_per_s)
                                      : 0.0;

    return Json(Object{
        {"status", Json(std::string("OK"))},
        {"solver_backend", Json(std::string(is_cuda ? "wf_cuda" : "wf_cpu"))},
        {"device", Json(o.solver_device)},
        {"preconditioner", Json(precond)},
        {"grid_zyx", triple_sz({nz, ny, nx})},
        {"nodes", whole(nodes)},
        {"passes", whole(passes)},
        {"iterations_total", whole(total_iters)},
        {"avg_iterations_per_pass", num(avg_iters_pass, 2)},
        {"last_converged", Json(last_converged)},
        {"last_relative_residual", num(last_rel, 10)},
        {"prepare_seconds", num(0.0, 3)},
        {"solve_seconds", num(solve_total_s, 3)},
        {"wall_seconds", num(solve_total_s, 3)},
        {"seconds_per_iteration", num(sec_per_iter, 6)},
        {"prepare_nodes_per_second", num(0.0, 0)},
        {"node_iterations_per_second", num(node_iters_per_s, 0)},
        {"scroll_nodes", num(scroll_nodes, 0)},
        {"scroll_iterations_assumed", whole(assumed_iters)},
        {"scroll_seconds_prepare", num(0.0, 1)},
        {"scroll_seconds_solve", num(scroll_solve_s, 1)},
        {"scroll_seconds", num(scroll_solve_s, 1)},
    });
}

Json bench_mesh(const BenchmarkOptions& o, const RunOptions& run,
                const std::array<std::size_t, 3>& scroll_shape, double field_sp_um) {
    const std::size_t ny = o.mesh_nodes;
    const std::size_t nx = o.mesh_nodes;
    const std::size_t nz = std::clamp<std::size_t>(ny / 2, 16, 48);
    const std::size_t cells = (nz - 1) * (ny - 1) * (nx - 1);
    auto syn = make_synthetic_scroll_field(nz, ny, nx, field_sp_um, o.sheet_lock);

    SurfaceNetsOptions sn_opt;
    sn_opt.require_mask = true;
    sn_opt.cuda_surface = o.surface_cuda;
    SheetLockOptions lock_opt;
    lock_opt.enabled = o.sheet_lock;
    lock_opt.pixel_lock = false;
    lock_opt.cuda_surface = o.surface_cuda;

    SheetEvidence ev;
    if (o.sheet_lock) {
        ev.ct = &syn.ct;
        ev.ct_geometry = syn.ct_geom;
    }

    const auto t_stage0 = Clock::now();
    double extract_s = 0.0;
    double lock_s = 0.0;
    std::uint64_t total_faces = 0;
    std::uint64_t total_verts = 0;
    std::size_t last_faces = 0;
    std::size_t last_verts = 0;
    std::size_t passes = 0;

    for (;;) {
        if (run.stop && run.stop()) break;
        const double lv = syn.mid_level + 0.03 * static_cast<double>(passes % 5) - 0.06;
        const auto te0 = Clock::now();
        auto surf = extract_surface_nets(syn.field, syn.mask, syn.geom, lv, sn_opt);
        extract_s += seconds_since(te0);
        if (o.sheet_lock && !surf.mesh.faces.empty()) {
            const auto tl0 = Clock::now();
            (void)lock_mesh_to_sheet(surf.mesh, surf.normals, syn.field, syn.geom, 1.0, ev, lock_opt);
            lock_s += seconds_since(tl0);
        }
        last_faces = surf.mesh.faces.size();
        last_verts = surf.mesh.vertices.size();
        total_faces += last_faces;
        total_verts += last_verts;
        ++passes;
        if (seconds_since(t_stage0) >= o.seconds) break;
    }

    if (passes == 0) {
        return Json(Object{
            {"status", Json(std::string("CANCELLED"))},
            {"reason", Json(std::string("cancelled before completing a pass"))},
        });
    }
    const double tot_s = extract_s + lock_s;
    const double faces_per_s = (tot_s > 0.0 && total_faces > 0)
                                   ? (static_cast<double>(total_faces) / tot_s)
                                   : 0.0;
    const double cells_per_s = (extract_s > 0.0)
                                   ? (static_cast<double>(cells) * static_cast<double>(passes) / extract_s)
                                   : 0.0;
    const double sec_per_mfaces = (faces_per_s > 0.0) ? (1e6 / faces_per_s) : 0.0;
    const double faces_per_turn = estimate_faces_per_turn(scroll_shape, o.voxel_um, field_sp_um);
    const double per_turn_s = (faces_per_s > 0.0) ? (faces_per_turn / faces_per_s) : 0.0;
    const double scroll_s = per_turn_s * static_cast<double>(o.scroll_turns);

    return Json(Object{
        {"status", Json(std::string("OK"))},
        {"extractor", Json(std::string(o.surface_cuda.empty() ? "surface-nets" : "surface-nets-cuda"))},
        {"sheet_lock", Json(o.sheet_lock)},
        {"grid_zyx", triple_sz({nz, ny, nx})},
        {"passes", whole(passes)},
        {"vertices_per_pass", whole(last_verts)},
        {"vertices_total", whole(total_verts)},
        {"faces_per_pass", whole(last_faces)},
        {"faces_total", whole(total_faces)},
        {"extract_seconds", num(extract_s, 3)},
        {"lock_seconds", num(lock_s, 3)},
        {"wall_seconds", num(tot_s, 3)},
        {"cells_per_second", num(cells_per_s, 0)},
        {"faces_per_second", num(faces_per_s, 0)},
        {"seconds_per_million_faces", num(sec_per_mfaces, 2)},
        {"scroll_faces_per_turn_est", num(faces_per_turn, 0)},
        {"scroll_turns_assumed", whole(o.scroll_turns)},
        {"per_turn_seconds", num(per_turn_s, 2)},
        {"scroll_seconds", num(scroll_s, 1)},
    });
}

Json bench_slim(const BenchmarkOptions& o, const RunOptions& run,
                const std::array<std::size_t, 3>& scroll_shape, double field_sp_um) {
    const std::size_t ny = o.mesh_nodes;
    const std::size_t nx = o.mesh_nodes;
    const std::size_t nz = std::clamp<std::size_t>(ny / 2, 16, 48);
    auto syn = make_synthetic_scroll_field(nz, ny, nx, field_sp_um, false);

    // Cut an open C-arc cylinder so every flattening backend (fibre-slim, slim, lscm) gets a valid topological disk.
    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    const std::size_t pl = ny * nx;
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            const double dy = static_cast<double>(y) - cy;
            for (std::size_t x = 0; x < nx; ++x) {
                const double dx = static_cast<double>(x) - cx;
                if (dx < 0.0 && std::abs(dy) < 2.0) syn.mask.data[z * pl + y * nx + x] = 0.0;
            }
        }
    }

    SurfaceNetsOptions sn_opt;
    sn_opt.require_mask = true;
    const auto base = extract_surface_nets(syn.field, syn.mask, syn.geom, syn.mid_level, sn_opt);
    check_runtime(!base.mesh.faces.empty(), "synthetic benchmark mesh is empty");
    const double pitch_um = o.pitch_um ? *o.pitch_um : o.voxel_um;

    const auto t_stage0 = Clock::now();
    double slim_s = 0.0;
    double rast_s = 0.0;
    std::uint64_t total_iters = 0;
    std::uint64_t total_faces = 0;
    std::uint64_t total_pixels = 0;
    std::size_t passes = 0;
    bool last_conv = true;
    bool has_stretch = false;
    double last_stretch_p95 = 0.0;

    for (;;) {
        if (run.stop && run.stop()) break;
        Mesh m = base.mesh;
        const auto tf0 = Clock::now();
        if (o.flattening == "fibre-slim") {
            FibreAlignOptions fopt;
            fopt.solver = "auto";
            fopt.iterations = 40;
            fopt.rtol = 1e-6;
            fopt.cudss = o.cudss;
            fopt.cuda_surface = o.surface_cuda;
            fopt.precision = o.surface_precision;
            const auto rep = flatten_fibre_aligned(m, base.normals, fopt);
            total_iters += std::max<std::size_t>(1, rep.iterations);
            last_conv = rep.converged;
            has_stretch = true;
            last_stretch_p95 = rep.stretch_p95;
        } else if (o.flattening == "lscm") {
            if (!o.surface_cuda.empty()) flatten_cuda(m, o.surface_cuda, o.surface_precision);
            else flatten(m);
            total_iters += 1;
        } else if (o.flattening == "cuda-slim") {
            if (!o.surface_cuda.empty()) seed_lscm_cuda(m, o.surface_cuda, o.surface_precision);
            else seed_lscm(m);
            const auto rep = !o.cudss.empty()
                                 ? refine_cudss(m, 40, 1e-6, o.cudss)
                                 : refine_surface_cuda(m, 40, 1e-6, o.surface_cuda, o.surface_precision);
            total_iters += std::max<std::size_t>(1, rep.iterations);
            last_conv = rep.converged;
        } else {
            if (!o.surface_cuda.empty()) {
                seed_lscm_cuda(m, o.surface_cuda, o.surface_precision);
                const auto rep = refine_surface_cuda(m, 40, 1e-6, o.surface_cuda, o.surface_precision);
                total_iters += std::max<std::size_t>(1, rep.iterations);
                last_conv = rep.converged;
            } else {
                seed_lscm(m);
                const auto rep = refine_slim(m, 40, 1e-6);
                total_iters += std::max<std::size_t>(1, rep.iterations);
                last_conv = rep.converged;
            }
        }
        slim_s += seconds_since(tf0);

        const auto tr0 = Clock::now();
        const auto grid = rasterize_smooth_grid(
            m, base.normals, pitch_um, 67'108'864,
            o.surface_cuda.empty() ? nullptr : &o.surface_cuda);
        rast_s += seconds_since(tr0);

        total_faces += m.faces.size();
        total_pixels += grid.mask.data.size();
        ++passes;
        if (seconds_since(t_stage0) >= o.seconds) break;
    }

    if (passes == 0) {
        return Json(Object{
            {"status", Json(std::string("CANCELLED"))},
            {"reason", Json(std::string("cancelled before completing a pass"))},
        });
    }
    const double tot_s = slim_s + rast_s;
    const double faces_per_s = (tot_s > 0.0 && total_faces > 0)
                                   ? (static_cast<double>(total_faces) / tot_s)
                                   : 0.0;
    const double face_iters_per_s = (slim_s > 0.0 && total_iters > 0)
                                        ? (static_cast<double>(base.mesh.faces.size()) *
                                           static_cast<double>(total_iters) / slim_s)
                                        : 0.0;
    const double pixels_per_s = (rast_s > 0.0 && total_pixels > 0)
                                    ? (static_cast<double>(total_pixels) / rast_s)
                                    : 0.0;
    const double sec_per_mfaces = (faces_per_s > 0.0) ? (1e6 / faces_per_s) : 0.0;
    const double faces_per_turn = estimate_faces_per_turn(scroll_shape, o.voxel_um, field_sp_um);
    const double per_turn_s = (faces_per_s > 0.0) ? (faces_per_turn / faces_per_s) : 0.0;
    const double scroll_s = per_turn_s * static_cast<double>(o.scroll_turns);

    return Json(Object{
        {"status", Json(std::string("OK"))},
        {"flattening", Json(o.flattening)},
        {"pitch_um", num(pitch_um, 4)},
        {"passes", whole(passes)},
        {"vertices_per_pass", whole(base.mesh.vertices.size())},
        {"faces_per_pass", whole(base.mesh.faces.size())},
        {"faces_total", whole(total_faces)},
        {"iterations_total", whole(total_iters)},
        {"last_converged", Json(last_conv)},
        {"last_stretch_p95", has_stretch ? num(last_stretch_p95, 6) : Json()},
        {"slim_seconds", num(slim_s, 3)},
        {"rasterize_seconds", num(rast_s, 3)},
        {"wall_seconds", num(tot_s, 3)},
        {"faces_per_second", num(faces_per_s, 0)},
        {"face_iterations_per_second", num(face_iters_per_s, 0)},
        {"pixels_per_second", num(pixels_per_s, 0)},
        {"seconds_per_million_faces", num(sec_per_mfaces, 2)},
        {"scroll_faces_per_turn_est", num(faces_per_turn, 0)},
        {"scroll_turns_assumed", whole(o.scroll_turns)},
        {"per_turn_seconds", num(per_turn_s, 2)},
        {"scroll_seconds", num(scroll_s, 1)},
    });
}

Json extrapolate_preset(const std::string& name, const std::array<std::size_t, 3>& shape,
                        double vox_um, double fld_sp, std::size_t turns,
                        const BenchmarkOptions& o, const OccupancyBand& occ, const Object& stages) {
    bool has_winding = false, has_fibres = false, has_field = false, has_mesh = false, has_slim = false;
    double winding_mean_s = 0.0, winding_p10_s = 0.0, winding_p90_s = 0.0;
    double fibres_mean_s = 0.0;
    double field_s = 0.0;
    double mesh_turn_s = 0.0;
    double slim_turn_s = 0.0;

    if (const auto it = stages.find("winding"); it != stages.end() && it->second.at("status").str() == "OK") {
        const double rate = it->second.at("windows_per_second").number();
        if (rate > 0.0) {
            has_winding = true;
            const std::size_t ov = (o.wsm_window > o.wsm_stride) ? (o.wsm_window - o.wsm_stride) : 0;
            const double base = static_cast<double>(grid_windows(shape, o.wsm_stride, ov)) / rate;
            winding_p10_s = base * occ.p10;
            winding_mean_s = base * occ.mean;
            winding_p90_s = base * occ.p90;
        }
    }
    if (const auto it = stages.find("fibres"); it != stages.end() && it->second.at("status").str() == "OK") {
        const double rate = it->second.at("stream_windows_per_second").number();
        const double trace_spb = it->second.at("trace_seconds_per_block_thread").number();
        const std::uint64_t tracers = it->second.at("tracers").size_value();
        const std::uint64_t tb_side = it->second.has("trace_block") ? it->second.at("trace_block").size_value() : 0ULL;
        const std::size_t eff_win = it->second.at("window_size").size_value();
        const std::size_t eff_border = it->second.at("border").size_value();
        const std::size_t core = (eff_win > 2 * eff_border) ? (eff_win - 2 * eff_border) : eff_win;
        const double stream_base = (rate > 0.0) ? (static_cast<double>(grid_windows(shape, core, 0)) / rate) : 0.0;
        const double trace_base = (tracers > 0 && tb_side > 0 && trace_spb > 0.0)
                                      ? (static_cast<double>(grid_windows(shape, 2 * tb_side, 0)) * trace_spb /
                                         static_cast<double>(tracers))
                                      : 0.0;
        const double base = std::max(stream_base, trace_base);
        if (base > 0.0) {
            has_fibres = true;
            fibres_mean_s = base * occ.mean;
        }
    }
    if (const auto it = stages.find("field"); it != stages.end() && it->second.at("status").str() == "OK") {
        const double nps = it->second.at("prepare_nodes_per_second").number();
        const double nips = it->second.at("node_iterations_per_second").number();
        const std::size_t assumed_iters = it->second.at("scroll_iterations_assumed").size_value();
        const double r = fld_sp / vox_um;
        const double nodes = (static_cast<double>(shape[0]) / r) *
                             (static_cast<double>(shape[1]) / r) *
                             (static_cast<double>(shape[2]) / r);
        if (nps > 0.0) field_s += nodes / nps;
        if (nips > 0.0) field_s += nodes * static_cast<double>(assumed_iters) / nips;
        if (field_s > 0.0) has_field = true;
    }
    const double fpt = estimate_faces_per_turn(shape, vox_um, fld_sp);
    if (const auto it = stages.find("mesh"); it != stages.end() && it->second.at("status").str() == "OK") {
        const double fps = it->second.at("faces_per_second").number();
        if (fps > 0.0) {
            has_mesh = true;
            mesh_turn_s = fpt / fps;
        }
    }
    if (const auto it = stages.find("slim"); it != stages.end() && it->second.at("status").str() == "OK") {
        const double fps = it->second.at("faces_per_second").number();
        if (fps > 0.0) {
            has_slim = true;
            slim_turn_s = fpt / fps;
        }
    }

    List included, missing;
    auto mark = [&](const char* stage_name, bool ok) {
        if (ok) included.push_back(Json(std::string(stage_name)));
        else missing.push_back(Json(std::string(stage_name)));
    };
    mark("winding", has_winding);
    mark("fibres", has_fibres);
    mark("field", has_field);
    mark("mesh", has_mesh);
    mark("slim", has_slim);

    const bool has_phase_a = has_winding || has_field;
    const bool has_phase_b = has_mesh || has_slim;
    const bool has_any = has_phase_a || has_fibres || has_phase_b;
    const double turn_s = mesh_turn_s + slim_turn_s;
    const double all_turns_s = turn_s * static_cast<double>(turns);
    return Json(Object{
        {"name", Json(name)},
        {"shape_zyx", triple_sz(shape)},
        {"voxel_um", num(vox_um, 4)},
        {"field_spacing_um", num(fld_sp, 4)},
        {"turns", whole(turns)},
        {"stages_included", Json(std::move(included))},
        {"stages_missing", Json(std::move(missing))},
        {"winding_hours_mean", has_winding ? num(winding_mean_s / 3600.0, 2) : Json()},
        {"field_hours", has_field ? num(field_s / 3600.0, 2) : Json()},
        {"phase_a_field_hours_p10", has_phase_a ? num((winding_p10_s + field_s) / 3600.0, 2) : Json()},
        {"phase_a_field_hours_mean", has_phase_a ? num((winding_mean_s + field_s) / 3600.0, 2) : Json()},
        {"phase_a_field_hours_p90", has_phase_a ? num((winding_p90_s + field_s) / 3600.0, 2) : Json()},
        {"fibres_hours_mean", has_fibres ? num(fibres_mean_s / 3600.0, 2) : Json()},
        {"phase_b_per_turn_minutes", has_phase_b ? num(turn_s / 60.0, 2) : Json()},
        {"phase_b_all_turns_hours", has_phase_b ? num(all_turns_s / 3600.0, 2) : Json()},
        {"total_hours_mean", has_any ? num((winding_mean_s + fibres_mean_s + field_s + all_turns_s) / 3600.0, 2) : Json()},
    });
}

void print_summary_table(const Json& report) {
    events::emit_diagnostic(events::Level::info, "benchmark", "=== Sprezzatura Performance Benchmark Summary ===");
    const auto& stages = report.at("stages").object();
    std::ostringstream hdr;
    hdr << std::left << std::setw(10) << "Stage" << std::setw(10) << "Status"
        << std::setw(12) << "Wall(s)" << std::setw(26) << "Throughput"
        << "Whole-Scroll ETA (mean)";
    events::emit_diagnostic(events::Level::info, "benchmark", hdr.str());
    events::emit_diagnostic(events::Level::info, "benchmark", std::string(78, '-'));
    for (const char* name : {"winding", "fibres", "field", "mesh", "slim"}) {
        const auto it = stages.find(name);
        if (it == stages.end()) continue;
        const auto& st = it->second;
        const std::string status = st.at("status").str();
        std::ostringstream rate_s, eta_s;
        double wall = 0.0;
        if (status == "OK") {
            wall = st.at("wall_seconds").number();
            if (std::string(name) == "winding") {
                rate_s << std::fixed << std::setprecision(2) << st.at("windows_per_second").number() << " win/s";
                if (!st.at("scroll_seconds").is_null())
                    eta_s << std::fixed << std::setprecision(2) << (st.at("scroll_seconds").at("mean").number() / 3600.0) << " h";
                else if (st.has("warning"))
                    eta_s << st.at("warning").str();
            } else if (std::string(name) == "fibres") {
                rate_s << std::fixed << std::setprecision(2) << st.at("stream_windows_per_second").number() << " win/s";
                if (!st.at("scroll_seconds").is_null())
                    eta_s << std::fixed << std::setprecision(2) << (st.at("scroll_seconds").at("mean").number() / 3600.0) << " h";
                else if (st.has("warning"))
                    eta_s << st.at("warning").str();
            } else if (std::string(name) == "field") {
                const double nips = st.at("node_iterations_per_second").number();
                if (nips >= 1e9) {
                    rate_s << std::fixed << std::setprecision(2) << (nips / 1e9) << " Gnode-it/s";
                } else {
                    rate_s << std::fixed << std::setprecision(1) << (nips / 1e6) << " Mnode-it/s";
                }
                eta_s << std::fixed << std::setprecision(2) << (st.at("scroll_seconds").number() / 3600.0) << " h";
            } else {
                rate_s << std::fixed << std::setprecision(1) << (st.at("faces_per_second").number() / 1e3) << " kface/s";
                eta_s << std::fixed << std::setprecision(1) << (st.at("per_turn_seconds").number() / 60.0)
                      << " min/turn (" << std::setprecision(2) << (st.at("scroll_seconds").number() / 3600.0) << " h)";
            }
        } else {
            eta_s << (st.has("reason") ? st.at("reason").str() : (st.has("error") ? st.at("error").str() : "-"));
        }
        std::ostringstream row;
        row << std::left << std::setw(10) << name << std::setw(10) << status
            << std::setw(12) << std::fixed << std::setprecision(2) << wall
            << std::setw(26) << rate_s.str() << eta_s.str();
        events::emit_diagnostic(status == "FAILED" ? events::Level::error : events::Level::info,
                                "benchmark", row.str());
    }
    events::emit_diagnostic(events::Level::info, "benchmark", std::string(78, '-'));
}

}  // namespace

std::string benchmark(const BenchmarkOptions& o, const RunOptions& run) {
    require(run.output.has_filename() && run.output.filename() != "." && run.output.filename() != "..",
            "expected a named output directory");
    require(valid_sha256(run.binary_sha256), "invalid executable SHA-256 identity");
    require(o.mode == "synthetic" || o.mode == "real", "mode must be synthetic or real");
    require(std::isfinite(o.seconds) && o.seconds >= 0.5 && o.seconds <= 3600.0,
            "seconds must be in [0.5, 3600]");
    require(std::isfinite(o.voxel_um) && o.voxel_um > 0.0, "voxel_um must be positive");
    require(o.scroll_shape[0] >= 16 && o.scroll_shape[1] >= 16 && o.scroll_shape[2] >= 16,
            "scroll_shape axes must be >= 16");
    require(o.scroll_turns >= 1 && o.scroll_turns <= 500, "scroll_turns must be in [1, 500]");
    require(o.air >= -1 && o.air <= 255, "air must be in [-1, 255]");
    if (o.scroll_iterations)
        require(*o.scroll_iterations >= 1 && *o.scroll_iterations <= 1000000,
                "scroll_iterations must be in [1, 1000000]");
    if (o.pitch_um) require(std::isfinite(*o.pitch_um) && *o.pitch_um > 0.0, "pitch_um must be positive");
    require(o.wsm_window >= 64 && o.wsm_window <= 512, "wsm_window must be in [64, 512]");
    require(o.wsm_stride >= 16 && o.wsm_stride <= o.wsm_window, "wsm_stride must be in [16, wsm_window]");
    require(o.wsm_ratio >= 1 && o.wsm_ratio <= 64, "wsm_ratio must be in [1, 64]");
    require(o.wsm_window >= 2 * o.wsm_ratio, "wsm_window must be >= 2 * wsm_ratio");
    require(o.wsm_stride % o.wsm_ratio == 0, "wsm_stride must be divisible by wsm_ratio");
    require(o.wsm_batch >= 1 && o.wsm_batch <= 64, "wsm_batch must be in [1, 64]");
    require(o.fibres_crop >= 64 && o.fibres_crop <= 2048, "fibres_crop must be in [64, 2048]");
    require(o.fibres_window >= 64 && o.fibres_window <= 512 && o.fibres_window % 64 == 0,
            "fibres_window must be a multiple of 64 in [64, 512]");
    require(o.fibres_border <= 96 && o.fibres_border % 2 == 0 && 2 * o.fibres_border < o.fibres_window,
            "fibres_border must be an even integer in [0, 96] and < fibres_window / 2");
    require(o.fibres_batch >= 1 && o.fibres_batch <= 64, "fibres_batch must be in [1, 64]");
    require(o.tracer == "ridge" || o.tracer == "qual", "tracer must be ridge or qual");
    if (o.tracer == "ridge") require(o.fibres_border >= 8, "ridge tracer requires fibres_border >= 8");
    require(o.fibres_precision.empty() || o.fibres_precision == "bf16" || o.fibres_precision == "fp32",
            "fibres_precision must be bf16 or fp32");
    if (o.field_nodes) {
        require(*o.field_nodes >= 16 && *o.field_nodes <= 1024, "field_nodes must be in [16, 1024]");
    }
    require(o.mesh_nodes >= 24 && o.mesh_nodes <= 512, "mesh_nodes must be in [24, 512]");
    const auto cuda_ord = parse_cuda_ordinal(o.solver_device);
    const bool is_cuda_solver_dev = cuda_ord.has_value();
    const std::string precond = resolve_preconditioner(o);
    require(precond == "amg" || precond == "geometric" || precond == "jacobi" ||
                precond == "schwarz" || precond == "schwarz-cuda",
            "preconditioner must be amg, geometric, jacobi, schwarz or schwarz-cuda");
    if (is_cuda_solver_dev) {
        require(precond == "schwarz-cuda" || precond == "geometric" || precond == "jacobi",
                "CUDA solver_device supports schwarz-cuda, geometric or jacobi preconditioner");
    } else {
        require(precond != "schwarz-cuda", "schwarz-cuda requires a CUDA solver_device");
    }
    if (!o.cuda_solver.empty() && o.cuda_solver != "none") {
        require(has_usable_cuda_solver(o), "cuda_solver must be an executable file or 'none': " + o.cuda_solver.string());
    }
    if (precond == "schwarz-cuda") {
        require(has_usable_cuda_solver(o),
                "schwarz-cuda requires an executable --cuda-solver (paris4_wsm_ridge_global_cuda)");
    }
    require(o.flattening == "fibre-slim" || o.flattening == "slim" ||
                o.flattening == "cuda-slim" || o.flattening == "lscm",
            "flattening must be fibre-slim, slim, cuda-slim or lscm");
    if (o.flattening == "cuda-slim") {
        require(!o.cudss.empty() || !o.surface_cuda.empty(),
                "cuda-slim requires --cudss or --surface-cuda");
    }
    require(o.surface_precision == "auto" || o.surface_precision == "fp64" ||
                o.surface_precision == "mixed",
            "surface_precision must be auto, fp64 or mixed");
    if (o.occupied) require(std::isfinite(*o.occupied) && *o.occupied > 0.0 && *o.occupied <= 1.0,
                            "occupied must be in (0, 1]");
    require(!o.stages.empty(), "at least one stage must be selected");
    static const std::set<std::string> valid_stages{"winding", "fibres", "field", "mesh", "slim"};
    std::set<std::string> unique_stages;
    for (const auto& s : o.stages) {
        require(valid_stages.contains(s), "unknown benchmark stage: " + s);
        require(unique_stages.insert(s).second, "duplicate benchmark stage: " + s);
    }

    const double field_sp_um = o.field_spacing_um ? *o.field_spacing_um : (static_cast<double>(o.wsm_ratio) * o.voxel_um);
    require(std::isfinite(field_sp_um) && field_sp_um >= o.voxel_um, "field_spacing_um must be >= voxel_um");

    const bool want_wsm = unique_stages.contains("winding") && !o.wsm.empty();
    const bool want_fib = unique_stages.contains("fibres") && !o.fibres_model.empty();
    if (want_fib) require(o.air <= 254, "fibres stage requires air <= 254");
    if (want_wsm || want_fib) {
        require(!o.provider.empty() && o.provider.is_absolute() && fs::is_regular_file(o.provider) &&
                    ::access(o.provider.c_str(), X_OK) == 0,
                "inference stages require an absolute executable --provider (sprezzatura-nn)");
    }
    if (o.mode == "real") {
        require(!o.ct.empty(), "real mode requires --ct");
    } else {
        require(o.ct.empty(), "--ct requires --mode real");
    }

    const std::string wsm_pin = want_wsm ? resolve_pin(o.wsm_sha256, "wsm-v3", kWsmV3Pin, !want_fib) : "";
    const std::string fib_pin = want_fib ? resolve_pin(o.fibres_sha256, "fibre-v2", kFibreV2Pin, !want_wsm) : "";

    const Path parent = fs::canonical(fs::absolute(run.output).parent_path());
    const Path root = parent / run.output.filename();
    require(!fs::exists(fs::symlink_status(root)), "output directory already exists: " + root.string());
    require(fs::create_directory(root), "output directory already exists: " + root.string());

    Path ct_path;
    std::array<std::size_t, 3> ct_shape{0, 0, 0};
    std::array<std::size_t, 3> scroll_shape = o.scroll_shape;
    CleanupGuard cleanup_ct;

    if (o.mode == "real") {
        ct_path = fs::canonical(o.ct);
        const auto dims = array_shape(ct_path);
        require(dims.size() == 3 && dims[0] >= 2 && dims[1] >= 2 && dims[2] >= 2,
                "real --ct must be a rank-3 ZYX volume");
        ct_shape = {dims[0], dims[1], dims[2]};
        scroll_shape = ct_shape;
    } else if (want_wsm || want_fib) {
        const std::size_t wsm_need = o.wsm_window + 3 * o.wsm_stride;  // fits up to 4x4x4 windows
        const std::size_t side = std::max<std::size_t>(want_wsm ? wsm_need : 0, want_fib ? o.fibres_crop : 0);
        ct_shape = {side, side, side};
        ct_path = root / "synthetic_ct.npy";
        cleanup_ct.path = ct_path;
        cleanup_ct.active = !o.keep;
        write_synthetic_spiral_ct(ct_path, ct_shape);
    }

    OccupancyBand occ;
    if (o.occupied) {
        occ.min_v = occ.p10 = occ.mean = occ.p90 = occ.max_v = *o.occupied;
        occ.source = "explicit_occupied";
    }

    const std::string started = utc_now();
    const auto t_all0 = Clock::now();
    Object stages_json;
    bool any_failed = false;
    bool any_cancelled = false;

    for (const auto& stage : o.stages) {
        if (run.stop && run.stop()) {
            stages_json[stage] = Json(Object{
                {"status", Json(std::string("CANCELLED"))},
                {"reason", Json(std::string("cancelled before stage started"))},
            });
            any_cancelled = true;
            continue;
        }
        events::Stage watched("benchmark." + stage);
        {
            std::ostringstream msg;
            msg << "running stage=" << stage << " target_seconds=" << o.seconds;
            events::emit_diagnostic(events::Level::info, "benchmark", msg.str());
        }
        try {
            if (stage == "winding") {
                stages_json[stage] = bench_winding(o, run, root / "winding", ct_path, ct_shape, scroll_shape, occ, wsm_pin);
            } else if (stage == "fibres") {
                stages_json[stage] = bench_fibres(o, run, root / "fibres", ct_path, ct_shape, scroll_shape, occ, fib_pin);
            } else if (stage == "field") {
                stages_json[stage] = bench_field(o, run, scroll_shape, field_sp_um);
            } else if (stage == "mesh") {
                stages_json[stage] = bench_mesh(o, run, scroll_shape, field_sp_um);
            } else if (stage == "slim") {
                stages_json[stage] = bench_slim(o, run, scroll_shape, field_sp_um);
            }
            const auto st_str = stages_json[stage].at("status").str();
            if (st_str == "CANCELLED") { any_cancelled = true; watched.done("paused"); }
            else if (st_str == "FAILED") { any_failed = true; watched.done("failed"); }
            else watched.done("ok");
            events::log_info("benchmark." + stage, "stage finished status=" + st_str, stages_json[stage].dump());
        } catch (const std::exception& e) {
            stages_json[stage] = Json(Object{
                {"status", Json(std::string("FAILED"))},
                {"error", Json(std::string(e.what()))},
            });
            events::log_error("benchmark." + stage, std::string("stage failed: ") + e.what());
            watched.done("failed");
            any_failed = true;
        }
    }

    const Json target_eta = extrapolate_preset("target", scroll_shape, o.voxel_um, field_sp_um,
                                               o.scroll_turns, o, occ, stages_json);
    List presets;
    presets.push_back(extrapolate_preset("PHerc1447", {24300, 6400, 6400}, 8.64, 17.28, 50, o, occ, stages_json));
    presets.push_back(extrapolate_preset("PHerc0175A", {12750, 9376, 9376}, 7.91, 15.82, 50, o, occ, stages_json));
    presets.push_back(extrapolate_preset("Paris4_fibres", {10000, 5120, 5888}, 9.60, 19.20, 60, o, occ, stages_json));

    const std::string top_status = any_failed ? "FAILED" : (any_cancelled ? "CANCELLED" : "COMPLETE");
    Object report{
        {"schema", Json(std::string("sprezzatura-benchmark-v1"))},
        {"status", Json(top_status)},
        {"scope", Json(std::string("performance_benchmark_only"))},
        {"physical_review", Json(std::string("unassessed"))},
        {"started_utc", Json(started)},
        {"binary_sha256", Json(run.binary_sha256)},
        {"mode", Json(o.mode)},
        {"seconds_per_stage", num(o.seconds, 2)},
        {"total_wall_seconds", num(seconds_since(t_all0), 2)},
        {"host", Json(collect_host_info())},
        {"scroll_target", Json(Object{
                              {"shape_zyx", triple_sz(scroll_shape)},
                              {"voxel_um", num(o.voxel_um, 4)},
                              {"field_spacing_um", num(field_sp_um, 4)},
                              {"turns", whole(o.scroll_turns)},
                              {"occupied", occupancy_json(occ)},
                          })},
        {"stages", Json(std::move(stages_json))},
        {"eta_summary", target_eta},
        {"scroll_presets", Json(std::move(presets))},
    };

    const Json doc(std::move(report));
    write_json_atomic(root / "BENCHMARK.json", doc);
    print_summary_table(doc);
    if (any_failed) throw std::runtime_error("one or more benchmark stages failed; see " + (root / "BENCHMARK.json").string());
    return doc.dump();
}

}  // namespace wf::flow
