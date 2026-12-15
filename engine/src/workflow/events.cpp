#include "wf/events.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <unistd.h>

namespace wf::flow::events {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string timestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const std::time_t whole = static_cast<std::time_t>(ms / 1000);
    std::tm utc{};
    gmtime_r(&whole, &utc);
    char text[96];
    std::snprintf(text, sizeof text, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", utc.tm_year + 1900,
                  utc.tm_mon + 1, utc.tm_mday, utc.tm_hour, utc.tm_min, utc.tm_sec,
                  static_cast<int>(ms % 1000));
    return text;
}

std::string real(double value) {
    if (!std::isfinite(value)) return "null";
    char text[32];
    const auto end = std::to_chars(text, text + sizeof text, value).ptr;
    return std::string(text, end);
}

// One field list in emission order. Values are already JSON.
struct Fields {
    std::string text;
    Fields& raw(std::string_view key, std::string_view json) {
        text += ",";
        text += quote_json(key);
        text += ":";
        text += json;
        return *this;
    }
    Fields& str(std::string_view key, std::string_view value) { return raw(key, quote_json(value)); }
    Fields& num(std::string_view key, double value) { return raw(key, real(value)); }
    Fields& count(std::string_view key, std::uint64_t value) { return raw(key, std::to_string(value)); }
};

#ifdef __linux__
std::optional<std::uint64_t> meminfo(std::string_view name) {
    std::ifstream file("/proc/meminfo");
    std::string key;
    std::uint64_t kib = 0;
    std::string unit;
    while (file >> key >> kib) {
        std::getline(file, unit);
        if (key == name) return kib * 1024;
    }
    return std::nullopt;
}
std::optional<std::uint64_t> resident() {
    std::ifstream file("/proc/self/statm");
    std::uint64_t size = 0, pages = 0;
    if (!(file >> size >> pages)) return std::nullopt;
    return pages * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
}
#else
std::optional<std::uint64_t> meminfo(std::string_view) { return std::nullopt; }
std::optional<std::uint64_t> resident() { return std::nullopt; }
#endif


// Optional NVIDIA counters through the management library of the driver.
// The library is absent on a CPU host. A failed call disables the counters.
struct Nvml {
    struct Utilization { unsigned gpu, memory; };
    struct Memory { unsigned long long total, free, used; };
    void* library = nullptr;
    int (*shutdown)() = nullptr;
    int (*device)(unsigned, void**) = nullptr;
    int (*utilization)(void*, Utilization*) = nullptr;
    int (*memory)(void*, Memory*) = nullptr;
    unsigned count = 0;

    static std::unique_ptr<Nvml> load() {
        const char* chosen = std::getenv("SPREZZATURA_NVML");
        const char* target = "libnvidia-ml.so.1";
        Path resolved;
        if (chosen != nullptr) {
            if (!*chosen) return nullptr;
            const Path p(chosen);
            std::error_code ec;
            if (!p.is_absolute() || !fs::is_regular_file(fs::symlink_status(p, ec)) || ec)
                return nullptr;
            resolved = fs::canonical(p, ec);
            if (ec) return nullptr;
            target = resolved.c_str();
        }
        auto n = std::make_unique<Nvml>();
        n->library = dlopen(target, RTLD_NOW | RTLD_LOCAL);
        if (!n->library) return nullptr;
        auto symbol = [&](const char* name) { return dlsym(n->library, name); };
        const auto init = reinterpret_cast<int (*)()>(symbol("nvmlInit_v2"));
        const auto total = reinterpret_cast<int (*)(unsigned*)>(symbol("nvmlDeviceGetCount_v2"));
        n->shutdown = reinterpret_cast<int (*)()>(symbol("nvmlShutdown"));
        n->device = reinterpret_cast<int (*)(unsigned, void**)>(symbol("nvmlDeviceGetHandleByIndex_v2"));
        n->utilization = reinterpret_cast<int (*)(void*, Utilization*)>(symbol("nvmlDeviceGetUtilizationRates"));
        n->memory = reinterpret_cast<int (*)(void*, Memory*)>(symbol("nvmlDeviceGetMemoryInfo"));
        if (!init || !total || !n->shutdown || !n->device || !n->utilization || !n->memory || init() != 0) {
            n->shutdown = nullptr;
            return nullptr;
        }
        if (total(&n->count) != 0 || !n->count) return nullptr;
        return n;
    }
    // Append the "gpus" member. Return the largest utilization, or -1.
    double sample(Fields& f) const {
        std::string list = "[";
        double busiest = -1;
        for (unsigned i = 0; i < count; ++i) {
            void* handle = nullptr;
            Utilization u{};
            Memory m{};
            if (device(i, &handle) != 0 || utilization(handle, &u) != 0 || memory(handle, &m) != 0) return -1;
            const double use = u.gpu / 100.0;
            busiest = std::max(busiest, use);
            if (i) list += ',';
            list += R"({"index":)" + std::to_string(i) + R"(,"utilization":)" + real(use) +
                    R"(,"memory_used_bytes":)" + std::to_string(m.used) + R"(,"memory_total_bytes":)" +
                    std::to_string(m.total) + "}";
        }
        f.raw("gpus", list + "]");
        return busiest;
    }
    ~Nvml() {
        if (shutdown) shutdown();
        if (library) dlclose(library);
    }
};

struct Episode {
    bool active = false;
};

struct State {
    std::mutex mutex;
    std::condition_variable wake;
    int fd = -1;
    ~State() { if (fd >= 0) ::close(fd); }
    bool failed = false, closing = false, crash_installed = false;
    std::uint64_t seq = 0, attempt = 1;
    std::string run_id, stage;
    Path output;
    Limits limits;
    Clock::time_point opened, activity;
    std::thread watchdog;
    Episode stall, disk, memory, gpu;
    Clock::time_point gpu_busy;
    std::unique_ptr<Nvml> nvml;
    bool nvml_tried = false;
    std::array<struct sigaction, 5> previous_signals{};
    struct Trend { double last = 0; std::size_t rises = 0; bool seen = false, warned = false; };
    std::map<std::string, Trend, std::less<>> trends;
};

State* state = nullptr;  // owned between open and close
std::atomic<bool> stop_flag{false};

constexpr std::array<int, 5> crash_signals{SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT};

// Storage for the fatal signal record. The handler uses only these bytes.
char crash_prefix[160];
std::atomic<std::size_t> crash_length{0};
std::atomic<int> crash_fd{-1};

void write_all(State& s, const std::string& line, bool sync) {
    if (s.fd < 0 || s.failed) return;
    // One write per record keeps each line whole after an abrupt exit.
    const auto n = ::write(s.fd, line.data(), line.size());
    if (n != static_cast<ssize_t>(line.size()) || (sync && ::fsync(s.fd) != 0)) {
        s.failed = true;
        std::cerr << "sprezzatura: event log disabled: " << std::strerror(errno) << '\n';
    }
}

// Call with the mutex held.
void emit(State& s, std::string_view event, std::string_view stage, const Fields& fields, bool sync = false) {
    std::string line = R"({"v":1,"seq":)" + std::to_string(s.seq++) + R"(,"time":)" + quote_json(timestamp()) +
                       R"(,"elapsed_s":)" + real(seconds_since(s.opened)) + R"(,"run_id":)" + quote_json(s.run_id) +
                       R"(,"attempt":)" + std::to_string(s.attempt) + R"(,"event":)" + quote_json(event);
    if (!stage.empty()) line += R"(,"stage":)" + quote_json(stage);
    line += fields.text;
    line += "}\n";
    write_all(s, line, sync);
}

void raise_warning(State& s, std::string_view kind, std::string_view message, bool may_stop = true) {
    const bool stop = may_stop && s.limits.policy == Policy::stop;
    emit(s, "warning", s.stage,
         Fields{}.str("kind", kind).str("message", message).str("action", stop ? "stop" : "none"), true);
    if (stop) stop_flag.store(true);
}

void recover(State& s, std::string_view kind) {
    emit(s, "recovered", s.stage, Fields{}.str("kind", kind), true);
}

void check(State& s, Episode& episode, bool bad, std::string_view kind, const std::string& message,
           bool may_stop = true) {
    if (bad && !episode.active) raise_warning(s, kind, message, may_stop);
    if (!bad && episode.active) recover(s, kind);
    episode.active = bad;
}

void heartbeat(State& s) {
    Fields f;
    const double age = seconds_since(s.activity);
    f.num("progress_age_s", age);
    if (auto rss = resident()) f.count("rss_bytes", *rss);
    const auto total = meminfo("MemTotal:"), available = meminfo("MemAvailable:");
    if (total && available) f.count("memory_total_bytes", *total).count("memory_available_bytes", *available);
    std::error_code ec;
    const auto space = fs::space(s.output.empty() ? Path(".") : s.output.parent_path(), ec);
    if (!ec) f.count("disk_total_bytes", space.capacity).count("disk_free_bytes", space.available);
    if (!s.nvml_tried) {
        s.nvml_tried = true;
        s.nvml = Nvml::load();
        s.gpu_busy = Clock::now();
    }
    const double busiest = s.nvml ? s.nvml->sample(f) : -1;
    emit(s, "heartbeat", s.stage, f);
    const auto& l = s.limits;
    if (busiest >= 0 && l.gpu_idle_seconds > 0) {
        if (busiest >= l.gpu_idle_max) s.gpu_busy = Clock::now();
        const double idle = seconds_since(s.gpu_busy);
        // An idle device is a cost signal. It never stops the work.
        check(s, s.gpu, idle > l.gpu_idle_seconds, "gpu_idle", "every GPU idle for " + real(idle) + " s", false);
    }
    check(s, s.stall, l.stall_seconds > 0 && age > l.stall_seconds, "stall",
          "no progress for " + real(age) + " s");
    if (!ec && space.capacity && l.disk_free_min > 0) {
        const double free = static_cast<double>(space.available) / static_cast<double>(space.capacity);
        check(s, s.disk, free < l.disk_free_min, "disk_low", "free disk fraction " + real(free));
    }
    if (total && available && *total && l.memory_used_max > 0) {
        const double used = 1.0 - static_cast<double>(*available) / static_cast<double>(*total);
        check(s, s.memory, used > l.memory_used_max, "memory_high", "used memory fraction " + real(used));
    }
}

void watch(State& s) {
    std::unique_lock lock(s.mutex);
    const auto period = std::chrono::duration<double>(s.limits.heartbeat_seconds);
    while (!s.wake.wait_for(lock, period, [&] { return s.closing; })) heartbeat(s);
}

void crash(int sig) {
    const int saved_errno = errno;
    const int fd = crash_fd.load();
    const auto n = crash_length.load();
    if (fd >= 0 && n) {
        char line[200];
        std::memcpy(line, crash_prefix, n);
        std::size_t at = n;
        char digits[12];
        int count = 0;
        for (int v = sig; v > 0; v /= 10) digits[count++] = static_cast<char>('0' + v % 10);
        while (count) line[at++] = digits[--count];
        line[at++] = '}';
        line[at++] = '\n';
        const auto ignored = ::write(fd, line, at);
        (void)ignored;
    }
    // SA_RESETHAND restored the default action. Repeat the signal to keep
    // the original exit status and core dump behaviour.
    errno = saved_errno;
    ::raise(sig);
}

double number(const char* name, double fallback, double low, double high) {
    const char* text = std::getenv(name);
    if (!text) return fallback;
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end || !(value >= low && value <= high))
        throw std::invalid_argument(std::string("invalid ") + name);
    return value;
}

// A truncated history can have gaps. Continue after its largest start number.
void adopt(State& s, const Path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot read event log history");
    std::string line;
    bool unfinished = false;
    while (std::getline(in, line)) {
        unfinished = in.eof();
        if (line.find(R"("event":"run.start")") == std::string::npos) continue;
        try {
            const auto record = parse_json(line);
            const auto previous = record.at("attempt").size_value();
            if (previous == 0) continue;
            if (s.attempt == 1) s.run_id = record.at("run_id").str();
            if (previous >= s.attempt) s.attempt = static_cast<std::uint64_t>(previous) + 1;
            if (s.attempt == 0) break;
        } catch (const std::exception&) {
        }
    }
    if (s.attempt == 0) throw std::runtime_error("event log attempt counter exhausted");
    if (in.bad()) throw std::runtime_error("failed to read event log history");
    // Isolate a record cut by a full disk from the first new record.
    if (unfinished) write_all(s, "\n", false);
}
}  // namespace

Limits limits_from_environment() {
    Limits l;
    if (const char* mode = std::getenv("SPREZZATURA_WATCHDOG")) {
        const std::string_view value = mode;
        if (value == "off") l.watchdog = false;
        else if (value == "stop") l.policy = Policy::stop;
        else if (value != "warn") throw std::invalid_argument("invalid SPREZZATURA_WATCHDOG");
    }
    l.heartbeat_seconds = number("SPREZZATURA_HEARTBEAT_SECONDS", l.heartbeat_seconds, 0.01, 86400);
    l.stall_seconds = number("SPREZZATURA_STALL_SECONDS", l.stall_seconds, 0, 31536000);
    l.disk_free_min = number("SPREZZATURA_DISK_FREE_MIN", l.disk_free_min, 0, 1);
    l.memory_used_max = number("SPREZZATURA_MEMORY_USED_MAX", l.memory_used_max, 0, 1);
    l.gpu_idle_seconds = number("SPREZZATURA_GPU_IDLE_SECONDS", l.gpu_idle_seconds, 0, 31536000);
    l.residual_rising = static_cast<std::size_t>(
        number("SPREZZATURA_RESIDUAL_RISING", static_cast<double>(l.residual_rising), 0, 1e6));
    return l;
}

Path log_path(const Path& output) {
    if (const char* chosen = std::getenv("SPREZZATURA_EVENTS")) {
        const std::string_view value = chosen;
        if (value == "off") return {};
        if (value.empty()) throw std::invalid_argument("invalid SPREZZATURA_EVENTS");
        return fs::absolute(Path(value));
    }
    auto file = output;
    file += ".events.jsonl";
    return file;
}

void open(const Path& file, std::string_view command, std::string_view binary_sha256, const Path& output,
          const Limits& limits) {
    if (state) throw std::logic_error("event log already open");
    auto owned = std::make_unique<State>();
    auto& s = *owned;
    s.fd = ::open(file.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0600);
    if (s.fd < 0) throw std::runtime_error("cannot open event log " + file.string() + ": " + std::strerror(errno));
    s.limits = limits;
    s.output = output;
    s.opened = s.activity = Clock::now();
    std::random_device device;
    std::ostringstream id;
    for (int i = 0; i < 4; ++i) id << std::hex << std::setw(8) << std::setfill('0') << device();
    s.run_id = id.str();
    char host[256]{};
    if (gethostname(host, sizeof host - 1) != 0) host[0] = '\0';
    Fields f;
    f.str("schema", schema).str("command", command).str("host", host).count("pid", static_cast<std::uint64_t>(getpid()))
        .str("binary_sha256", binary_sha256).str("output", output.string())
        .str("watchdog", !limits.watchdog ? "off" : limits.policy == Policy::stop ? "stop" : "warn")
        .num("heartbeat_seconds", limits.heartbeat_seconds).num("stall_seconds", limits.stall_seconds)
        .num("disk_free_min", limits.disk_free_min).num("memory_used_max", limits.memory_used_max)
        .count("residual_rising", limits.residual_rising).num("gpu_idle_seconds", limits.gpu_idle_seconds);
    {
        std::lock_guard lock(s.mutex);
        // Reserve the next attempt by publishing its start under one process lock.
        // Bound the wait so an unrelated lock holder cannot stop a reconstruction.
        const auto deadline = Clock::now() + std::chrono::seconds(2);
        while (::flock(s.fd, LOCK_EX | LOCK_NB) < 0) {
            if ((errno != EWOULDBLOCK && errno != EINTR) || Clock::now() >= deadline)
                throw std::runtime_error("cannot reserve event log attempt");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        adopt(s, file);
        emit(s, "run.start", {}, f, true);
        if (::flock(s.fd, LOCK_UN) < 0) throw std::runtime_error("cannot release event log lock");
    }
    const std::string prefix = R"({"v":1,"run_id":)" + quote_json(s.run_id) + R"(,"attempt":)" +
                               std::to_string(s.attempt) + R"(,"event":"crash","signal":)";
    if (limits.install_crash_handler && prefix.size() < sizeof crash_prefix) {
        std::memcpy(crash_prefix, prefix.data(), prefix.size());
        crash_length.store(prefix.size());
        crash_fd.store(s.fd);
        struct sigaction action {};
        action.sa_handler = crash;
        action.sa_flags = static_cast<int>(SA_RESETHAND | SA_NODEFER);
        sigemptyset(&action.sa_mask);
        for (std::size_t i = 0; i < crash_signals.size(); ++i)
            ::sigaction(crash_signals[i], &action, &s.previous_signals[i]);
        s.crash_installed = true;
    }
    stop_flag.store(false);
    state = owned.release();
    if (limits.watchdog) state->watchdog = std::thread(watch, std::ref(*state));
}

bool active() { return state != nullptr; }
bool stop_requested() { return stop_flag.load(); }

void stage_start(std::string_view stage) {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    state->stage = stage;
    state->activity = Clock::now();
    emit(*state, "stage.start", stage, {});
}

void stage_end(std::string_view stage, std::string_view status) {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    state->activity = Clock::now();
    emit(*state, "stage.end", stage, Fields{}.str("status", status), true);
    if (state->stage == stage) state->stage.clear();
}

void progress(std::string_view stage, std::uint64_t done, std::uint64_t total, std::optional<double> residual) {
    if (!state) return;
    auto& s = *state;
    std::lock_guard lock(s.mutex);
    s.activity = Clock::now();
    const bool stalled = s.stall.active;
    s.stall.active = false;
    Fields f;
    f.count("done", done).count("total", total);
    if (residual) f.num("residual", *residual);
    emit(s, "progress", stage, f);
    if (stalled) recover(s, "stall");
    if (!residual) return;
    auto& trend = s.trends[std::string(stage)];
    if (!std::isfinite(*residual)) {
        raise_warning(s, "residual_nonfinite", "residual is not finite at step " + std::to_string(done));
        return;
    }
    trend.rises = trend.seen && *residual > trend.last ? trend.rises + 1 : 0;
    if (!trend.rises && trend.warned) {
        trend.warned = false;
        recover(s, "residual_rising");
    }
    trend.last = *residual;
    trend.seen = true;
    if (s.limits.residual_rising && trend.rises >= s.limits.residual_rising && !trend.warned) {
        trend.warned = true;
        raise_warning(s, "residual_rising",
                      "residual rose " + std::to_string(trend.rises) + " consecutive times, now " + real(*residual));
    }
}

void warning(std::string_view kind, std::string_view message) {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    emit(*state, "warning", state->stage, Fields{}.str("kind", kind).str("message", message).str("action", "none"),
         true);
}

void error(std::string_view message, std::string_view kind) {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    auto fields = Fields{}.str("message", message);
    if (!kind.empty()) fields.str("class", kind);
    emit(*state, "error", state->stage, std::move(fields), true);
}

void close(std::string_view status, int exit_code, std::string_view result) {
    if (!state) return;
    std::unique_ptr<State> s(state);
    {
        std::lock_guard lock(s->mutex);
        s->closing = true;
    }
    s->wake.notify_all();
    if (s->watchdog.joinable()) s->watchdog.join();
    state = nullptr;
    crash_fd.store(-1);
    crash_length.store(0);
    if (s->crash_installed) {
        for (std::size_t i = 0; i < crash_signals.size(); ++i)
            ::sigaction(crash_signals[i], &s->previous_signals[i], nullptr);
    }
    std::lock_guard lock(s->mutex);
    emit(*s, "run.end", {},
         Fields{}.str("status", status).str("result", result).count("exit_code", static_cast<std::uint64_t>(exit_code))
             .num("seconds", seconds_since(s->opened)),
         true);
}

Stage::Stage(std::string_view name) : name_(name) { stage_start(name_); }
void Stage::done(std::string_view status) {
    if (!open_) return;
    open_ = false;
    stage_end(name_, status);
}
Stage::~Stage() {
    if (open_) stage_end(name_, "failed");
}

}  // namespace wf::flow::events
