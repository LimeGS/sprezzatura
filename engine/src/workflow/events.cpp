#include "wf/events.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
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

std::mutex stderr_mutex;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string timestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const std::time_t whole = static_cast<std::time_t>(ms / 1000);
    int frac = static_cast<int>(ms % 1000);
    if (frac < 0) frac += 1000;
    std::tm utc{};
    gmtime_r(&whole, &utc);
    char text[96];
    std::snprintf(text, sizeof text, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", utc.tm_year + 1900,
                  utc.tm_mon + 1, utc.tm_mday, utc.tm_hour, utc.tm_min, utc.tm_sec, frac);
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

std::string sanitize_single_line(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        if (c == '\r') continue;
        if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

bool write_fd_complete(int fd, const char* data, std::size_t size, bool sync) {
    std::size_t off = 0;
    while (off < size) {
        const auto n = ::write(fd, data + off, size - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<std::size_t>(n);
    }
    if (sync) {
        while (::fsync(fd) != 0) {
            if (errno == EINTR) continue;
            return false;
        }
    }
    return true;
}

void write_stderr_line(const std::string& line) {
    std::lock_guard lock(stderr_mutex);
    std::string payload = line;
    if (payload.empty() || payload.back() != '\n') payload.push_back('\n');
    (void)write_fd_complete(STDERR_FILENO, payload.data(), payload.size(), false);
}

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
    int text_fd = -1;
    ~State() {
        if (fd >= 0) ::close(fd);
        if (text_fd >= 0) ::close(text_fd);
    }
    bool failed = false, text_failed = false, closing = false, crash_installed = false;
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
std::atomic<int> active_log_level{static_cast<int>(Level::off)};

constexpr std::array<int, 5> crash_signals{SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT};

// Storage for the fatal signal record. The handler uses only these bytes.
char crash_run_id[40];
std::atomic<std::size_t> crash_run_id_len{0};
std::atomic<std::uint64_t> crash_attempt{0};
std::atomic<int> crash_fd{-1};
std::atomic<int> crash_text_fd{-1};

void write_all(State& s, const std::string& line, bool sync) {
    if (s.fd < 0 || s.failed) return;
    if (!write_fd_complete(s.fd, line.data(), line.size(), sync)) {
        s.failed = true;
        write_stderr_line(format_log_line(Level::error, "events",
            std::string("sprezzatura: event log disabled: ") + std::strerror(errno)));
    }
}

void write_text_line(State& s, const std::string& line, bool sync) {
    if (s.text_fd < 0 || s.text_failed) return;
    std::string payload = line;
    if (payload.empty() || payload.back() != '\n') payload.push_back('\n');
    if (!write_fd_complete(s.text_fd, payload.data(), payload.size(), sync)) {
        s.text_failed = true;
        write_stderr_line(format_log_line(Level::error, "events",
            std::string("sprezzatura: text log disabled: ") + std::strerror(errno)));
    }
}

std::string format_line_with_time(const std::string& ts, Level level, std::string_view component,
                                  std::string_view message) {
    std::string out;
    out.reserve(ts.size() + component.size() + message.size() + 16);
    out += ts;
    out += " [";
    out += level_name(level);
    out += ']';
    if (!component.empty()) {
        out += " [";
        out += component;
        out += ']';
    }
    if (!message.empty()) {
        out += ' ';
        out += sanitize_single_line(message);
    }
    return out;
}

// Call with the mutex held.
void emit(State& s, Level level, std::string_view event, std::string_view stage, const Fields& fields,
          bool sync = false, std::string_view text_component = {}, std::string_view text_summary = {}) {
    const std::string ts = timestamp();
    std::string line = R"({"v":1,"seq":)" + std::to_string(s.seq++) + R"(,"time":)" + quote_json(ts) +
                       R"(,"elapsed_s":)" + real(seconds_since(s.opened)) + R"(,"level":)" +
                       quote_json(level_name(level)) + R"(,"run_id":)" + quote_json(s.run_id) +
                       R"(,"attempt":)" + std::to_string(s.attempt) + R"(,"event":)" + quote_json(event);
    if (!stage.empty()) line += R"(,"stage":)" + quote_json(stage);
    line += fields.text;
    line += "}\n";
    write_all(s, line, sync);
    if (s.text_fd >= 0 && !s.text_failed && static_cast<int>(level) >= static_cast<int>(s.limits.log_level)) {
        const std::string_view comp = !text_component.empty() ? text_component : (!stage.empty() ? stage : event);
        const std::string msg = !text_summary.empty() ? std::string(text_summary) : std::string(event);
        write_text_line(s, format_line_with_time(ts, level, comp, msg), sync);
    }
}

void raise_warning(State& s, std::string_view kind, std::string_view message, bool may_stop = true) {
    const bool stop = may_stop && s.limits.policy == Policy::stop;
    emit(s, Level::warn, "warning", s.stage,
         Fields{}.str("kind", kind).str("message", message).str("action", stop ? "stop" : "none"), true,
         "watchdog", std::string(kind) + ": " + std::string(message) + (stop ? " (action=stop)" : ""));
    if (static_cast<int>(Level::warn) >= static_cast<int>(s.limits.stderr_level))
        write_stderr_line(format_log_line(Level::warn, "watchdog",
            std::string(kind) + ": " + std::string(message)));
    if (stop) stop_flag.store(true);
}

void recover(State& s, std::string_view kind) {
    emit(s, Level::info, "recovered", s.stage, Fields{}.str("kind", kind), true,
         "watchdog", "recovered: " + std::string(kind));
    if (static_cast<int>(Level::info) >= static_cast<int>(s.limits.stderr_level))
        write_stderr_line(format_log_line(Level::info, "watchdog", "recovered: " + std::string(kind)));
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
    emit(s, Level::debug, "heartbeat", s.stage, f, false, "watchdog",
         "heartbeat progress_age_s=" + real(age));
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

// Async-signal-safe helpers for crash records.
void append_str(char* buf, std::size_t& pos, std::size_t cap, const char* s, std::size_t len) noexcept {
    for (std::size_t i = 0; i < len && pos < cap; ++i) buf[pos++] = s[i];
}
void append_lit(char* buf, std::size_t& pos, std::size_t cap, const char* s) noexcept {
    while (*s && pos < cap) buf[pos++] = *s++;
}
void append_fixed(char* buf, std::size_t& pos, std::size_t cap, std::int64_t value, int width) noexcept {
    char tmp[16];
    if (value < 0) value = 0;
    for (int i = width - 1; i >= 0; --i) {
        tmp[i] = static_cast<char>('0' + (value % 10));
        value /= 10;
    }
    for (int i = 0; i < width && pos < cap; ++i) buf[pos++] = tmp[i];
}
void append_uint(char* buf, std::size_t& pos, std::size_t cap, std::uint64_t value) noexcept {
    char tmp[24];
    int count = 0;
    if (value == 0) tmp[count++] = '0';
    else while (value > 0) { tmp[count++] = static_cast<char>('0' + (value % 10)); value /= 10; }
    while (count > 0 && pos < cap) buf[pos++] = tmp[--count];
}
void format_utc_signal_safe(char out[25]) noexcept {
    struct timespec ts {};
    if (::clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        ts.tv_sec = 0;
        ts.tv_nsec = 0;
    }
    std::int64_t sec = static_cast<std::int64_t>(ts.tv_sec);
    std::int64_t days = sec / 86400;
    std::int64_t rem = sec % 86400;
    if (rem < 0) { rem += 86400; --days; }
    // Howard Hinnant's civil-from-days algorithm (pure integer, async-signal-safe).
    const std::int64_t z = days + 719468;
    const std::int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const std::int64_t doe = z - era * 146097;
    const std::int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    std::int64_t y = yoe + era * 400;
    const std::int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const std::int64_t mp = (5 * doy + 2) / 153;
    const std::int64_t d = doy - (153 * mp + 2) / 5 + 1;
    const std::int64_t m = mp + (mp < 10 ? 3 : -9);
    if (m <= 2) ++y;
    const std::int64_t hour = rem / 3600;
    const std::int64_t minute = (rem % 3600) / 60;
    const std::int64_t second = rem % 60;
    const std::int64_t ms = static_cast<std::int64_t>(ts.tv_nsec / 1000000);
    std::size_t pos = 0;
    append_fixed(out, pos, 24, y, 4);
    out[pos++] = '-';
    append_fixed(out, pos, 24, m, 2);
    out[pos++] = '-';
    append_fixed(out, pos, 24, d, 2);
    out[pos++] = 'T';
    append_fixed(out, pos, 24, hour, 2);
    out[pos++] = ':';
    append_fixed(out, pos, 24, minute, 2);
    out[pos++] = ':';
    append_fixed(out, pos, 24, second, 2);
    out[pos++] = '.';
    append_fixed(out, pos, 24, ms, 3);
    out[pos++] = 'Z';
    out[pos] = '\0';
}

void crash(int sig) {
    const int saved_errno = errno;
    const int fd = crash_fd.load();
    const int tfd = crash_text_fd.load();
    const auto id_len = crash_run_id_len.load();
    if ((fd >= 0 || tfd >= 0) && id_len > 0) {
        char ts[25]{};
        format_utc_signal_safe(ts);
        if (fd >= 0) {
            char line[320];
            std::size_t at = 0;
            append_lit(line, at, sizeof line - 2, R"({"v":1,"time":")");
            append_str(line, at, sizeof line - 2, ts, 24);
            append_lit(line, at, sizeof line - 2, R"(","level":"CRITICAL","run_id":")");
            append_str(line, at, sizeof line - 2, crash_run_id, id_len);
            append_lit(line, at, sizeof line - 2, R"(","attempt":)");
            append_uint(line, at, sizeof line - 2, crash_attempt.load());
            append_lit(line, at, sizeof line - 2, R"(,"event":"crash","signal":)");
            append_uint(line, at, sizeof line - 2, static_cast<std::uint64_t>(sig > 0 ? sig : 0));
            line[at++] = '}';
            line[at++] = '\n';
            const auto ignored = ::write(fd, line, at);
            (void)ignored;
        }
        if (tfd >= 0) {
            char line[160];
            std::size_t at = 0;
            append_str(line, at, sizeof line - 2, ts, 24);
            append_lit(line, at, sizeof line - 2, " [CRITICAL] [process] fatal signal=");
            append_uint(line, at, sizeof line - 2, static_cast<std::uint64_t>(sig > 0 ? sig : 0));
            line[at++] = '\n';
            const auto ignored = ::write(tfd, line, at);
            (void)ignored;
        }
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

bool looks_like_timestamp(std::string_view sv) {
    return sv.size() >= 24 && sv[4] == '-' && sv[7] == '-' && sv[10] == 'T' &&
           sv[13] == ':' && sv[16] == ':' && sv[19] == '.' && sv[23] == 'Z';
}

// Parse "YYYY-MM-DDTHH:MM:SS.mmmZ [LEVEL] [comp] msg" or "[LEVEL] msg" if present.
struct ParsedLine {
    Level level = Level::info;
    std::string component;
    std::string message;
    bool had_format = false;
};

ParsedLine parse_subprocess_text(std::string_view default_component, std::string_view raw) {
    ParsedLine out;
    out.component = std::string(default_component);
    std::string_view sv = raw;
    while (!sv.empty() && (sv.back() == '\r' || sv.back() == '\n')) sv.remove_suffix(1);
    out.message = std::string(sv);
    if (looks_like_timestamp(sv) && sv.size() > 26 && sv[24] == ' ' && sv[25] == '[') {
        const auto close_lvl = sv.find(']', 26);
        if (close_lvl != std::string_view::npos) {
            std::string_view lvl_sv = sv.substr(26, close_lvl - 26);
            while (!lvl_sv.empty() && lvl_sv.back() == ' ') lvl_sv.remove_suffix(1);
            try {
                out.level = parse_level(lvl_sv);
                out.had_format = true;
                std::string_view rest = sv.substr(close_lvl + 1);
                while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
                if (!rest.empty() && rest.front() == '[') {
                    const auto close_comp = rest.find(']', 1);
                    if (close_comp != std::string_view::npos) {
                        const auto comp = rest.substr(1, close_comp - 1);
                        if (!comp.empty()) out.component = std::string(comp);
                        rest = rest.substr(close_comp + 1);
                        while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
                    }
                }
                out.message = std::string(rest);
                return out;
            } catch (const std::invalid_argument&) {
            }
        }
    }
    // Heuristic level detection for unformatted external providers.
    std::string lower;
    lower.reserve(std::min<std::size_t>(sv.size(), 96));
    for (std::size_t i = 0; i < std::min<std::size_t>(sv.size(), 96); ++i)
        lower += static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    if (lower.find("critical") != std::string::npos || lower.find("fatal") != std::string::npos)
        out.level = Level::critical;
    else if (lower.find("error") != std::string::npos || lower.find("failed") != std::string::npos ||
             lower.find("exception") != std::string::npos || lower.find("traceback") != std::string::npos)
        out.level = Level::error;
    else if (lower.find("warn") != std::string::npos || lower.find("fallback") != std::string::npos ||
             lower.find("exhausted") != std::string::npos || lower.find("retry") != std::string::npos)
        out.level = Level::warn;
    return out;
}
}  // namespace

std::string_view level_name(Level level) noexcept {
    switch (level) {
        case Level::debug: return "DEBUG";
        case Level::info: return "INFO";
        case Level::warn: return "WARN";
        case Level::error: return "ERROR";
        case Level::critical: return "CRITICAL";
        case Level::off: return "OFF";
    }
    return "INFO";
}

Level parse_level(std::string_view text) {
    if (text.empty()) throw std::invalid_argument("invalid log level");
    std::string upper;
    upper.reserve(text.size());
    for (char c : text) upper += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (upper == "DEBUG") return Level::debug;
    if (upper == "INFO") return Level::info;
    if (upper == "WARN" || upper == "WARNING") return Level::warn;
    if (upper == "ERROR") return Level::error;
    if (upper == "CRITICAL" || upper == "FATAL") return Level::critical;
    if (upper == "OFF" || upper == "NONE") return Level::off;
    throw std::invalid_argument("invalid log level: " + std::string(text));
}

std::string format_timestamp_utc() { return timestamp(); }

std::string format_log_line(Level level, std::string_view component, std::string_view message) {
    return format_line_with_time(timestamp(), level, component, message);
}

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
    if (const char* lvl = std::getenv("SPREZZATURA_LOG_LEVEL")) {
        try { l.log_level = parse_level(lvl); }
        catch (const std::invalid_argument&) { throw std::invalid_argument("invalid SPREZZATURA_LOG_LEVEL"); }
    }
    if (const char* slvl = std::getenv("SPREZZATURA_LOG_STDERR")) {
        try { l.stderr_level = parse_level(slvl); }
        catch (const std::invalid_argument&) { throw std::invalid_argument("invalid SPREZZATURA_LOG_STDERR"); }
    }
    if (const char* lf = std::getenv("SPREZZATURA_LOG_FILE")) {
        const std::string_view value = lf;
        if (value.empty()) throw std::invalid_argument("invalid SPREZZATURA_LOG_FILE");
        if (value == "off") {
            l.auto_text_log = false;
            l.text_log.clear();
        } else if (value == "auto") {
            l.auto_text_log = true;
            l.text_log.clear();
        } else {
            l.auto_text_log = false;
            l.text_log = fs::absolute(Path(value));
        }
    }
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
    Path text_path = limits.text_log;
    if (text_path.empty() && limits.auto_text_log && !output.empty()) {
        text_path = output;
        text_path += ".log";
    }
    if (!text_path.empty()) {
        s.text_fd = ::open(text_path.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0600);
        if (s.text_fd < 0) {
            write_stderr_line(format_log_line(Level::warn, "events",
                "cannot open text log " + text_path.string() + ": " + std::strerror(errno)));
        }
    }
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
        .str("log_level", level_name(limits.log_level))
        .num("heartbeat_seconds", limits.heartbeat_seconds).num("stall_seconds", limits.stall_seconds)
        .num("disk_free_min", limits.disk_free_min).num("memory_used_max", limits.memory_used_max)
        .count("residual_rising", limits.residual_rising).num("gpu_idle_seconds", limits.gpu_idle_seconds);
    if (!limits.argv.empty()) {
        std::string arr = "[";
        for (std::size_t i = 0; i < limits.argv.size(); ++i) {
            if (i) arr += ',';
            arr += quote_json(limits.argv[i]);
        }
        arr += ']';
        f.raw("argv", arr);
    }
    if (!text_path.empty() && s.text_fd >= 0) f.str("text_log", text_path.string());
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
        emit(s, Level::info, "run.start", {}, f, true, "run",
             "start command=" + std::string(command) + " attempt=" + std::to_string(s.attempt) +
             " pid=" + std::to_string(getpid()) + " output=" + output.string() +
             " log_level=" + std::string(level_name(limits.log_level)));
        if (::flock(s.fd, LOCK_UN) < 0) throw std::runtime_error("cannot release event log lock");
    }
    if (limits.install_crash_handler && s.run_id.size() < sizeof crash_run_id) {
        std::memcpy(crash_run_id, s.run_id.data(), s.run_id.size());
        crash_run_id_len.store(s.run_id.size());
        crash_attempt.store(s.attempt);
        crash_fd.store(s.fd);
        crash_text_fd.store(s.text_fd);
        struct sigaction action {};
        action.sa_handler = crash;
        action.sa_flags = static_cast<int>(SA_RESETHAND | SA_NODEFER);
        sigemptyset(&action.sa_mask);
        for (std::size_t i = 0; i < crash_signals.size(); ++i)
            ::sigaction(crash_signals[i], &action, &s.previous_signals[i]);
        s.crash_installed = true;
    }
    stop_flag.store(false);
    active_log_level.store(static_cast<int>(limits.log_level));
    state = owned.release();
    if (limits.watchdog) state->watchdog = std::thread(watch, std::ref(*state));
}

bool active() { return state != nullptr; }
Level current_log_level() noexcept { return static_cast<Level>(active_log_level.load()); }
bool stop_requested() { return stop_flag.load(); }

void stage_start(std::string_view stage) {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    state->stage = stage;
    state->activity = Clock::now();
    emit(*state, Level::info, "stage.start", stage, {}, false, stage, "stage started");
    if (static_cast<int>(Level::info) >= static_cast<int>(state->limits.stderr_level))
        write_stderr_line(format_log_line(Level::info, stage, "stage started"));
}

void stage_end(std::string_view stage, std::string_view status) {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    state->activity = Clock::now();
    const Level lvl = status == "failed" ? Level::error : status == "paused" ? Level::warn : Level::info;
    emit(*state, lvl, "stage.end", stage, Fields{}.str("status", status), true,
         stage, "stage ended status=" + std::string(status));
    if (static_cast<int>(lvl) >= static_cast<int>(state->limits.stderr_level))
        write_stderr_line(format_log_line(lvl, stage, "stage ended status=" + std::string(status)));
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
    std::string summary = "progress " + std::to_string(done);
    if (total) summary += "/" + std::to_string(total);
    if (residual) summary += " residual=" + real(*residual);
    emit(s, Level::info, "progress", stage, f, false, stage, summary);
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
    emit(*state, Level::warn, "warning", state->stage,
         Fields{}.str("kind", kind).str("message", message).str("action", "none"), true,
         !state->stage.empty() ? std::string_view(state->stage) : std::string_view("warning"),
         std::string(kind) + ": " + std::string(message));
    if (static_cast<int>(Level::warn) >= static_cast<int>(state->limits.stderr_level))
        write_stderr_line(format_log_line(Level::warn, state->stage.empty() ? "warning" : state->stage,
            std::string(kind) + ": " + std::string(message)));
}

void error(std::string_view message, std::string_view kind) {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    auto fields = Fields{}.str("message", message);
    if (!kind.empty()) fields.str("class", kind);
    const std::string summary = kind.empty() ? std::string(message) : (std::string(kind) + " error: " + std::string(message));
    emit(*state, Level::error, "error", state->stage, std::move(fields), true,
         !state->stage.empty() ? std::string_view(state->stage) : std::string_view("error"), summary);
}

void log(Level level, std::string_view component, std::string_view message, std::string_view fields_json) {
    if (level == Level::off) return;
    if (!state) return;
    auto& s = *state;
    std::lock_guard lock(s.mutex);
    const bool to_file = static_cast<int>(level) >= static_cast<int>(s.limits.log_level);
    const bool to_stderr = static_cast<int>(level) >= static_cast<int>(s.limits.stderr_level);
    if (!to_file && !to_stderr) return;
    const std::string_view comp = component.empty() ? std::string_view("sprezzatura") : component;
    if (to_file) {
        Fields f;
        f.str("component", comp).str("message", message);
        if (!fields_json.empty()) {
            try {
                const auto parsed = parse_json(std::string(fields_json));
                if (parsed.is_object()) f.raw("fields", parsed.dump());
                else f.str("fields_raw", fields_json);
            } catch (const std::exception&) {
                f.str("fields_raw", fields_json);
            }
        }
        const bool sync = static_cast<int>(level) >= static_cast<int>(Level::warn);
        std::string text_msg(message);
        if (!fields_json.empty()) {
            text_msg += " ";
            text_msg += sanitize_single_line(fields_json);
        }
        emit(s, level, "log", s.stage, f, sync, comp, text_msg);
    }
    if (to_stderr) {
        std::string text_msg(message);
        if (!fields_json.empty()) {
            text_msg += " ";
            text_msg += sanitize_single_line(fields_json);
        }
        write_stderr_line(format_log_line(level, comp, text_msg));
    }
}

void log_debug(std::string_view component, std::string_view message, std::string_view fields_json) {
    log(Level::debug, component, message, fields_json);
}
void log_info(std::string_view component, std::string_view message, std::string_view fields_json) {
    log(Level::info, component, message, fields_json);
}
void log_warn(std::string_view component, std::string_view message, std::string_view fields_json) {
    log(Level::warn, component, message, fields_json);
}
void log_error(std::string_view component, std::string_view message, std::string_view fields_json) {
    log(Level::error, component, message, fields_json);
}
void log_critical(std::string_view component, std::string_view message, std::string_view fields_json) {
    log(Level::critical, component, message, fields_json);
}

void emit_diagnostic(Level level, std::string_view component, std::string_view message,
                     std::string_view fields_json) {
    const std::string_view comp = component.empty() ? std::string_view("sprezzatura") : component;
    write_stderr_line(format_log_line(level, comp, message));
    if (!state) return;
    // Avoid duplicating on stderr if stderr_level would also mirror it.
    auto& s = *state;
    std::lock_guard lock(s.mutex);
    if (static_cast<int>(level) < static_cast<int>(s.limits.log_level)) return;
    Fields f;
    f.str("component", comp).str("message", message);
    if (!fields_json.empty()) {
        try {
            const auto parsed = parse_json(std::string(fields_json));
            if (parsed.is_object()) f.raw("fields", parsed.dump());
            else f.str("fields_raw", fields_json);
        } catch (const std::exception&) {
            f.str("fields_raw", fields_json);
        }
    }
    const bool sync = static_cast<int>(level) >= static_cast<int>(Level::warn);
    emit(s, level, "log", s.stage, f, sync, comp, message);
}

void log_subprocess_line(std::string_view component, std::string_view line, bool forward_to_stderr) {
    std::string_view trimmed = line;
    while (!trimmed.empty() && (trimmed.back() == '\r' || trimmed.back() == '\n')) trimmed.remove_suffix(1);
    if (trimmed.empty()) return;
    const auto parsed = parse_subprocess_text(component, trimmed);
    if (forward_to_stderr) {
        if (parsed.had_format) write_stderr_line(std::string(trimmed));
        else write_stderr_line(format_log_line(parsed.level, parsed.component, parsed.message));
    }
    if (!state) return;
    auto& s = *state;
    std::lock_guard lock(s.mutex);
    if (static_cast<int>(parsed.level) < static_cast<int>(s.limits.log_level)) return;
    Fields f;
    f.str("component", parsed.component).str("message", parsed.message);
    const bool sync = static_cast<int>(parsed.level) >= static_cast<int>(Level::warn);
    emit(s, parsed.level, "log", s.stage, f, sync, parsed.component, parsed.message);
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
    active_log_level.store(static_cast<int>(Level::off));
    crash_fd.store(-1);
    crash_text_fd.store(-1);
    crash_run_id_len.store(0);
    crash_attempt.store(0);
    if (s->crash_installed) {
        for (std::size_t i = 0; i < crash_signals.size(); ++i)
            ::sigaction(crash_signals[i], &s->previous_signals[i], nullptr);
    }
    std::lock_guard lock(s->mutex);
    const Level lvl = status == "error" ? Level::error
                    : (status == "ok" ? Level::info : Level::warn);
    const double secs = seconds_since(s->opened);
    emit(*s, lvl, "run.end", {},
         Fields{}.str("status", status).str("result", result)
             .count("exit_code", static_cast<std::uint64_t>(exit_code))
             .num("seconds", secs),
         true, "run",
         "end status=" + std::string(status) + " exit_code=" + std::to_string(exit_code) +
         (result.empty() ? std::string() : " result=" + std::string(result)) +
         " seconds=" + real(secs));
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
