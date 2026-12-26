#include "wf/events.hpp"
#include "wf/json.hpp"

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace wf::flow;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Directory {
    Path root;
    Directory() {
        auto pattern = (fs::temp_directory_path() / "wf-events-XXXXXX").string();
        check(::mkdtemp(pattern.data()) != nullptr, "mkdtemp");
        root = pattern;
    }
    ~Directory() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

// Every stored line must be one complete record of this schema version.
std::vector<Json> records(const Path& file) {
    std::ifstream in(file);
    check(bool(in), "missing event log");
    std::vector<Json> list;
    std::string line;
    while (std::getline(in, line)) {
        check(!in.eof(), "unterminated record");
        list.push_back(parse_json(line));
        const auto& r = list.back();
        check(r.at("v").integer() == 1 && r.at("run_id").str().size() == 32 && r.at("attempt").integer() >= 1 &&
              !r.at("event").str().empty(), "invalid record");
    }
    return list;
}

std::size_t count(const std::vector<Json>& list, std::string_view event, std::string_view kind = {}) {
    std::size_t n = 0;
    for (const auto& r : list)
        if (r.at("event").str() == event && (kind.empty() || r.at("kind").str() == kind)) ++n;
    return n;
}

void pause(double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); }

events::Limits quiet() {
    events::Limits l;
    l.watchdog = false;
    return l;
}

void concurrent_attempts(const Path& root) {
    const auto file = root / "concurrent.events.jsonl";
    constexpr std::size_t writers = 8;
    int gate[2];
    check(::pipe(gate) == 0, "cannot create start gate");
    pid_t children[writers];
    for (auto& child : children) {
        child = ::fork();
        check(child >= 0, "cannot start event writer");
        if (child == 0) {
            ::close(gate[1]);
            char byte;
            if (::read(gate[0], &byte, 1) != 0) ::_exit(2);
            ::close(gate[0]);
            try {
                events::open(file, "test", std::string(64, 'a'), root / "shared", quiet());
                events::close("ok", 0);
                ::_exit(0);
            } catch (const std::exception& e) {
                std::cerr << "event writer " << ::getpid() << ": " << e.what() << '\n';
                ::_exit(1);
            } catch (...) { ::_exit(3); }
        }
    }
    ::close(gate[0]);
    ::close(gate[1]);
    for (auto child : children) {
        int status = 0;
        check(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "event writer failed");
    }
    const auto list = records(file);
    check(list.size() == 2 * writers, "lost event records");
    std::size_t starts = 0;
    bool finished[writers]{};
    for (const auto& record : list) {
        check(record.at("run_id").str() == list.front().at("run_id").str(), "split log identity");
        const auto attempt = record.at("attempt").size_value();
        if (record.at("event").str() == "run.start") {
            ++starts;
            check(attempt == starts && record.at("seq").integer() == 0, "duplicate attempt");
        } else {
            check(attempt > 0 && attempt <= starts && attempt <= writers && !finished[attempt-1] &&
                  record.at("event").str() == "run.end" && record.at("seq").integer() == 1, "invalid end");
            finished[attempt-1] = true;
        }
    }
    check(starts == writers, "wrong attempt count");

    // Force overlap on a serial host. All attempts start before any end.
    // A late record from an older writer must not change the latest attempt.
    const auto overlap = root / "overlap.events.jsonl";
    {
        std::ofstream stream(overlap);
        for (const auto& item : list) if (item.at("event").str() == "run.start") {
            auto start = item.object();
            start["pid"] = Json(Json::Number{std::to_string(::getpid())});
            stream << Json(std::move(start)).dump() << '\n';
        }
    }
    const auto pending = parse_json(events::report(overlap));
    for (const auto& item : pending.at("attempts").array())
        check(item.at("state").str() == "running", "live concurrent attempt marked lost");
    {
        std::ofstream stream(overlap, std::ios::app);
        for (auto i = writers; i > 0; --i)
            for (const auto& item : list)
                if (item.at("event").str() == "run.end" && item.at("attempt").size_value() == i) {
                    auto end = item.object();
                    if (i <= 2) {
                        auto error = end;
                        error["event"] = Json(std::string("error"));
                        error["message"] = Json(std::to_string(i));
                        stream << Json(std::move(error)).dump() << '\n';
                        end["seq"] = Json(Json::Number{"2"});
                        end["status"] = Json(std::string("error"));
                        end["exit_code"] = Json(Json::Number{"1"});
                    }
                    end["result"] = Json(std::to_string(i));
                    stream << Json(std::move(end)).dump() << '\n';
                }
    }
    const auto snapshot = parse_json(events::snapshot(overlap));
    check(snapshot.at("attempt").size_value() == writers && snapshot.at("result").str() == std::to_string(writers)
          && snapshot.at("command").str() == "test", "late record changed latest attempt");
    const auto report = parse_json(events::report(overlap));
    const auto& attempts = report.at("attempts").array();
    check(report.at("first_error").at("attempt").size_value() == 2 &&
          report.at("first_error").at("message").str() == "2", "first error reordered");
    check(attempts.size() == writers && report.at("skipped_lines").size_value() == 0, "split event history");
    for (std::size_t i = 0; i < writers; ++i)
        check(attempts[i].at("attempt").size_value() == i + 1 && attempts[i].at("state").str() == (i < 2 ? "error" : "ok") &&
              attempts[i].at("result").str() == std::to_string(i + 1), "mixed concurrent results");

    const auto exhausted = root / "exhausted.events.jsonl";
    std::ofstream(exhausted) << R"({"event":"run.start","run_id":"old","attempt":18446744073709551615})" << '\n';
    bool rejected = false;
    try {
        events::open(exhausted, "test", std::string(64, 'a'), root / "shared", quiet());
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected && !events::active(), "attempt number wrapped");
}

void lifecycle(const Path& root) {
    const auto file = root / "run.events.jsonl";
    events::open(file, "test", std::string(64, 'a'), root / "run", quiet());
    check(events::active(), "inactive log");
    {
        events::Stage stage("prepare");
        events::progress("prepare", 1, 2);
        stage.done();
    }
    try {
        events::Stage stage("field");
        throw std::runtime_error("x");
    } catch (const std::runtime_error&) {
    }
    const std::string message(5000, 'e');
    events::error(message);
    events::close("error", 1, "PAUSED");
    check(!events::active(), "log stayed open");
    events::progress("field", 1, 1);  // closed logs ignore events

    auto list = records(file);
    check(list.size() == 8, "unexpected record count");
    for (std::size_t i = 0; i < list.size(); ++i) check(list[i].at("seq").size_value() == i, "sequence gap");
    const auto start = list.front();
    check(start.at("event").str() == "run.start" && start.at("schema").str() == events::schema &&
          start.at("command").str() == "test" && start.at("binary_sha256").str() == std::string(64, 'a') &&
          start.at("time").str().size() == 24, "invalid start");
    check(list[3].at("event").str() == "stage.end" && list[3].at("status").str() == "ok", "missing stage end");
    check(list[5].at("event").str() == "stage.end" && list[5].at("status").str() == "failed", "missing failure");
    check(list[6].at("event").str() == "error" && list[6].at("message").str() == message, "truncated error");
    const auto& end = list.back();
    check(end.at("event").str() == "run.end" && end.at("status").str() == "error" &&
          end.at("exit_code").integer() == 1 && end.at("result").str() == "PAUSED", "invalid end");

    auto view = parse_json(events::snapshot(file));
    check(view.at("schema").str() == "sprezzatura-monitor-v1" && view.at("state").str() == "error" &&
          view.at("error").str() == message && view.at("attempt").integer() == 1 &&
          view.at("stages").array().size() == 2 && view.at("stages").array()[1].at("status").str() == "failed" &&
          view.at("progress").at("fraction").number() == 0.5 && view.at("skipped_lines").integer() == 0,
          "invalid snapshot");
    check(events::exit_code(events::snapshot(file)) == 6, "failed run must exit 6");
    check(events::describe(events::snapshot(file)).find(" error attempt 1 ") != std::string::npos, "description");

    // A second process invocation keeps the identifier and counts the attempt.
    events::open(file, "resume", std::string(64, 'a'), root / "run", quiet());
    events::close("ok", 0);
    list = records(file);
    check(list.size() == 10 && list[8].at("attempt").integer() == 2 &&
          list[8].at("run_id").str() == start.at("run_id").str() && list[8].at("seq").integer() == 0,
          "attempt was not continued");

    // A retained suffix must not reuse its own attempt number.
    const auto suffix = root / "suffix.events.jsonl";
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line))
        if (parse_json(line).at("attempt").integer() == 2) std::ofstream(suffix, std::ios::app) << line << '\n';
    events::open(suffix, "resume", std::string(64, 'a'), root / "run", quiet());
    events::close("ok", 0);
    const auto resumed = records(suffix);
    check(resumed.size() == 4 && resumed[2].at("attempt").integer() == 3 &&
          resumed[2].at("run_id").str() == start.at("run_id").str(), "reused attempt after a gap");
    check(events::exit_code(events::snapshot(file)) == 0, "finished run must exit 0");
    events::open(file, "resume", "", root / "run", quiet());
    events::close("ok", 0, "PAUSED");
    check(parse_json(events::snapshot(file)).at("state").str() == "paused" &&
          events::exit_code(events::snapshot(file)) == 3, "paused run must exit 3");
    events::open(suffix, "worker run", "", root / "run", quiet());
    events::close("incomplete", 3, "PAUSED");
    check(events::exit_code(events::snapshot(suffix)) == 3 &&
          parse_json(events::report(suffix)).at("state").str() == "paused", "worker pause reported as failure");
    events::open(suffix, "worker verify", "", root / "run", quiet());
    events::close("incomplete", 3);
    check(events::exit_code(events::snapshot(suffix)) == 6, "exit 3 alone cannot confirm a pause");
    // Readers skip damaged lines and count them.
    {
        std::ofstream damage(file, std::ios::app);
        damage << "{\"v\":1,\"event\":\n" << "not json\n" << "{\"v\":1,\"cut";
    }
    const auto history = parse_json(events::report(file));
    check(history.at("schema").str() == "sprezzatura-report-v1" && history.at("attempts").array().size() == 3 &&
          history.at("skipped_lines").integer() == 3 && history.at("state").str() == "paused" &&
          history.at("first_error").at("attempt").integer() == 1 &&
          history.at("first_error").at("message").str() == message &&
          history.at("attempts").array()[0].at("state").str() == "error", "invalid report");
    try {
        events::snapshot(root / "absent.jsonl");
        check(false, "read a missing log");
    } catch (const std::runtime_error&) {
    }
}

void watchdog(const Path& root) {
    const auto file = root / "stall.events.jsonl";
    events::Limits l;
    l.heartbeat_seconds = 0.02;
    l.stall_seconds = 0.1;
    l.disk_free_min = 0;
    l.memory_used_max = 0;
    l.policy = events::Policy::stop;
    events::open(file, "test", "", root / "stall", l);
    events::stage_start("field");
    check(!events::stop_requested(), "premature stop");
    pause(0.4);
    check(events::stop_requested(), "stall did not request a stop");
    // The open attempt belongs to this live process.
    check(parse_json(events::snapshot(file)).at("state").str() == "warning" &&
          events::exit_code(events::snapshot(file)) == 5, "active warning must exit 5");
    events::progress("field", 1, 2);
    auto live = parse_json(events::snapshot(file));
    check(live.at("state").str() == "running" && live.at("active_warnings").array().empty() &&
          live.at("resources").has("disk_free_bytes") && live.at("progress_age_s").number() < 0.3, "invalid live view");
    pause(0.4);
    events::close("ok", 0);
    const auto list = records(file);
    check(count(list, "recovered") == 1, "stall recovery not recorded");
    check(count(list, "heartbeat") >= 4, "missing heartbeats");
    // One warning per episode. Progress ends the first episode.
    check(count(list, "warning", "stall") == 2, "expected two stall episodes");
    for (const auto& r : list) {
        if (r.at("event").str() == "warning")
            check(r.at("action").str() == "stop" && r.at("stage").str() == "field", "invalid warning");
        if (r.at("event").str() == "heartbeat")
            check(r.at("progress_age_s").number() >= 0 && r.at("disk_free_bytes").size_value() > 0, "invalid heartbeat");
    }

    const auto plain = root / "warn.events.jsonl";
    l.policy = events::Policy::warn;
    l.disk_free_min = 1;  // every filesystem is below a full free fraction
    l.stall_seconds = 0;
    events::open(plain, "test", "", root / "warn", l);
    pause(0.2);
    check(!events::stop_requested(), "warn policy requested a stop");
    events::close("ok", 0);
    const auto warned = records(plain);
    check(count(warned, "warning", "disk_low") == 1 && count(warned, "warning", "stall") == 0, "disk check failed");
}

void residuals(const Path& root) {
    const auto file = root / "residual.events.jsonl";
    auto l = quiet();
    l.residual_rising = 2;
    events::open(file, "test", "", root / "residual", l);
    for (double r : {1.0, 0.5, 0.6, 0.7, 0.8, 0.1, 0.2}) events::progress("sweeps", 1, 9, r);
    events::progress("windows", 1, 9);
    events::progress("sweeps", 2, 9, std::nan(""));
    events::close("ok", 0);
    const auto list = records(file);
    check(count(list, "warning", "residual_rising") == 1, "rising residual not reported once");
    check(count(list, "recovered") == 1, "residual recovery not recorded");
    check(count(list, "warning", "residual_nonfinite") == 1, "nonfinite residual not reported");
    check(list[list.size() - 3].at("residual").is_null(), "nonfinite residual must be null");
}

// A killed or crashed writer must leave only complete records.
void abrupt(const Path& root, int sig) {
    const auto file = root / ("abrupt-" + std::to_string(sig) + ".events.jsonl");
    int ready[2];
    check(::pipe(ready) == 0, "pipe");
    const auto child = ::fork();
    check(child >= 0, "fork");
    if (child == 0) {
        ::close(ready[0]);
        events::Limits l;
        l.heartbeat_seconds = 0.01;
        events::open(file, "test", "", root / "abrupt", l);
        const auto ignored = ::write(ready[1], "x", 1);
        (void)ignored;
        if (sig != SIGKILL) {
            if (!std::freopen("/dev/null", "w", stderr)) ::_exit(3);
            ::raise(sig);
        }
        for (std::uint64_t i = 0;; ++i) events::progress("field", i, 0, 1.0 / static_cast<double>(i + 1));
    }
    ::close(ready[1]);
    char byte;
    check(::read(ready[0], &byte, 1) == 1, "child did not start");
    ::close(ready[0]);
    if (sig == SIGKILL) {
        pause(0.2);
        check(::kill(child, SIGKILL) == 0, "kill");
    }
    int status = 0;
    check(::waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == sig, "wrong exit");
    const auto list = records(file);
    check(count(list, "run.start") == 1 && count(list, "run.end") == 0, "invalid abrupt history");
    if (sig == SIGKILL) check(count(list, "progress") > 10, "missing progress");
    else {
        // A heartbeat can follow the record before the process ends.
        check(count(list, "crash") == 1, "missing crash record");
        for (const auto& r : list)
            if (r.at("event").str() == "crash") {
                check(r.at("signal").integer() == sig, "wrong signal");
                check(r.at("level").str() == "CRITICAL", "crash level must be CRITICAL");
                check(r.has("time") && r.at("time").str().size() == 24 && r.at("time").str().back() == 'Z',
                      "crash record missing UTC timestamp");
            }
    }
    const auto view = parse_json(events::snapshot(file));
    check(view.at("state").str() == (sig == SIGKILL ? "lost" : "crashed") &&
          events::exit_code(events::snapshot(file)) == 6, "abrupt exit must read as lost or crashed");
    if (sig == SIGKILL)
        check(view.at("progress").at("stage").str() == "field" && view.at("progress").has("residual"), "lost progress");
    else check(view.at("signal").integer() == sig, "signal not reported");
    // The next attempt appends to the same history.
    events::open(file, "resume", "", root / "abrupt", quiet());
    events::close("ok", 0);
    check(records(file).back().at("attempt").integer() == 2, "attempt after abrupt exit");
}

// Idle devices are a cost signal. They never stop the work.
void gpus(const Path& root, const char* stub) {
    // Restore the caller's choice afterwards: an empty value keeps the real driver library out.
    const char* before = std::getenv("SPREZZATURA_NVML");
    const std::optional<std::string> saved = before ? std::optional<std::string>(before) : std::nullopt;
    const auto restore = [&] {
        if (saved) ::setenv("SPREZZATURA_NVML", saved->c_str(), 1);
        else ::unsetenv("SPREZZATURA_NVML");
    };
    ::setenv("SPREZZATURA_NVML", stub, 1);
    const auto file = root / "gpu.events.jsonl";
    events::Limits l;
    l.heartbeat_seconds = 0.02;
    l.stall_seconds = 0;
    l.disk_free_min = 0;
    l.memory_used_max = 0;
    l.gpu_idle_seconds = 0.1;
    l.policy = events::Policy::stop;
    events::open(file, "test", "", root / "gpu", l);
    pause(0.4);
    check(!events::stop_requested(), "idle GPU requested a stop");
    const auto view = parse_json(events::snapshot(file));
    events::close("ok", 0);
    restore();
    const auto list = records(file);
    check(count(list, "warning", "gpu_idle") == 1, "idle GPU not reported once");
    for (const auto& r : list) {
        if (r.at("event").str() == "warning") check(r.at("action").str() == "none", "idle GPU action");
        if (r.at("event").str() != "heartbeat") continue;
        const auto& devices = r.at("gpus").array();
        check(devices.size() == 2 && devices[1].at("index").integer() == 1 &&
              devices[0].at("utilization").number() == 0.01 &&
              devices[0].at("memory_used_bytes").size_value() == (1ULL << 30) &&
              devices[0].at("memory_total_bytes").size_value() == (8ULL << 30), "invalid GPU counters");
    }
    check(view.at("state").str() == "warning" && view.at("resources").at("gpus").array().size() == 2, "GPU view");
    check(parse_json(events::report(file)).at("attempts").array()[0].at("peak_gpu_utilization").number() == 0.01,
          "GPU peak");

    // A missing library leaves the heartbeat without device counters.
    ::setenv("SPREZZATURA_NVML", (root / "absent.so").c_str(), 1);
    const auto plain = root / "nogpu.events.jsonl";
    events::open(plain, "test", "", root / "nogpu", l);
    pause(0.1);
    events::close("ok", 0);
    for (const auto& r : records(plain)) check(!r.has("gpus"), "counters without a library");

    // Relative paths and symlinks are rejected before dlopen.
    const auto link_path = root / "nvml-link.so";
    fs::create_symlink(stub, link_path);
    for (const char* untrusted : {"relative-nvml.so", link_path.c_str()}) {
        ::setenv("SPREZZATURA_NVML", untrusted, 1);
        const auto rejected = root / (std::string("rejected-") + (untrusted[0] == '/' ? "link" : "rel") + ".events.jsonl");
        events::open(rejected, "test", "", root / "rejected", l);
        pause(0.1);
        events::close("ok", 0);
        for (const auto& r : records(rejected)) check(!r.has("gpus"), "untrusted NVML library loaded");
    }
    restore();
}

void crash_sentinel(int) {}

void crash_handler_policy(const Path& root) {
    struct sigaction sentinel {}, previous {}, during {}, after {};
    sentinel.sa_handler = crash_sentinel;
    sigemptyset(&sentinel.sa_mask);
    check(::sigaction(SIGFPE, &sentinel, &previous) == 0, "install SIGFPE test sentinel");

    auto opt_out = quiet();
    opt_out.install_crash_handler = false;
    events::open(root / "no-handler.events.jsonl", "test", "", root / "no-handler", opt_out);
    check(::sigaction(SIGFPE, nullptr, &during) == 0 && during.sa_handler == crash_sentinel,
          "install_crash_handler=false changed SIGFPE");
    events::close("ok", 0);

    auto opt_in = quiet();
    opt_in.install_crash_handler = true;
    events::open(root / "restore-handler.events.jsonl", "test", "", root / "restore-handler", opt_in);
    check(::sigaction(SIGFPE, nullptr, &during) == 0 && during.sa_handler != crash_sentinel,
          "install_crash_handler=true did not install crash handler");
    events::close("ok", 0);
    check(::sigaction(SIGFPE, nullptr, &after) == 0 && after.sa_handler == crash_sentinel,
          "events::close did not restore previous SIGFPE handler");
    check(::sigaction(SIGFPE, &previous, nullptr) == 0, "restore test SIGFPE");
}

void environment(const Path& root) {
    check(events::log_path(root / "run") == root / "run.events.jsonl", "default path");
    ::setenv("SPREZZATURA_EVENTS", "off", 1);
    check(events::log_path(root / "run").empty(), "off path");
    ::setenv("SPREZZATURA_EVENTS", (root / "chosen.jsonl").c_str(), 1);
    check(events::log_path(root / "run") == root / "chosen.jsonl", "chosen path");
    ::unsetenv("SPREZZATURA_EVENTS");
    ::setenv("SPREZZATURA_WATCHDOG", "stop", 1);
    ::setenv("SPREZZATURA_STALL_SECONDS", "12.5", 1);
    const auto l = events::limits_from_environment();
    check(l.policy == events::Policy::stop && l.stall_seconds == 12.5 && l.watchdog, "environment limits");
    ::setenv("SPREZZATURA_WATCHDOG", "sometimes", 1);
    try {
        (void)events::limits_from_environment();
        check(false, "accepted invalid policy");
    } catch (const std::invalid_argument&) {
    }
    ::setenv("SPREZZATURA_WATCHDOG", "off", 1);
    ::setenv("SPREZZATURA_STALL_SECONDS", "-1", 1);
    try {
        (void)events::limits_from_environment();
        check(false, "accepted invalid limit");
    } catch (const std::invalid_argument&) {
    }
    ::unsetenv("SPREZZATURA_WATCHDOG");
    ::unsetenv("SPREZZATURA_STALL_SECONDS");

    // Log level and text log environment variables.
    check(events::parse_level("debug") == events::Level::debug, "parse debug");
    check(events::parse_level("WARNING") == events::Level::warn, "parse warning");
    check(events::parse_level("fatal") == events::Level::critical, "parse fatal");
    check(events::level_name(events::Level::warn) == "WARN", "level_name warn");
    ::setenv("SPREZZATURA_LOG_LEVEL", "debug", 1);
    ::setenv("SPREZZATURA_LOG_STDERR", "warn", 1);
    ::setenv("SPREZZATURA_LOG_FILE", "auto", 1);
    const auto ll = events::limits_from_environment();
    check(ll.log_level == events::Level::debug && ll.stderr_level == events::Level::warn && ll.auto_text_log,
          "log environment settings");
    ::setenv("SPREZZATURA_LOG_LEVEL", "bogus", 1);
    try {
        (void)events::limits_from_environment();
        check(false, "accepted invalid SPREZZATURA_LOG_LEVEL");
    } catch (const std::invalid_argument&) {
    }
    ::unsetenv("SPREZZATURA_LOG_LEVEL");
    ::unsetenv("SPREZZATURA_LOG_STDERR");
    ::unsetenv("SPREZZATURA_LOG_FILE");
}

void structured_logging(const Path& root) {
    const auto file = root / "structured.events.jsonl";
    const auto text_file = root / "structured.log";
    auto l = quiet();
    l.log_level = events::Level::info;
    l.text_log = text_file;
    l.argv = {"reconstruct", "--ct", "scroll.zarr"};
    events::open(file, "reconstruct", std::string(64, 'b'), root / "structured", l);
    {
        events::Stage stage("fibres");
        events::log_debug("fibres", "should be filtered at INFO");
        events::log_info("fibres", "layer done", R"({"layer":1,"windows":64})");
        events::log_warn("fibres", "malformed fields handled safely", "{not-json");
        events::log_subprocess_line("nn.worker",
            "2026-12-26T16:41:12.123Z [WARN] [nn.adaptive] sprezzatura-nn: VRAM exhausted, retry batch 2",
            false);
        events::log_subprocess_line("infer.provider", "plain error: bad tensor shape", false);
        stage.done("ok");
    }
    events::close("ok", 0, "COMPLETE");

    const auto list = records(file);
    check(list.front().at("level").str() == "INFO", "run.start level");
    check(list.front().at("log_level").str() == "INFO", "run.start log_level");
    check(list.front().at("argv").array().size() == 3, "run.start argv");
    std::size_t log_records = 0;
    bool saw_layer = false, saw_raw = false, saw_nn = false, saw_plain = false;
    for (const auto& r : list) {
        check(r.has("level") && r.at("level").is_string(), "missing level on record");
        if (r.at("event").str() != "log") continue;
        ++log_records;
        const auto& comp = r.at("component").str();
        const auto& msg = r.at("message").str();
        check(msg != "should be filtered at INFO", "DEBUG record leaked at INFO level");
        if (comp == "fibres" && msg == "layer done") {
            saw_layer = r.at("level").str() == "INFO" && r.at("fields").at("windows").integer() == 64;
        } else if (comp == "fibres" && msg == "malformed fields handled safely") {
            saw_raw = r.at("level").str() == "WARN" && r.at("fields_raw").str() == "{not-json";
        } else if (comp == "nn.adaptive") {
            saw_nn = r.at("level").str() == "WARN" && msg.find("VRAM exhausted") != std::string::npos;
        } else if (comp == "infer.provider") {
            saw_plain = r.at("level").str() == "ERROR" && msg == "plain error: bad tensor shape";
        }
    }
    check(log_records == 4 && saw_layer && saw_raw && saw_nn && saw_plain, "missing structured log records");

    const auto rep = parse_json(events::report(file));
    check(rep.at("log_counts").at("INFO").integer() == 1 &&
          rep.at("log_counts").at("WARN").integer() == 2 &&
          rep.at("log_counts").at("ERROR").integer() == 1, "report log_counts mismatch");

    events::LogFilter warn_only;
    warn_only.min_level = events::Level::warn;
    const auto warn_text = events::format_logs(file, warn_only);
    check(warn_text.find("[WARN]") != std::string::npos &&
          warn_text.find("[ERROR]") != std::string::npos &&
          warn_text.find("layer done") == std::string::npos, "format_logs level filter");

    events::LogFilter nn_only;
    nn_only.component = "nn.";
    const auto nn_text = events::format_logs(file, nn_only);
    check(nn_text.find("[nn.adaptive]") != std::string::npos &&
          nn_text.find("layer done") == std::string::npos, "format_logs component filter");

    std::ifstream tf(text_file);
    std::string text_content((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    check(text_content.find("[INFO] [fibres] layer done") != std::string::npos &&
          text_content.find("[WARN] [nn.adaptive]") != std::string::npos &&
          text_content.find("should be filtered at INFO") == std::string::npos, "text mirror log mismatch");
}
}  // namespace

int main(int argc, char** argv) try {
    Directory dir;
    if (argc == 2) {
        gpus(dir.root, argv[1]);
        std::cout << "event GPU counters: PASS\n";
        return 0;
    }
    environment(dir.root);
    crash_handler_policy(dir.root);
    concurrent_attempts(dir.root);
    lifecycle(dir.root);
    structured_logging(dir.root);
    watchdog(dir.root);
    residuals(dir.root);
    abrupt(dir.root, SIGKILL);
    abrupt(dir.root, SIGSEGV);
    std::cout << "events: PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "events: " << e.what() << '\n';
    return 1;
}
