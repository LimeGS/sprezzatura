#include "wf/events.hpp"
#include "wf/json.hpp"

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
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

    // A second process invocation keeps the identifier and counts the attempt.
    events::open(file, "resume", std::string(64, 'a'), root / "run", quiet());
    events::close("ok", 0);
    list = records(file);
    check(list.size() == 10 && list[8].at("attempt").integer() == 2 &&
          list[8].at("run_id").str() == start.at("run_id").str() && list[8].at("seq").integer() == 0,
          "attempt was not continued");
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
    events::progress("field", 1, 2);
    pause(0.4);
    events::close("ok", 0);
    const auto list = records(file);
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
            if (r.at("event").str() == "crash") check(r.at("signal").integer() == sig, "wrong signal");
    }
    // The next attempt appends to the same history.
    events::open(file, "resume", "", root / "abrupt", quiet());
    events::close("ok", 0);
    check(records(file).back().at("attempt").integer() == 2, "attempt after abrupt exit");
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
        events::limits_from_environment();
        check(false, "accepted invalid policy");
    } catch (const std::invalid_argument&) {
    }
    ::setenv("SPREZZATURA_WATCHDOG", "off", 1);
    ::setenv("SPREZZATURA_STALL_SECONDS", "-1", 1);
    try {
        events::limits_from_environment();
        check(false, "accepted invalid limit");
    } catch (const std::invalid_argument&) {
    }
    ::unsetenv("SPREZZATURA_WATCHDOG");
    ::unsetenv("SPREZZATURA_STALL_SECONDS");
}
}  // namespace

int main() try {
    Directory dir;
    environment(dir.root);
    lifecycle(dir.root);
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
