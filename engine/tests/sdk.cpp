// In-process workflow SDK (libsprezzatura): catalogue, results, refusals,
// cancellation and exclusion. Usage: sdk_test SCRATCH_DIR LIBRARY
#include "sprezzatura/sdk.hpp"

#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

void sdk_signal_sentinel(int) {}

bool is_sha256(const std::string& text) {
    return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::string now_utc() {
    const auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    char text[32];
    std::strftime(text, sizeof text, "%Y-%m-%dT%H:%M:%S.000Z", std::gmtime(&t));
    return text;
}

// Commands of the catalogue as space-joined words.
std::vector<std::string> catalogue_commands(const std::string& text) {
    std::vector<std::string> result;
    const std::string key = "\"command\":";
    for (std::size_t pos = 0; (pos = text.find(key, pos)) != std::string::npos;) {
        pos += key.size();
        const auto open = text.find('[', pos);
        if (open == std::string::npos) break;
        const auto close = text.find(']', open);
        if (close == std::string::npos) break;
        std::string joined;
        for (std::size_t i = open + 1; i < close;) {
            const auto q1 = text.find('"', i);
            if (q1 == std::string::npos || q1 >= close) break;
            const auto q2 = text.find('"', q1 + 1);
            if (q2 == std::string::npos || q2 > close) break;
            if (!joined.empty()) joined += ' ';
            joined.append(text, q1 + 1, q2 - q1 - 1);
            i = q2 + 1;
        }
        result.push_back(std::move(joined));
        pos = close + 1;
    }
    return result;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: sdk_test SCRATCH_DIR LIBRARY\n";
        return 2;
    }
    const fs::path scratch = argv[1];
    fs::remove_all(scratch);
    fs::create_directories(scratch);

    // SDK-100: ABI version, identity and the doctor result of the library.
    expect(sz_abi_version_v1() == SZ_ABI_VERSION, "abi version");
    expect(sz_identity_v1(nullptr) == -1, "null identity buffer refused");
    const auto identity = sprezzatura::identity();
    expect(is_sha256(identity), "identity is a SHA-256");
    auto doctor = sprezzatura::run({"doctor"});
    expect(doctor.ok() && doctor.error.empty(), "doctor succeeds");
    expect(doctor.json.find("\"binary_sha256\":\"" + identity + "\"") != std::string::npos,
           "doctor binds the library digest");

    // SDK-101: every catalogue command reaches its own option parser.
    const auto commands = catalogue_commands(sprezzatura::catalogue());
    expect(commands.size() >= 60, "catalogue lists the commands");
    std::set<std::string> seen;
    for (const auto& command : commands) {
        expect(seen.insert(command).second, "catalogue command is unique: " + command);
        if (command == "wfrows") continue;  // the standalone solver parses its own words
        std::vector<std::string> words;
        for (std::size_t a = 0, b; a < command.size(); a = b + 1) {
            b = command.find(' ', a);
            if (b == std::string::npos) b = command.size();
            words.push_back(command.substr(a, b - a));
        }
        words.insert(words.end(), {"--sz-unknown-option", "1"});
        const auto r = sprezzatura::run(words);
        expect(r.code == 1 && r.error.rfind("input error: ", 0) == 0, "probe fails as input: " + command);
        for (const char* foreign : {"unknown command", "unsupported prepared command", "expected scroll"})
            expect(r.error.find(foreign) == std::string::npos, "dispatch knows " + command + ": " + r.error);
    }

    // C-SDK-022: opening an event log inside libsprezzatura installs no fatal signal handlers.
    struct sigaction sentinel {}, previous_sigfpe {}, after_sigfpe {};
    sentinel.sa_handler = sdk_signal_sentinel;
    sigemptyset(&sentinel.sa_mask);
    expect(::sigaction(SIGFPE, &sentinel, &previous_sigfpe) == 0, "install SIGFPE sentinel");

    // SDK-102: a run in process equals the executable's result, and failures carry their class.
    auto demo = sprezzatura::run({"demo", "--output", (scratch / "demo").string()});
    expect(demo.ok() && demo.json.find("\"status\":\"COMPLETE\"") != std::string::npos, "demo completes");
    expect(::sigaction(SIGFPE, nullptr, &after_sigfpe) == 0 && after_sigfpe.sa_handler == sdk_signal_sentinel,
           "libsprezzatura modified host SIGFPE handler");
    expect(::sigaction(SIGFPE, &previous_sigfpe, nullptr) == 0, "restore SIGFPE handler");
    auto status = sprezzatura::run({"status"}, {{"output", (scratch / "demo" / "run").string()}});
    expect(status.ok() && status.json.find("COMPLETE") != std::string::npos, "status reads the run");
    auto unknown = sprezzatura::run({"no-such-command", "--output", (scratch / "x").string()});
    expect(unknown.code == 1 && unknown.error == "input error: unknown command: no-such-command", "unknown command");
    auto mcp = sprezzatura::run({"mcp", "--root", scratch.string()});
    expect(mcp.code == 1 && mcp.error.find("stdio server") != std::string::npos, "mcp refused");
    expect(sprezzatura::run({"hash"}, {{"source", (scratch / "demo" / "recipe.json").string()}}).ok(), "hash");
    try {
        (void)sprezzatura::run({"monitor"}, {{"once", "yes"}});
        expect(false, "flag value refused");
    } catch (const sprezzatura::Error& e) {
        expect(e.status() == SZ_INVALID, "flag value status");
    }
    char* out = nullptr;
    char* err = nullptr;
    const char* null_word[] = {nullptr};
    expect(sz_run_v1(null_word, 1, &out, &err) == SZ_INVALID && !out && !err, "null word refused");
    expect(sz_run_v1(nullptr, 0, nullptr, &err) == SZ_INVALID, "null result refused");

    // SDK-103: cancellation pauses the active call; a concurrent call is refused.
    sprezzatura::cancel();  // idle: no effect on the next call
    expect(sprezzatura::run({"doctor"}).ok(), "idle cancel has no effect");
    const auto log = scratch / "open.events.jsonl";
    {
        std::ofstream file(log);
        file << R"({"v":1,"seq":0,"time":")" << now_utc()
             << R"(","elapsed_s":0,"run_id":"0123456789abcdef0123456789abcdef","attempt":1,"event":"run.start",)"
             << R"("schema":"sprezzatura-events-v1","command":"demo","host":"test","pid":)" << ::getpid()
             << R"(,"binary_sha256":")" << std::string(64, '0') << R"(","output":")" << (scratch / "open").string()
             << R"(","watchdog":"warn","heartbeat_seconds":30,"stall_seconds":900,"disk_free_min":0.1,)"
             << R"("memory_used_max":0.9,"residual_rising":5,"gpu_idle_seconds":600})" << '\n';
    }
    std::atomic<int> code{-100};
    std::thread follower([&] {
        code = sprezzatura::run({"monitor", "--log", log.string(), "--interval", "0.05"}).code;
    });
    int busy = 0;
    for (int i = 0; i < 400 && code == -100 && busy != SZ_BUSY; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const char* words[] = {"doctor"};
        busy = sz_run_v1(words, 1, &out, &err);
        sz_free_v1(out);
        sz_free_v1(err);
    }
    expect(busy == SZ_BUSY, "a concurrent call is refused while monitor follows");
    sprezzatura::cancel();
    follower.join();
    expect(code == 130, "cancel stops the follower with 128 + SIGINT, got " + std::to_string(code));
    expect(sprezzatura::run({"doctor"}).ok(), "the next call runs after a cancel");

    // Concurrent host std::cout writing sees neither rdbuf() mutation nor output mixing.
    {
        std::ostringstream host_cout;
        auto* saved_buf = std::cout.rdbuf(host_cout.rdbuf());
        std::atomic<bool> stop_chatter{false};
        std::atomic<bool> rdbuf_changed{false};
        std::thread host_writer([&] {
            for (int i = 0; !stop_chatter.load(std::memory_order_relaxed) && i < 2000; ++i) {
                if (std::cout.rdbuf() != host_cout.rdbuf()) rdbuf_changed.store(true);
                std::cout << "host:" << i << '\n';
            }
        });
        auto wf_help = sprezzatura::run({"wfrows", "--help"});
        expect(wf_help.ok() && wf_help.json.find("sprezzatura-native") != std::string::npos,
               "wfrows --help returns via explicit stream");
        for (int i = 0; i < 4; ++i) {
            const auto doc = sprezzatura::run({"doctor"});
            expect(doc.ok() && doc.json.find("binary_sha256") != std::string::npos,
                   "doctor succeeds during concurrent std::cout writes");
        }
        stop_chatter.store(true, std::memory_order_relaxed);
        host_writer.join();
        std::cout.rdbuf(saved_buf);
        expect(!rdbuf_changed.load(), "libsprezzatura did not mutate std::cout.rdbuf()");
        expect(host_cout.str().find("sprezzatura-native") == std::string::npos &&
                   host_cout.str().find("binary_sha256") == std::string::npos,
               "SDK output did not leak into host std::cout");
    }

    fs::remove_all(scratch);
    if (failures) return 1;
    std::cout << "sdk: " << commands.size() << " commands, PASS\n";
    return 0;
}
