// In-process workflow SDK (libsprezzatura): catalogue, results, refusals,
// cancellation and exclusion. Usage: sdk_test SCRATCH_DIR LIBRARY
#include "sprezzatura/sdk.hpp"

#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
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

void host_handler(int) {}

bool host_handlers() {
    for (int signal : {SIGINT, SIGTERM, SIGPIPE}) {
        struct sigaction action{};
        if (sigaction(signal, nullptr, &action) || action.sa_handler != host_handler) return false;
    }
    return true;
}

// Cancel on the first complete event. This exercises the commit boundary
// without relying on a timeout, file polling or a particular CPU speed.
struct CancelAfterCommit : std::stringbuf {
    bool cancelled = false;
    bool reconfigured = false;
    void imbue(const std::locale&) override { reconfigured = true; }
    int sync() override {
        if (!cancelled && str().ends_with('\n')) {
            cancelled = true;
            expect(host_handlers(), "wfrows preserves host signals during a solve");
            sz_cancel_v1();
        }
        return 0;
    }
};

void check_wfrows(const fs::path& scratch) {
    const int signals[] = {SIGINT, SIGTERM, SIGPIPE};
    struct sigaction saved[3]{}, action{};
    action.sa_handler = host_handler;
    sigemptyset(&action.sa_mask);
    for (int i = 0; i < 3; ++i)
        expect(sigaction(signals[i], &action, &saved[i]) == 0, "install host handler");

    const auto rows = (scratch / "ramp.rows").string();
    const auto run = (scratch / "wfrows").string();
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision();
    const auto missing = sprezzatura::run({"wfrows", "--events", "solve", rows, run, "8"});
    expect(missing.code == 1 && missing.error.starts_with("io error: open") && missing.json.empty(),
           "wfrows returns the I/O diagnostic through the ABI");
    expect(host_handlers(), "wfrows preserves host signals on error");

    std::ofstream(rows) << "WFROWS1 1 1 4 1 3\n0 2\n1 1 2 0 -1 1 1\n1 1 2 1 -1 2 1\n1 1 2 2 -1 3 1\n";
    CancelAfterCommit events;
    auto* previous = std::cerr.rdbuf(&events);
    const auto paused = sprezzatura::run({"wfrows", "--events", "solve", rows, run, "8"});
    std::cerr.rdbuf(previous);
    expect(!events.reconfigured, "wfrows preserves the host event buffer locale");
    expect(events.cancelled && events.str().find("IterationCommitted") != std::string::npos,
           "wfrows publishes a committed step");
    expect(paused.code == 130 && paused.error.empty() && paused.json.find("\"iterations\":1,") != std::string::npos,
           "wfrows cancellation returns a one-step result");
    expect(host_handlers(), "wfrows preserves host signals after cancellation");
    const auto verified = sprezzatura::run({"wfrows", "verify", rows, run});
    expect(verified.code == 2 && verified.error.empty() && verified.json == paused.json,
           "wfrows verify reports the paused checkpoint with code 2");
    const auto resumed = sprezzatura::run({"wfrows", "resume", rows, run, "8"});
    const auto direct = sprezzatura::run({"wfrows", "solve", rows, run + "-direct", "8"});
    expect(resumed.ok() && resumed.error.empty() && direct.ok() && resumed.json == direct.json &&
           resumed.json.find("\"converged\":true") != std::string::npos,
           "wfrows resumes after cancellation to the uninterrupted result");
    expect(host_handlers(), "wfrows preserves host signals after success");
    expect(std::cout.flags() == flags && std::cout.precision() == precision, "wfrows preserves host output format");
    for (int i = 0; i < 3; ++i)
        expect(sigaction(signals[i], &saved[i], nullptr) == 0, "restore host handler");
}

void sdk_signal_sentinel(int) {}

bool is_sha256(const std::string& text) {
    return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// A worker can install and restore crash handlers before its caller returns.
// Sample the disposition while a real assignment is running in the SDK.
void check_worker_handler(const fs::path& root, const std::string& identity) {
    const auto recipe = (root / "demo" / "recipe.json").string();
    const auto digest = sprezzatura::run({"hash", "--source", recipe});
    const std::string prefix = R"({"sha256":")";
    if (!digest.ok() || !digest.json.starts_with(prefix)) {
        expect(false, "worker recipe digest");
        return;
    }
    const auto sha = digest.json.substr(prefix.size(), 64);
    expect(is_sha256(sha), "worker assignment config digest");
    fs::permissions(root, fs::perms::owner_all);
    const std::vector<std::string> queue{"worker", "--root", fs::canonical(root).string(), "--queue", "pending", "--once"};
    expect(sprezzatura::run(queue).ok(), "initialize the private queue");
    auto exercise = [&](const fs::path& job, const std::string& output, const std::vector<std::string>& args) {
        std::ofstream(job)
            << R"({"schema":"sprezzatura-attempt-v1","attempt_id":"sdk-signals","workspace":"demo",)"
            << R"("binary_sha256":")" << identity << R"(","config_sha256":")" << sha << R"(",)"
            << R"("output_path":")" << output << R"(","argv":["sprezzatura","run","--config","recipe.json",)"
            << R"("--output",")" << output << R"("]})";
        fs::permissions(job, fs::perms::owner_read | fs::perms::owner_write);
        std::atomic<bool> done{false};
        sprezzatura::Result result;
        std::thread worker([&] {
            result = sprezzatura::run(args);
            done.store(true);
        });
        bool preserved = true;
        do {
            struct sigaction current {};
            if (::sigaction(SIGFPE, nullptr, &current) != 0 || current.sa_handler != sdk_signal_sentinel)
                preserved = false;
            std::this_thread::yield();
        } while (!done.load());
        worker.join();
        expect(result.ok() && fs::exists(root / "demo" / (output + ".events.jsonl")),
               "logged SDK worker assignment " + output + ": " + result.error);
        expect(preserved, output + " temporarily replaced the host SIGFPE handler");
    };
    exercise(root / "sdk-job.json", "direct-worker",
             {"worker", "--root", fs::canonical(root).string(), "--assignment", "sdk-job.json"});
    exercise(root / "pending" / "inbox" / "sdk-signals.json", "queued-worker", queue);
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
    expect(::unsetenv("SPREZZATURA_EVENTS") == 0, "use private event logs for the SDK tests");
    const fs::path scratch = argv[1];
    fs::remove_all(scratch);
    fs::create_directories(scratch);

    // SDK-100: ABI version, identity and the doctor result of the library.
    expect(sz_abi_version_v1() == SZ_ABI_VERSION, "abi version");
    double rows[48]{};
    rows[6]=rows[15]=1;
    int8_t codes[]{42,42};
    expect(sz_classify_predicates_v1(3,2,rows,codes)==SZ_INVALID &&
           sz_classify_predicates_v1(0,65537,rows,codes)==SZ_INVALID &&
           sz_classify_predicates_v1(0,1,nullptr,codes)==SZ_INVALID &&
           sz_classify_predicates_v1(0,1,rows,nullptr)==SZ_INVALID &&
           codes[0]==42 && codes[1]==42, "invalid predicate call wrote a result");
    expect(sz_classify_predicates_v1(0,2,rows,codes)==0 && codes[0]==1 && codes[1]==-1, "predicate codes");
    expect(sz_identity_v1(nullptr) == -1, "null identity buffer refused");
    const auto identity = sprezzatura::identity();
    expect(is_sha256(identity), "identity is a SHA-256");
    auto doctor = sprezzatura::run({"doctor"});
    expect(doctor.ok() && doctor.error.empty(), "doctor succeeds");
    const auto output = scratch / "salida ñ";
    for (size_t field = 0; field < 3; ++field) {
        const std::vector<std::string> original{"demo", "output", output.string()};
        for (size_t offset : {size_t{0}, original[field].size() - 1, original[field].size()}) {
            auto words = original;
            words[field].insert(offset, 1, '\0');
            for (bool mapped : {false, true}) {
                try {
                    if (mapped) (void)sprezzatura::run({words[0]}, {{words[1], words[2]}});
                    else (void)sprezzatura::run({words[0], "--" + words[1], words[2]});
                    expect(false, "embedded NUL accepted");
                } catch (const sprezzatura::Error& e) {
                    expect(e.status() == SZ_INVALID, "embedded NUL status");
                }
                expect(!fs::exists(output), "embedded NUL created output");
            }
        }
    }
    std::ofstream(output) << "test";
    expect(sprezzatura::run({"hash"}, {{"source", output.string()}}).ok(), "spaces and UTF-8");
    expect(doctor.json.find("\"binary_sha256\":\"" + identity + "\"") != std::string::npos,
           "doctor binds the library digest");

    // SDK-101: every catalogue command reaches its own option parser.
    const auto commands = catalogue_commands(sprezzatura::catalogue());
    expect(commands.size() >= 60, "catalogue lists the commands");
    expect(sprezzatura::remote_call("get_project", "[]").code == 1, "reject non-object MCP arguments");
    expect(sprezzatura::remote_call("get_project", R"({"path":{},"path":{}})").code == 1,
           "reject duplicate MCP arguments");
    expect(sprezzatura::remote_list("\r\nInjected: yes").code == 1, "reject Studio header injection");
    std::set<std::string> seen;
    for (const auto& command : commands) {
        expect(seen.insert(command).second, "catalogue command is unique: " + command);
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
    check_worker_handler(scratch, identity);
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
    expect(sz_run_v1(nullptr, 0, &out, &out) == SZ_INVALID && !out, "aliased result slots refused");
    expect(sz_run_v1(null_word, SIZE_MAX, &out, &err) == SZ_INVALID && !out && !err, "invalid count refused");

    check_wfrows(scratch);  // SDK-102 and SDK-103 also apply to the prepared solver.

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

    // Parity regressions: boolean flag map overload (json, heartbeats, etc.) and resources inspect.
    {
        const auto res = sprezzatura::run({"resources", "inspect"}, {{"json", "true"}});
        expect(res.ok() && res.json.find("threads") != std::string::npos,
               "resources inspect --json via map overload failed: " + res.error);
        const auto logs_res = sprezzatura::run(
            {"logs"}, {{"log", log.string()}, {"json", "true"}, {"heartbeats", "true"}});
        expect(logs_res.ok() && logs_res.json.find("run.start") != std::string::npos,
               "logs --json --heartbeats via map overload failed: " + logs_res.error);
        bool bad_flag_threw = false;
        try {
            (void)sprezzatura::run({"logs"}, {{"log", log.string()}, {"json", "false"}});
        } catch (const sprezzatura::Error& e) {
            bad_flag_threw = (e.status() == SZ_INVALID);
        }
        expect(bad_flag_threw, "flag option with non-true value must throw SZ_INVALID");
    }

    // Persistent Zarr session C ABI: open, info, crop, verify, tamper detection, not-found, close,
    // and compatibility of stateless sz_read_crop_f64_v1.
    {
        sz_zarr_session_t* null_sess = nullptr;
        char* zerr = nullptr;
        char* zinfo = nullptr;
        expect(sz_zarr_open_v1(nullptr, nullptr, nullptr, 0, nullptr, &null_sess, &zerr) == SZ_INVALID && !null_sess,
               "sz_zarr_open_v1 rejects null source");
        sz_free_v1(zerr);
        zerr = nullptr;
        expect(sz_zarr_info_v1(nullptr, &zinfo, &zerr) == SZ_INVALID && !zinfo,
               "sz_zarr_info_v1 rejects null session");
        sz_free_v1(zerr);
        zerr = nullptr;
        expect(sz_zarr_verify_v1(nullptr, &zerr) == SZ_INVALID, "sz_zarr_verify_v1 rejects null session");
        sz_free_v1(zerr);
        zerr = nullptr;
        sz_zarr_close_v1(nullptr);

        const fs::path zdir = scratch / "zarr_sdk";
        fs::create_directories(zdir);
        const std::string zarray =
            R"({"zarr_format":2,"shape":[2,2,4],"chunks":[2,2,2],"dtype":"|u1","order":"C",)"
            R"("filters":null,"compressor":null,"fill_value":0,"dimension_separator":"."})";
        {
            std::ofstream(zdir / ".zarray", std::ios::binary) << zarray;
            const std::string c0 = {1, 2, 3, 4, 5, 6, 7, 8};
            const std::string c1 = {11, 12, 13, 14, 15, 16, 17, 18};
            std::ofstream(zdir / "0.0.0", std::ios::binary) << c0;
            std::ofstream(zdir / "0.0.1", std::ios::binary) << c1;
        }

        sz_zarr_session_t* sess = nullptr;
        expect(sz_zarr_open_v1(zdir.c_str(), nullptr, "v2", 0, nullptr, &sess, &zerr) == 0 && sess != nullptr,
               "sz_zarr_open_v1 opens local Zarr v2 array");
        sz_free_v1(zerr);
        zerr = nullptr;

        expect(sz_zarr_info_v1(sess, &zinfo, &zerr) == 0 && zinfo != nullptr,
               "sz_zarr_info_v1 returns JSON");
        if (zinfo) {
            const std::string info_str(zinfo);
            expect(info_str.find("\"metadata_sha256\":") != std::string::npos &&
                       info_str.find("\"shape\":[2,2,4]") != std::string::npos &&
                       info_str.find("\"chunks\":[2,2,2]") != std::string::npos,
                   "sz_zarr_info_v1 reports geometry and metadata digest");
        }
        sz_free_v1(zinfo);
        sz_free_v1(zerr);
        zinfo = zerr = nullptr;

        const size_t lo0[3] = {0, 0, 0}, hi0[3] = {2, 2, 2};
        double buf0[8]{};
        expect(sz_zarr_crop_f64_v1(sess, lo0, hi0, buf0, 8, &zerr) == 0 && buf0[0] == 1.0 && buf0[7] == 8.0,
               "sz_zarr_crop_f64_v1 reads first chunk");
        sz_free_v1(zerr);
        zerr = nullptr;

        expect(sz_zarr_info_v1(sess, &zinfo, &zerr) == 0 && zinfo != nullptr, "sz_zarr_info_v1 after first crop");
        if (zinfo) {
            const std::string info_str(zinfo);
            expect(info_str.find("\"0.0.0\":") != std::string::npos &&
                       info_str.find("\"0.0.1\":") == std::string::npos,
                   "sz_zarr_info_v1 pins only touched chunks");
        }
        sz_free_v1(zinfo);
        sz_free_v1(zerr);
        zinfo = zerr = nullptr;

        const size_t lo1[3] = {0, 0, 0}, hi1[3] = {2, 2, 4};
        double buf1[16]{}, ref1[16]{};
        expect(sz_zarr_crop_f64_v1(sess, lo1, hi1, buf1, 16, &zerr) == 0,
               "sz_zarr_crop_f64_v1 reads full array");
        sz_free_v1(zerr);
        zerr = nullptr;
        expect(sz_read_crop_f64_v1(zdir.c_str(), lo1, hi1, ref1, 16) == 0,
               "sz_read_crop_f64_v1 remains intact");
        bool parity = true;
        for (size_t i = 0; i < 16; ++i)
            if (buf1[i] != ref1[i]) parity = false;
        expect(parity, "sz_zarr_crop_f64_v1 matches sz_read_crop_f64_v1");

        expect(sz_zarr_verify_v1(sess, &zerr) == 0, "sz_zarr_verify_v1 passes before tampering");
        sz_free_v1(zerr);
        zerr = nullptr;

        {
            std::ofstream(zdir / "0.0.0", std::ios::binary) << std::string(8, '\0');
        }
        expect(sz_zarr_verify_v1(sess, &zerr) == SZ_TAMPERED, "sz_zarr_verify_v1 detects chunk tampering");
        sz_free_v1(zerr);
        zerr = nullptr;

        {
            const std::string c0 = {1, 2, 3, 4, 5, 6, 7, 8};
            std::ofstream(zdir / "0.0.0", std::ios::binary) << c0;
            std::ofstream(zdir / ".zarray", std::ios::binary) << zarray << "\n";
        }
        expect(sz_zarr_verify_v1(sess, &zerr) == SZ_TAMPERED, "sz_zarr_verify_v1 detects metadata tampering");
        sz_free_v1(zerr);
        zerr = nullptr;
        sz_zarr_close_v1(sess);

        {
            std::ofstream(zdir / ".zarray", std::ios::binary) << zarray;
            fs::remove(zdir / "0.0.1");
        }
        sz_zarr_session_t* miss_sess = nullptr;
        expect(sz_zarr_open_v1(zdir.c_str(), nullptr, "v2", 0, nullptr, &miss_sess, &zerr) == 0 && miss_sess,
               "open session with missing chunk");
        sz_free_v1(zerr);
        zerr = nullptr;
        const size_t lo_m[3] = {0, 0, 2}, hi_m[3] = {2, 2, 4};
        expect(sz_zarr_crop_f64_v1(miss_sess, lo_m, hi_m, buf0, 8, &zerr) == SZ_NOT_FOUND,
               "sz_zarr_crop_f64_v1 returns SZ_NOT_FOUND for missing chunk");
        sz_free_v1(zerr);
        zerr = nullptr;
        sz_zarr_close_v1(miss_sess);

        // Regression 1: SSRF / plaintext HTTP / arbitrary host rejection by default.
        for (const char* bad_url : {
                 "http://127.0.0.1:8080/scan/0",
                 "http://169.254.169.254/latest/meta-data",
                 "http://vesuvius-challenge-open-data.s3.amazonaws.com/scroll/0",
                 "https://example.com/scroll/0",
                 "s3://other-public-bucket/scroll/0"}) {
            sz_zarr_session_t* bad_sess = nullptr;
            const int rc = sz_zarr_open_v1(bad_url, (scratch / "bad_cache").c_str(), "auto", 0, nullptr,
                                           &bad_sess, &zerr);
            expect(rc == SZ_INVALID && !bad_sess, std::string("reject disallowed URL: ") + bad_url);
            sz_free_v1(zerr);
            zerr = nullptr;
        }

        // Regression 2: Existing offline cache without .pins/ (both plain v2 and sharded v3 .remote_zarr.json).
        {
            const std::string v2_url = "https://vesuvius-challenge-open-data.s3.amazonaws.com/test_offline_v2/0";
            const fs::path off_cache = scratch / "offline_compat_cache";
            const fs::path v2_root = off_cache / "976669c77aead29135dfd716136347f9";
            fs::create_directories(v2_root / ".absent");
            const std::string c0 = {1, 2, 3, 4, 5, 6, 7, 8};
            std::ofstream(v2_root / ".zarray", std::ios::binary) << zarray;
            std::ofstream(v2_root / "0.0.0", std::ios::binary) << c0;
            std::ofstream(v2_root / ".absent/0.0.1", std::ios::binary) << "";
            expect(!fs::exists(v2_root / ".pins"), "legacy cache has no .pins dir");

            sz_zarr_session_t* off_sess = nullptr;
            expect(sz_zarr_open_v1(v2_url.c_str(), off_cache.c_str(), "auto", 0, nullptr, &off_sess, &zerr) == 0 &&
                       off_sess != nullptr,
                   "offline open succeeds on existing cache without .pins/");
            sz_free_v1(zerr);
            zerr = nullptr;
            double off_buf[16]{};
            const size_t olo[3] = {0, 0, 0}, ohi[3] = {2, 2, 4};
            expect(sz_zarr_crop_f64_v1(off_sess, olo, ohi, off_buf, 16, &zerr) == 0 &&
                       off_buf[0] == 1.0 && off_buf[1] == 2.0 && off_buf[2] == 0.0 &&
                       off_buf[13] == 8.0 && off_buf[15] == 0.0,
                   "offline crop reads cached chunk and sparse .absent fill value without .pins/");
            sz_free_v1(zerr);
            zerr = nullptr;
            expect(sz_zarr_verify_v1(off_sess, &zerr) == 0, "offline verify passes on legacy cache");
            sz_free_v1(zerr);
            zerr = nullptr;
            sz_zarr_close_v1(off_sess);

            // Sharded Zarr v3 existing cache with .remote_zarr.json and no .pins/.
            const std::string v3_url = "https://vesuvius-challenge-open-data.s3.amazonaws.com/test_sharded_v3/0";
            const fs::path sharded_root = off_cache / "551c131f161a719511bb18ef829e3256";
            fs::create_directories(sharded_root / "c/0/0");
            fs::create_directories(sharded_root / ".absent/c/0/0");
            const std::string sharded_meta =
                R"({"zarr_format":3,"node_type":"array","shape":[2,2,4],"data_type":"uint8",)"
                R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,4]}},)"
                R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                R"("fill_value":9,"codecs":[{"name":"sharding_indexed","configuration":{)"
                R"("chunk_shape":[2,2,2],"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],)"
                R"("index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_location":"end"}}]})";
            const std::string sharded_sha = "b9a494ce18ce376636358f9eaba3b66082f59f2ca0369adb188a4797ed12ded6";
            std::ofstream(sharded_root / ".remote_zarr.json", std::ios::binary) << sharded_meta;
            std::ofstream(sharded_root / "c/0/0/0", std::ios::binary) << c0;
            std::ofstream(sharded_root / ".absent/c/0/0/1", std::ios::binary) << "";

            sz_zarr_session_t* v3_sess = nullptr;
            expect(sz_zarr_open_v1(v3_url.c_str(), off_cache.c_str(), "v3", 0, sharded_sha.c_str(),
                                   &v3_sess, &zerr) == 0 && v3_sess != nullptr,
                   "offline open succeeds on sharded v3 .remote_zarr.json cache without .pins/");
            sz_free_v1(zerr);
            zerr = nullptr;
            double v3_buf[16]{};
            expect(sz_zarr_crop_f64_v1(v3_sess, olo, ohi, v3_buf, 16, &zerr) == 0 &&
                       v3_buf[0] == 1.0 && v3_buf[1] == 2.0 && v3_buf[2] == 9.0 &&
                       v3_buf[13] == 8.0 && v3_buf[15] == 9.0,
                   "sharded v3 offline crop decodes present chunk and sparse fill_value=9");
            sz_free_v1(zerr);
            zerr = nullptr;
            sz_zarr_close_v1(v3_sess);

            // Mismatched metadata_sha256 against .remote_zarr.json fails closed with SZ_TAMPERED.
            const std::string wrong_sha(64, '0');
            sz_zarr_session_t* bad_v3 = nullptr;
            expect(sz_zarr_open_v1(v3_url.c_str(), off_cache.c_str(), "auto", 0, wrong_sha.c_str(),
                                   &bad_v3, &zerr) == SZ_TAMPERED && !bad_v3,
                   "mismatched metadata_sha256 on .remote_zarr.json fails closed with SZ_TAMPERED");
            sz_free_v1(zerr);
            zerr = nullptr;

            // Tampering with materialized zarr.json vs .remote_zarr.json fails closed with SZ_TAMPERED.
            {
                std::ofstream(sharded_root / "zarr.json", std::ios::binary | std::ios::app) << " ";
            }
            expect(sz_zarr_open_v1(v3_url.c_str(), off_cache.c_str(), "auto", 0, nullptr,
                                   &bad_v3, &zerr) == SZ_TAMPERED && !bad_v3,
                   "tampered materialized zarr.json vs .remote_zarr.json fails closed with SZ_TAMPERED");
            sz_free_v1(zerr);
            zerr = nullptr;
        }

        // Regression 3: Local Zarr v3 with sparse .absent chunk and format="auto".
        {
            const fs::path z3dir = scratch / "zarr_sdk_v3";
            fs::create_directories(z3dir / "c/0/0");
            fs::create_directories(z3dir / ".absent/c/0/0");
            const std::string z3meta =
                R"({"zarr_format":3,"node_type":"array","shape":[2,2,4],"data_type":"uint8",)"
                R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,2]}},)"
                R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                R"("fill_value":7,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}]})";
            std::ofstream(z3dir / "zarr.json", std::ios::binary) << z3meta;
            const std::string c0 = {10, 11, 12, 13, 14, 15, 16, 17};
            std::ofstream(z3dir / "c/0/0/0", std::ios::binary) << c0;
            std::ofstream(z3dir / ".absent/c/0/0/1", std::ios::binary) << "";

            sz_zarr_session_t* z3sess = nullptr;
            expect(sz_zarr_open_v1(z3dir.c_str(), nullptr, "auto", 0, nullptr, &z3sess, &zerr) == 0 && z3sess,
                   "sz_zarr_open_v1 auto-detects Zarr v3");
            sz_free_v1(zerr);
            zerr = nullptr;
            expect(sz_zarr_info_v1(z3sess, &zinfo, &zerr) == 0 && zinfo &&
                       std::string(zinfo).find("\"format\":\"v3\"") != std::string::npos,
                   "sz_zarr_info_v1 reports format v3");
            sz_free_v1(zinfo);
            sz_free_v1(zerr);
            zinfo = zerr = nullptr;
            const size_t lo3[3] = {0, 0, 0}, hi3[3] = {2, 2, 4};
            double buf3[16]{};
            expect(sz_zarr_crop_f64_v1(z3sess, lo3, hi3, buf3, 16, &zerr) == 0 &&
                       buf3[0] == 10.0 && buf3[1] == 11.0 && buf3[2] == 7.0 &&
                       buf3[13] == 17.0 && buf3[15] == 7.0,
                   "Zarr v3 crop decodes present chunk and sparse fill_value=7");
            sz_free_v1(zerr);
            zerr = nullptr;
            expect(sz_zarr_verify_v1(z3sess, &zerr) == 0, "Zarr v3 verify succeeds with sparse chunk");
            sz_free_v1(zerr);
            zerr = nullptr;
            sz_zarr_close_v1(z3sess);
        }

        // Regression 4: Concurrent sz_zarr_crop_f64_v1, sz_zarr_info_v1, and sz_zarr_verify_v1 calls.
        {
            const std::string c1 = {11, 12, 13, 14, 15, 16, 17, 18};
            std::ofstream(zdir / "0.0.1", std::ios::binary) << c1;
            sz_zarr_session_t* conc_sess = nullptr;
            expect(sz_zarr_open_v1(zdir.c_str(), nullptr, "auto", 0, nullptr, &conc_sess, &zerr) == 0 && conc_sess,
                   "open session for concurrency test");
            sz_free_v1(zerr);
            zerr = nullptr;

            std::atomic<int> conc_errors{0};
            std::vector<std::thread> workers;
            for (int t = 0; t < 8; ++t) {
                workers.emplace_back([&, t]() {
                    for (int iter = 0; iter < 40; ++iter) {
                        const size_t lo[3] = {0, 0, (t + iter) % 2 == 0 ? 0u : 2u};
                        const size_t hi[3] = {2, 2, (t + iter) % 2 == 0 ? 4u : 4u};
                        const size_t cnt = 2 * 2 * (hi[2] - lo[2]);
                        double buf[16]{};
                        char* terr = nullptr;
                        if (sz_zarr_crop_f64_v1(conc_sess, lo, hi, buf, cnt, &terr) != 0) {
                            conc_errors.fetch_add(1, std::memory_order_relaxed);
                        }
                        sz_free_v1(terr);
                        if (lo[2] == 0 && (buf[0] != 1.0 || buf[15] != 18.0)) {
                            conc_errors.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (lo[2] == 2 && (buf[0] != 11.0 || buf[7] != 18.0)) {
                            conc_errors.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (iter % 10 == 0) {
                            char* tinfo = nullptr;
                            char* ierr = nullptr;
                            if (sz_zarr_info_v1(conc_sess, &tinfo, &ierr) != 0 || !tinfo) {
                                conc_errors.fetch_add(1, std::memory_order_relaxed);
                            }
                            sz_free_v1(tinfo);
                            sz_free_v1(ierr);
                            char* verr = nullptr;
                            if (sz_zarr_verify_v1(conc_sess, &verr) != 0) {
                                conc_errors.fetch_add(1, std::memory_order_relaxed);
                            }
                            sz_free_v1(verr);
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
            expect(conc_errors.load() == 0, "concurrent sz_zarr_crop_f64_v1/info/verify succeeded without races");
            sz_zarr_close_v1(conc_sess);
        }
    }

    fs::remove_all(scratch);
    if (failures) return 1;
    std::cout << "sdk: " << commands.size() << " commands, PASS\n";
    return 0;
}
