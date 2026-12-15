// In-process workflow SDK (libsprezzatura): catalogue, results, refusals,
// cancellation and exclusion. Usage: sdk_test SCRATCH_DIR LIBRARY
#include "sprezzatura/sdk.hpp"

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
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

std::string now_utc() {
    const auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    char text[32];
    std::strftime(text, sizeof text, "%Y-%m-%dT%H:%M:%S.000Z", std::gmtime(&t));
    return text;
}

// Commands of the catalogue as space-joined words.
std::vector<std::string> catalogue_commands(const std::string& text) {
    std::vector<std::string> result;
    const std::regex entry(R"re("command":\s*\[([^\]]*)\])re"), word(R"re("([^"]+)")re");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), entry); it != std::sregex_iterator(); ++it) {
        const std::string words = (*it)[1];
        std::string joined;
        for (auto w = std::sregex_iterator(words.begin(), words.end(), word); w != std::sregex_iterator(); ++w)
            joined += (joined.empty() ? "" : " ") + (*w)[1].str();
        result.push_back(joined);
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
    const auto identity = sprezzatura::identity();
    expect(std::regex_match(identity, std::regex("[0-9a-f]{64}")), "identity is a SHA-256");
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

    // SDK-102: a run in process equals the executable's result, and failures carry their class.
    auto demo = sprezzatura::run({"demo", "--output", (scratch / "demo").string()});
    expect(demo.ok() && demo.json.find("\"status\":\"COMPLETE\"") != std::string::npos, "demo completes");
    auto status = sprezzatura::run({"status"}, {{"output", (scratch / "demo" / "run").string()}});
    expect(status.ok() && status.json.find("COMPLETE") != std::string::npos, "status reads the run");
    auto unknown = sprezzatura::run({"no-such-command", "--output", (scratch / "x").string()});
    expect(unknown.code == 1 && unknown.error == "input error: unknown command: no-such-command", "unknown command");
    auto mcp = sprezzatura::run({"mcp", "--root", scratch.string()});
    expect(mcp.code == 1 && mcp.error.find("stdio server") != std::string::npos, "mcp refused");
    expect(sprezzatura::run({"hash"}, {{"source", (scratch / "demo" / "recipe.json").string()}}).ok(), "hash");
    try {
        sprezzatura::run({"monitor"}, {{"once", "yes"}});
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

    fs::remove_all(scratch);
    if (failures) return 1;
    std::cout << "sdk: " << commands.size() << " commands, PASS\n";
    return 0;
}
