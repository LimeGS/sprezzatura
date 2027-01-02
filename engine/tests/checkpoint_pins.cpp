#include "../src/workflow/checkpoint_pins.hpp"
#include "wf/arrays.hpp"
#include "wf/benchmark.hpp"
#include "wf/reconstruct.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace wf::flow;

namespace {
int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct EnvGuard {
    std::string key;
    std::optional<std::string> previous;

    explicit EnvGuard(const char* name) : key(name) {
        if (const char* cur = std::getenv(name)) previous = std::string(cur);
    }
    ~EnvGuard() { restore(); }

    void set(const char* value) const { ::setenv(key.c_str(), value, 1); }
    void unset() const { ::unsetenv(key.c_str()); }
    void restore() const {
        if (previous.has_value()) {
            ::setenv(key.c_str(), previous->c_str(), 1);
        } else {
            ::unsetenv(key.c_str());
        }
    }

    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

template <typename Ex, typename Fn>
void expect_exception(Fn&& fn, std::string_view expected_prefix, const std::string& what) {
    try {
        fn();
        ++failures;
        std::cerr << "FAIL (did not throw): " << what << '\n';
    } catch (const Ex& e) {
        const std::string_view msg(e.what());
        if (!msg.starts_with(expected_prefix)) {
            ++failures;
            std::cerr << "FAIL (unexpected message): " << what << " -> got \"" << msg
                      << "\", expected prefix \"" << expected_prefix << "\"\n";
        }
    } catch (const std::exception& e) {
        ++failures;
        std::cerr << "FAIL (wrong exception type): " << what << " -> " << e.what() << '\n';
    }
}

void benchmark_require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument("benchmark: " + message);
}

void reconstruct_require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("reconstruct: " + message);
}

void test_constants_and_valid_sha256() {
    check(std::string_view(kCheckpointSha256Env) == "SPREZZATURA_NN_CHECKPOINT_SHA256",
          "kCheckpointSha256Env matches SPREZZATURA_NN_CHECKPOINT_SHA256");
    check(std::string_view(kFibreV2Pin) ==
              "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967",
          "kFibreV2Pin matches expected digest");
    check(std::string_view(kWsmV3Pin) ==
              "f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9",
          "kWsmV3Pin matches expected digest");

    check(valid_sha256(kFibreV2Pin), "valid_sha256 accepts kFibreV2Pin");
    check(valid_sha256(kWsmV3Pin), "valid_sha256 accepts kWsmV3Pin");
    check(valid_sha256("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
          "valid_sha256 accepts all lowercase hex digits");

    check(!valid_sha256(""), "valid_sha256 rejects empty string");
    check(!valid_sha256(std::string(63, 'a')), "valid_sha256 rejects 63-char string");
    check(!valid_sha256(std::string(65, 'a')), "valid_sha256 rejects 65-char string");
    check(!valid_sha256("A" + std::string(63, 'a')), "valid_sha256 rejects uppercase hex");
    check(!valid_sha256("g" + std::string(63, '0')), "valid_sha256 rejects non-hex character");
    check(!valid_sha256(" " + std::string(63, '0')), "valid_sha256 rejects whitespace");
}

void test_resolve_pin_unit() {
    EnvGuard env(kCheckpointSha256Env);
    const std::string explicit_sha(64, 'c');
    const std::string env_sha(64, 'd');

    // Alias resolution takes precedence even when env is invalid.
    env.set("not-a-valid-sha");
    check(resolve_pin("fibre-v2", "fibre-v2", kFibreV2Pin, true, benchmark_require) == kFibreV2Pin,
          "fibre-v2 alias resolves to kFibreV2Pin");
    check(resolve_pin("wsm-v3", "wsm-v3", kWsmV3Pin, true, reconstruct_require) == kWsmV3Pin,
          "wsm-v3 alias resolves to kWsmV3Pin");

    // Explicit digest takes precedence over env.
    check(resolve_pin(explicit_sha, "wsm-v3", kWsmV3Pin, true, benchmark_require) == explicit_sha,
          "explicit 64-hex digest returned verbatim");

    // Invalid explicit digest invokes caller exception type and prefix.
    expect_exception<std::invalid_argument>(
        [&] { (void)resolve_pin("nothex", "wsm-v3", kWsmV3Pin, true, benchmark_require); },
        "benchmark: invalid 64-hex checkpoint digest: nothex",
        "resolve_pin invalid explicit digest uses benchmark invalid_argument");
    expect_exception<std::runtime_error>(
        [&] { (void)resolve_pin("nothex", "wsm-v3", kWsmV3Pin, true, reconstruct_require); },
        "reconstruct: invalid 64-hex checkpoint digest: nothex",
        "resolve_pin invalid explicit digest uses reconstruct runtime_error");

    // Env fallback when allow_env is true and explicit_pin is empty.
    env.set(env_sha.c_str());
    check(resolve_pin("", "wsm-v3", kWsmV3Pin, true, benchmark_require) == env_sha,
          "valid env digest used when explicit_pin is empty and allow_env is true");

    // Env ignored when allow_env is false.
    check(resolve_pin("", "wsm-v3", kWsmV3Pin, false, benchmark_require) == kWsmV3Pin,
          "valid env digest ignored when allow_env is false");

    // Invalid env digest rejected when allow_env is true, ignored when allow_env is false.
    env.set("BAD_ENV_SHA");
    check(resolve_pin("", "fibre-v2", kFibreV2Pin, false, benchmark_require) == kFibreV2Pin,
          "invalid env digest ignored when allow_env is false");
    expect_exception<std::invalid_argument>(
        [&] { (void)resolve_pin("", "wsm-v3", kWsmV3Pin, true, benchmark_require); },
        "benchmark: invalid SPREZZATURA_NN_CHECKPOINT_SHA256",
        "resolve_pin invalid env uses benchmark invalid_argument");
    expect_exception<std::runtime_error>(
        [&] { (void)resolve_pin("", "wsm-v3", kWsmV3Pin, true, reconstruct_require); },
        "reconstruct: invalid SPREZZATURA_NN_CHECKPOINT_SHA256",
        "resolve_pin invalid env uses reconstruct runtime_error");

    // Empty or unset env falls back to alias_sha.
    env.set("");
    check(resolve_pin("", "wsm-v3", kWsmV3Pin, true, benchmark_require) == kWsmV3Pin,
          "empty env falls back to alias_sha");
    env.unset();
    check(resolve_pin("", "fibre-v2", kFibreV2Pin, true, reconstruct_require) == kFibreV2Pin,
          "unset env falls back to alias_sha");
}

void test_caller_entry_points() {
    EnvGuard env(kCheckpointSha256Env);
    const fs::path base =
        fs::canonical(fs::temp_directory_path()) / ("spz-checkpoint-pins-" + std::to_string(::getpid()));
    fs::remove_all(base);
    fs::create_directories(base);

    const Path ct = base / "ct.npy";
    save_array(ct, Array{{4, 4, 4}, std::vector<double>(64, 1.0)}, "|u1");

    // benchmark() must throw std::invalid_argument with "benchmark: " prefix.
    {
        BenchmarkOptions o;
        o.stages = {"winding"};
        o.seconds = 0.5;
        o.provider = "/bin/sh";
        o.wsm = ct;

        RunOptions run;
        run.output = base / "bench-out";
        run.binary_sha256 = std::string(64, 'a');

        env.unset();
        o.wsm_sha256 = "nothex";
        expect_exception<std::invalid_argument>(
            [&] { (void)benchmark(o, run); },
            "benchmark: invalid 64-hex checkpoint digest: nothex",
            "benchmark throws invalid_argument on invalid explicit digest");

        o.wsm_sha256.clear();
        env.set("INVALID_ENV");
        expect_exception<std::invalid_argument>(
            [&] { (void)benchmark(o, run); },
            "benchmark: invalid SPREZZATURA_NN_CHECKPOINT_SHA256",
            "benchmark throws invalid_argument on invalid SPREZZATURA_NN_CHECKPOINT_SHA256");
    }

    // reconstruct() must throw std::runtime_error with "reconstruct: " prefix.
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.provider = "/bin/sh";
        o.wsm = ct;

        RunOptions run;
        run.output = base / "recon-out";
        run.binary_sha256 = std::string(64, 'b');

        env.unset();
        o.wsm_sha256 = "nothex";
        expect_exception<std::runtime_error>(
            [&] { (void)reconstruct(o, run); },
            "reconstruct: invalid 64-hex checkpoint digest: nothex",
            "reconstruct throws runtime_error on invalid explicit digest");

        o.wsm_sha256.clear();
        env.set("INVALID_ENV");
        expect_exception<std::runtime_error>(
            [&] { (void)reconstruct(o, run); },
            "reconstruct: invalid SPREZZATURA_NN_CHECKPOINT_SHA256",
            "reconstruct throws runtime_error on invalid SPREZZATURA_NN_CHECKPOINT_SHA256");
    }

    env.restore();
    fs::remove_all(base);
}
}  // namespace

int main() {
    test_constants_and_valid_sha256();
    test_resolve_pin_unit();
    test_caller_entry_points();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    return 0;
}
