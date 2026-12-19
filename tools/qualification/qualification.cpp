#include "qualification.hpp"
#include "sheet_replay.hpp"

#include <libxml/parser.h>
#include <fcntl.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <system_error>

namespace qualification {
using replay::require;
using namespace std::string_literals;

namespace {
constexpr auto core_dir = "components/core";
#ifdef __APPLE__
constexpr auto suffix = ".dylib";
#else
constexpr auto suffix = ".so";
#endif

// Keep this explicit: a missing suite must fail both CI and the installed campaign.
const std::pair<string, string> fields[] = {
    {"sdk-rollback", "python/sprezzatura/tests/sdk_rollback.py"},
    {"field-reference", "python/sprezzatura/tests/native_field.py"},
    {"field-preconditioners", "python/sprezzatura/tests/native_preconditioners.py"},
    {"field-schwarz", "python/sprezzatura/tests/native_schwarz.py"},
    {"field-plan", "python/sprezzatura/tests/native_plan.py"},
    {"field-relations", "python/sprezzatura/tests/native_relations.py"},
    {"field-buffers", "python/sprezzatura/tests/native_buffers.py"},
    {"field-coarse", "python/sprezzatura/tests/native_coarse.py"},
    {"field-energy", "python/sprezzatura/tests/native_energy.py"},
    {"field-exact", "python/sprezzatura/tests/native_exact.py"},
    {"field-blocks", "python/sprezzatura/tests/native_blocks.py"},
    {"slim-host", "tools/ci/replay_slim.sh"},
};

Args field_command(const string& python, const string& name, const string& script) {
    if (name == "slim-host") return {"bash", script, "host", python};
    return {python, "-I", script};
}

string env(const char* key, const string& fallback = {}) {
    const char* value = std::getenv(key);
    return value && *value ? value : fallback;
}

bool contains(const Args& args, const string& value) {
    return std::ranges::find(args, value) != args.end();
}
}  // namespace

string interpreter(const char* variable, const string& fallback) {
    // Resolving the final symlink would silently leave a virtual environment.
    const auto python = env(variable, fallback);
    if (python.find('/') != string::npos) return fs::absolute(python);
    std::istringstream path(env("PATH"));
    for (string dir; std::getline(path, dir, ':');) {
        const auto file = fs::path(dir) / python;
        if (access(file.c_str(), X_OK) == 0 && fs::is_regular_file(file)) return fs::absolute(file);
    }
    return python;
}

Plan plan(const string& action, const fs::path& out, const string& head, const string& py,
          const string& core, const string& science, const fs::path& evidence) {
    const bool release = action == "qualify";
    const bool verify = release || action == "verify";
    const bool cpu = verify || action == "test-cpu";
    const bool resume = action == "test-resume";
    const bool lean = verify || action == "verify-lean";
    const bool studio = verify || action == "test-studio" || action == "e2e" ||
                        action == "runtime-check" || action == "contract-check";
    const auto root = fs::current_path();
    const auto binary = out / "native/sprezzatura-native";
    const auto dist = out / "distributions";
    const auto build = out / "ct";
    Plan jobs;
    auto add = [&](string name, Args argv, Args dependencies = {}, string cwd = ".", string backend = "cpu",
                   Args missing = {}) {
        jobs.push_back({name, argv, cwd, dependencies, backend, missing});
    };
    auto tests = [&](const string& name, const Args& args) {
        Args argv{core, "-m", "pytest", "-q"};
        argv.insert(argv.end(), args.begin(), args.end());
        argv.insert(argv.end(), {"--junitxml", out / (name + ".xml")});
        add(name, argv, {}, core_dir);
    };
    if (verify) {
        add("fast", {"make", "check-fast", "PYTHON=" + py});
        add("catalog", {"env", "PYTHON=" + py, "bash", "tools/repo/catalog.sh", "--check"});
    }
    if (cpu || resume || lean) add("native", {"bash", "tests/scripts/native.sh", out / "native"});
    if (cpu) {
        const auto reference = env("CORE");
        for (const string name : {"pcg", "schwarz"}) {
            const string script = name == "pcg" ? "oracle" : "schwarz_oracle";
            Args argv = reference.empty() ? Args{"bash", "tools/oracles/run.sh", script}
                                          : Args{"env", "ORACLE_PYTHON=" + core, "bash", "tools/oracles/run.sh", script};
            if (name == "pcg") argv.push_back("--native");
            argv.push_back(binary);
            if (!reference.empty()) argv.insert(argv.end(), {"--core", reference});
            add(name, argv, {"native"}, ".", "cpu", verify && reference.empty() ? Args{"CORE"} : Args{});
        }
    }
    if (cpu || studio || resume || action == "test-ct") {
        add("ct-configure", {"cmake", "-S", ".", "-B", build, "-DWF_CT=ON", "-DWF_WORKFLOW=ON",
                             "-DWF_NN=ON", "-DWF_QUAL=ON", "-DWF_GEOMETRY=ON", "-DWF_WERROR=ON",
                             "-DWF_STRICT_CONVERSIONS=ON", "-DWF_FUZZ=ON", "-DCMAKE_BUILD_TYPE=Release",
                             "-DBUILD_TESTING=ON"});
        add("ct-build", {"cmake", "--build", build, "--parallel", "3"}, {"ct-configure"});
        add("ct-native", {"ctest", "--test-dir", build, "--output-on-failure", "--no-tests=error",
                          "--output-junit", out / "ct-native.xml"}, {"ct-build"});
    }
    const Args installed{"ct-native", "installed-identity"};
    if (cpu || action == "test-ct") {
        add("ridge-contact", {build / "native_inference_chain", build / "sprezzatura-nn", "--qualify-ridge"},
            {"ct-build"});
        add("installed-identity", {"env", "PYTHON=" + science, "bash", "tools/qualification/installed_identity.sh",
                                   "--root", root});
        add("ct-sampling", {"env", "SPREZZATURA_LIBRARY=" + (build / ("libsprezzatura"s + suffix)).string(),
                            science, "-I", "python/sprezzatura/tests/native_ct.py", build / ("libwf_ct"s + suffix)},
            installed);
        add("fibre-adapter", {"bash", "tools/oracles/fibre.sh", science, build / "sprezzatura-nn"},
            installed);
        add("ct-zarr", {"env", "SPREZZATURA_LIBRARY=" + (build / ("libsprezzatura"s + suffix)).string(),
                        science, "-I", "python/sprezzatura/tests/native_zarr.py", build / "engine/tests/workflow_arrays_test"},
            installed);
        add("grid-reference", {science, "-I", "python/sprezzatura/tests/native_grid.py", build / "grid_test"}, installed);
    }
    if (cpu) {
        for (const auto& [name, script] : fields) add(name, field_command(science, name, script), installed);
        add("amg-native", {"bash", "tools/oracles/run.sh", "amg_oracle", binary}, {"native"});
        add("amg", {"env", "ORACLE_PYTHON=" + science, "bash", "tools/oracles/replay.sh", "amg_oracle", binary},
            {"amg-native", "installed-identity"});
        tests("core-cpu", {"--cov=src", "--cov-report=term-missing"});
        Args args{py, "python/sprezzatura/tests/sdk_profile.py", "--output", out / "profiles"};
        if (release) args.push_back("--bare-runtime");
        add("profiles", args, {"native", "ct-build"});
    }
    if (resume) {
        tests("core-resume", {"tests/test_schwarz_restart_contract.py", "tests/test_block_coarse.py",
                              "tests/test_field_store.py"});
    }
    if (cpu || lean) {
        add("precision", {core, "benchmarks/winding/schwarz_precision.py", "--device", "cpu",
                          "--warmups", "1", "--repeats", "1", "--threads", "1"}, {}, core_dir);
    }
    if (lean || studio) {
        Args args{"env", "PYTHON=" + py, "bash", "tools/packaging/packages.sh"};
        if (lean) args.push_back("--with-reference");
        args.push_back(dist);
        add("packages", args);
    }
    if (lean) {
        add("native-certificate", {"make", "-f", "tools/qualification/native_certificate.mk",
                                   "BUILD=" + binary.parent_path().string(), "BINARY=" + binary.string(),
                                   "all", "test"}, {"native"});
        add("proofs", {"lake", "--wfail", "build"}, {}, "components/core/lean-verification");
        add("axioms", {core, "lean-verification/scripts/check_axioms.py"}, {"proofs"}, core_dir);
        Args bridges{"lean-verification/bridge"};
        if (!cpu) {
            bridges.insert(bridges.end(), {"tests/test_fibre_selection.py", "tests/test_block_exterior_residual.py",
                                           "tests/test_schwarz_restart_contract.py",
                                           "benchmarks/winding/test_schwarz_precision.py",
                                           "benchmarks/winding/test_compare_schwarz_tiles.py"});
        }
        tests("bridges", bridges);
        for (const string kind : {"wheel", "sdist"}) {
            add("lean-" + kind, {"env", "PYTHON=" + core, "bash", "tools/qualification/qualification.sh",
                                 "installed-proof", kind, dist, binary},
                {"proofs", "packages", "native", "native-certificate"});
        }
    }
    if (studio) {
        const string web = "studio/apps/web";
        Args isolated{"env", "PYTHON=" + py, "bash", "tools/qualification/isolated_products.sh", dist};
        if (lean) isolated.push_back("--with-reference");
        add("isolated-products", isolated, {"packages"});
        add("worker-image", {"docker", "compose", "-f", "studio/docker-compose.yml", "config", "-q"});
        add("studio-install", {"uv", "sync", "--frozen", "--extra", "test", "--extra", "dev"}, {}, "studio");
        add("studio", {"env", "STUDIO_TEST_ENGINE=" + (build / "sprezzatura").string(), "PYTHONPATH=",
                       root / "studio/.venv/bin/python", "-m", "pytest", "-q", "--tb=short",
                       "--junitxml", out / "studio.xml"}, {"studio-install", "ct-build"}, "studio");
        add("web-install", {"npm", "ci", "--no-audit", "--no-fund"}, {}, web);
        add("web-build", {"npm", "run", "build"}, {"web-install"}, web);
        Args args{"bash", "tools/ci/native_studio.sh", build / "sprezzatura"};
        if (action == "e2e" || verify) {
            add("chromium", {"npx", "--no-install", "playwright", "install", "chromium"}, {"web-install"}, web);
            add("browser", args, {"studio-install", "ct-build", "web-build", "chromium"});
        } else {
            args.push_back("--api-only");
            add("mcp", args, {"studio-install", "ct-build"});
        }
    }
    for (bool multi : {false, true}) {
        if (!release && action != (multi ? "test-multigpu" : "test-cuda")) continue;
        const string name = multi ? "gpu-multi" : "gpu-single";
        add(name, {"env", "GPU_PROFILE=extended", "OUT=" + (out / name).string(), "RUNNER_TEMP=" + out.string(),
                   "bash", "tools/ci/ci_gpu.sh", head, multi ? "true" : "false"}, {}, ".", "cuda");
    }
    if (release) add("matrix", {"bash", "tools/qualification/check_matrix.sh", evidence}, {}, ".", "release");
    return jobs;
}

namespace {
void set(const char* key, const string& value) {
    if (setenv(key, value.c_str(), 1)) throw std::system_error(errno, std::generic_category(), key);
}

void isolate(const Check& job, const fs::path& out) {
    set("PYTHONDONTWRITEBYTECODE", "1");
    set("WINDING_FLATBOI_OFFLINE", "1");
    set("COVERAGE_FILE", out / ".coverage");
    set("WINDING_FLATBOI_CACHE", out / "empty-historical-cache");
    for (const auto* key : {"PYTHONPYCACHEPREFIX", "WF_CUDA_LIBRARY", "WF_GEOMETRY_LIBRARY", "WF_QUAL_LIBRARY",
                            "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "WINDING_SLIM_BACKEND",
                            "WINDING_FLATBOI_APP_RUN", "WINDING_REQUIRE_FLATBOI", "MATRIX_NATIVE_APP", "MATRIX_NATIVE_RECIPE"}) {
        unsetenv(key);
    }
    const auto& name = job.name;
    if (name == "native-crops") {
        set("WF_GEOMETRY_LIBRARY", out / "ct" / ("libwf_geometry"s + suffix));
        set("WF_QUAL_LIBRARY", out / "ct" / ("libwf_qual"s + suffix));
    }
    if (name == "profiles" || name == "studio" ||
        std::ranges::any_of(fields, [&](const auto& item) { return item.first == name; })) {
        set("WF_SOLVER_LIBRARY", out / "ct" / ("libwf_solver"s + suffix));
    } else if (name == "cuda-field" || name == "cuda-field-multi" || name == "cuda-notebook") {
        set("WF_SOLVER_LIBRARY", out / "field-cuda/libwf_solver.so");
        set("WF_CUDA_LIBRARY", out / "field-cuda/libwf_cuda.so");
    }
    if (name == "cli-cpu") unsetenv("WINDING_REQUIRE_CUDA");
    auto path = env("PATH");
    if (job.argv.front().find('/') != string::npos &&
        contains({"sdk-cli", "cli-cpu", "cli-frozen-core", "cli-resume", "cli-reference",
                  "cuda-slim", "cuda-cudss-direct", "cuda-notebook", "cuda-cli"}, name)) {
        path = fs::absolute(job.argv.front()).parent_path().string() + ":" + path;
    }
    set("PATH", (out / "native").string() + ":" + path);
    if (job.backend == "cpu") set("CUDA_VISIBLE_DEVICES", "");
    if (name == "cuda-cli" || name == "cuda-notebook") set("WINDING_REQUIRE_CUDA", "1");
}

// The close-on-exec pipe distinguishes launch errors (BLOCKED) from a child exiting 127 (FAIL).
int run(const Check& job, const fs::path& out = {}) {
    std::vector<char*> argv;
    for (const auto& arg : job.argv) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    int errors[2];
    if (pipe(errors)) throw std::system_error(errno, std::generic_category(), "pipe");
    const auto pid = fork();
    if (pid == 0) {
        close(errors[0]);
        auto fail = [&](int error) {
            const auto written = write(errors[1], &error, sizeof error);
            _exit(written == sizeof error ? 127 : 126);
        };
        if (fcntl(errors[1], F_SETFD, FD_CLOEXEC) < 0) fail(errno);
        if (!out.empty()) {
            const int log = open((out / (job.name + ".log")).c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
            if (log < 0 || dup2(log, STDOUT_FILENO) < 0 || dup2(log, STDERR_FILENO) < 0) fail(errno);
            if (log > STDERR_FILENO) close(log);
            try {
                isolate(job, out);
            } catch (...) {
                fail(errno ? errno : EINVAL);
            }
        }
        if (chdir(job.cwd.c_str())) fail(errno);
        execvp(argv[0], argv.data());
        fail(errno);
    }
    const int fork_error = errno;
    close(errors[1]);
    if (pid < 0) {
        close(errors[0]);
        throw std::system_error(fork_error, std::generic_category(), "fork");
    }
    int error = 0, status = 0;
    ssize_t n;
    do n = read(errors[0], &error, sizeof error); while (n < 0 && errno == EINTR);
    close(errors[0]);
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "waitpid");
    }
    if (n != 0) throw std::system_error(error ? error : EIO, std::generic_category(), job.argv.front());
    return WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status);
}

Json attribute(xmlNode* node, const char* name) {
    std::unique_ptr<xmlChar, xmlFreeFunc> value(xmlGetNoNsProp(node, BAD_CAST name), xmlFree);
    return value ? Json(reinterpret_cast<const char*>(value.get())) : Json(nullptr);
}

string junit_status(const fs::path& path, Json& skipped) {
    std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> doc(
        xmlReadFile(path.c_str(), nullptr, XML_PARSE_NONET | XML_PARSE_NOERROR | XML_PARSE_NOWARNING), xmlFreeDoc);
    if (!doc || doc->intSubset || doc->extSubset) return "FAIL";
    auto* root = xmlDocGetRootElement(doc.get());
    auto tag = [](xmlNode* node) -> string {
        return node && !node->ns ? reinterpret_cast<const char*>(node->name) : "";
    };
    if (tag(root) != "testsuites" && tag(root) != "testsuite") return "FAIL";
    auto metadata = [](const string& name) {
        return name == "properties" || name == "system-out" || name == "system-err";
    };
    using Counts = std::map<string, size_t>;
    Counts totals;
    auto* first = tag(root) == "testsuite" ? root : xmlFirstElementChild(root);
    if (!first) return "FAIL";
    for (auto* suite = first; suite; suite = xmlNextElementSibling(suite)) {
        if (tag(suite) != "testsuite") return "FAIL";
        Counts counts{{"tests", 0}, {"errors", 0}, {"failures", 0}, {"skipped", 0}};
        Json reasons = Json::array();
        for (auto* item = xmlFirstElementChild(suite); item; item = xmlNextElementSibling(item)) {
            if (metadata(tag(item))) continue;
            if (tag(item) != "testcase") return "FAIL";
            ++counts["tests"];
            bool seen = false;
            for (auto* child = xmlFirstElementChild(item); child; child = xmlNextElementSibling(child)) {
                if (metadata(tag(child))) continue;
                if (tag(child) != "skipped" || seen) return "FAIL";
                seen = true;
                ++counts["skipped"];
                reasons.push_back({{"classname", attribute(item, "classname")}, {"name", attribute(item, "name")},
                                   {"reason", attribute(child, "message")}});
            }
        }
        if (!counts["tests"]) return "FAIL";
        for (const auto& [key, count] : counts) {
            const auto value = attribute(suite, key.c_str());
            // ctest omits the errors attribute because it records failures only.
            if (!(key == "errors" && value.is_null()) && value != std::to_string(count)) return "FAIL";
            totals[key] += count;
        }
        skipped.insert(skipped.end(), reasons.begin(), reasons.end());
    }
    for (const auto& [key, count] : totals) {
        auto value = attribute(root, key.c_str());
        if (!value.is_null() && value != std::to_string(count)) return "FAIL";
    }
    return skipped.empty() ? "PASS" : "INCONCLUSIVE";
}

string reference_status(const Json& data, const string& backend, int code) {
    if (backend == "cpu") {
        return code == 0 && data.at("status") == "PASS" && data.at("cpu") == "PASS" ? "PASS" : "INCONCLUSIVE";
    }
    const auto gaps = data.value("outstanding", Json::array());
    const bool historical_only = code == 2 && data.value("status", "") == "INCONCLUSIVE" &&
        data.value("full_comparison", "") == "INCONCLUSIVE" && data.value("historical_slim", "") == "NOT_RUN" &&
        gaps == Json::array({"historical native SLIM golden"});
    const bool passed = data.value("candidate_comparison", "") == "PASS" && data.value("cpu", "") == "PASS" &&
        data.value("cuda", "") == "PASS" && (historical_only || (code == 0 && data.at("status") == "PASS" && gaps.empty()));
    return passed ? "PASS" : "INCONCLUSIVE";
}

Json describe(const Check& job) {
    return {{"name", job.name}, {"argv", job.argv}, {"cwd", job.cwd}, {"requires", job.dependencies},
            {"backend", job.backend}, {"missing", job.missing}};
}
}  // namespace

int field_sdk(const string& python) {
    bool failed = false;
    for (const auto& [name, script] : fields) {
        std::cout << script << std::endl;
        if (run({name, field_command(python, name, script)})) failed = true;
    }
    return failed;
}

namespace {
bool valid_multigpu(const Json& report, const string& head) {
    auto sha = [](const string& text) {
        return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == string::npos;
    };
    auto nonempty = [](const string& text) { return text.find_first_not_of(" \r\t\n\f\v") != string::npos; };
    const auto& devices = report.at("devices");
    const auto& trials = report.at("trials");
    const auto field = report.at("field_sha256").get<string>();
    if (report.at("candidate") != head || !nonempty(report.at("cuda")) || !nonempty(report.at("torch")) ||
        devices.size() != 2 || !trials.is_array() || trials.size() != 4 || !sha(field)) return false;
    std::set<string> boards;
    for (const auto* key : {"cuda:0", "cuda:1"}) {
        const auto& device = devices.at(key);
        const auto uuid = device.at("uuid_sha256").get<string>();
        if (!nonempty(device.at("model")) || !sha(uuid) || !boards.insert(uuid).second) return false;
    }
    if (trials.at(2).at("end_checkpoint") != trials.at(3).at("start_checkpoint")) return false;
    for (size_t i = 0; i < trials.size(); ++i) {
        const auto& row = trials.at(i);
        const size_t width = i % 2 + 1;
        const size_t first = i == 3 ? 1 : 0, last = i == 2 ? 1 : 3;
        const auto& sweeps = row.at("sweeps");
        const auto& solves = row.at("solves");
        const auto& peaks = row.at("peak_allocated_bytes");
        if (!sha(row.at("start_checkpoint")) || !sha(row.at("end_checkpoint")) ||
            row.at("start_checkpoint") == row.at("end_checkpoint") ||
            row.at("status") != (last == 1 ? "CHECKPOINTED_STOP" : "SWEEP_BUDGET_REACHED") ||
            row.at("local_solves_converged") != true || !sha(row.at("field_sha256")) ||
            (last == 3 && row.at("field_sha256") != field) || !row.at("elapsed").is_number() ||
            row.at("elapsed").get<double>() <= 0 || !sweeps.is_array() || sweeps.size() != last - first + 1 ||
            solves.size() != width || peaks.size() != width) return false;
        for (size_t n = first; n <= last; ++n) {
            if (!sweeps.at(n - first).is_number_unsigned() || sweeps.at(n - first) != n) return false;
        }
        size_t remaining = (last - first) * 12;  // 20 x 16 x 16 fixture, chunk width 8.
        for (size_t n = 0; n < width; ++n) {
            const auto key = "cuda:" + std::to_string(n);
            const auto& count = solves.at(key);
            const auto& peak = peaks.at(key);
            if (!count.is_number_unsigned() || count == 0 || count > remaining ||
                !peak.is_number_unsigned() || peak == 0) return false;
            remaining -= count.get<size_t>();
        }
        if (remaining) return false;
    }
    return true;
}

string digest(const fs::path& file) {
    std::ifstream stream(file, std::ios::binary);
    require(stream.good(), "cannot open " + file.string());
    return replay::sha(stream);
}
}  // namespace

Json execute(const Check& job, const fs::path& out, const Json& prior, const string& head) {
    auto record = describe(job);
    record["fingerprint"] = replay::digest(Json::array({head, record}));
    Args unmet;
    for (const auto& dep : job.dependencies) {
        if (prior.at(dep).at("status") != "PASS") unmet.push_back(dep);
    }
    const auto& name = job.name;
    if (name == "gpu-single" || name == "gpu-multi") {
        const auto authorization = env("SPREZZATURA_GPU_AUTHORIZATION");
        if (authorization != head + ":0,1" && !(name == "gpu-single" && authorization == head + ":0")) {
            unmet.push_back("SPREZZATURA_GPU_AUTHORIZATION");
        }
    }
    if (!job.missing.empty() || !unmet.empty()) {
        record.update({{"status", "BLOCKED"}, {"unmet", unmet}});
        return record;
    }
    if (name == "cli-cpu" && fs::is_regular_file("/opt/vc3d/AppRun")) {
        record.update({{"status", "BLOCKED"}, {"reason", "use a CPU runner without an embedded historical launcher"}});
        return record;
    }
    const auto log = out / (name + ".log");
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    try {
        int code = run(job, out);
        record["exit"] = code;
        if (name == "cli-reference" && (code == 0 || code == 2)) {
            const auto assessment = out / "cli-reference/assessment.json";
            record["assessment_sha256"] = digest(assessment);
            record["assessment"] = replay::read(assessment);
            record["status"] = reference_status(record.at("assessment"), job.backend, code);
        } else if (code != 0) {
            record["status"] = code == 2 && name == "matrix" ? "INCONCLUSIVE" : "FAIL";
        } else if (contains(job.argv, "--junitxml") || contains(job.argv, "--output-junit")) {
            const auto path = out / (name + ".xml");
            record["skipped_tests"] = Json::array();
            record["status"] = junit_status(path, record.at("skipped_tests"));
            record["junit_sha256"] = digest(path);
        } else if (name == "multigpu") {
            const auto data = replay::read(log);
            record.update({{"check", name}, {"candidate", head}, {"measurement", data}});
            record["status"] = valid_multigpu(data, head) ? "PASS" : "FAIL";
        } else if (name == "precision" || name == "cuda-eager" || name == "cuda-fused") {
            const auto data = replay::read(log);
            record["device"] = data.at("hardware").at("device");
            const auto& cases = data.at("cases");
            std::set<string> types;
            for (const auto& test : cases) {
                if (test.at("passed") == true) types.insert(test.at("dtype").get<string>());
            }
            const bool passed = data.at("passed") == true && cases.is_array() && cases.size() == 2 &&
                data.at("kernel") == (name == "cuda-fused" ? "fused" : "eager") &&
                record.at("device") == (job.backend == "cuda" ? "cuda:0" : "cpu") &&
                types == std::set<string>{"float32", "float64"};
            record["status"] = passed ? "PASS" : "FAIL";
        } else {
            record["status"] = "PASS";
        }
    } catch (const std::exception& error) {
        record["status"] = record.contains("exit") ? "FAIL" : "BLOCKED";
        record["reason"] = error.what();
    }
    record["elapsed_s"] = std::chrono::duration<double>(Clock::now() - start).count();
    if (fs::is_regular_file(log)) {
        record["log"] = log.filename();
        record["sha256"] = digest(log);
    }
    return record;
}

namespace {
string command(const char* cmd) {
    std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen(cmd, "r"), pclose);
    require(bool(pipe), cmd);
    string text;
    char buffer[4096];
    while (fgets(buffer, sizeof buffer, pipe.get())) text += buffer;
    require(!ferror(pipe.get()) && pclose(pipe.release()) == 0, cmd);
    if (text.ends_with('\n')) text.pop_back();
    return text;
}

bool core_present(bool required) {
    // --check-core requires a complete reference. Studio may start with no reference at all.
    if (!required) {
        bool found = fs::is_symlink("components") || fs::is_symlink(core_dir);
        for (const auto& entry : fs::directory_iterator(core_dir)) {
            const auto& path = entry.path();
            auto code = [](const fs::path& file) {
                return file.extension() == ".py" || file.extension() == ".pyc" || file.extension() == ".so";
            };
            if (code(path)) found = true;
            if (!contains({"src", "benchmarks", "examples", "lean-verification", "tests", "tools"}, path.filename()))
                continue;
            if (entry.is_symlink() || !entry.is_directory()) found = true;
            if (found) break;
            for (const auto& file : fs::recursive_directory_iterator(path)) {
                if (file.is_symlink() || code(file.path()) || (!file.is_directory() &&
                    (path.filename() == "src" || file.path().parent_path().filename() == "__pycache__"))) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) return false;
    }
    command("bash tools/repo/sources.sh --check-core");
    return true;
}

void publish(const fs::path& file, const string& bytes) {
    std::unique_ptr<FILE, int (*)(FILE*)> stream(fopen(file.c_str(), "wx"), fclose);
    require(stream && fwrite(bytes.data(), 1, bytes.size(), stream.get()) == bytes.size() &&
            fclose(stream.release()) == 0, "cannot write " + file.string());
}

string host() {
    utsname info{};
    require(uname(&info) == 0, "uname failed");
    string result = string(info.sysname) + "-" + info.release + "-" + info.machine;
#ifdef __GLIBC__
    char version[128]{};
    if (confstr(_CS_GNU_LIBC_VERSION, version, sizeof version)) {
        result += "-with-"s + version;
        std::erase(result, ' ');
    }
#endif
    return result;
}
}  // namespace

string git_head() { return command("git rev-parse HEAD"); }

Json compare_gpus(const string& python, const fs::path& work) {
    const auto head = git_head();
    require(command("git status --porcelain").empty(), "multi-GPU evidence requires a clean checkout");
    command("bash tools/repo/sources.sh --prepare-core");
    const auto file = work / "measurement.json";
    const int code = run({"multigpu", {python, "-I", "-B", "python/sprezzatura/tests/compare_gpus.py", head, file}});
    command("bash tools/repo/sources.sh --check-core");
    require(git_head() == head && command("git status --porcelain").empty(), "checkout changed during GPU comparison");
    require(code == 0, "multi-GPU probe failed");
    const auto data = replay::read(file);
    require(valid_multigpu(data, head), "multi-GPU execution or field mismatch");
    return data;
}

Json campaign(const string& action, const Plan& jobs, const fs::path& out, const string& head,
              const fs::path& verifier, bool dry) {
    require(!jobs.empty(), "empty campaign");
    std::set<string> names;
    bool needs_core = false;
    for (const auto& job : jobs) {
        for (const auto& dep : job.dependencies) require(names.contains(dep), "unknown prerequisite: " + dep);
        require(names.insert(job.name).second && !job.argv.empty(), "duplicate or empty job: " + job.name);
        needs_core |= job.cwd.starts_with(core_dir);
    }
    const bool dirty = !command("git status --porcelain").empty();
    Json summary{{"action", action}, {"candidate", head}, {"dirty", dirty}, {"host", host()},
                 {"verifier_sha256", digest(verifier)}, {"reference_lock_sha256", digest("provenance/sources.lock.json")},
                 {"active_lock_sha256", digest("provenance/active.lock.json")}, {"output", out}};
    if (dry) {
        summary["status"] = "NOT_RUN";
        for (const auto& job : jobs) summary["plan"].push_back(describe(job));
        return summary;
    }
    const auto relative = out.lexically_relative(fs::current_path());
    require(!relative.empty() && *relative.begin() == "..", "choose a new OUT directory outside the checkout");
    const bool inspect = needs_core || names.contains("studio");
    if (needs_core) command("bash tools/repo/sources.sh --prepare-core");
    const bool had_core = inspect && core_present(needs_core);
    require(fs::create_directory(out), "output already exists: " + out.string());
    auto& results = summary["results"];
    std::map<string, size_t> counts;
    for (const auto& job : jobs) {
        auto record = execute(job, out, results, head);
        ++counts[record.at("status").get<string>()];
        publish(out / (job.name + ".json"), record.dump() + "\n");
        results[job.name] = std::move(record);
    }
    string status = "PASS";
    for (const auto* key : {"FAIL", "BLOCKED", "INCONCLUSIVE"}) {
        if (counts.contains(key)) {
            status = key;
            break;
        }
    }
    bool intact = true;
    try {
        if (inspect) intact = core_present(had_core) == had_core;
    } catch (const std::exception& error) {
        summary["core_error"] = error.what();
        intact = false;
    }
    if (!intact || dirty || git_head() != head || !command("git status --porcelain").empty()) {
        summary["unverified_tree"] = true;
        if (status == "PASS") status = "INCONCLUSIVE";
    }
    summary["counts"] = counts;
    summary["status"] = status;
    const auto binary = out / "native/sprezzatura-native";
    if (fs::is_regular_file(binary)) summary["native_sha256"] = digest(binary);
    const auto receipt = out / "result.json";
    publish(receipt, summary.dump() + "\n");
    publish(out / "SHA256", digest(receipt) + "  result.json\n");
    return summary;
}
}  // namespace qualification
