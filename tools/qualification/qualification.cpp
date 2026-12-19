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
    {"field-restrict", "python/sprezzatura/tests/native_restrict.py"},
    {"field-schwarz", "python/sprezzatura/tests/native_schwarz.py"},
    {"field-plan", "python/sprezzatura/tests/native_plan.py"},
    {"field-relations", "python/sprezzatura/tests/native_relations.py"},
    {"field-coarse", "python/sprezzatura/tests/native_coarse.py"},
    {"field-energy", "python/sprezzatura/tests/native_energy.py"},
    {"field-exact", "python/sprezzatura/tests/native_exact.py"},
};

Args field_command(const string& python, const string& script) {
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
          const string& science, const fs::path& evidence) {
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
    if (verify) add("fast", {"make", "check-fast", "PYTHON=" + py});
    if (cpu || resume || lean) add("native", {"bash", "tests/scripts/native.sh", out / "native"});
    if (cpu) {
        for (const string name : {"pcg", "schwarz"}) {
            Args argv{"bash", "tools/oracles/run.sh", name == "pcg" ? "oracle" : "schwarz_oracle"};
            if (name == "pcg") argv.push_back("--native");
            argv.push_back(binary);
            add(name, argv, {"native"});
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
        add("ct-zarr", {"env", "SPREZZATURA_LIBRARY=" + (build / ("libsprezzatura"s + suffix)).string(),
                        science, "-I", "python/sprezzatura/tests/native_zarr.py", build / "engine/tests/workflow_arrays_test"},
            installed);
        add("grid-reference", {science, "-I", "python/sprezzatura/tests/native_grid.py", build / "grid_test"}, installed);
    }
    if (cpu) {
        for (const auto& [name, script] : fields) add(name, field_command(science, script), installed);
        add("amg-native", {"bash", "tools/oracles/run.sh", "amg_oracle", binary}, {"native"});
        Args args{py, "python/sprezzatura/tests/sdk_profile.py", "--output", out / "profiles"};
        if (release) args.push_back("--bare-runtime");
        add("profiles", args, {"native", "ct-build"});
    }
    if (lean || studio) {
        add("packages", {"env", "PYTHON=" + py, "bash", "tools/packaging/packages.sh", dist});
    }
    if (verify) {
        add("sdk-without-core",
            {"bash", "tools/qualification/sdk_without_core.sh", dist,
             (build / ("libwf_solver"s + suffix)).string(),
             (build / ("libsprezzatura"s + suffix)).string(), py, science},
            {"packages", "ct-native", "installed-identity"});
    }
    if (lean) {
        add("proofs", {"lake", "--wfail", "build"}, {}, "components/core/lean-verification");
        add("native-certificate", {"make", "-f", "tools/qualification/native_certificate.mk",
                                   "BUILD=" + binary.parent_path().string(), "BINARY=" + binary.string(),
                                   "test"}, {"native", "proofs"});
        add("axioms", {"bash", "tools/qualification/check_axioms.sh"}, {"proofs"});
    }
    if (studio) {
        const string web = "studio/apps/web";
        Args isolated{"env", "PYTHON=" + py, "bash", "tools/qualification/isolated_products.sh", dist};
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
    set("COVERAGE_FILE", out / ".coverage");
    for (const auto* key : {"PYTHONPYCACHEPREFIX", "WF_CUDA_LIBRARY", "WF_GEOMETRY_LIBRARY", "WF_QUAL_LIBRARY",
                            "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "WINDING_SLIM_BACKEND",
                            "MATRIX_NATIVE_APP", "MATRIX_NATIVE_RECIPE"}) {
        unsetenv(key);
    }
    const auto& name = job.name;
    if (name == "profiles" || name == "studio" ||
        std::ranges::any_of(fields, [&](const auto& item) { return item.first == name; })) {
        set("WF_SOLVER_LIBRARY", out / "ct" / ("libwf_solver"s + suffix));
        set("SPREZZATURA_LIBRARY", out / "ct" / ("libsprezzatura"s + suffix));
    }
    set("PATH", (out / "native").string() + ":" + env("PATH"));
    if (job.backend == "cpu") set("CUDA_VISIBLE_DEVICES", "");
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

Json describe(const Check& job) {
    return {{"name", job.name}, {"argv", job.argv}, {"cwd", job.cwd}, {"requires", job.dependencies},
            {"backend", job.backend}, {"missing", job.missing}};
}
}  // namespace

int field_sdk(const string& python) {
    bool failed = false;
    for (const auto& [name, script] : fields) {
        std::cout << script << std::endl;
        if (run({name, field_command(python, script)})) failed = true;
    }
    return failed;
}

namespace {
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
    const auto log = out / (name + ".log");
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    try {
        int code = run(job, out);
        record["exit"] = code;
        if (code != 0) {
            record["status"] = code == 2 && name == "matrix" ? "INCONCLUSIVE" : "FAIL";
        } else if (contains(job.argv, "--junitxml") || contains(job.argv, "--output-junit")) {
            const auto path = out / (name + ".xml");
            record["skipped_tests"] = Json::array();
            record["status"] = junit_status(path, record.at("skipped_tests"));
            record["junit_sha256"] = digest(path);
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

Json campaign(const string& action, const Plan& jobs, const fs::path& out, const string& head,
              const fs::path& verifier, bool dry) {
    require(!jobs.empty(), "empty campaign");
    std::set<string> names;
    for (const auto& job : jobs) {
        for (const auto& dep : job.dependencies) require(names.contains(dep), "unknown prerequisite: " + dep);
        require(names.insert(job.name).second && !job.argv.empty(), "duplicate or empty job: " + job.name);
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
    if (dirty || git_head() != head || !command("git status --porcelain").empty()) {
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
