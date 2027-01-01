// Check the parsed Actions documents. Emit each shell step separately for bash -n.
#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

using Json = nlohmann::json;
using Strings = std::initializer_list<std::string>;

namespace {
constexpr auto guard = "./.github/actions/runner-guard";
constexpr auto ubuntu_deps = "./.github/actions/ubuntu-deps";
std::string context;

void require(bool valid, const std::string& message) {
    if (!valid) throw std::runtime_error(message);
}

void keys(const Json& object, Strings names) {
    require(object.is_object() && object.size() == names.size(), "unexpected keys");
    for (const auto& name : names) require(object.contains(name), "missing " + name);
}

void includes(const std::string& text, Strings probes) {
    for (const auto& probe : probes)
        require(text.find(probe) != std::string::npos, "missing " + probe);
}

void excludes(const std::string& text, Strings probes) {
    for (const auto& probe : probes)
        require(text.find(probe) == std::string::npos, "unexpected " + probe);
}

std::string steps(const Json& list, bool allow_local_deps = false) {
    static const std::regex pinned(R"(^actions/[-\w/]+@[a-f0-9]{40}$)");
    static const std::regex forbidden(R"(\bsudo\b|apt-get|--with-deps)");
    static const std::regex expression(R"(\$\{\{.*?\}\})");
    require(list.is_array(), "expected steps");
    std::string commands = "\n";
    for (const auto& step : list) {
        if (step.contains("uses")) {
            const auto action = step.at("uses").get<std::string>();
            const bool local_ok = action == guard || (allow_local_deps && action == ubuntu_deps);
            require(local_ok || std::regex_match(action, pinned), "unpinned action: " + action);
            if (action.starts_with("actions/checkout@")) {
                require(step.value("with", Json::object()).value("persist-credentials", "") == "false",
                        "unsafe checkout");
            }
            if (action.starts_with("actions/setup-node@")) {
                require(step.value("with", Json::object()).value("package-manager-cache", "") != "false",
                        "disabled npm cache");
            }
        }
        if (step.contains("run")) {
            const auto command = step.at("run").get<std::string>();
            require(!std::regex_search(command, forbidden), "privileged command");
            require(command.find('\0') == std::string::npos, "NUL in command");
            std::cout << std::regex_replace(command, expression, "placeholder") << '\0';
            commands += command + '\n';
        }
    }
    return commands;
}

void has_cache(const Json& list, const std::string& path_probe, const std::string& key_probe) {
    for (const auto& step : list) {
        if (step.contains("uses") && step.at("uses").get<std::string>().starts_with("actions/cache@")) {
            const auto with = step.value("with", Json::object());
            const auto path = with.value("path", std::string{});
            const auto key = with.value("key", std::string{});
            if (path.find(path_probe) != std::string::npos && key.find(key_probe) != std::string::npos) {
                return;
            }
        }
    }
    throw std::runtime_error("missing cache for " + path_probe);
}

void check_node_cache(const Json& list, const std::string& lockfile) {
    for (const auto& step : list) {
        if (step.contains("uses") && step.at("uses").get<std::string>().starts_with("actions/setup-node@")) {
            const auto with = step.value("with", Json::object());
            require(with.value("package-manager-cache", "") == "true", "missing npm cache");
            require(with.value("cache-dependency-path", "") == lockfile, "wrong npm cache lockfile");
            return;
        }
    }
    throw std::runtime_error("missing actions/setup-node");
}

void sanitizers(const Json& list) {
    const auto& asan = list.at(list.size() - 2);
    const auto& tsan = list.at(list.size() - 1);
    for (const auto* step : {&asan, &tsan}) {
        includes(step->at("run"), {"-DWF_WERROR=ON", "-DWF_CT=ON", "--no-tests=error",
                                   "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"});
    }
    includes(asan.at("env").at("UBSAN_OPTIONS"), {"halt_on_error=1"});
    includes(tsan.at("env").at("TSAN_OPTIONS"), {"halt_on_error=1"});
    includes(asan.at("run"), {"-DWF_SANITIZE=ON", "ctest --test-dir \"$RUNNER_TEMP/sanitized\""});
    includes(tsan.at("run"), {"-DWF_TSAN=ON", "ctest --test-dir \"$RUNNER_TEMP/tsan\"",
        "-R '^(grid-operators|field-solver|workflow-events|workflow-afv|workflow-stream_verify|"
        "workflow-safe_io|workflow-worker|workflow-queue|workflow-sdk|nn)$'"});
}

void job(const std::string& name, const Json& config) {
    const auto timeout = config.at("timeout-minutes").get<std::string>();
    static const std::regex positive("[1-9][0-9]*");
    require(std::regex_match(timeout, positive), "invalid timeout");
    const auto predicate = config.value("if", std::string{});
    excludes(predicate, {"github.event.repository.private"});
    const bool fast_job = name == "plan" || name == "docs" || name == "native" || name == "fast";
    if (fast_job) {
        excludes(predicate, {"head.repo.full_name"});
        require(std::stoul(timeout) <= 30, "fast budget exceeded");
    } else if (name == "proofs-and-bridges") {
        includes(predicate, {"github.repository == 'LimeGS/sprezzatura'", "github.ref == 'refs/heads/main'"});
    } else {
        includes(predicate, {"github.repository == 'LimeGS/sprezzatura'", "github.ref == 'refs/heads/main'"});
    }
    if (name != "site")
        require(config.value("permissions", Json{{"contents", "read"}}) == Json{{"contents", "read"}},
                "unexpected job permissions");
    const auto& list = config.at("steps");
    const bool hosted = name != "hardware" && name != "preflight" && name != "native-arm64";
    const auto commands = steps(list, hosted);
    if (name == "fast") {
        require(config.at("runs-on") == "ubuntu-latest", "expected ubuntu-latest runner");
        require(config.at("needs") == Json::array({"plan", "docs", "native"}), "unexpected fast gate needs");
        require(predicate == "always()", "fast gate must run always()");
        includes(commands, {"PLAN_RESULT", "DOCS_RESULT", "NATIVE_RESULT"});
        return;
    }
    const auto& checkout = list.at(0);
    require(checkout.at("uses").get<std::string>().starts_with("actions/checkout@") &&
            checkout.at("with").at("persist-credentials") == "false", "unsafe checkout");
    if (name == "plan") {
        require(config.at("runs-on") == "ubuntu-latest", "expected ubuntu-latest runner");
        require(checkout.at("with").value("fetch-depth", "") == "0", "plan needs full history");
        require(config.at("outputs").contains("native"), "missing native plan output");
        includes(commands, {"tools/repo/check.sh affected"});
        return;
    }
    const auto& setup = list.at(1);
    if (name == "native-arm64") {
        require(config.at("runs-on") == Json::array({"self-hosted", "macOS", "ARM64", "sprezzatura-ci"}),
                "unexpected Mac runner");
        includes(predicate, {"github.event_name == 'workflow_dispatch'",
                             "vars.SPREZZATURA_MACOS_READY == 'true'", "inputs.target == 'macos'"});
        return;
    }
    if (!hosted) {
        require(config.at("runs-on") == Json::array({"self-hosted", "linux", "x64", "gpu-1", "sprezzatura-ci"}),
                "unexpected Linux runner");
        require(setup.at("uses") == guard, "missing runner guard");
        const bool docker = name == "preflight";
        require(setup.value("with", Json::object()).value("docker", "false") == (docker ? "true" : "false"),
                "wrong Docker guard");
        includes(predicate, {"github.event_name == 'workflow_dispatch'"});
        if (name == "preflight")
            includes(predicate, {"inputs.target == 'preflight'"});
        else
            includes(predicate, {"vars.SPREZZATURA_CI_READY == 'true'", "inputs.reviewed_sha == github.sha"});
        return;
    }
    require(config.at("runs-on") == "ubuntu-latest", "expected ubuntu-latest runner");
    require(setup.at("uses") == ubuntu_deps, "missing ubuntu-deps action");
    if (name == "docs" || name == "site") {
        check_node_cache(list, "tools/docs-ui/package-lock.json");
        includes(commands, {"python -m pip install --require-hashes -r docs/requirements.txt",
                            "make docs-ste PYTHON=python", "npm ci --prefix tools/docs-ui --ignore-scripts",
                            "make docs-site PYTHON=python"});
    }
    if (name == "site") {
        require(config.at("permissions") == Json{{"contents", "read"}, {"pages", "write"}, {"id-token", "write"}} &&
                config.at("environment").at("name") == "github-pages" &&
                list.back().at("if") == "vars.SPREZZATURA_PAGES_READY == 'true'", "unsafe Pages deployment");
    } else if (name == "docs") {
        require(config.at("needs") == "plan", "docs must depend on plan");
        require(setup.value("with", Json::object()).value("browser", "false") == "true", "docs needs browser deps");
        has_cache(list, "PLAYWRIGHT_BROWSERS_PATH", "tools/docs-ui/package-lock.json");
        includes(commands, {"make -j4 docs-audit build/repo/specs pilot-tools\n",
            "make -C studio env-docs-check PY=python", "bash tests/integration/ci_workflows.sh",
            "make docs-check", "make docs-browser-test"});
        excludes(commands, {"WF_SANITIZE", "WF_TSAN", "clang-tidy", "pytest"});
    } else if (name == "native") {
        require(config.at("needs") == "plan", "native must depend on plan");
        require(setup.value("with", Json::object()).value("browser", "false") == "false",
                "native must not install browser deps");
        has_cache(list, "CCACHE_DIR", "ccache-ci-fast");
        includes(commands, {"make check-fast", "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
            "-DWF_WERROR=ON", "-DWF_WORKFLOW=OFF", "-DWF_CT=ON", "-DWF_NN=ON",
            "make verify-pilot PYTHON=python BINARY=\"$RUNNER_TEMP/fast/sprezzatura-native\"",
            "\nctest --test-dir \"$RUNNER_TEMP/fast\" --parallel 4 --output-on-failure --no-tests=error\n"});
        excludes(commands, {"WF_SANITIZE", "WF_TSAN", "clang-tidy", "pytest"});
    } else if (name == "cpp") {
        has_cache(list, "CCACHE_DIR", "ccache-cpp");
        includes(commands, {"-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"});
    } else if (name == "studio-web") {
        check_node_cache(list, "studio/apps/web/package-lock.json");
        has_cache(list, "PLAYWRIGHT_BROWSERS_PATH", "studio/apps/web/package-lock.json");
    } else if (name == "pilot" || name == "native-sanitizers" || name == "installed-science") {
        includes(predicate, {"github.event_name == 'schedule'", "inputs.target == 'linux'"});
        if (name == "pilot") {
            has_cache(list, "CCACHE_DIR", "ccache-pilot");
            includes(commands, {"-DCMAKE_CXX_COMPILER_LAUNCHER=ccache", "bash tools/ci/run_coverage.sh",
                                "--min-line-coverage 10",
                                "make bench-workflow-check BUILD=\"$RUNNER_TEMP/cpu\""});
        } else if (name == "native-sanitizers") {
            has_cache(list, "CCACHE_DIR", "ccache-native-sanitizers");
            includes(commands, {"-DWF_FUZZ=ON"});
            sanitizers(list);
        } else {
            check_node_cache(list, "studio/apps/web/package-lock.json");
            has_cache(list, "CCACHE_DIR", "ccache-installed-science");
            has_cache(list, "UV_CACHE_DIR", "studio/uv.lock");
            has_cache(list, "PLAYWRIGHT_BROWSERS_PATH", "studio/apps/web/package-lock.json");
            includes(commands, {"-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                "-DWF_WORKFLOW=ON", "-DWF_CT=ON",
                "-DWF_WERROR=ON", "-DWF_FUZZ=ON", "uv sync --frozen", "npm run build", "tools/ci/native_studio.sh",
                "bash tools/ci/run_clang_tidy.sh", "clang-tidy-19", "clang-tidy-17", "ruff check", "ruff format", "pytest",
                "\nctest --test-dir \"$RUNNER_TEMP/grid\" --output-on-failure --no-tests=error "
                "--output-junit \"$RUNNER_TEMP/native.xml\"\n"});
            excludes(commands, {"components/cli", "components/core", "core-reference", "WINDING_FIELD_CLI"});
            std::ifstream studio("tools/ci/native_studio.sh");
            includes({std::istreambuf_iterator<char>(studio), {}},
                     {"native_queue.py", "generate_client.py --check", "playwright.engine.config.ts", "worker --root"});
        }
    }
}

void workflow(const Json& docs, const std::string& name, Strings events, Strings jobs) {
    context = name;
    const auto& doc = docs.at(name);
    const auto& on = doc.at("on");
    keys(on, events);
    if (on.contains("push"))
        require(on.at("push").at("branches") == Json::array({"main"}), "unexpected push branches");
    require(doc.at("permissions") == Json{{"contents", "read"}}, "workflow permissions");
    const auto& concurrency = doc.at("concurrency");
    if (name == "gpu-qualification") {
        includes(concurrency.at("group"), {"sprezzatura-gpu-1"});
    } else {
        includes(concurrency.at("group"), {"sprezzatura-"});
    }
    if (name == "ci-fast") {
        includes(concurrency.at("group"), {"pull_request.number || github.ref"});
        require(concurrency.at("cancel-in-progress") == "true", "fast cancellation");
    } else {
        require(concurrency.at("queue") == "max" && concurrency.at("cancel-in-progress") == "false",
                "workflow queue");
    }
    const auto& env = doc.at("env");
    require(env.at("CUDA_VISIBLE_DEVICES") == "", "CUDA must be hidden");
    for (auto key : {"CMAKE_BUILD_PARALLEL_LEVEL", "MAX_JOBS"}) require(env.at(key) == "4", key);
    for (auto key : {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}) require(env.at(key) == "1", key);
    keys(doc.at("jobs"), jobs);
    for (const auto& [id, config] : doc.at("jobs").items()) {
        context = name + "/" + id;
        job(id, config);
    }
}

void pins(const char* file) {
    context = "GPU wheels";
    std::ifstream input(file);
    std::set<std::string> names;
    const std::regex pinned(R"(^([a-z0-9-]+)==[\w.+]+$)");
    const std::regex digest("^--hash=sha256:[0-9a-f]{64}$");
    std::string line, next;
    while (std::getline(input, line)) {
        while (line.ends_with('\\')) {
            require(bool(std::getline(input, next)), "incomplete pin");
            line.back() = ' ';
            line += next;
        }
        std::istringstream fields(line);
        std::string package, hash;
        std::smatch match;
        fields >> package;
        require(std::regex_match(package, match, pinned), "invalid pin: " + package);
        require(names.insert(match[1]).second, "duplicate pin: " + package);
        require(bool(fields >> hash), "missing hash: " + package);
        do {
            require(std::regex_match(hash, digest), "invalid hash: " + package);
        } while (fields >> hash);
    }
    for (auto name : {"torch", "triton", "nvidia-cudss-cu12"}) require(names.contains(name), name);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const auto docs = Json::parse(std::cin);
    keys(docs, {"migration", "lean-pilot", "gpu-qualification", "ci-fast", "pages", "action", "ubuntu-deps"});
    workflow(docs, "migration", {"schedule", "workflow_dispatch"},
             {"preflight", "native-sanitizers", "cpp", "pilot", "studio-web", "installed-science", "native-arm64"});
    workflow(docs, "lean-pilot", {"workflow_call", "schedule", "workflow_dispatch"}, {"proofs-and-bridges"});
    workflow(docs, "gpu-qualification", {"workflow_dispatch"}, {"hardware"});
    workflow(docs, "ci-fast", {"pull_request", "push", "workflow_dispatch"}, {"plan", "docs", "native", "fast"});
    workflow(docs, "pages", {"push", "workflow_dispatch"}, {"site"});
    context = "dispatch";
    const auto& gpu = docs.at("gpu-qualification").at("on").at("workflow_dispatch").at("inputs");
    require(gpu.at("profile").at("default") == "extended" &&
            gpu.at("profile").at("options") == Json::array({"native", "extended"}) &&
            gpu.at("multi_gpu").at("type") == "boolean" && gpu.at("multi_gpu").at("default") == "false",
            "GPU defaults");
    require(docs.at("migration").at("on").at("workflow_dispatch").at("inputs").at("target").at("default") == "preflight",
            "migration default");
    context = guard;
    const auto& action = docs.at("action").at("runs").at("steps");
    steps(action);
    includes(action.at(0).at("run"), {"bash tools/ci/ci_runner.sh --docker"});
    context = ubuntu_deps;
    const auto& deps_action = docs.at("ubuntu-deps").at("runs").at("steps");
    static const std::regex pinned(R"(^actions/[-\w/]+@[a-f0-9]{40}$)");
    std::string deps_commands;
    bool has_python_cache = false;
    for (const auto& step : deps_action) {
        if (step.contains("uses")) {
            const auto u = step.at("uses").get<std::string>();
            require(std::regex_match(u, pinned), "unpinned action: " + u);
            if (u.starts_with("actions/setup-python@")) {
                const auto with = step.value("with", Json::object());
                require(with.value("cache", "") == "pip", "ubuntu-deps pip cache");
                require(!with.value("cache-dependency-path", "").empty(), "ubuntu-deps pip cache dependency path");
                has_python_cache = true;
            }
        }
        if (step.contains("run")) {
            static const std::regex expression(R"(\$\{\{.*?\}\})");
            const auto cmd = step.at("run").get<std::string>();
            std::cout << std::regex_replace(cmd, expression, "placeholder") << '\0';
            deps_commands += cmd + '\n';
        }
    }
    require(has_python_cache, "missing ubuntu-deps pip cache");
    includes(deps_commands, {"ccache", "PIP_CACHE_DIR=", "UV_CACHE_DIR=",
                             "npm_config_cache=", "CCACHE_DIR=", "PLAYWRIGHT_BROWSERS_PATH="});
    excludes(deps_commands, {"PIP_NO_CACHE_DIR=1"});
    pins(argv[1]);
    return !std::cout.flush();
} catch (const std::exception& error) {
    std::cerr << context << ": " << error.what() << '\n';
    return 1;
}
