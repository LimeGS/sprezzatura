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

std::string steps(const Json& list) {
    static const std::regex pinned(R"(^actions/[-\w/]+@[a-f0-9]{40}$)");
    static const std::regex forbidden(R"(\bsudo\b|apt-get|--with-deps)");
    static const std::regex expression(R"(\$\{\{.*?\}\})");
    require(list.is_array(), "expected steps");
    std::string commands = "\n";
    for (const auto& step : list) {
        if (step.contains("uses")) {
            const auto action = step.at("uses").get<std::string>();
            require(action == guard || std::regex_match(action, pinned), "unpinned action: " + action);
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

void sanitizers(const Json& list) {
    const auto& asan = list.at(list.size() - 2);
    const auto& tsan = list.at(list.size() - 1);
    for (const auto* step : {&asan, &tsan}) {
        includes(step->at("run"), {"-DWF_WERROR=ON", "-DWF_CT=ON", "--no-tests=error"});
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
    const auto predicate = config.at("if").get<std::string>();
    includes(predicate, {"github.repository == 'LimeGS/sprezzatura'", "github.event.repository.private"});
    if (name != "fast") includes(predicate, {"github.ref == 'refs/heads/main'"});
    if (name != "site")
        require(config.value("permissions", Json{{"contents", "read"}}) == Json{{"contents", "read"}},
                "unexpected job permissions");
    const auto& list = config.at("steps");
    const auto commands = steps(list);
    const auto& checkout = list.at(0);
    const auto& setup = list.at(1);
    require(checkout.at("uses").get<std::string>().starts_with("actions/checkout@") &&
            checkout.at("with").at("persist-credentials") == "false", "unsafe checkout");
    if (name == "native-arm64") {
        require(config.at("runs-on") == Json::array({"self-hosted", "macOS", "ARM64", "sprezzatura-ci"}),
                "unexpected Mac runner");
        includes(predicate, {"vars.SPREZZATURA_MACOS_READY == 'true'", "inputs.target == 'macos'"});
        return;
    }
    require(config.at("runs-on") == Json::array({"self-hosted", "linux", "x64", "gpu-1", "sprezzatura-ci"}),
            "unexpected Linux runner");
    require(setup.at("uses") == guard, "missing runner guard");
    const bool docker = name == "pilot" || name == "installed-science" || name == "preflight";
    require(setup.value("with", Json::object()).value("docker", "false") == (docker ? "true" : "false"),
            "wrong Docker guard");
    if (name == "preflight")
        includes(predicate, {"github.event_name == 'workflow_dispatch'", "inputs.target == 'preflight'"});
    else
        includes(predicate, {"vars.SPREZZATURA_CI_READY == 'true'"});
    if (name == "site") {
        require(config.at("permissions") == Json{{"contents", "read"}, {"pages", "write"}, {"id-token", "write"}} &&
                config.at("environment").at("name") == "github-pages" &&
                list.back().at("if") == "vars.SPREZZATURA_PAGES_READY == 'true'", "unsafe Pages deployment");
    } else if (name == "hardware") {
        includes(predicate, {"inputs.reviewed_sha == github.sha"});
    } else if (name == "fast") {
        includes(predicate, {"github.event.pull_request.head.repo.full_name == github.repository"});
        require(std::stoul(timeout) <= 15, "fast budget exceeded");
        includes(commands, {"make -j4 docs-audit build/repo/specs pilot-tools\n",
            "make check-fast", "make docs-check", "-DCMAKE_BUILD_TYPE=Release",
            "-DWF_WERROR=ON", "-DWF_WORKFLOW=OFF", "-DWF_CT=ON", "-DWF_NN=ON",
            "make verify-pilot PYTHON=python BINARY=\"$RUNNER_TEMP/fast/sprezzatura-native\"",
            "\nctest --test-dir \"$RUNNER_TEMP/fast\" --parallel 4 --output-on-failure --no-tests=error\n"});
        excludes(commands, {"WF_SANITIZE", "WF_TSAN", "clang-tidy", "pytest"});
    } else if (name == "pilot" || name == "native-sanitizers" || name == "core-cpu" || name == "installed-science") {
        includes(predicate, {"github.event_name == 'schedule'", "inputs.target == 'linux'"});
        if (name == "pilot") {
            includes(commands, {"bash tools/ci/run_coverage.sh", "--min-line-coverage 10",
                                "make bench-workflow-check BUILD=\"$RUNNER_TEMP/cpu\""});
        } else if (name == "native-sanitizers") {
            includes(commands, {"-DWF_FUZZ=ON"});
            sanitizers(list);
        } else if (name == "core-cpu") {
            const auto& strategy = config.at("strategy");
            require(strategy.at("max-parallel") == "1" &&
                    strategy.at("matrix").at("python") == Json::array({"3.11", "3.12"}), "Core matrix");
            includes(commands, {"--prepare-core", "reference-packages", "--with-reference", "mypy", "pytest"});
        } else {
            includes(commands, {"-DCMAKE_BUILD_TYPE=Release", "-DWF_WORKFLOW=ON", "-DWF_CT=ON",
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
    includes(concurrency.at("group"), {"sprezzatura-gpu-1"});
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
    keys(docs, {"migration", "lean-pilot", "gpu-qualification", "ci-fast", "pages", "action"});
    workflow(docs, "migration", {"schedule", "workflow_dispatch"},
             {"preflight", "native-sanitizers", "cpp", "pilot", "studio-web", "core-cpu", "installed-science", "native-arm64"});
    workflow(docs, "lean-pilot", {"workflow_call", "schedule", "workflow_dispatch"}, {"proofs-and-bridges"});
    workflow(docs, "gpu-qualification", {"workflow_dispatch"}, {"hardware"});
    workflow(docs, "ci-fast", {"pull_request", "push", "workflow_dispatch"}, {"fast"});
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
    pins(argv[1]);
    return !std::cout.flush();
} catch (const std::exception& error) {
    std::cerr << context << ": " << error.what() << '\n';
    return 1;
}
