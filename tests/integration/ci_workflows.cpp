// Check the parsed Actions documents. Emit each shell step separately for bash -n.
#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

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

void check_expression_scopes(const Json& node, bool in_if = false) {
    static const std::regex status_check(
        R"(\b(failure|success|always|cancelled)\s*\()",
        std::regex::ECMAScript | std::regex::icase);
    if (node.is_object()) {
        for (const auto& [key, value] : node.items()) {
            check_expression_scopes(value, key == "if");
        }
    } else if (node.is_array()) {
        for (const auto& item : node) {
            check_expression_scopes(item, false);
        }
    } else if (node.is_string() && !in_if) {
        const auto& text = node.get_ref<const std::string&>();
        std::size_t pos = 0;
        while ((pos = text.find("${{", pos)) != std::string::npos) {
            const auto start = pos + 3;
            const auto end = text.find("}}", start);
            if (end == std::string::npos) break;
            const auto expr = text.substr(start, end - start);
            std::smatch match;
            if (std::regex_search(expr, match, status_check)) {
                throw std::runtime_error("status check function outside if: " + match[1].str() + "()");
            }
            pos = end + 2;
        }
    }
}

std::string steps(const Json& list, bool allow_local_deps = false) {
    static const std::regex pinned(R"(^actions/[-\w/]+@[a-f0-9]{40}$)");
    static const std::regex forbidden(R"(\bsudo\b|apt-get|--with-deps)");
    static const std::regex pip_install(R"(\bpip\s+install\b)");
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
            std::istringstream lines(command);
            std::string line;
            while (std::getline(lines, line)) {
                if (std::regex_search(line, pip_install)) {
                    require(line.find("--require-hashes") != std::string::npos,
                            "unhashed pip install");
                }
            }
            std::cout << std::regex_replace(command, expression, "placeholder") << '\0';
            commands += command + '\n';
        }
    }
    return commands;
}

bool has_action_prefix(const Json& list, const std::string& prefix) {
    for (const auto& step : list) {
        if (step.contains("uses") && step.at("uses").get<std::string>().starts_with(prefix))
            return true;
    }
    return false;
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

void job(const std::string& workflow_name, const std::string& name, const Json& config) {
    const auto timeout = config.at("timeout-minutes").get<std::string>();
    static const std::regex positive("[1-9][0-9]*");
    require(std::regex_match(timeout, positive), "invalid timeout");
    const auto predicate = config.value("if", std::string{});
    excludes(predicate, {"github.event.repository.private"});
    const bool is_ci_fast = workflow_name == "ci-fast";
    if (is_ci_fast) {
        excludes(predicate, {"head.repo.full_name", "refs/heads/main"});
        require(std::stoul(timeout) <= 30, "fast budget exceeded");
    } else if (workflow_name == "release") {
        includes(predicate, {"github.repository == 'LimeGS/sprezzatura'",
                             "github.event_name == 'push'",
                             "startsWith(github.ref, 'refs/tags/v')"});
        if (name == "publish") {
            includes(predicate, {"vars.SPREZZATURA_RELEASE_READY == 'true'"});
        } else {
            includes(predicate, {"github.event_name == 'workflow_dispatch'",
                                 "github.ref == 'refs/heads/main'"});
        }
    } else if (name == "proofs-and-bridges") {
        includes(predicate, {"github.repository == 'LimeGS/sprezzatura'", "github.ref == 'refs/heads/main'"});
    } else {
        includes(predicate, {"github.repository == 'LimeGS/sprezzatura'", "github.ref == 'refs/heads/main'"});
    }
    if (!(workflow_name == "pages" && name == "deploy") && !(workflow_name == "release" && name == "publish"))
        require(config.value("permissions", Json{{"contents", "read"}}) == Json{{"contents", "read"}},
                "unexpected job permissions");
    const auto& list = config.at("steps");
    const bool hosted = name != "hardware" && name != "preflight" && name != "native-arm64";
    const auto commands = steps(list, hosted);
    if (name == "fast") {
        require(config.at("runs-on") == "ubuntu-latest", "expected ubuntu-latest runner");
        require(config.at("needs") ==
                    Json::array({"plan", "docs", "native", "python-lint", "studio-web", "studio-backend"}),
                "unexpected fast gate needs");
        require(predicate == "always()", "fast gate must run always()");
        includes(commands, {"PLAN_RESULT", "DOCS_RESULT", "NATIVE_RESULT",
                            "PYTHON_LINT_RESULT", "STUDIO_WEB_RESULT", "STUDIO_BACKEND_RESULT"});
        return;
    }
    if (workflow_name == "pages" && name == "deploy") {
        require(config.at("runs-on") == "ubuntu-latest", "expected ubuntu-latest runner");
        require(config.at("needs") == Json::array({"build"}), "pages deploy must depend on build");
        require(config.at("permissions") == Json{{"pages", "write"}, {"id-token", "write"}} &&
                    config.at("environment").at("name") == "github-pages" &&
                    config.at("environment").at("url") == "${{ steps.deploy.outputs.page_url }}",
                "unsafe Pages deployment");
        includes(predicate, {"vars.SPREZZATURA_PAGES_READY == 'true'"});
        require(list.size() == 1 && list.at(0).value("id", "") == "deploy" &&
                    has_action_prefix(list, "actions/deploy-pages@"),
                "unsafe Pages deployment");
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
    const auto setup_with = setup.value("with", Json::object());
    const auto cache_dep_path = setup_with.value("cache-dependency-path", std::string{});
    static const std::regex pip_install(R"(\bpip\s+install\b)");
    if (std::regex_search(commands, pip_install)) {
        require(!cache_dep_path.empty(), "missing ubuntu-deps cache-dependency-path");
    } else {
        require(cache_dep_path.empty(), "unexpected ubuntu-deps cache-dependency-path");
    }
    if (name == "docs" || (workflow_name == "pages" && name == "build")) {
        check_node_cache(list, "tools/docs-ui/package-lock.json");
        includes(commands, {"python -m pip install --require-hashes -r docs/requirements.txt",
                            "make docs-ste PYTHON=python", "npm ci --prefix tools/docs-ui --ignore-scripts",
                            "make docs-site PYTHON=python"});
    }
    if (workflow_name == "release") {
        if (name == "validate") {
            includes(commands, {"python/sprezzatura/pyproject.toml", "tomllib"});
        } else if (name == "package-cpp") {
            includes(commands, {"bash tools/packaging/package-cpp.sh", "ctest --test-dir", "--no-tests=error"});
        } else if (name == "package-sdk") {
            includes(commands, {"pip install --require-hashes -r tools/ci/locks/ci-build.txt",
                                "bash tools/packaging/packages.sh --component sdk"});
        } else if (name == "package-cpu-pilot") {
            includes(commands, {"pip install --require-hashes -r tools/ci/locks/ci-build.txt",
                                "make test-profiles", "bash tools/packaging/package_cpu.sh"});
        } else if (name == "verify-manifest") {
            includes(commands, {"sha256sum --check --strict SHA256SUMS"});
        } else if (name == "publish") {
            require(config.at("permissions") ==
                        Json{{"contents", "write"}, {"id-token", "write"}, {"attestations", "write"}} &&
                        config.at("environment").at("name") == "github-release",
                    "unsafe release deployment");
            require(has_action_prefix(list, "actions/attest-build-provenance@"),
                    "missing SLSA provenance attestation");
            includes(commands, {"sha256sum --check --strict SHA256SUMS", "gh release create", "--verify-tag"});
        }
        return;
    }
    if (workflow_name == "pages" && name == "build") {
        require(!config.contains("environment"), "pages build must not target an environment");
        require(has_action_prefix(list, "actions/upload-pages-artifact@"),
                "missing actions/upload-pages-artifact");
        require(!has_action_prefix(list, "actions/deploy-pages@"),
                "pages build must not deploy");
    } else if (name == "docs") {
        require(config.at("needs") == "plan", "docs must depend on plan");
        require(setup.value("with", Json::object()).value("browser", "false") == "true", "docs needs browser deps");
        has_cache(list, "PLAYWRIGHT_BROWSERS_PATH", "tools/docs-ui/package-lock.json");
        includes(commands, {"shellcheck -S warning",
            "make -j4 docs-audit build/repo/specs pilot-tools\n",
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
    } else if (is_ci_fast && name == "python-lint") {
        require(setup.value("with", Json::object()).value("apt", "true") == "false", "python-lint must set apt=false");
        includes(commands, {
            "pip install --require-hashes -r tools/ci/locks/ci-lint.txt",
            "ruff check tools tests benchmarks python/sprezzatura deploy/native studio/tools studio/tests/standalone",
            "ruff format --check tools tests benchmarks python/sprezzatura deploy/native studio/tools studio/tests/standalone",
            "cd studio && ruff check . && ruff format --check .",
        });
    } else if (is_ci_fast && name == "studio-web") {
        require(setup.value("with", Json::object()).value("apt", "true") == "false", "studio-web must set apt=false");
        require(setup.value("with", Json::object()).value("browser", "false") == "true",
                "studio-web needs browser deps");
        require(list.back().value("working-directory", "") == "studio/apps/web",
                "studio-web working-directory");
        check_node_cache(list, "studio/apps/web/package-lock.json");
        has_cache(list, "PLAYWRIGHT_BROWSERS_PATH",
                  "playwright-studio-${{ hashFiles('studio/apps/web/package-lock.json') }}");
        includes(commands, {
            "npm ci --no-audit --no-fund",
            "npm run format:check",
            "npm run typecheck",
            "npm run test:unit",
            "npm run build",
            "npm run test:e2e:smoke",
        });
    } else if (is_ci_fast && name == "studio-backend") {
        has_cache(list, "CCACHE_DIR", "ccache-studio-backend");
        has_cache(list, "UV_CACHE_DIR", "studio/uv.lock");
        includes(commands, {
            "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
            "pip install --require-hashes -r tools/ci/locks/ci-uv.txt",
            "uv sync --frozen --extra test --extra dev",
            "--target sprezzatura sprezzatura-mesh wf_solver",
            "make -C studio client-check env-docs-check",
            "STUDIO_TEST_ENGINE=",
            "pytest -q --tb=short",
        });
    } else if (name == "cpp") {
        has_cache(list, "CCACHE_DIR", "ccache-cpp");
        includes(commands, {"-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"});
    } else if (name == "pilot" || name == "native-sanitizers" || name == "installed-science" ||
               (workflow_name == "migration" && name == "studio-web")) {
        includes(predicate, {"github.event_name == 'schedule'", "inputs.target == 'linux'"});
        if (name == "pilot") {
            includes(cache_dep_path, {"tools/ci/locks/ci-lint.txt", "tools/ci/locks/ci-build.txt",
                                      "tools/ci/locks/ci-numpy.txt"});
            has_cache(list, "CCACHE_DIR", "ccache-pilot");
            includes(commands, {"-DCMAKE_CXX_COMPILER_LAUNCHER=ccache", "bash tools/ci/run_coverage.sh",
                                "--min-line-coverage 10",
                                "make bench-workflow-check BUILD=\"$RUNNER_TEMP/cpu\"",
                                "-f deploy/Dockerfile", "--build-context engine_src=..",
                                "--target worker", "--target control", "--target preview",
                                "--network none", "10001", "sprezzatura doctor",
                                "STUDIO_ENGINE_SHA256", "studio_api.main", "studio_scheduler.main",
                                "studio_preview.main"});
            excludes(commands, {"WF_SANITIZE"});
        } else if (name == "native-sanitizers") {
            has_cache(list, "CCACHE_DIR", "ccache-native-sanitizers");
            includes(commands, {"-DWF_FUZZ=ON"});
            sanitizers(list);
        } else if (name == "studio-web") {
            check_node_cache(list, "studio/apps/web/package-lock.json");
            has_cache(list, "PLAYWRIGHT_BROWSERS_PATH",
                      "playwright-studio-${{ hashFiles('studio/apps/web/package-lock.json') }}");
            includes(commands, {"npm run test:e2e:mocked", "npm run test:e2e:native",
                                "docker build", "-f deploy/Dockerfile.web", "--add-host api:127.0.0.1",
                                "/usr/share/nginx/html/index.html", "nginx"});
        } else {
            require(setup.at("with").at("python-version") == "3.12", "unexpected Python version");
            const auto if_no_files_found = list.back().at("with").at("if-no-files-found").get<std::string>();
            require(if_no_files_found != "error", "test result upload masks setup failure");
            require(if_no_files_found == "warn" || if_no_files_found == "ignore",
                    "invalid if-no-files-found: " + if_no_files_found);
            check_node_cache(list, "studio/apps/web/package-lock.json");
            has_cache(list, "CCACHE_DIR", "ccache-installed-science");
            has_cache(list, "UV_CACHE_DIR", "studio/uv.lock");
            has_cache(list, "PLAYWRIGHT_BROWSERS_PATH",
                      "playwright-studio-${{ hashFiles('studio/apps/web/package-lock.json') }}");
            includes(commands, {"-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                "-DWF_WORKFLOW=ON", "-DWF_CT=ON",
                "-DWF_WERROR=ON", "-DWF_FUZZ=ON", "uv sync --frozen", "npm run build",
                "bash tools/ci/native_studio.sh \"$RUNNER_TEMP/grid/sprezzatura\" --full",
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
    if (on.contains("push")) {
        if (name == "release") {
            keys(on.at("push"), {"tags"});
            require(on.at("push").at("tags") == Json::array({"v*"}), "unexpected release tags");
        } else {
            require(on.at("push").at("branches") == Json::array({"main"}), "unexpected push branches");
        }
    }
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
    std::set<std::string> uploaded_artifacts;
    for (const auto& [id, config] : doc.at("jobs").items()) {
        context = name + "/" + id;
        job(name, id, config);
        for (const auto& step : config.at("steps")) {
            if (step.contains("uses") &&
                step.at("uses").get<std::string>().starts_with("actions/upload-artifact@")) {
                const auto artifact_name = step.at("with").at("name").get<std::string>();
                require(uploaded_artifacts.insert(artifact_name).second,
                        "duplicate artifact name: " + artifact_name);
            }
        }
    }
}

void parse_lock_file(const char* file, std::set<std::string>& names, bool allow_comments) {
    std::ifstream input(file);
    require(bool(input), std::string("missing lock file: ") + file);
    const std::regex pinned(R"(^([a-z0-9-]+)==[\w.+]+$)");
    const std::regex digest("^--hash=sha256:[0-9a-f]{64}$");
    std::string line, next;
    std::set<std::string> local_names;
    while (std::getline(input, line)) {
        if (allow_comments) {
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos || line[first] == '#') continue;
        }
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
        require(local_names.insert(match[1]).second, "duplicate pin: " + package);
        names.insert(match[1]);
        require(bool(fields >> hash), "missing hash: " + package);
        do {
            require(std::regex_match(hash, digest), "invalid hash: " + package);
        } while (fields >> hash);
    }
    require(!local_names.empty(), std::string("empty lock file: ") + file);
}

void pins(const char* file) {
    context = "GPU wheels";
    std::set<std::string> names;
    parse_lock_file(file, names, false);
    for (auto name : {"torch", "triton", "nvidia-cudss-cu12"}) require(names.contains(name), name);
}

void ci_locks(int count, char** files) {
    std::set<std::string> names;
    for (int i = 0; i < count; ++i) {
        context = std::string("CI lock ") + files[i];
        parse_lock_file(files[i], names, true);
    }
    context = "CI locks";
    for (auto name : {"ruff", "setuptools", "wheel", "build", "numpy", "uv"})
        require(names.contains(name), std::string("missing CI lock tool: ") + name);
}

void dependabot_ignore(const Json& entry, const std::string& dependency, Strings update_types) {
    std::set<std::string> ignored;
    if (entry.contains("ignore")) {
        const auto& rules = entry.at("ignore");
        require(rules.is_array(), "dependabot ignore must be a list");
        for (const auto& rule : rules) {
            if (rule.value("dependency-name", std::string{}) == dependency && rule.contains("update-types")) {
                const auto& types = rule.at("update-types");
                require(types.is_array(), "dependabot update-types must be a list");
                for (const auto& type : types) ignored.insert(type.get<std::string>());
            }
        }
    }
    for (const auto& expected : update_types) {
        require(ignored.contains(expected),
                "missing dependabot ignore for " + dependency + ": " + expected);
    }
}

void dependabot(const Json& doc) {
    context = "dependabot";
    require(doc.at("version") == "2", "dependabot version must be 2");
    const auto& updates = doc.at("updates");
    require(updates.is_array(), "dependabot updates must be a list");

    std::map<std::pair<std::string, std::string>, const Json*> by_key;
    for (const auto& entry : updates) {
        const auto ecosystem = entry.at("package-ecosystem").get<std::string>();
        const auto directory = entry.at("directory").get<std::string>();
        require(!(ecosystem == "pip" && directory == "/studio"),
                "studio must use uv, not pip");
        require(entry.at("schedule").at("interval") == "weekly",
                "dependabot schedule must be weekly for " + ecosystem + " " + directory);
        require(by_key.emplace(std::make_pair(ecosystem, directory), &entry).second,
                "duplicate dependabot entry: " + ecosystem + " " + directory);
    }

    auto find_entry = [&](const std::string& ecosystem, const std::string& directory) -> const Json& {
        const auto it = by_key.find({ecosystem, directory});
        require(it != by_key.end(), "missing dependabot entry: " + ecosystem + " " + directory);
        return *it->second;
    };

    auto check_group = [](const Json& entry, const std::string& group) {
        require(entry.contains("groups") && entry.at("groups").is_object() &&
                entry.at("groups").contains(group),
                "missing dependabot group: " + group);
        const auto& patterns = entry.at("groups").at(group).at("patterns");
        require(patterns.is_array() && !patterns.empty(),
                "empty dependabot group patterns: " + group);
    };

    check_group(find_entry("github-actions", "/"), "actions");
    check_group(find_entry("npm", "/studio/apps/web"), "studio-web");
    check_group(find_entry("npm", "/tools/docs-ui"), "docs-ui");
    check_group(find_entry("uv", "/studio"), "studio-python");
    check_group(find_entry("pip", "/python/sprezzatura"), "python-sdk");
    check_group(find_entry("pip", "/docs"), "docs-python");

    const auto& ci_locks_entry = find_entry("pip", "/tools/ci/locks");
    check_group(ci_locks_entry, "ci-locks");
    dependabot_ignore(ci_locks_entry, "uv",
                      {"version-update:semver-major",
                       "version-update:semver-minor",
                       "version-update:semver-patch"});

    (void)find_entry("docker", "/apps/native");

    const auto& studio_deploy = find_entry("docker", "/studio/deploy");
    dependabot_ignore(studio_deploy, "python",
                      {"version-update:semver-major",
                       "version-update:semver-minor"});
    dependabot_ignore(studio_deploy, "ghcr.io/astral-sh/uv",
                      {"version-update:semver-major",
                       "version-update:semver-minor",
                       "version-update:semver-patch"});

    const auto& studio_compose = find_entry("docker-compose", "/studio");
    dependabot_ignore(studio_compose, "postgres", {"version-update:semver-major"});
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 3) return 2;
    const auto docs = Json::parse(std::cin);
    keys(docs, {"migration", "lean-pilot", "gpu-qualification", "ci-fast", "pages", "release", "action", "ubuntu-deps", "dependabot"});
    for (const auto& [doc_name, doc] : docs.items()) {
        context = doc_name;
        check_expression_scopes(doc);
    }
    workflow(docs, "migration", {"schedule", "workflow_dispatch"},
             {"preflight", "native-sanitizers", "cpp", "pilot", "studio-web", "installed-science", "native-arm64"});
    workflow(docs, "lean-pilot", {"workflow_call", "schedule", "workflow_dispatch"}, {"proofs-and-bridges"});
    workflow(docs, "gpu-qualification", {"workflow_dispatch"}, {"hardware"});
    workflow(docs, "ci-fast", {"pull_request", "push", "workflow_dispatch"},
             {"plan", "docs", "native", "python-lint", "studio-web", "studio-backend", "fast"});
    workflow(docs, "pages", {"push", "workflow_dispatch"}, {"build", "deploy"});
    workflow(docs, "release", {"push", "workflow_dispatch"},
             {"validate", "package-cpp", "package-sdk", "package-cpu-pilot", "verify-manifest", "publish"});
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
    const auto& deps_inputs = docs.at("ubuntu-deps").at("inputs");
    require(deps_inputs.at("cache-dependency-path").at("default") == "",
            "ubuntu-deps cache-dependency-path default must be empty");
    const auto& deps_action = docs.at("ubuntu-deps").at("runs").at("steps");
    static const std::regex pinned(R"(^actions/[-\w/]+@[a-f0-9]{40}$)");
    std::string deps_commands;
    bool has_python_cache = false;
    bool has_apt_step = false;
    for (const auto& step : deps_action) {
        if (step.contains("uses")) {
            const auto u = step.at("uses").get<std::string>();
            require(std::regex_match(u, pinned), "unpinned action: " + u);
            if (u.starts_with("actions/setup-python@")) {
                const auto with = step.value("with", Json::object());
                const auto cache_expr = with.value("cache", std::string{});
                require(cache_expr.find("inputs.cache-dependency-path") != std::string::npos &&
                        cache_expr.find("'pip'") != std::string::npos,
                        "ubuntu-deps pip cache");
                require(with.value("cache-dependency-path", "") == "${{ inputs.cache-dependency-path }}",
                        "ubuntu-deps pip cache dependency path");
                has_python_cache = true;
            }
        }
        if (step.contains("run")) {
            static const std::regex expression(R"(\$\{\{.*?\}\})");
            const auto cmd = step.at("run").get<std::string>();
            if (cmd.find("apt-get") != std::string::npos) {
                const auto step_if = step.value("if", std::string{});
                require(step_if.find("inputs.apt == 'true'") != std::string::npos &&
                        step_if.find("inputs.browser == 'true'") != std::string::npos &&
                        step_if.find("||") != std::string::npos,
                        "ubuntu-deps browser apt condition");
                const auto step_env = step.value("env", Json::object());
                require(step_env.value("INSTALL_APT", "") == "${{ inputs.apt }}",
                        "ubuntu-deps INSTALL_APT env");
                require(step_env.value("INSTALL_BROWSER", "") == "${{ inputs.browser }}",
                        "ubuntu-deps INSTALL_BROWSER env");
                includes(cmd, {"packages=()", "if [[ \"$INSTALL_APT\" == true ]]; then",
                               "shellcheck",
                               "if [[ \"$INSTALL_BROWSER\" == true ]]; then"});
                has_apt_step = true;
            }
            std::cout << std::regex_replace(cmd, expression, "placeholder") << '\0';
            deps_commands += cmd + '\n';
        }
    }
    require(has_apt_step, "missing ubuntu-deps apt step");
    require(has_python_cache, "missing ubuntu-deps pip cache");
    includes(deps_commands, {"ccache", "PIP_CACHE_DIR=", "UV_CACHE_DIR=",
                             "npm_config_cache=", "CCACHE_DIR=", "PLAYWRIGHT_BROWSERS_PATH="});
    excludes(deps_commands, {"PIP_NO_CACHE_DIR=1"});
    dependabot(docs.at("dependabot"));
    pins(argv[1]);
    ci_locks(argc - 2, argv + 2);
    return !std::cout.flush();
} catch (const std::exception& error) {
    std::cerr << context << ": " << error.what() << '\n';
    return 1;
}
