#include "qualification.hpp"
#include "sheet_replay.hpp"

#include <cstdlib>
#include <iostream>

namespace {
using namespace qualification;
using replay::require;

void write(const fs::path& file, const string& text) {
    std::ofstream out(file);
    require(bool(out << text), "write " + file.string());
}

void junit(const fs::path& tmp) {
    const string suite = R"(<testsuite tests="1" errors="0" failures="0" skipped="0"><testcase/></testsuite>)";
    auto check = [&](const string& xml, const string& expected) {
        const auto file = tmp / "suite.xml";
        write(file, xml);
        fs::remove(tmp / "suite.log");
        auto record = execute({"suite", {"true", "--junitxml", file}}, tmp, {}, "head");
        require(record.at("status") == expected && record.at("junit_sha256") == replay::sha(file), xml);
        return record.at("skipped_tests");
    };
    check(suite, "PASS");
    check(R"(<testsuite tests="1" failures="0" skipped="0"><testcase/></testsuite>)", "PASS");
    check(R"(<testsuite tests="1" errors="1" failures="0" skipped="0"><testcase/></testsuite>)", "FAIL");
    check("<testsuites tests=\"2\">" + suite + suite + "</testsuites>", "PASS");
    check("<testsuites tests=\"2\">" + suite + "</testsuites>", "FAIL");
    check("<testsuites>" + suite + "<testcase/></testsuites>", "FAIL");
    for (const auto* invalid : {
             "<testsuites/>", "<foo><testcase/></foo>", "<testsuite><testcase/></testsuite>", "<invalid",
             R"(<testsuite tests="0" errors="0" failures="0" skipped="0"/>)",
             R"(<testsuite tests="5" errors="2" failures="1" skipped="1"><testcase/></testsuite>)",
             R"(<testsuite tests="1" errors="0" failures="1" skipped="0"><testcase><failure/></testcase></testsuite>)",
             R"(<testsuite tests="1" errors="0" failures="0" skipped="0"><testcase><error/></testcase></testsuite>)",
             R"(<testsuite tests="1" errors="0" failures="0" skipped="0"><testcase><unknown/></testcase></testsuite>)"}) {
        check(invalid, "FAIL");
    }
    for (const auto* attr : {"tests=\"1\"", "errors=\"0\"", "failures=\"0\"", "skipped=\"0\""}) {
        auto bad = suite;
        check(bad.replace(bad.find(attr) + string(attr).size() - 2, 1, "2"), "FAIL");
    }
    const auto skips = check(R"(<testsuites><testsuite tests="2" errors="0" failures="0" skipped="2">
        <testcase classname="test" name="device"><skipped message="CUDA required"/></testcase>
        <testcase name="ownership"><skipped message="root required"/></testcase></testsuite></testsuites>)",
        "INCONCLUSIVE");
    require(skips == Json::array({{{"classname", "test"}, {"name", "device"}, {"reason", "CUDA required"}},
                                 {{"classname", nullptr}, {"name", "ownership"}, {"reason", "root required"}}}),
            "lost skipped cases");
}

void authorization(const fs::path& tmp) {
    const string head(40, 'a');
    for (const auto* name : {"gpu-single", "gpu-multi"}) {
        for (const auto& auth : Args{"", string(40, 'b') + ":0", head + ":1,0", head + ":0", head + ":0,1"}) {
            setenv("SPREZZATURA_GPU_AUTHORIZATION", auth.c_str(), 1);
            const auto log = tmp / (string(name) + ".log");
            fs::remove(log);
            const auto result = execute({name, {"bash", "-c", "exit 17"}, ".", {}, "cuda"}, tmp, {}, head);
            if (auth == head + ":0,1" || (auth == head + ":0" && string(name) == "gpu-single")) {
                require(result.at("status") == "FAIL" && result.at("exit") == 17, "authorized child");
            } else {
                require(result.at("status") == "BLOCKED" && !fs::exists(log) &&
                        result.at("unmet") == Json::array({"SPREZZATURA_GPU_AUTHORIZATION"}), "authorization");
            }
        }
    }
    unsetenv("SPREZZATURA_GPU_AUTHORIZATION");
}

void campaigns(const fs::path& tmp, const fs::path& verifier) {
    const auto root = tmp / "checkout";
    fs::create_directories(root / "provenance");
    fs::current_path(root);
    write("provenance/sources.lock.json", "{}");
    write("provenance/active.lock.json", "{}");
    write("git", R"(#!/usr/bin/env bash
case "$*" in
    "rev-parse HEAD") cat head ;;
    "status --porcelain") cat dirty ;;
    *) exit 1 ;;
esac
)");
    fs::permissions("git", fs::perms::owner_exec, fs::perm_options::add);
    setenv("PATH", (root.string() + ":" + std::getenv("PATH")).c_str(), 1);
    write("head", "same");
    write("dirty", "");
    auto run = [&](const fs::path& out, const Plan& jobs) {
        return campaign("verify", jobs, out, git_head(), verifier, false);
    };
    const Plan jobs{{"fail", {"bash", "-c", "exit 2"}}, {"dependent", {"false"}, ".", {"fail"}},
                    {"independent", {"echo", "42"}}};
    auto out = tmp / "new";
    auto result = run(out, jobs);
    require(result.at("status") == "FAIL" && result.at("counts") == Json{{"FAIL", 1}, {"BLOCKED", 1}, {"PASS", 1}} &&
            result.at("results").at("fail").at("exit") == 2 && !fs::exists(out / "dependent.log"), "status precedence");
    const auto& independent = result.at("results").at("independent");
    require(independent.at("sha256") == replay::sha(out / "independent.log") &&
            replay::read(out / "independent.json") == independent && replay::read(out / "result.json") == result,
            "inconsistent receipts");
    string sha;
    std::getline(std::ifstream(out / "SHA256"), sha);
    require(sha == replay::sha(out / "result.json") + "  result.json", "summary hash");
    for (const auto& rejected : {out, root / "new"}) {
        bool refused = false;
        try { run(rejected, jobs); } catch (const std::runtime_error&) { refused = true; }
        require(refused && !fs::exists(root / "new") && replay::read(out / "result.json") == result, "OUT reused");
    }
    result = run(tmp / "blocked", {{"needs-input", {"false"}, ".", {}, "cpu", {"CLI"}},
                                   {"matrix", {"bash", "-c", "exit 2"}, ".", {}, "release"}});
    require(result.at("status") == "BLOCKED" && !fs::exists(tmp / "blocked/needs-input.log") &&
            result.at("results").at("matrix").at("status") == "INCONCLUSIVE", "missing input or matrix gap");
    result = run(tmp / "launch", {{"missing", {"/no/such/command"}}, {"exit", {"bash", "-c", "exit 127"}}});
    require(result.at("results").at("missing").at("status") == "BLOCKED" &&
            result.at("results").at("exit").at("status") == "FAIL", "launch error");
    result = run(tmp / "head", {{"change", {"bash", "-c", "echo new > head"}}});
    require(result.at("status") == "INCONCLUSIVE" && result.at("unverified_tree"), "changed checkout");
    write("dirty", "edited");
    require(run(tmp / "dirty", {{"true", {"true"}}}).at("status") == "INCONCLUSIVE", "dirty checkout");
    write("dirty", "");
    require(run(tmp / "studio", {{"studio", {"true"}}}).at("status") == "PASS", "studio runs without Core");
}

void isolation(const fs::path& tmp) {
    for (const auto* key : {"PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
                            "MATRIX_NATIVE_APP", "MATRIX_NATIVE_RECIPE", "WINDING_SLIM_BACKEND",
                            "WF_CUDA_LIBRARY", "WF_GEOMETRY_LIBRARY", "WF_QUAL_LIBRARY",
                            "PYTHONPYCACHEPREFIX", "CUDA_VISIBLE_DEVICES"}) {
        setenv(key, "unwanted", 1);
    }
    const string script = R"(set -eu
if env | grep -E '^(PYTEST_|MATRIX_NATIVE_|WINDING_SLIM_BACKEND=|WF_(CUDA|GEOMETRY|QUAL)_LIBRARY=|PYTHONPYCACHEPREFIX=)'; then exit 1; fi
[[ -z $CUDA_VISIBLE_DEVICES && $PYTHONDONTWRITEBYTECODE == 1 ]]
[[ $COVERAGE_FILE == "$1/.coverage" ]]
[[ $PATH == "$1/native:"* && $WF_SOLVER_LIBRARY == "$1/ct/libwf_solver."* ]]
)";
    auto record = execute({"field-plan", {"bash", "-c", script, "check", tmp}}, tmp, {}, "head");
    require(record.at("status") == "PASS" && std::getenv("PYTEST_ADDOPTS"), "child isolation");
}
}  // namespace

int main(int argc, char** argv) try {
    require(argc == 2, "expected isolated directory");
    const auto tmp = fs::canonical(argv[1]);
    junit(tmp);
    authorization(tmp);
    campaigns(tmp, fs::canonical(argv[0]));
    isolation(tmp);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
