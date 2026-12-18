#pragma once

#include "exact.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace evidence {
using namespace oracle;
using std::string;

inline const std::map<string, std::pair<string, string>> checks{
    {"unit", {"P01", "Unit and mutation tests must exit successfully."}},
    {"studio-unit", {"P01", "Standalone Studio tests must exit successfully."}},
    {"sources", {"P00", "Git trees, reviewed changes, materialized bytes and 1120 source records agree."}},
    {"history", {"P00", "Studio B digest, inventory and 55 unqualified IDs agree."}},
    {"catalog", {"P00", "Active static inventory matches the tracked map."}},
    {"native", {"P06", "Native CLI tests including restart and negative cases exit successfully."}},
    {"oracle", {"P01", "Exact anchors, support and error bounds, residual at most 1e-12 and exact restart where applicable."}},
    {"reference", {"P01", "Independent core comparison against the exact solve under fixture-specific limits."}},
};

inline Json parse(const string& text) {
    require(text.find('\0') == string::npos, "invalid JSON input");
    std::vector<std::set<string>> keys;
    using Event = Json::parse_event_t;
    return Json::parse(text, [&](int depth, Event event, Json& value) {
        require(depth <= 256, "JSON nesting limit");
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::key) require(keys.back().insert(value.get<string>()).second, "duplicate JSON key");
        if (event == Event::object_end) keys.pop_back();
        return true;
    });
}

inline bool hex(const string& text, size_t length = 64) {
    return text.size() == length && text.find_first_not_of("0123456789abcdef") == string::npos;
}

inline string core_commit() {
    const auto commit = parse(read(SOURCE_LOCK)).at("sources").at("core").at("commit").get<string>();
    require(hex(commit, 40), "invalid core pin");
    return commit;
}

// Recognize the recorded launchers without executing any receipt command.
inline Args selection(const string& name, const Args& command, bool& core, bool& native) {
    const string error = "wrong verifier command";
    require(command.size() >= 4, error);
    const auto exe = fs::path(command.front()).filename().string();
    const bool bash = exe == "bash";
    if (bash) {
        require(command[1] == "tools/oracles/run.sh" && command[2] == "oracle", error);
    } else {
        require(exe.starts_with("python") && exe.find_first_not_of("0123456789.", 6) == string::npos &&
                (command[1] == "tools/oracles/oracle.py" || command[1] == "tools/oracle.py"), error);
    }
    Args selected = cases;
    std::set<string> seen;
    for (size_t i = bash ? 3 : 2; i < command.size(); i += 2) {
        const auto& flag = command[i];
        require(i + 1 < command.size() && seen.insert(flag).second, error);
        const auto& value = command[i + 1];
        require(!value.empty() && !value.starts_with("--"), error);
        if (flag == "--case") {
            require(std::ranges::find(cases, value) != cases.end(), "missing or duplicate case");
            selected = {value};
        } else require(flag == "--native" || (!bash && flag == "--core"), error);
    }
    core = seen.contains("--core");
    native = seen.contains("--native");
    require(name == "reference" ? core && !native : native, error);
    return selected;
}

inline void validate_cases(const string& name, const Args& command, const Json& results,
                           const string& commit, Json& inputs, Json& metrics) {
    bool core, native;
    const auto selected = selection(name, command, core, native);
    require(results.is_array() && results.size() == selected.size(), "missing or duplicate case");
    for (size_t i = 0; i < selected.size(); ++i) {
        const auto& key = selected[i];
        const auto& item = results.at(i);
        require(item.at("case") == key, "missing or duplicate case");
        const auto& roles = item.at("checks");
        require(item.value("frozen", "") == "PASS" && item.at("status") == "PASS" &&
                roles.is_object() && roles.size() == size_t(core) + size_t(native) &&
                roles.contains("core") == core && roles.contains("native") == native,
                "missing numerical result");
        const Fixture fixture(key);
        const auto& problem = fixture.problem;
        inputs[key] = sha(fixture.rows);
        inputs[key + ".manifest"] = sha(fixture.manifest);
        require(item.at("input_sha256") == inputs.at(key) &&
                item.at("manifest_sha256") == inputs.at(key + ".manifest"), "fixture drift");
        for (const auto& [role, result] : roles.items()) {
            const auto& report = result.at("receipt");
            const auto verified = fixture.compare(report.at("field"));
            const auto residual = number(report.at("relative_residual"));
            require(verified.at("status") == "PASS" && verified == result.at("metrics") &&
                    report.at("converged") == true && residual >= 0 && residual <= rtol,
                    "inconsistent numeric pass");
            if (role == "core") {
                require(report.value("commit", "") == commit && report.value("dtype", "") == "float64" &&
                        report.value("preconditioner", "") == "jacobi" && report.value("reason", "") == "converged",
                        "inconsistent core identity");
            } else {
                const auto binary = report.at("binary_sha256").get<string>();
                const double energy = number(report.at("energy")), expected = number(verified.at("energy"));
                require(hex(binary) && inputs.value("binary", binary) == binary &&
                        hex(report.value("checkpoint_sha256", "")) &&
                        report.at("problem_sha256") == sha(problem.prepared(true)) &&
                        report.at("method") == "jacobi-pcg" && report.at("rtol") == rtol &&
                        report.at("nodes") == problem.size() && report.at("rows") == problem.rows().size() &&
                        report.at("reason") == "converged" && report.at("backend") == "cpu" &&
                        report.at("precision") == "float64" && report.at("resumed") == (key != "constant") &&
                        std::abs(energy - expected) <= std::max(1e-20, rtol * std::max(std::abs(energy), expected)),
                        "inconsistent native report");
                inputs["binary"] = binary;
            }
            metrics[key][role] = result.at("metrics");
        }
        Json delta, location;
        if (core && native) {
            const auto& a = roles.at("core").at("receipt").at("field");
            const auto& b = roles.at("native").at("receipt").at("field");
            for (int j = 0; j < problem.size(); ++j) {
                const auto gap = std::abs(number(a.at(j)) - number(b.at(j)));
                if (!j || gap > delta) {
                    delta = gap;
                    location = problem.point(j);
                }
            }
        }
        require(item.at("max_native_vs_core") == delta && item.at("worst_native_vs_core_zyx") == location,
                "incorrect worst error");
        metrics[key]["max_native_vs_core"] = delta;
        metrics[key]["worst_native_vs_core_zyx"] = location;
    }
}

inline Json rows(fs::path folder) {
    const auto data = read(folder / "result.json");
    const auto digest = sha(data);
    require(read(folder / "SHA256") == digest + "  result.json\n", "receipt drift");
    const auto receipt = parse(data);
    require(receipt.at("dirty") == false, "dirty candidate");
    const auto& jobs = receipt.at("results");
    require(jobs.is_array() && !jobs.empty(), "empty or duplicate result");
    std::set<string> seen;
    bool passed = true;
    for (const auto& job : jobs) {
        require(seen.insert(job.at("check").get<string>()).second, "empty or duplicate result");
        const bool success = job.at("status") == "PASS";
        require(job.at("exit").is_number_integer() && (job.at("exit") == 0) == success, "contradictory exit");
        passed &= success;
    }
    require(receipt.at("status") == (passed ? "PASS" : "FAIL"), "contradictory aggregate");
    const auto commit = core_commit();
    const auto& platform = receipt.at("platform");
    require(hex(receipt.at("candidate").get<string>(), 40) && hex(receipt.at("verifier").get<string>()) &&
            platform.contains("machine") && platform.contains("platform") && platform.contains("python"),
            "invalid result identity");
    // Preserve the recorded path component, including ".." after a symlink.
    while (folder.has_relative_path() && (!folder.has_filename() || folder.filename() == "."))
        folder = folder.parent_path();
    Json output = Json::array();
    for (const auto& job : jobs) {
        const auto name = job.at("check").get<string>();
        require(checks.contains(name), "unsupported check: " + name);
        const auto& [phase, criterion] = checks.at(name);
        const bool comparison = name == "oracle" || name == "reference";
        const string backend = comparison || name == "native" ? "cpu" : "static";
        const auto status = job.at("status").get<string>();
        const auto command = job.at("command").get<Args>();
        const auto& duration = job.at("duration");
        require(!command.empty() && (duration.is_null() || number(duration) >= 0) &&
                (status == "PASS" || status == "FAIL" || status == "BLOCKED" ||
                 status == "INCONCLUSIVE" || status == "NOT_RUN"), "invalid result");
        const auto text = job.at("output").get<string>();
        Json metrics = Json::object(), inputs{{"receipt", digest}};
        if (comparison && status == "PASS")
            validate_cases(name, command, parse(text), commit, inputs, metrics);
        const auto reference = std::ranges::find(command, "--core") != command.end()
            ? commit : receipt.at("reference").get<string>();
        require(!reference.empty(), "missing reference");
        output.push_back({{"phase", phase}, {"case", name}, {"reference", reference},
                          {"candidate", receipt.at("candidate")}, {"inputs", inputs}, {"platform", platform},
                          {"requested_backend", backend}, {"effective_backend", status == "PASS" ? Json(backend) : Json()},
                          {"verifier", receipt.at("verifier")}, {"command", command},
                          {"output", text + job.at("errors").get<string>()}, {"duration_seconds", duration},
                          {"criterion", criterion}, {"metrics", metrics},
                          {"artifacts", {{folder.filename().string() + "/result.json", digest}}}, {"status", status}});
    }
    return output;
}
} // namespace evidence
