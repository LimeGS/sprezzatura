#pragma once

#include "exact.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

namespace evidence {
using namespace oracle;
using std::string;

inline const std::map<string, std::pair<string, string>> checks{
    {"unit", {"P01", "Unit and mutation tests must exit successfully."}},
    {"plan-test", {"P01", "Pilot planning and receipt tests must exit successfully."}},
    {"certificate", {"P01", "Certificate verifier tests must exit successfully."}},
    {"sdk-unit", {"P01", "SDK unit tests must exit successfully."}},
    {"package-unit", {"P01", "Package unit tests must exit successfully."}},
    {"cpu-package", {"P01", "CPU package tests must exit successfully."}},
    {"image", {"P01", "Image staging tests must exit successfully."}},
    {"notebooks", {"P01", "Notebook tests must exit successfully."}},
    {"native-profiles", {"P01", "Native profile tests must exit successfully."}},
    {"native-routes", {"P01", "Historical route checks must exit successfully."}},
    {"ci-runner", {"P01", "Runner configuration tests must exit successfully."}},
    {"gpu-environment", {"P01", "GPU environment tests must exit successfully."}},
    {"gpu-launcher", {"P01", "GPU launcher tests must exit successfully."}},
    {"sheet-replay", {"P01", "Sheet replay tests must exit successfully."}},
    {"docs-audit-test", {"P01", "Documentation auditor tests must exit successfully."}},
    {"evidence", {"P01", "Pilot evidence tests must exit successfully."}},
    {"ssh", {"P01", "SSH launcher tests must exit successfully."}},
    {"remote-cpu", {"P01", "Remote CPU launcher tests must exit successfully."}},
    {"opencode", {"P01", "OpenCode configuration tests must exit successfully."}},
    {"paths", {"P01", "Path checks must exit successfully."}},
    {"core-boundary", {"P01", "Core boundary tests must exit successfully."}},
    {"operation-science", {"P01", "Operation science tests must exit successfully."}},
    {"science-inventory", {"P01", "Science inventory tests must exit successfully."}},
    {"cli-import", {"P01", "CLI import tests must exit successfully."}},
    {"golden-cpu", {"P01", "CPU reference tests must exit successfully."}},
    {"matrix", {"P01", "Matrix tests must exit successfully."}},
    {"qualification", {"P01", "Qualification tool tests must exit successfully."}},
    {"catalog-test", {"P01", "Catalog tests must exit successfully."}},
    {"slim-replay", {"P01", "SLIM replay tests must exit successfully."}},
    {"slim-unit", {"P01", "SLIM unit tests must exit successfully."}},
    {"oracle-unit", {"P01", "Oracle unit tests must exit successfully."}},
    {"oracle-history", {"P01", "Historical oracle tests must exit successfully."}},
    {"fibre-history", {"P01", "Historical fibre tests must exit successfully."}},
    {"studio-unit", {"P01", "Standalone Studio tests must exit successfully."}},
    {"sources", {"P00", "Git trees, reviewed changes, materialized bytes and 1120 source records agree."}},
    {"source-tests", {"P00", "Source integrity regression tests must exit successfully."}},
    {"source-counts", {"P00", "Source count tests must exit successfully."}},
    {"history", {"P00", "Studio B digest, inventory and 55 unqualified IDs agree."}},
    {"host", {"P00", "Historical host contract checks must exit successfully."}},
    {"catalog", {"P00", "Active static inventory matches the tracked map."}},
    {"native", {"P06", "Native CLI tests including restart and negative cases exit successfully."}},
    {"schwarz", {"P01", "Check reported Schwarz bounds only. The receipt omits fields and checkpoint bytes."}},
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

inline string core_pin(const string& key = "commit") {
    const auto pin = parse(read(SOURCE_LOCK)).at("sources").at("core").at(key).get<string>();
    require(hex(pin, 40), "invalid core pin");
    return pin;
}

// Recognize the recorded launchers without executing any receipt command.
inline size_t launcher(const Args& command, const string& tool) {
    const string error = "wrong verifier command";
    require(command.size() >= 3, error);
    const auto exe = fs::path(command.front()).filename().string();
    if (exe == "bash") {
        require(command[1] == "tools/oracles/run.sh" && command[2] == tool, error);
        return 3;
    }
    require(exe.starts_with("python") && exe.find_first_not_of("0123456789.", 6) == string::npos &&
            (command[1] == "tools/oracles/" + tool + ".py" || command[1] == "tools/" + tool + ".py"), error);
    return 2;
}

inline Args selection(const string& name, const Args& command, bool& core, bool& native) {
    const string error = "wrong verifier command";
    const auto first = launcher(command, "oracle");
    Args selected = cases;
    std::set<string> seen;
    for (size_t i = first; i < command.size(); i += 2) {
        const auto& flag = command[i];
        require(i + 1 < command.size() && seen.insert(flag).second, error);
        const auto& value = command[i + 1];
        require(!value.empty() && !value.starts_with("--"), error);
        if (flag == "--case") {
            require(std::ranges::find(cases, value) != cases.end(), "missing or duplicate case");
            selected = {value};
        } else require(flag == "--native" || flag == "--core", error);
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
                require(!report.contains("kernel") && !report.contains("kernel_fallback") &&
                        (!report.contains("backend") || report.at("backend") == "cpu") &&
                        report.value("commit", "") == commit && report.value("dtype", "") == "float64" &&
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

// Schwarz records summary statistics without the field. Check their internal consistency.
inline void schwarz_metrics(const Json& row, const Fixture& fixture) {
    const auto& problem = fixture.problem;
    const auto& worst = row.at("worst_zyx");
    const string error = "inconsistent Schwarz case";
    require(worst.is_array() && worst.size() == problem.shape.size(), error);
    for (size_t i = 0; i < worst.size(); ++i)
        require(worst[i].is_number_integer() && worst[i] >= 0 && worst[i] < problem.shape[i], error);

    const double maximum = number(row.at("max")), rms = number(row.at("rms"));
    const double p50 = number(row.at("p50")), p95 = number(row.at("p95")), p99 = number(row.at("p99"));
    const double residual = number(row.at("relative_residual"));
    const double norm = number(row.at("residual_norm"));
    // With twelve samples the nearest-rank 95th and 99th percentiles both select the maximum.
    require(row.at("support") == Json{{"union", problem.size()}, {"lost", 0}, {"gained", 0}} &&
            row.at("out_of_range") == 0 && 0 <= p50 && p50 <= p95 && p95 == p99 && p99 == maximum &&
            maximum <= fixture.atol && maximum / std::sqrt(problem.size()) <= rms && rms <= maximum &&
            number(row.at("energy")) >= 0 && norm >= 0 && norm / fixture.ref.scale() == residual &&
            residual <= rtol, error);
    // p50 is error 6 of 12. Ranks 6–11 are at least p50; ranks 1–6 are at most p50.
    const double lower = std::hypot(std::sqrt(6.0) * p50, maximum) / std::sqrt(12.0);
    // Exact anchors contribute zero among the six smallest errors.
    const double upper = std::hypot(std::sqrt(6.0 - problem.anchors.size()) * p50,
                                    std::sqrt(6.0) * maximum) / std::sqrt(12.0);
    const double rounding = 8 * std::numeric_limits<double>::epsilon() * maximum;
    require(lower - rounding <= rms && rms <= upper + rounding, error);
}

inline void schwarz(const Args& command, const Json& report, Json& inputs) {
    const auto first = launcher(command, "schwarz_oracle");
    const bool core = command.size() == first + 3 && command[first + 1] == "--core" &&
                      !command.back().empty() && !command.back().starts_with("--");
    require((core || command.size() == first + 1) && !command[first].empty() &&
            !command[first].starts_with("--"), "wrong verifier command");
    const auto binary = report.at("binary_sha256").get<string>();
    const auto interior = number(report.at("interior_sweep_error"));
    const auto& results = report.at("cases");
    require(report.at("status") == "PASS" && hex(binary) && interior >= 0 && interior < 1e-11 &&
            results.is_array() && results.size() == 8, "invalid Schwarz receipt");
    require(report.contains("core_tree") == core && report.contains("python_sweep_error") == core,
            "inconsistent Schwarz reference");
    if (core) {
        const auto error = number(report.at("python_sweep_error"));
        require(report.at("core_tree") == core_pin("tree") && error >= 0 && error < 1e-11,
                "inconsistent Schwarz reference");
    }
    size_t index = 0;
    for (const auto& [name, width] : std::vector<std::pair<string, int>>{
             {"constant", 3}, {"ramp", 5}, {"coupled", 4}, {"coupled", 5}}) {
        const Fixture fixture(name);
        for (const auto& factor : {Json(nullptr), Json(2)}) {
            const auto& row = results.at(index++);
            const auto& sweeps = row.at("sweeps");
            const auto& errors = row.at("first_sweep_errors");
            require(row.at("case") == name && row.at("width") == width && row.at("factor") == factor &&
                    row.at("status") == "PASS" && hex(row.at("generation").get<string>()) &&
                    sweeps.is_number_integer() &&
                    sweeps >= 0 && sweeps <= 512 && (sweeps == 0) == (name == "constant") &&
                    errors.is_array() && errors.size() == std::min<size_t>(4, sweeps.get<size_t>()),
                    "inconsistent Schwarz case");
            schwarz_metrics(row, fixture);
            for (const auto& value : errors)
                require(number(value) >= 0 && number(value) <= fixture.atol, "inconsistent Schwarz sweep");
        }
    }
    inputs["binary"] = binary;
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
    const auto commit = core_pin();
    const auto& platform = receipt.at("platform");
    require(hex(receipt.at("candidate").get<string>(), 40) && hex(receipt.at("verifier").get<string>()) &&
            platform.contains("machine") && platform.contains("platform") && platform.contains("python"),
            "invalid result identity");
    // Preserve the recorded path component, including ".." after a symlink.
    while (folder.has_relative_path() && (!folder.has_filename() || folder.filename() == "."))
        folder = folder.parent_path();
    Json output = Json::array();
    string binary;
    for (const auto& job : jobs) {
        const auto name = job.at("check").get<string>();
        require(checks.contains(name), "unsupported check: " + name);
        const auto& [phase, criterion] = checks.at(name);
        const bool comparison = name == "oracle" || name == "reference";
        const bool numerical = comparison || name == "native" || name == "schwarz" || name == "certificate";
        const string backend = numerical ? "cpu" : "static";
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
        if (name == "schwarz" && status == "PASS") schwarz(command, parse(text), inputs);
        if (inputs.contains("binary")) {
            require(binary.empty() || inputs.at("binary") == binary, "inconsistent campaign binary");
            binary = inputs.at("binary").get<string>();
        }
        // Even an exact field match cannot authenticate the solver or its restart.
        const bool recomputed = comparison && status == "PASS";
        metrics["evidence"] = {{"recorded_status", status}, {"execution_authenticated", false},
                               {"validation", recomputed ? "recomputed_fields" :
                                name == "schwarz" && status == "PASS" ? "reported_bounds" : "receipt_only"}};
        const auto verdict = numerical && status == "PASS" ? "INCONCLUSIVE" : status;
        const auto reference = std::ranges::find(command, "--core") != command.end()
            ? commit : receipt.at("reference").get<string>();
        require(!reference.empty(), "missing reference");
        output.push_back({{"phase", phase}, {"case", name}, {"reference", reference},
                          {"candidate", receipt.at("candidate")}, {"inputs", inputs}, {"platform", platform},
                          {"requested_backend", backend}, {"effective_backend", verdict == "PASS" ? Json(backend) : Json()},
                          {"verifier", receipt.at("verifier")}, {"command", command},
                          {"output", text + job.at("errors").get<string>()}, {"duration_seconds", duration},
                          {"criterion", criterion}, {"metrics", metrics},
                          {"artifacts", {{folder.filename().string() + "/result.json", digest}}}, {"status", verdict}});
    }
    return output;
}
} // namespace evidence
