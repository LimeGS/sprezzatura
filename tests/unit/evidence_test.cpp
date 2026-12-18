#include "evidence.hpp"

#include <iostream>

namespace {
using namespace oracle;
using std::string;

Json example(const string& key, bool core, bool native) {
    const Fixture f(key);
    Values field;
    for (const auto& value : f.ref.field) field.push_back(double(value));
    Json roles = Json::object();
    Json receipt{{"field", field}, {"relative_residual", 0}, {"converged", true}, {"reason", "converged"}};
    if (core) {
        auto report = receipt;
        report.update({{"commit", evidence::core_pin()}, {"dtype", "float64"}, {"preconditioner", "jacobi"}});
        roles["core"] = {{"receipt", report}, {"metrics", f.compare(field)}};
    }
    if (native) {
        if (core) receipt["field"][7] = std::nextafter(field[7], 10.0);
        const auto metrics = f.compare(receipt.at("field"));
        receipt.update({{"binary_sha256", string(64, 'a')}, {"checkpoint_sha256", string(64, 'b')},
                        {"problem_sha256", sha(f.problem.prepared(true))}, {"method", "jacobi-pcg"},
                        {"nodes", 12}, {"rows", key == "coupled" ? 23 : 20}, {"rtol", 1e-12},
                        {"backend", "cpu"}, {"precision", "float64"}, {"resumed", key != "constant"},
                        {"energy", metrics.at("energy")}});
        roles["native"] = {{"receipt", receipt}, {"metrics", metrics}};
    }
    Json result{{"case", key}, {"status", "PASS"}, {"frozen", "PASS"}, {"checks", roles},
                {"input_sha256", sha(f.rows)}, {"manifest_sha256", sha(f.manifest)},
                {"max_native_vs_core", nullptr}, {"worst_native_vs_core_zyx", nullptr}};
    if (core && native) {
        result["max_native_vs_core"] = std::nextafter(field[7], 10.0) - field[7];
        result["worst_native_vs_core_zyx"] = {1, 0, 1};
    }
    return result;
}

Json job(const string& name, const Args& command, const Json& output) {
    return {{"check", name}, {"command", command}, {"exit", 0}, {"status", "PASS"},
            {"output", output.dump() + "\n"}, {"errors", "log\n"}, {"duration", 1.25}};
}

string store(const fs::path& root, const Json& receipt) {
    const auto data = receipt.dump() + "\n";
    write(root / "result.json", data);
    write(root / "SHA256", sha(data) + "  result.json\n");
    return sha(data);
}

void rejected(const fs::path& root, const string& reason) {
    try {
        evidence::rows(root);
    } catch (const std::runtime_error& e) {
        require(string(e.what()).starts_with(reason), e.what());
        return;
    }
    throw std::runtime_error("expected rejection: " + reason);
}

Json schwarz_report() {
    Json results = Json::array();
    for (const auto& [name, width] : std::vector<std::pair<string, int>>{
             {"constant", 3}, {"ramp", 5}, {"coupled", 4}, {"coupled", 5}}) {
        for (const auto& factor : {Json(nullptr), Json(2)}) {
            auto record = example(name, false, true).at("checks").at("native").at("metrics");
            const auto sweeps = name == "constant" ? 0 : 12;
            record.update({{"case", name}, {"width", width}, {"factor", factor}, {"sweeps", sweeps},
                           {"first_sweep_errors", Values(std::min(4, sweeps))}, {"generation", string(64, 'c')}});
            results.push_back(record);
        }
    }
    return {{"cases", results}, {"binary_sha256", string(64, 'a')}, {"status", "PASS"}, {"interior_sweep_error", 0}};
}

void campaigns(const fs::path& root, Json receipt) {
    const Args fast{"sources", "source-tests", "source-counts", "unit", "plan-test", "certificate", "sdk-unit", "package-unit",
                    "cpu-package", "image", "notebooks", "native-profiles", "native-routes", "ci-runner",
                    "gpu-environment", "gpu-launcher", "studio-unit", "history", "sheet-replay", "docs-audit-test",
                    "evidence", "ssh", "remote-cpu", "opencode", "paths", "core-boundary", "operation-science", "science-inventory",
                    "cli-import", "golden-cpu", "matrix", "qualification", "catalog-test", "slim-replay",
                    "slim-unit", "oracle-unit", "oracle-history", "fibre-history"};
    const auto exact = receipt.at("results").at(1);
    auto& jobs = receipt["results"];
    jobs = Json::array();
    for (const auto& name : fast) jobs.push_back(job(name, {"test", name}, nullptr));
    store(root, receipt);
    const auto recorded = evidence::rows(root);
    require(recorded.size() == fast.size(), "incomplete fast campaign");
    for (const auto& row : recorded) {
        const auto& audit = row.at("metrics").at("evidence");
        require(audit.at("execution_authenticated") == false && audit.at("recorded_status") == "PASS" &&
                audit.at("validation") == "receipt_only", "execution claim from a receipt");
        if (row.at("case") == "certificate")
            require(row.at("status") == "INCONCLUSIVE" && row.at("effective_backend").is_null(), "certificate promoted");
    }
    jobs.push_back(job("host", {"test", "host"}, nullptr));
    jobs.push_back(job("catalog", {"test", "catalog"}, nullptr));
    jobs.push_back(job("native", {"bash", "tests/scripts/native.sh", "build/pilot"}, nullptr));
    jobs.push_back(exact);
    const auto report = schwarz_report();
    jobs.push_back(job("schwarz", {"bash", "tools/oracles/run.sh", "schwarz_oracle", "exe"}, report));
    store(root, receipt);
    const auto rows = evidence::rows(root);
    require(rows.size() == fast.size() + 5 && rows.back().at("status") == "INCONCLUSIVE" &&
            rows.back().at("effective_backend").is_null() && rows.back().at("inputs").at("binary") == string(64, 'a') &&
            rows.back().at("metrics").at("evidence").at("validation") == "reported_bounds" &&
            rows.at(fast.size() + 2).at("status") == "INCONCLUSIVE" &&
            rows.at(fast.size() + 3).at("metrics").at("evidence").at("validation") == "recomputed_fields",
            "unsupported numerical claim");
    const auto corrupt = [&](const string& path, const Json& value, const string& reason) {
        auto changed = report;
        changed.at(Json::json_pointer(path)) = value;
        jobs.back()["output"] = changed.dump();
        store(root, receipt);
        rejected(root, reason);
    };
    corrupt("/status", "FAIL", "invalid Schwarz receipt");
    corrupt("/binary_sha256", string(64, 'b'), "inconsistent campaign binary");
    corrupt("/cases", Json::array(), "invalid Schwarz receipt");
    corrupt("/cases/2/width", 1, "inconsistent Schwarz case");
    corrupt("/cases/3/relative_residual", 1e-11, "inconsistent Schwarz case");
    for (auto key : {"p50", "p95", "p99", "rms"})
        corrupt(string("/cases/2/") + key, 1e-13, "inconsistent Schwarz case");
    corrupt("/cases/4/p50", -1, "inconsistent Schwarz case");
    corrupt("/cases/4/p95", 0, "inconsistent Schwarz case");
    corrupt("/cases/4/p99", 0, "inconsistent Schwarz case");
    corrupt("/cases/4/rms", 0, "inconsistent Schwarz case");
    auto sample = report.at("cases").at(4);
    const double maximum = number(sample.at("max"));
    sample.update({{"p50", maximum}, {"p95", maximum}, {"p99", maximum}, {"rms", maximum / 2}});
    corrupt("/cases/4", sample, "inconsistent Schwarz case");
    sample["rms"] = maximum;
    corrupt("/cases/4", sample, "inconsistent Schwarz case");
    sample.update({{"p50", 0}, {"rms", 0.9 * maximum}});
    corrupt("/cases/4", sample, "inconsistent Schwarz case");

    // Six equal nonzero errors reach the upper RMS bound; seven reach the lower bound.
    const Fixture ramp("ramp");
    Values field;
    for (const auto& value : ramp.ref.field) field.push_back(double(value));
    for (int i = 0; i < 7; ++i) {
        field.at(ramp.ref.free.at(i)) += 0x1p-46;
        if (i >= 5) evidence::schwarz_metrics(ramp.compare(field), ramp);
    }
    corrupt("/cases/4/energy", -1, "inconsistent Schwarz case");
    corrupt("/cases/4/residual_norm", 1e-10, "inconsistent Schwarz case");
    corrupt("/cases/4/worst_zyx", Json{0, 0, 3}, "inconsistent Schwarz case");
    corrupt("/cases/4/worst_zyx", Json{0, 0}, "inconsistent Schwarz case");
    corrupt("/cases/7/first_sweep_errors/2", 1, "inconsistent Schwarz sweep");
    corrupt("/interior_sweep_error", 1e-11, "invalid Schwarz receipt");
    jobs.back() = job("schwarz", {"python", "tools/oracles/schwarz_oracle.py", "exe", "--core", "core"}, report);
    store(root, receipt);
    rejected(root, "inconsistent Schwarz reference");
    auto paired = report;
    paired.update({{"core_tree", evidence::core_pin("tree")}, {"python_sweep_error", 0}});
    jobs.back()["output"] = paired.dump();
    store(root, receipt);
    require(evidence::rows(root).back().at("reference") == evidence::core_pin(), "Schwarz Core reference");
    jobs.back()["command"] = Args{"bash", "tools/oracles/run.sh", "schwarz_oracle", "exe", "--core", "core"};
    store(root, receipt);
    require(evidence::rows(root).back().at("reference") == evidence::core_pin(), "current Schwarz Core reference");
    jobs.back()["command"][1] = "tools/oracles/oracle.py";
    store(root, receipt);
    rejected(root, "wrong verifier command");
}

void run(const string& exe) {
    Workspace workspace;
    if (fs::exists("tools/repo/check.sh")) {
        const auto runner = fs::absolute("tools/repo/check.sh").string();
        const auto commands = workspace.invoke({"/bin/bash", runner, "commands", "--core", "core"});
        for (const auto& [name, command] : commands.items())
            require(evidence::checks.contains(name), "unregistered pilot job: " + name);
    }
    const auto root = workspace.root / "campaign";
    fs::create_directory(root);
    const Args bash{"bash", "tools/oracles/run.sh", "oracle", "--native", "exe"};
    const Args baseline{"bash", "tools/oracles/run.sh", "oracle", "--core", "core", "--case", "ramp"};
    Json all = Json::array();
    for (const auto& key : cases) all.push_back(example(key, false, true));
    const auto reference = Json::array({example("ramp", true, false)});
    const auto paired = Json::array({example("ramp", true, true)});
    const Json receipt{
        {"dirty", false}, {"status", "PASS"}, {"candidate", string(40, '1')}, {"verifier", string(64, '2')},
        {"reference", "exact only"}, {"platform", {{"machine", "x86_64"}, {"platform", "Linux"}, {"python", "3.12"}}},
        {"results", Json::array({job("unit", {"make", "test"}, nullptr),
                                 job("oracle", bash, all), job("reference", baseline, reference)})}};
    const auto digest = store(root, receipt);
    const auto rows = evidence::rows(root);
    const auto& numerical = rows.at(1);
    for (const auto i : {1, 2}) {
        const auto& row = rows.at(i);
        const auto& audit = row.at("metrics").at("evidence");
        require(row.at("status") == "INCONCLUSIVE" && row.at("effective_backend").is_null() &&
                audit.at("recorded_status") == "PASS" && audit.at("execution_authenticated") == false &&
                audit.at("validation") == "recomputed_fields", "replayed field authenticated execution");
    }
    require(rows.size() == 3 && rows.at(0).at("requested_backend") == "static" &&
            numerical.size() == 16 && numerical.at("phase") == "P01" &&
            numerical.at("inputs").at("receipt") == digest &&
            numerical.at("artifacts").at("campaign/result.json") == digest &&
            numerical.at("inputs").at("binary") == string(64, 'a') &&
            numerical.at("metrics").at("ramp").at("native").at("energy") == 0 &&
            numerical.at("output") == all.dump() + "\nlog\n" &&
            rows.at(2).at("reference") == evidence::core_pin(), "result identity");
    const auto multi = workspace.invoke({exe, root.string(), root.string() + "/"});
    require(multi.size() == 6 && multi.at(1) == numerical && multi.at(4) == numerical, "multiple campaigns");
    fs::create_directory(root / "nested");
    require(evidence::rows(root / "nested/..").at(0).at("artifacts").contains("../result.json"),
            "historical artifact path");
    write(root / "result.json", read(root / "result.json") + " ");
    rejected(root, "receipt drift");

    auto failed = receipt;
    failed["results"][1].update({{"exit", 1}, {"status", "FAIL"}, {"output", "incomplete"}});
    store(root, failed);
    rejected(root, "contradictory aggregate");
    failed["status"] = "FAIL";
    store(root, failed);
    const auto fail = evidence::rows(root).at(1);
    require(fail.at("effective_backend").is_null() && fail.at("metrics").size() == 1 &&
            fail.at("metrics").at("evidence").at("recorded_status") == "FAIL" &&
            fail.at("output") == "incompletelog\n", "failed job promoted");
    const auto bad = [&](const string& path, const Json& value, const string& reason) {
        auto changed = receipt;
        changed.at(Json::json_pointer(path)) = value;
        store(root, changed);
        rejected(root, reason);
    };
    bad("/dirty", true, "dirty candidate");
    bad("/results", Json::array(), "empty or duplicate result");
    bad("/results/0/check", "oracle", "empty or duplicate result");
    bad("/results/0/check", "unregistered", "unsupported check");
    bad("/results/0/exit", 1, "contradictory exit");
    bad("/results/1/command/2", "oracle_test", "wrong verifier command");
    bad("/results/1/command", baseline, "wrong verifier command");
    bad("/results/2/command", bash, "wrong verifier command");
    bad("/results/2/command/6", "unknown", "missing or duplicate case");
    bad("/results/2/command/6", "constant", "missing or duplicate case");
    bad("/results/1/output", "[]", "missing or duplicate case");
    const auto corrupt = [&](const string& path, const Json& value, const string& reason) {
        auto changed = all;
        changed.at(Json::json_pointer(path)) = value;
        bad("/results/1/output", changed.dump(), reason);
    };
    corrupt("/0/checks", Json::object(), "missing numerical result");
    corrupt("/0/frozen", "FAIL", "missing numerical result");
    corrupt("/0/input_sha256", string(64, '0'), "fixture drift");
    corrupt("/1/manifest_sha256", string(64, '0'), "fixture drift");
    corrupt("/0/checks/native/metrics/p95", 1, "inconsistent numeric pass");
    corrupt("/0/checks/native/receipt/field/1", 2, "inconsistent numeric pass");
    corrupt("/0/checks/native/receipt/relative_residual", 1.1e-12, "inconsistent numeric pass");
    corrupt("/0/checks/native/receipt/converged", false, "inconsistent numeric pass");
    corrupt("/1/checks/native/receipt/binary_sha256", string(64, 'c'), "inconsistent native report");
    corrupt("/2/checks/native/receipt/resumed", true, "inconsistent native report");
    corrupt("/0/checks/native/receipt/problem_sha256", all.at(0).at("input_sha256"), "inconsistent native report");
    corrupt("/0/checks/native/receipt/checkpoint_sha256", string(64, 'A'), "inconsistent native report");
    corrupt("/0/checks/native/receipt/rows", 19, "inconsistent native report");
    corrupt("/0/checks/native/receipt/energy", 1.1e-20, "inconsistent native report");
    auto wrong = reference;
    wrong[0]["checks"]["core"]["receipt"]["commit"] = string(40, '0');
    bad("/results/2/output", wrong.dump(), "inconsistent core identity");
    for (auto key : {"kernel", "kernel_fallback", "backend"}) {
        wrong = reference;
        wrong[0]["checks"]["core"]["receipt"][key] = "cuda";
        bad("/results/2/output", wrong.dump(), "inconsistent core identity");
    }
    wrong = reference;
    wrong[0]["checks"]["core"]["receipt"]["backend"] = "cpu";
    auto cpu = receipt;
    cpu["results"][2]["output"] = wrong.dump();
    store(root, cpu);
    require(evidence::rows(root).at(2).at("status") == "INCONCLUSIVE", "explicit Core CPU backend");

    auto legacy = receipt;
    legacy["results"][1] = job("oracle", {"/bin/python3.12", "tools/oracle.py", "--native", "exe",
                                         "--core", "core", "--case", "ramp"}, paired);
    store(root, legacy);
    require(evidence::rows(root).at(1).at("metrics").at("ramp").at("worst_native_vs_core_zyx") ==
            Json{1, 0, 1}, "paired result");
    auto moved = paired;
    moved[0]["worst_native_vs_core_zyx"] = {0, 0, 0};
    legacy["results"][1]["output"] = moved.dump();
    store(root, legacy);
    rejected(root, "incorrect worst error");
    campaigns(root, receipt);
}
} // namespace

int main(int argc, char** argv) {
    try {
        oracle::require(argc == 2, "expected evidence executable");
        run(argv[1]);
        std::cout << "pilot evidence: PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
