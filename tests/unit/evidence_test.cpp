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
        report.update({{"commit", evidence::core_commit()}, {"dtype", "float64"}, {"preconditioner", "jacobi"}});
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

void run(const string& exe) {
    Workspace workspace;
    const auto root = workspace.root / "campaign";
    fs::create_directory(root);
    const Args bash{"bash", "tools/oracles/run.sh", "oracle", "--native", "exe"};
    const Args python{"python", "tools/oracles/oracle.py", "--core", "core", "--case", "ramp"};
    Json all = Json::array();
    for (const auto& key : cases) all.push_back(example(key, false, true));
    const auto reference = Json::array({example("ramp", true, false)});
    const auto paired = Json::array({example("ramp", true, true)});
    const Json receipt{
        {"dirty", false}, {"status", "PASS"}, {"candidate", string(40, '1')}, {"verifier", string(64, '2')},
        {"reference", "exact only"}, {"platform", {{"machine", "x86_64"}, {"platform", "Linux"}, {"python", "3.12"}}},
        {"results", Json::array({job("unit", {"make", "test"}, nullptr),
                                 job("oracle", bash, all), job("reference", python, reference)})}};
    const auto digest = store(root, receipt);
    const auto rows = evidence::rows(root);
    const auto& numerical = rows.at(1);
    require(rows.size() == 3 && rows.at(0).at("requested_backend") == "static" &&
            numerical.size() == 16 && numerical.at("phase") == "P01" &&
            numerical.at("inputs").at("receipt") == digest &&
            numerical.at("artifacts").at("campaign/result.json") == digest &&
            numerical.at("inputs").at("binary") == string(64, 'a') &&
            numerical.at("metrics").at("ramp").at("native").at("energy") == 0 &&
            numerical.at("output") == all.dump() + "\nlog\n" &&
            rows.at(2).at("reference") == evidence::core_commit(), "result identity");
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
    require(fail.at("effective_backend").is_null() && fail.at("metrics") == Json::object() &&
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
    bad("/results/0/check", "schwarz", "unsupported check");
    bad("/results/0/exit", 1, "contradictory exit");
    bad("/results/1/command/2", "oracle_test", "wrong verifier command");
    bad("/results/1/command", python, "wrong verifier command");
    bad("/results/2/command", bash, "wrong verifier command");
    bad("/results/2/command/5", "unknown", "missing or duplicate case");
    bad("/results/2/command/5", "constant", "missing or duplicate case");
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
