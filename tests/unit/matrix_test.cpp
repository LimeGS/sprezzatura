#include "matrix.hpp"
#include "native_routes.hpp"
#include "sheet_replay.hpp"

#include <algorithm>
#include <iostream>
#include <limits>

namespace {
using namespace matrix;
using routes::require;
using routes::read;
const string head(40, '5');
const Json trees = {{"core", string(40, 'a')}, {"engine", string(40, 'b')},
                    {"application", string(40, 'c')}, {"studio", string(40, 'd')}};
const string zeros(64, '0');
const string header = "operation_id,C_contract,C_UI_API_MCP,C_execution,C_science\n";
const string inventory = "missing or inconsistent operation evidence inventory";
const string stale = "Studio runtime does not match candidate";

void write(const fs::path& path, const string& raw) {
    std::ofstream out(path, std::ios::binary);
    require(bool(out << raw), "fixture write failed");
    out.close();
    require(bool(out), "fixture close failed");
}

Json changed(Json value, const Json& edits) {
    value.update(edits);
    return value;
}

Json measurement() {
    Json devices, trials = Json::array();
    for (int i = 0; i < 2; ++i)
        devices["cuda:" + std::to_string(i)] = {{"uuid_sha256", string(64, '0' + i)}, {"model", "test"}};
    for (int i = 0; i < 4; ++i) {
        const int first = i == 3 ? 1 : 0, last = i == 2 ? 1 : 3;
        const int width = 1 + i % 2;
        Json solves, peaks;
        for (int j = 0; j < width; ++j) {
            const auto key = "cuda:" + std::to_string(j);
            solves[key] = (last - first) * 12 / width;
            peaks[key] = 1024;
        }
        Json sweeps = Json::array();
        for (int n = first; n <= last; ++n) sweeps.push_back(n);
        trials.push_back({{"start_checkpoint", string(64, '0' + first)}, {"end_checkpoint", string(64, '0' + last)},
                          {"sweeps", sweeps}, {"status", i == 2 ? "CHECKPOINTED_STOP" : "SWEEP_BUDGET_REACHED"},
                          {"local_solves_converged", true}, {"solves", solves}, {"peak_allocated_bytes", peaks},
                          {"elapsed", 1.0}, {"field_sha256", string(64, '0' + last)}});
    }
    return {{"candidate", head}, {"cuda", "test"}, {"torch", "test"}, {"devices", devices},
            {"trials", trials}, {"field_sha256", string(64, '3')}};
}

void trials() {
    const auto valid = measurement();
    require(valid_multigpu(valid, head) && !valid_multigpu(valid, "old"), "GPU candidate");
    const std::pair<int, Json> cases[] = {
        {0, {{"field_sha256", string(64, '4')}}}, {1, {{"solves", {{"cuda:0", 36}}}}},
        {1, {{"solves", {{"cuda:0", 18}, {"cuda:1", 17}}}}},
        {1, {{"peak_allocated_bytes", {{"cuda:0", 100}, {"cuda:1", 0}}}}},
        {1, {{"elapsed", std::numeric_limits<double>::quiet_NaN()}}}, {0, {{"elapsed", true}}},
        {2, {{"status", "SWEEP_BUDGET_REACHED"}}}, {3, {{"start_checkpoint", string(64, '4')}}},
        {3, {{"sweeps", {0, 1, 2, 3}}}}, {3, {{"field_sha256", string(64, '5')}}},
        {3, {{"local_solves_converged", false}}}, {0, {{"sweeps", {false, 1, 2, 3}}}},
        {1, {{"solves", {{"cuda:0", 18.0}, {"cuda:1", 18}}}}}};
    for (const auto& [trial, edit] : cases) {
        auto data = valid;
        data["trials"][trial].update(edit);
        require(!valid_multigpu(data, head), "accepted GPU trial: " + edit.dump());
    }
    auto data = valid;
    data["devices"]["cuda:1"] = data["devices"]["cuda:0"];
    require(!valid_multigpu(data, head), "same GPU twice");
}

struct Campaign {
    fs::path root, deployment;
    Json state, contract, runtime;
    string matrix = header;
    size_t cases = 0;

    explicit Campaign(const fs::path& dir) : root(dir), deployment(dir / "deploy/candidate") {
        fs::create_directories(deployment);
        state = {{"phase", "P01"}, {"checks", Json::object()},
                 {"integrated_candidate", {{"component_trees", Json::object()}}}};
        write(root / "compatibility.csv", header + "x,PASS,PASS,PASS,NOT_RUN\n");
        for (auto gap : {"x:C_science", "first open phase P01", "component trees changed", "multigpu"}) expect(gap);
        state["phase"] = "P12";
        state["integrated_candidate"] = {{"monorepo", head}, {"component_trees", trees}};
        state["campaign"] = "synthetic-campaign";
        for (string key : {"real-scroll-qualification", "macos-arm64", "playwright-oidc-stack",
                           "gpu-slim-hardware", "multigpu"}) {
            Json result = {{"candidate", head}, {"check", key}, {"status", "PASS"}};
            Json artifacts;
            if (key == "multigpu") {
                const auto data = measurement();
                write(root / "multigpu.log", data.dump());
                artifacts["multigpu.log"] = sha("multigpu.log");
                result.update({{"name", key}, {"measurement", data}, {"backend", "multi-gpu"}, {"exit", 0},
                               {"log", "multigpu.log"}, {"sha256", artifacts["multigpu.log"]}});
            }
            const auto name = key + ".json";
            write(root / name, result.dump());
            artifacts[name] = sha(name);
            state["checks"][key] = {{"status", "PASS"}, {"revision", head}, {"artifacts", artifacts}};
        }
        const auto rows = routes::csv("records/compatibility.csv");
        const auto required = replay::read(fs::canonical("records/operation-checks.json"));
        // CPython's AST with one-space indentation puts module-level definitions at depth two.
        const std::map<string, string> modules = {{"operation_science", read(root / "operation_science.ast")},
                                                  {"operation_research", read(root / "operation_research.ast")}};
        std::set<string> checks;
        for (const auto& value : required) {
            const auto check = value.get<string>();
            const auto first = check.find('.'), last = check.rfind('.');
            require(first < last && last + 1 < check.size() && std::count(check.begin(), check.end(), '.') == 2,
                    "invalid comparator: " + check);
            const auto& ast = modules.at(check.substr(0, first));
            const auto function = check.substr(first + 1, last - first - 1);
            require(ast.find("\n  FunctionDef(\n   name='" + function + "',") != string::npos,
                    "missing top-level comparator: " + check);
            checks.insert(check);
        }
        require(rows.size() == 60 && checks.size() == 60 && required.size() == 60 &&
                required.at("wf.scroll_surface") ==
                    "operation_science.check_surface_maps.reduced_windows_match_full_resolution_maps",
                "reviewed checks");
        runtime = {{"revision", head}, {"variant", "cuda"}, {"contract_digest", rows.front().at("host_digest")},
                   {"image_id", "sha256:" + string(64, 'a')}};
        for (const auto& [key, tree] : trees.items()) runtime[key] = {{"source_tree", tree}};
        contract = {{"runtime_identity", runtime}, {"contract_digest", runtime.at("contract_digest")}};
        for (const auto& row : rows) {
            const auto& op = row.at("operation_id");
            const auto& path = row.at("host_path");
            matrix += op + ",PASS,PASS,PASS,PASS\n";
            Json tokens = Json::array(), module;
            if (path.starts_with("winding_field.")) module = path;
            else {
                std::istringstream input(path);
                for (string token; input >> token;) tokens.push_back(token);
            }
            contract["operations"].push_back({{"operation_id", op}, {"invocation", tokens}, {"module", module}});
        }
        write(root / "compatibility.csv", matrix);
        write(deployment / "runtime.lock.json", runtime.dump());
        write(deployment / "cli-contract.snapshot.json", contract.dump());
        expect(inventory);
        auto& index = state["operation_evidence"];
        index = {{"matrix_sha256", sha("compatibility.csv")},
                 {"runtime_sha256", sha("deploy/candidate/runtime.lock.json")},
                 {"contract_sha256", sha("deploy/candidate/cli-contract.snapshot.json")}};
        for (const auto& row : rows) {
            const auto& op = row.at("operation_id");
            write(root / (op + ".bin"), op);
            const Json binding = {{"candidate", head}, {"campaign", state.at("campaign")}, {"attempt", "test-" + op},
                                  {"operation_id", op}, {"command", row.at("host_path")}, {"backend", "test"},
                                  {"skipped", false}, {"image_id", runtime.at("image_id")}, {"status", "PASS"},
                                  {"runtime_sha256", index.at("runtime_sha256")},
                                  {"contract_digest", runtime.at("contract_digest")},
                                  {"products", {{op + ".bin", sha(op + ".bin")}}}};
            const auto verdict = changed(binding, {{"schema", "sprezzatura-operation-assessment-v1"},
                                                   {"reopened", true}, {"checks", {{required.at(op).get<string>(), "PASS"}}}});
            const auto job = changed(binding, {{"schema", "sprezzatura-operation-execution-v1"}, {"exit", 0},
                                               {"fallback", false}, {"requested_backend", "test"}});
            publish(op, job, verdict);
        }
        expect();
    }

    string sha(const string& name) const { return replay::sha(root / name); }

    void publish(const string& op, Json job, const Json& verdict) {
        const auto assessment = op + ".assessment.json", receipt = op + ".job.json";
        write(root / assessment, verdict.dump());
        job["assessment"] = {{"path", assessment}, {"sha256", sha(assessment)}};
        write(root / receipt, job.dump());
        state["operation_evidence"]["receipts"][op] = {{"path", receipt}, {"sha256", sha(receipt)}};
    }

    void expect(const string& problem = "", const string& context = "", const string& raw = "") {
        write(root / "state.json", raw.empty() ? state.dump() : raw);
        const auto found = gaps(root, deployment, head, trees);
        ++cases;
        if (problem.empty() ? !found.empty() : std::ranges::find(found, problem) == found.end())
            throw std::runtime_error("expected [" + problem + "] " + context + ", got " + Json(found).dump());
    }

    void controls() {
        const auto original = state.at("operation_evidence");
        state.erase("operation_evidence");
        expect(inventory);
        for (auto key : {"matrix_sha256", "contract_sha256", "runtime_sha256"}) {
            state["operation_evidence"] = changed(original, {{key, zeros}});
            expect(inventory, key);
        }
        state["operation_evidence"] = original;
        state["operation_evidence"]["receipts"].erase("wf.scroll_plan");
        expect(inventory);
        state["operation_evidence"] = original;
        const auto lock = deployment / "runtime.lock.json", snapshot = deployment / "cli-contract.snapshot.json";
        const Json edits[] = {{{"revision", string(40, '0')}}, {{"variant", "cpu"}}, {{"contract_digest", string(64, 'b')}},
                              {{"engine", {{"source_tree", string(40, '1')}}}},
                              {{"application", {{"source_tree", string(40, '3')}}}},
                              {{"studio", {{"source_tree", string(40, '4')}}}},
                              {{"core", {{"source_tree", string(40, '2')}}}}};
        for (const auto& edit : edits) {
            const auto other = changed(runtime, edit);
            write(lock, other.dump());
            write(snapshot, changed(contract, {{"runtime_identity", other}}).dump());
            expect(stale, edit.dump());
        }
        write(snapshot, contract.dump());
        write(lock, changed(runtime, {{"image_id", "changed"}}).dump());
        expect(stale);
        fs::remove(lock);
        expect(stale);
        write(lock, runtime.dump());
        auto duplicate = contract;
        duplicate["operations"].push_back(contract.at("operations").front());
        write(snapshot, duplicate.dump());
        expect("incomplete Studio inventory");
        write(snapshot, "{\"operations\":[]," + contract.dump().substr(1));
        expect("invalid Studio contract");
        write(snapshot, contract.dump());
        write(root / "compatibility.csv", "C_contract," + matrix);
        expect("invalid Studio matrix headers");
        for (auto row : {"x,PASS,PASS,PASS,PASS,FAIL\n", "x,PASS,PASS,PASS\n", "\"unterminated\n"}) {
            write(root / "compatibility.csv", header + row);
            expect("invalid Studio matrix row width");
        }
        write(root / "compatibility.csv", matrix);
        expect("invalid campaign state", "", "{\"phase\":\"P01\"," + state.dump().substr(1));
        state["integrated_candidate"]["monorepo"] = "stale";
        expect("monorepo revision changed");
        state["integrated_candidate"]["monorepo"] = head;
        expect();
    }
};

void observations(Campaign& c, const string& op, const Json& job, const Json& verdict) {
    const auto routes = Json::parse(read("records/evidence/host-routes-60.json"));
    const auto submit = [&](const string& raw, bool accept = false) {
        write(c.root / "unregistered.bin", raw);
        const Json edits = {{"products", {{"unregistered.bin", c.sha("unregistered.bin")}}}};
        c.publish(op, changed(job, edits), changed(verdict, edits));
        c.expect(accept ? "" : op + ":invalid operation evidence", raw.substr(0, 120));
    };
    submit(routes.at("operations").at("wf.assemble").dump());
    submit(Json{{"result", routes.at("extensions").at("wf.scroll_surface")}}.dump());
    submit(Json{{"history", routes.at("operations").at("wf.assemble")}}.dump());
    const auto native = routes::audit(".");
    const auto& row = native.at("operations").at("wf.assemble");
    submit(native.dump());
    submit(Json{{"status", "PASS"}, {"result", row}}.dump());
    submit(Json{{"scope", native.at("scope")}, {"counts", native.at("counts")}}.dump());
    submit(Json{{"history", native}}.dump());
    submit(Json{{"status", "COMPLETE"}, {"history", Json::array({row})}}.dump());
    for (auto status : {"INCONCLUSIVE", "PENDING", "ROUTE_ONLY", "CLASSIFICATION_ONLY", "PAUSED", "RUNNING",
                        "SWEEP_BUDGET_REACHED", "CHECKPOINTED_STOP", "NOT_RUN", "BLOCKED", "PARTIAL",
                        "INCOMPLETE", "RESOURCE_UNAVAILABLE", "ERROR", "NATIVE_FINISHED_PENDING_QUALITY_VALIDATION",
                        "FAILED", "FAIL", "SKIP", "SKIPPED", "CANCELLED"})
        submit(Json{{"status", status}}.dump());
    for (auto kind : {"CHECKPOINT", "RESPONSE", "FILE_CHANGE"}) {
        submit(Json{{"kind", kind}, {"changes_sha256", string(64, 'a')}}.dump());
        submit(Json{{"status", "PASS"}, {"product", {{"kind", kind}}}}.dump());
    }
    const auto cases = Json::parse(R"([
        {"status":"PASS","kind":"CLASSIFICATION"},
        {"status":"PASS","kind":"ROUTE"},
        {"status":"PASS","assessment":{"fallback":true}},
        {"status":"PASS","assessment":{"skipped":true}},
        {"status":"PASS","requested_backend":"native","backend":"python"},
        {"status":"PASS","results":[{"kind":"ROUTE"}]},
        {"status":"PASS","result":{"checks":{"equivalence":"SKIP"}}},
        {"status":"PASS","checks":[{"status":"SKIPPED"}]},
        {"status":"PASS","checks":{"numerical_parity":false}},
        {"status":"PASS","checks":{"surface":{"status":"BLOCKED"}}},
        {"status":"PASS","checks":{"field":{"fallback":true}}},
        {"status":"PASS","assessment":{"status":"UNVERIFIED"}},
        {"status":"COMPLETE","operations":[{"status":"PAUSED"}]},
        {"status":"COMPLETE","operations":{"wf.run":{"status":"PAUSED"}}},
        {"wf.run":{"status":"PAUSED"}},
        {"observed":{"wf.run":{"skipped":true}}},
        {"assessment":{"wf.run":{"product":{"kind":"CHECKPOINT"}}}},
        {"product":{"wf.run":{"status":"UV_READY_DIAGNOSTIC"}}},
        {"response":[{"wf.run":{"fallback":true}}]},
        {"rows":{"batch":{"wf.run":{"checks":{"parity":"SKIP"}}}}},
        {"results":{"wf.run":{"history":[{"status":"COMPLETE"}],"status":"PAUSED"}}},
        {"status":"PASS","observed":{"product":{"kind":"CHECKPOINT"}}},
        {"status":"PASS","result":{"status":"skipped"}},
        {"status":"PASS","results":[{"fallback":true}]},
        {"status":"PASS","extensions":[{"observed":{"skipped":true}}]},
        {"status":"PASS","response":{"status":"UV_READY_DIAGNOSTIC"}},
        {"status":"PASS","product":{"status":"NOT_EVALUATED"}},
        {"status":"PASS","result":{"status":" unmeasured "}},
        {"status":"PASS","skipped":true},
        {"status":"PASS","fallback":true},
        {"status":"PASS","delivery_verified":false},
        {"status":"PASS","observed":{"status":"PAUSED"}},
        {"status":"PASS","operations":{"wf.run":"PAUSED"}},
        {"status":"PASS","operations":{"wf.run":"CHECKPOINT"}},
        {"status":"PASS","results":{"field":"SKIPPED"}},
        {"status":"PASS","results":{"field":["SKIPPED"]}},
        {"status":"PASS","results":{"field":["CHECKPOINT"]}},
        {"status":"PASS","results":{"batch":{"field":[["PAUSED"]]}}},
        {"status":"PASS","results":["SKIPPED"]},
        {"operation_id":"wf.run","host_path":"run","status":"PASS"},
        [{"product":{"kind":"FILE_CHANGE"}}],
        {"group":"workflow","rows":[],"inventory":{}},
        {"profile_checks_passed":true,"qualified":false},
        {"schema":"sprezzatura-operation-execution-v1"},
        {"schema":"winding-field-studio/cli-contract/v2"},
        {"campaign":"abc","checks":{},"integrated_candidate":{}},
        {"image_id":"abc","contract_digest":"abc","revision":"abc"},
        {"cli":"x","dispatch":{},"endpoint":"x"}
    ])");
    for (const auto& row : cases) submit(row.dump());
    submit(Json{{"record_sha256", string(64, 'a')}, {"workspace_sha256", string(64, 'b')}}.dump());
    submit(R"({"status":"PAUSED","status":"COMPLETE"})");
    submit("[INFO] completed", true);
    submit(R"({"status":"PASS","files":["lámina.npy","SKIPPED"]})", true);
    submit(R"({"results":{"field":{"status":"COMPLETE","files":["lámina.npy","SKIPPED"]}}})", true);
    submit(R"([{"status":"COMPLETE"})");
    submit(R"({"status":"COMPLETE")");
    constexpr size_t limit = 16 << 20;
    for (const auto size : {limit - 1, limit, limit + 1}) {
        string paused = R"({"status":"PAUSED"})";
        paused.resize(size, ' ');
        submit(paused);
    }
    for (const auto size : {limit - 1, limit + 1}) {
        string current = R"({"status":"PASS","result":{"wf.run":{"status":"PAUSED"}}})";
        string resumed = R"({"status":"PASS","result":{"wf.run":{"status":"COMPLETE","history":[{"status":"PAUSED"}]}}})";
        current.resize(size, ' ');
        resumed.resize(size, ' ');
        submit(current);
        submit(resumed, true);
    }
    submit(string(limit, ' ') + R"([{"status":"PASS","result":{"status":"PAUSED"}}])");
    submit(string(limit, '\n') + R"({"status":"PAUSED","status":"COMPLETE"})");
    submit(string(limit, ' ') + R"({"status":"COMPLETE","history":[{"status":"PAUSED"}]})", true);
    submit(R"({"padding":")" + string(limit, 'x') + R"(","result":{"status":"PAUSED"}})");
    submit(string(limit + 1, '\xff'), true);
    submit(R"({"status":"COMPLETE","values":[0.1],"history":[{"status":"PAUSED"}]})", true);
    write(c.root / "skipped", "captured stdout");
    const Json paths = {{"products", {{"skipped", c.sha("skipped")}}}};
    c.publish(op, changed(job, paths), changed(verdict, paths));
    c.expect();
}

void operation(Campaign& c, const string& op) {
    const auto problem = op + ":invalid operation evidence";
    const auto job = Json::parse(read(c.root / (op + ".job.json")));
    const auto verdict = Json::parse(read(c.root / (op + ".assessment.json")));
    const auto product = c.root / (op + ".bin");
    write(product, "changed");
    c.expect(problem);
    fs::remove(product);
    write(c.root / "alias", op);
    fs::create_symlink(c.root / "alias", product);
    c.expect(problem);
    fs::remove(product);
    write(product, op);
    const Json edits[] = {
        {{"exit", false}}, {{"exit", 1}}, {{"exit", 0.0}}, {{"status", "NOT_RUN"}}, {{"fallback", true}},
        {{"skipped", true}}, {{"backend", "other"}}, {{"observed", {{"status", "SWEEP_BUDGET_REACHED"}}}},
        {{"result", {{"wf.run", {{"status", "PAUSED"}}}}}},
        {{"product", {{"kind", "RESPONSE"}}}}, {{"command", "doctor"}}, {{"campaign", "prior"}},
        {{"operation_id", "other"}}, {{"image_id", "other"}}, {{"runtime_sha256", zeros}},
        {{"products", Json::object()}}, {{"attempt", "test-wf.assemble"}}, {{"attempt", "\u2002"}}};
    for (const auto& edit : edits) {
        c.publish(op, changed(job, edit), verdict);
        c.expect(problem, edit.dump());
    }
    const Json changes[] = {
        {{"status", "FAIL"}}, {{"reopened", false}}, {{"observed", {{"status", "RUNNING"}}}},
        {{"assessment", {{"wf.run", {{"skipped", true}}}}}},
        {{"product", {{"kind", "FILE_CHANGE"}}}}, {{"fallback", true}}, {{"skipped", true}},
        {{"checks", Json::object()}}, {{"checks", {{"content", "SKIP"}}}},
        {{"checks", {{"dispatch", "PASS"}, {"route", "PASS"}}}},
        {{"checks", {{"operation_science.workflow.mapped_charts_in_work_database", "PASS"}}}},
        {{"operation_id", "other"}}, {{"attempt", "prior"}}, {{"products", {{"unbound", string(64, 'a')}}}},
        {{"checks", changed(verdict.at("checks"), {{"extra", "FAIL"}})}}};
    for (const auto& edit : changes) {
        c.publish(op, job, changed(verdict, edit));
        c.expect(problem, edit.dump());
    }
    fs::create_hard_link(c.root / "wf.assemble.bin", c.root / (op + "-hardlink.bin"));
    write(c.root / "renamed.bin", c.matrix);
    write(c.root / "report.json", R"({"schema":"sprezzatura-host-operation-replay-v2","status":"HOST_CHECKS_PASSED"})");
    std::vector<string> names = {"compatibility.csv", "deploy/candidate/runtime.lock.json",
                                 "deploy/candidate/cli-contract.snapshot.json", "wf.assemble.bin",
                                 "wf.assemble.job.json", "wf.tifxyz.assessment.json", "multigpu.json",
                                 op + "-hardlink.bin", "renamed.bin", "report.json"};
    const auto replay = Json::parse(read("records/evidence/host-products-checkpoints.json"));
    const auto& rows = replay.at("operations");
    for (auto kind : {"FILE_CHANGE", "RESPONSE", "CHECKPOINT"}) {
        const auto row = std::ranges::find_if(rows, [&](const Json& item) {
            return item.contains("product") && item.at("product").value("kind", "") == kind;
        });
        require(row != rows.end(), "missing replay example");
        for (const auto& part : {*row, row->at("product")}) {
            names.push_back("part-" + std::to_string(names.size()) + ".bin");
            write(c.root / names.back(), part.dump());
        }
    }
    for (const auto& name : names) {
        const Json edit = {{"products", {{name, c.sha(name)}}}};
        c.publish(op, changed(job, edit), changed(verdict, edit));
        c.expect(problem, name);
    }
    if (op == "wf.scroll_surface") observations(c, op, job, verdict);
    c.publish(op, job, verdict);
    c.expect();
}

void artifacts(Campaign& c) {
    auto& item = c.state["checks"]["multigpu"];
    item["revision"] = "stale";
    c.expect("multigpu");
    item["revision"] = head;
    const string name = "multigpu.json", log = "multigpu.log";
    const auto receipt = Json::parse(read(c.root / name));
    auto& files = item["artifacts"];
    const auto set = [&](const string& key, const string& raw) {
        write(c.root / key, raw);
        files[key] = c.sha(key);
    };
    set("device.log", "diagnostics");
    c.expect();
    const Json edits[] = {
        {{"status", "FAIL"}}, {{"candidate", "stale"}}, {{"check", "macos-arm64"}}, {{"measurement", nullptr}},
        {{"measurement", changed(measurement(), {{"candidate", "old"}})}}, {{"exit", 1}}, {{"exit", false}},
        {{"exit", 0.0}}, {{"exit", nullptr}}, {{"backend", "cpu"}}, {{"log", "device.log"}}, {{"sha256", zeros}}};
    for (const auto& edit : edits) {
        set(name, changed(receipt, edit).dump());
        c.expect("multigpu", edit.dump());
    }
    const auto raw = read(c.root / log);
    auto elapsed = measurement(), flag = measurement(), integer = measurement();
    elapsed["trials"][0]["elapsed"] = 2.0;
    integer["trials"][0]["elapsed"] = 1;
    flag["trials"][0]["local_solves_converged"] = 1;
    for (const auto& altered : {elapsed.dump(), flag.dump(), integer.dump(), "{\"cuda\":\"test\"," + raw.substr(1)}) {
        set(log, altered);
        set(name, changed(receipt, {{"sha256", files.at(log)}}).dump());
        c.expect("multigpu", altered);
    }
    // Insert literal integer tokens so that the fixture writer cannot round them before validation.
    const auto with_elapsed = [](string data, const string& token) {
        const string key = "\"elapsed\":";
        data.replace(data.find(key) + key.size(), 3, token);
        return data;
    };
    const auto compare = [&](const string& logged, const string& reported, bool accept = false) {
        set(log, with_elapsed(raw, logged));
        set(name, with_elapsed(changed(receipt, {{"sha256", files.at(log)}}).dump(), reported));
        c.expect(accept ? "" : "multigpu", logged + " vs " + reported);
    };
    compare("18446744073709551617", "18446744073709551616");
    compare("18446744073709551617", "1.8446744073709552e+19");
    compare("1.8446744073709552e+19", "18446744073709551616");
    compare("1e3", "1000.0", true);
    compare("18446744073709551615", "18446744073709551615", true);
    compare("18446744073709551614", "18446744073709551615");
    set(log, raw);
    set(name, receipt.dump());
    files.erase(log);
    c.expect("multigpu");
    files[log] = c.sha(log);
    c.expect();
    set(name, "{\"status\":\"FAIL\"," + receipt.dump().substr(1));
    c.expect("multigpu");
    set(name, receipt.dump());
    const auto original = files;
    files = {{"device.log", c.sha("device.log")}};
    c.expect("multigpu");
    files = original;
    set("failed.json", changed(receipt, {{"status", "FAIL"}}).dump());
    c.expect("multigpu");
    const auto absolute = c.root / name;
    const std::pair<string, string> paths[] = {
        {"no-such-file.json", "hash absent"}, {"missing.json", c.sha(name)}, {name, zeros},
        {absolute.string(), c.sha(name)}, {"../" + c.root.filename().string() + "/" + name, c.sha(name)},
        {"./multigpu.json", c.sha(name)}, {string("device.log\0suffix", 17), c.sha("device.log")}};
    for (const auto& [path, expected] : paths) {
        files = original;
        files[path] = expected;
        c.expect("multigpu", path);
    }
    fs::create_directory_symlink(c.root, c.root / "link");
    files = original;
    files["link/device.log"] = c.sha("device.log");
    c.expect("multigpu");
    files = original;
    c.expect();
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected temporary directory");
        trials();
        Campaign campaign(fs::canonical(argv[1]));
        campaign.controls();
        for (auto op : {"wf.scroll_surface", "wf.scroll_plan"}) operation(campaign, op);
        artifacts(campaign);
        std::cout << "matrix: " << campaign.cases << " campaign checks and GPU measurement tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
