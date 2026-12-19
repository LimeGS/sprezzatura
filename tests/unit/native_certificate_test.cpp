#include "native_certificate.hpp"

#include <iostream>
#include <zlib.h>

namespace {
using namespace certificate;
using Metrics = std::pair<double, double>;
const string zeros(64, '0');

template<class F>
void rejects(const string& reason, F action) {
    try {
        action();
    } catch (const std::runtime_error& error) {
        require(string(error.what()).find(reason) != string::npos, "wrong rejection: " + string(error.what()));
        return;
    }
    throw std::runtime_error("expected rejection: " + reason);
}

void decode_cases(const Fixture& anchored) {
    Workspace temp;
    const auto header = "WFAMG1 " + digest(anchored.rows) + " 1";
    const vector<string> valid{header, "2 3 4 5", "0 0 0 0", "0 3 4 5"};
    auto check = [&](size_t index, const string& line) {
        auto lines = valid;
        lines.at(index) = line;
        string raw;
        for (auto& row : lines) raw += row + '\n';
        write(temp.root / digest(raw), raw);
        write(temp.root / "CURRENT", digest(raw));
        return decode(temp.root, "WFAMG1", anchored).second;
    };
    require(check(0, header) == Field{2,3,4,5}, "valid AMG decode");
    for (size_t i = 1; i < 4; ++i)
        for (auto line : {"0", "0 0 0 0 0", "0 nan 3 4"})
            rejects("invalid support", [&] { check(i, line); });
    for (auto line : {"WFPCG1" + header.substr(6), header.substr(0, header.size()-1) + "2",
                      "WFAMG1 " + zeros + " 1"})
        rejects("wrong solver, objective or sweep", [&] { check(0, line); });
    for (string token : {"+2", "2_0", "2.00", "1e-9999"})
        rejects("noncanonical checkpoint value", [&] { check(1, token + " 3 4 5"); });
}

void stationarity(const Fixture& coupled, const Fixture& edges, const Fixture& grid) {
    const auto& model = coupled.model;
    check_input_rows(model, coupled.rows);
    auto altered = model;
    altered.rows[1].weight = 5;
    require(metrics(altered, {1,2,-1}) == Metrics{24,0}, "zero-misfit row");
    rejects("prepared rows differ", [&] { check_input_rows(altered, coupled.rows); });
    rejects("incomplete model support", [&] { metrics(model, {1,2}); });
    require(metrics(model, {1,1.5,0}) == Metrics{30,36} &&
            metrics(model, {1,2,-1}) == Metrics{24,0}, "coupled PCG");
    altered = model;
    altered.rows.pop_back();
    require(metrics(altered, {1,1,-2}) == Metrics{12,0} &&
            metrics(model, {1,1,-2}) == Metrics{48,288}, "missing cross-owner row");
    rejects("wrong hard anchor", [&] { metrics(model, {0,2,-1}); });
    check_input_rows(edges.model, edges.rows);
    altered = edges.model;
    altered.rows.pop_back();
    require(metrics(edges.model, {1,0,0}) == Metrics{18,80} &&
            metrics(edges.model, {1,2,0}) == Metrics{2,0} &&
            metrics(edges.model, {1,2,1}) == Metrics{4,8} &&
            metrics(altered, {1,2,1}) == Metrics{2,0}, "cross-owner edge");
    rejects("prepared rows differ", [&] { check_input_rows(altered, edges.rows); });
    auto perturbed = grid.fields.back();
    perturbed.back() = 4;
    altered = grid.model;
    altered.rows.pop_back();
    require(metrics(grid.model, grid.fields[0]) == Metrics{151,441} &&
            metrics(grid.model, grid.fields[1]) == Metrics{88,0} &&
            metrics(grid.model, perturbed) == Metrics{95,49} &&
            metrics(altered, grid.fields[1]) == Metrics{88,0} &&
            metrics(altered, perturbed) == Metrics{94,36}, "grid centre sample");
    rejects("prepared rows differ", [&] { check_input_rows(altered, grid.rows); });
}

void reference_cases(Fixture test) {
    auto states = expected_states(test, "WFPCG1");
    require(states.size() == 3 && states[0].report.at("energy") == 48 &&
            states[1].report.at("energy") == 30 && states[2].report.at("energy") == 24 &&
            states[1].payload.ends_with("\n0 0 -6 \n0 0.375 -0.75 \n") &&
            states[2].payload.ends_with("\n0 0.375 -0.75 \n"), "coupled trajectory");
    auto pins = [&] {
        std::map<string, string> result;
        for (const auto& pin : proof_sources(test.rows, {{"WFPCG1", states}}))
            result[pin.at("path").get<string>()] = pin.at("sha256").get<string>();
        return result;
    };
    auto old = pins();
    require(old.size() == 6 && old.at("input.rows") == digest(test.rows) &&
            old.at("WFPCG1/CURRENT") == digest(states.back().generation()), "source pins");
    for (const auto& state : states)
        require(old.at("WFPCG1/" + state.generation()) == digest(state.payload), "generation pin");
    states[1].report["converged"] = true;
    require(old.at("native.json") != pins().at("native.json"), "receipt pin");
    test.fields[1] = {1,1.5,1};
    rejects("wrong PCG step", [&] { expected_states(test, "WFPCG1"); });
}

void journal_cases(const Fixture& test) {
    Workspace temp, elsewhere;
    auto states = expected_states(test, "WFPCG1");
    const auto current = temp.root / "CURRENT";
    const auto& last = states.back();
    for (auto& state : states) write(temp.root / state.generation(), state.payload);
    write(current, last.generation());
    auto check = [&] { check_journal(temp.root, states); };
    check();
    for (int index : {2, 3}) {
        string raw = last.payload;
        size_t start = 0;
        for (int i = 0; i < index; ++i) start = raw.find('\n', start) + 1;
        raw.replace(start, raw.find('\n', start) - start, "0 1 0 ");
        fs::remove(temp.root / last.generation());
        write(temp.root / digest(raw), raw);
        write(current, digest(raw));
        rejects("unexpected checkpoint", check);
        fs::remove(temp.root / digest(raw));
        write(temp.root / last.generation(), last.payload);
        write(current, last.generation());
    }
    auto previous = temp.root / states[1].generation();
    string raw = states[1].payload;
    write(previous, raw.replace(raw.find("1.5"), 3, "1.6"));
    rejects("state mismatch", check);
    fs::remove(previous);
    rejects("unexpected checkpoint", check);
    write(previous, states[1].payload);
    write(current, states[1].generation());
    rejects("state mismatch", check);
    write(elsewhere.root / "CURRENT", last.generation());
    fs::remove(current);
    fs::create_symlink(elsewhere.root / "CURRENT", current);
    rejects("state mismatch", check);
}

void receipt_cases(const Fixture& edges) {
    const auto state = expected_states(edges, "WFSCHWARZ2 1 2").at(1);
    auto event = state.event();
    auto log = event.dump() + '\n';
    auto verify = [&](const Json& report, const string& stream, int status = 0) {
        check_result({status, report.dump(), stream}, state.report, Json::array({state.event()}));
    };
    verify(state.report, log);
    Json changes = {{"method","amg-pcg"}, {"backend","cuda"}, {"precision","float32"},
                    {"coarse_factor",1}, {"block_size",true}, {"blocks",1}, {"rows",2},
                    {"iterations",1.0}, {"converged",1}, {"reason","maxiter"},
                    {"physical_review","approved"}, {"rtol",0.1}, {"nodes",4}, {"energy",0},
                    {"residual_norm",false}, {"relative_residual",1}, {"problem_sha256",zeros},
                    {"field",{true,2,0}}, {"extra",nullptr}};
    for (auto& [key, value] : changes.items()) {
        auto report = state.report;
        report[key] = value;
        rejects("receipt", [&] { verify(report, log); });
    }
    auto report = state.report;
    report["field"] = {1,2};
    rejects("receipt", [&] { verify(report, log); });
    report = state.report;
    report.erase("coarse_factor");
    rejects("receipt", [&] { verify(report, log); });
    auto changed = event;
    changed["iterations"] = true;
    event["generation_sha256"] = zeros;
    for (auto bad : {string{}, log + log, changed.dump(), event.dump()})
        rejects("notification", [&] { verify(state.report, bad); });
    rejects("native exit", [&] { verify(state.report, log, 2); });
    rejects("duplicate", [] { load(R"({"lo": 2,"lo": 0})"); });
    for (string token : {"NaN", "Infinity", "-Infinity", "1e9999"})
        rejects("nonfinite", [&] { load("{\"energy\":" + token + "}"); });
}

const string edge_model = R"(import WindingPilot.Owned
import WindingPilot.FieldValues
open WindingPilot.Optimality WindingPilot.Owned
namespace CertifiedField
set_option maxRecDepth 100000
set_option maxHeartbeats 0
def nodeCount : Nat := 3
def rows : List SparseRow := [⟨1, [(0, -1), (1, 1)], 0⟩, ⟨1, [(0, -1), (1, 1)], 2⟩, ⟨2, [(1, -1), (2, 1)], -2⟩]
def values : FieldValues := (.leaf [(1, some (1)), (2, none), (0, none)])
theorem valueCount : values.checkedSize = some nodeCount := by decide
theorem lookup_flat : values.flatten.length = nodeCount ∧ ∀ i, values.entry i = values.flatten[i]?.getD (0, none) :=
  fieldValues_lookup values nodeCount valueCount
def free (i : Nat) := (values.entry i).2.isNone
def anchors : QField := ⟨fun i => (values.entry i).2.getD 0, 1, by decide⟩
def x : QField := ⟨fun i => (values.entry i).1, 1, by decide⟩
theorem closed : (rows.all fun r => r.terms.all fun t => decide (t.1 < nodeCount)) = true := by decide
end CertifiedField
)";

void lean_cases(const Fixture& edges) {
    const auto& raw = edge_model;
    check_model(raw, edges.model, {1,2,0});
    const std::map<string, string> edits{{"⟨2, [","⟨3, ["}, {"(1, some (1))","(1, none)"},
                                         {"(2, none)","(3, none)"}, {".1, 1,", ".1, 2,"}};
    for (auto& [before, after] : edits) {
        string changed = raw;
        changed.replace(raw.find(before), before.size(), after);
        rejects("Lean model", [&] { check_model(changed, edges.model, {1,2,0}); });
    }
}

void seed_cases(const Fixture& grid, Fixture test) {
    test.seeded = false;
    rejects("wrong initial field", [&] { expected_states(test, "WFPCG1"); });
    test.seeded = true;
    auto warm = expected_states(test, "WFPCG1"), cold = expected_states(grid, "WFPCG1");
    require(warm[0].report.at("energy") == 95 && warm[0].report.at("residual_norm") == 7 &&
            warm[0].report.at("relative_residual") == 1.0/3 &&
            warm[1].report.dump() == cold[1].report.dump() && warm[1].generation() != cold[1].generation() &&
            warm[1].payload.ends_with("\n0 0 0 0 0 0 0 1 \n") &&
            cold[1].payload.ends_with("\n0 0 0 0 0 0 0 3 \n"), "seeded direction and scale");
    test.fields[0][0] = 2;
    rejects("wrong hard anchor", [&] { expected_states(test, "WFPCG1"); });
}

void source_cases() {
    Workspace temp;
    auto source = [&](const string& name) {
        write(temp.root / name, name);
        return Json{{"path", name}, {"sha256", digest(name)}};
    };
    Json objective = {{"sources", {source("initial.wfseed"), source("native.json")}},
                      {"grid", {{"target", source("target.npy")}, {"weights", source("weights.npy")},
                                {"ct", {{"volume", source("ct.npy")}}}}}};
    auto check = [&] { check_sources(temp.root, objective); };
    check();
    for (const auto& entry : fs::directory_iterator(temp.root)) {
        auto original = read(entry.path());
        write(entry.path(), original + '\0');
        rejects("pinned proof source", check);
        write(entry.path(), original);
    }
    check();
}

string word(size_t x, int width = 2) {
    string bytes;
    for (int i = 0; i < width; ++i) bytes += char((x >> (8 * i)) & 255);
    return bytes;
}

string bundle_zip(const std::map<string, string>& files, bool duplicate, bool compressed) {
    string body, directory;
    auto append = [&](const string& name, const string& data) {
        string packed = data;
        auto bytes = reinterpret_cast<const Bytef*>(data.data());
        if (compressed) {
            uLongf size = compressBound(data.size());
            packed.resize(size);
            require(compress(reinterpret_cast<Bytef*>(packed.data()), &size, bytes, data.size()) == Z_OK,
                    "test compression");
            packed = packed.substr(2, size - 6); // ZIP omits the zlib header and Adler checksum.
        }
        string header = word(20) + word(0) + word(compressed ? 8 : 0) + word(0,4) +
                        word(crc32_z(0, bytes, data.size()),4) + word(packed.size(),4) +
                        word(data.size(),4) + word(name.size()) + word(0);
        directory += word(0x02014b50,4) + word(20) + header + string(10, '\0') + word(body.size(),4) + name;
        body += word(0x04034b50,4) + header + name + packed;
    };
    for (const auto& [name, data] : files) append(name, data);
    if (duplicate) append("receipt.json", files.at("receipt.json"));
    auto count = word(files.size() + duplicate);
    return body + directory + word(0x06054b50,4) + word(0,4) + count + count +
           word(directory.size(),4) + word(body.size(),4) + word(0);
}

void bundle_cases(const Fixture& edges) {
    Workspace temp;
    auto path = temp.root / "bundle.zip";
    std::map<string, string> files{{"field.npy","values"}, {"request.json","request"},
                                    {"problem.json","objective"}, {"FieldModel.lean","model"},
                                    {"GlobalMinimum.lean","minimum"}};
    Json receipt{{"owner_count",4}, {"block_nodes",1}, {"field_sha256",digest("values")},
                 {"request_sha256",digest("request")}, {"spec_sha256",digest("objective")},
                 {"model_sha256",digest("model")}, {"composition_sha256",digest("minimum")}};
    Json owners = Json::array();
    for (int i = 0; i < 4; ++i) {
        string name = "owners/Owner000000000000000" + std::to_string(i) + ".lean";
        files[name] = std::to_string(i);
        owners.push_back({{"lo",i}, {"hi",i+1}, {"proof",name}, {"sha256",digest(files.at(name))}});
    }
    auto validate = [&](const Json& entries, bool duplicate = false, bool compressed = true,
                        const Model* model = nullptr) {
        string inventory;
        for (const auto& entry : entries) inventory += entry.dump() + '\n';
        files["owners.jsonl"] = inventory;
        receipt["proof_sha256"] = digest(inventory);
        files["receipt.json"] = receipt.dump();
        write(path, bundle_zip(files, duplicate, compressed));
        check_bundle(path, receipt, model ? model->count() : 4, 1, model, edges.fields.back());
    };
    validate(owners);
    validate(owners, false, false);
    rejects("duplicate certificate member", [&] { validate(owners, true); });
    for (auto name : {"unlisted.json", "owners/Owner0000000000000004.lean"}) {
        files[name] = "extra";
        rejects("unlisted or missing", [&] { validate(owners); });
        files.erase(name);
    }
    auto changed = owners;
    changed[0]["lo"] = false;
    changed[0]["hi"] = true;
    rejects("wrong owner", [&] { validate(changed); });
    receipt["block_nodes"] = true;
    rejects("incomplete owners", [&] { validate(owners); });
    receipt["block_nodes"] = 1;
    changed = owners;
    changed.erase(3);
    rejects("incomplete owners", [&] { validate(changed); });
    Json changes{{"lo",0}, {"hi",3}, {"proof",owners[0].at("proof")}, {"sha256",zeros}};
    for (const auto& [key, value] : changes.items()) {
        changed = owners;
        changed[1][key] = value;
        rejects("wrong owner partition or proof", [&] { validate(changed); });
    }
    files["field.npy"] += ' ';
    rejects("published field.npy mismatch", [&] { validate(owners); });
    files["field.npy"] = "values";
    files.erase(owners.back().at("proof").get<string>());
    owners.erase(3);
    receipt["owner_count"] = 3;
    auto check_rehashed = [&](const string& model) {
        files["FieldModel.lean"] = model;
        receipt["model_sha256"] = digest(model);
        validate(owners, false, true, &edges.model);
    };
    check_rehashed(edge_model);
    auto continued = edge_model;
    continued.insert(continued.find("def values"), "  ++ [⟨1, [(0, 1)], 0⟩]\n");
    rejects("Lean model", [&] { check_rehashed(continued); });
    std::cout << "Rejected rehashed Lean row continuation\n";
}

void replay(const fs::path& binary, const vector<Fixture>& tests) {
    // Frozen request digests bind the original rows, NPY operands, reports and every journal byte.
    const std::map<string, string> expected{
        {"anchored", "41622bf7769a9a54e6aea8540eabf40e78b0417c20808969fbac566b76552c21"},
        {"coupled", "d9a6506e8cf149377281c0396411ead767f2c590c6d40ced29b8e093d6d84d48"},
        {"edges", "1b795da135d263a468ab8c3e843964117ddf709a3ce5f76601b016ac144f862e"},
        {"grid", "673a2e1de8c4a53111342deae69d355b53ed0875d5e169d087703ed63f00e7a3"},
        {"seeded", "375532d5251c6c62cdd1fd5ba7e030216491523616a4f56bfaf662706503e3ae"}};
    Workspace temp;
    size_t sessions = 0, generations = 0, accepted = 0, rejected = 0;
    for (const auto& test : tests) {
        auto root = temp.root / test.name;
        auto result = prepare_witness(binary, root, test);
        auto hash = result.at("request_sha256").get<string>();
        require(hash == expected.at(test.name), test.name + " request changed: " + hash);
        for (const auto& solver : test.solvers) {
            const auto field = decode(root / solver.tag, solver.tag, test).second;
            require(field == test.fields.back(), "decoded witness");
            auto lean = lean_certificate(test.model, test.block, field);
            require(lean.status == 0, "Lean certification failed for " + test.name + "/" + solver.tag +
                                          ": " + lean.out + lean.err);
            ++accepted;
            auto perturbed = field;
            perturbed.back() += 1;
            if (lean_certificate(test.model, test.block, perturbed).status != 0) ++rejected;
            if (test.name == "coupled") {
                const auto states = expected_states(test, solver.tag);
                for (string suffix : {"-solve", "-lost-1", "-lost-2"})
                    check_journal(root / (solver.tag + suffix), states);
                std::cout << "Coupled cursors 1 and 2: complete journals match; no duplicate events\n";
            }
            ++sessions;
            generations += result.at("recovery").at(solver.tag).size();
        }
    }
    require(sessions == 10 && generations == 21, "incomplete replay");
    require(accepted == 10 && rejected == 10, "incomplete Lean witness campaign");
    std::cout << "10 native sessions, 21 generations, 10 Lean certifications and 10 perturbations checked\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc <= 2, "usage: native_certificate_test [BINARY]");
        auto tests = fixtures();
        require(tests.size() == 5, "missing fixture");
        decode_cases(tests[0]);
        stationarity(tests[1], tests[2], tests[3]);
        reference_cases(tests[1]);
        journal_cases(tests[1]);
        receipt_cases(tests[2]);
        lean_cases(tests[2]);
        seed_cases(tests[3], tests[4]);
        source_cases();
        bundle_cases(tests[2]);
        std::cout << "Native certificate unit checks passed\n";
        if (argc == 2) replay(fs::canonical(argv[1]), tests);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
