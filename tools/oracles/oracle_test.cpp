#include "exact.hpp"
#include "tile_checks.hpp"
#include "tile_phase.hpp"

#include <cmath>
#include <iostream>

namespace {
using namespace oracle;

void rejects(auto check) {
    try { check(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid input accepted");
}

Values rounded(const Exact& ref) {
    Values out;
    for (const auto& v : ref.field) out.push_back(double(v));
    return out;
}

void comparisons() {
    for (const auto& name : cases) {
        const Fixture f(name);
        const auto result = f.compare(rounded(f.ref));
        require(result.at("status") == "PASS" && result.at("out_of_range") == 0, "frozen reference");
    }
    const Fixture ramp("ramp");
    auto field = rounded(ramp.ref), swapped = field;
    const auto shape = ramp.problem.shape;
    for (size_t i = 0; i < field.size(); ++i) {
        auto [z, y, x] = ramp.problem.point(i);
        require(field[i] == 1.25 + 0.5*x - 1.5*y + 3.75*z, "analytic ramp");
        swapped[i] = field[(y*2 + z)*3 + x];
    }
    require(ramp.compare(swapped).at("status") == "FAIL", "axis swap");
    require(ramp.compare(Values(12, 1.25)).at("status") == "FAIL", "constant field");
    Json mask = std::vector<bool>(12, true);
    rejects([&] { ramp.compare(field, {3, 2, 2}, "turns", mask); });
    rejects([&] { ramp.compare(field, shape, "raw", mask); });
    rejects([&] { ramp.compare(field, shape, "turns", std::vector<bool>(12)); });
    mask[11] = false;
    rejects([&] { ramp.compare(field, shape, "turns", mask); });
    for (double v : {std::nextafter(1.25, 2.), double(NAN), double(INFINITY)}) {
        auto bad = field;
        bad[0] = v;
        rejects([&] { ramp.compare(bad); });
    }
    rejects([&] { max_error(Json::array({0, NAN}), Vector(2)); });
    Problem p;
    p.anchors.emplace_back(0, 2);
    rejects([&] { Exact invalid(p); });
    const Fixture coupled("coupled");
    for (bool remove_row : {true, false}) {
        p = coupled.problem;
        if (remove_row) p.pairs.pop_back();
        else p.anchors.pop_back();
        auto bad = rounded(Exact(p));
        bad[11] = -1.75;
        const auto result = coupled.compare(bad);
        require(result.at("out_of_range") > 0 && result.at("relative_residual") > rtol &&
                result.at("status") == "FAIL", "missing pair or anchor");
    }
    field[4] += ramp.atol / 2;
    const auto result = ramp.compare(field);
    require(result.at("out_of_range") == 0 && result.at("status") == "FAIL" &&
            result.at("worst_zyx") == Json::array({0, 1, 1}), "independent residual");
}

void checkpoints() {
    Workspace work;
    Problem p;
    p.shape = {1, 1, 1};
    p.anchors = {{0, 1}};
    auto store = [&](const std::string& payload) {
        write(work.root / "CURRENT", sha(payload));
        write(work.root / sha(payload), payload);
    };
    const std::string data = "WFPCG1 test 0\n1\n0\n0\n";
    store(data);
    require(saved(work.root, "test", p, 0, 1).field == Values{1}, "decoded field");
    write(work.root / sha(data), data.substr(0, data.size()-1));
    rejects([&] { saved(work.root, "test", p, 0, 1); });
    for (std::string suffix : {"\n1\n0\n0", "0\n1\n0\n0", "01\n1\n0\n0", "1 2\n1\n0\n0",
                               "1\n1\n1\n0", "1\n1\n0\n1", "1\n1\n0\nnan", "1\n1\n0\n0 0"}) {
        store("WFPCG1 test " + suffix + "\n");
        rejects([&] { saved(work.root, "test", p, 1, 1); });
    }
}

void solver_identity() {
    const Problem p;
    const auto digest = sha(p.prepared(true));
    require(digest == "8ebb968b6fbc42d3c55b95e8d7f4d9dd37229483e2361b975ae6258df9e890c9",
            "canonical ramp identity");
    const std::string fake(64, 'f');
    for (auto method : {"multiplicative-schwarz", "amg-pcg"}) {
        auto verify = [&](const Json& r) { check_solver(r, method, digest, p.size(), p.rows().size()); };
        const Json good{{"backend", "cpu"}, {"precision", "float64"}, {"method", method},
                        {"nodes", 12}, {"rows", 20}, {"rtol", 1e-12}, {"problem_sha256", digest}};
        verify(good);
        for (auto [key, value] : std::vector<std::pair<std::string, Json>>{
                 {"backend", "cuda"}, {"precision", "float32"}, {"problem_sha256", fake},
                 {"method", "jacobi-pcg"}, {"nodes", 11}, {"rows", 19}, {"rtol", 1e-6}}) {
            auto changed = good;
            changed[key] = value;
            rejects([&] { verify(changed); });
        }
        rejects([&] { verify(Json{{"field", rounded(Exact(p))}}); });
    }
    Workspace work;
    const std::string payload = "WFAMG1 " + fake + " 0\n1\n0\n0\n";
    write(work.root / "CURRENT", sha(payload));
    write(work.root / sha(payload), payload);
    rejects([&] { decode(work.root, "WFAMG1 " + digest + " 0", 1); });
}

void final_generation() {
    Workspace work;
    Problem p;
    p.shape = {1, 1, 2};
    const std::string digest = sha(p.prepared(true));
    const Json report{{"iterations", 2}, {"field", {1.25, 1.75}}, {"problem_sha256", digest}};
    for (std::string tag : {"WFAMG1", "WFSCHWARZ1 1", "WFSCHWARZ2 1 2", "WFPCG1"}) {
        auto publish = [&](const std::string& identity, int cursor, const std::string& field) {
            const auto data = tag + " " + identity + " " + std::to_string(cursor) + "\n" +
                              field + " \n0 0 \n0 0 \n";
            write(work.root / sha(data), data);
            write(work.root / "CURRENT", sha(data));
        };
        auto check = [&] { generation(work.root, tag + " " + digest, 2, report, 2); };
        publish(digest, 2, "1.25 1.75");
        check();
        // Publish a self-consistent new generation while keeping the original receipt.
        publish(std::string(64, 'f'), 2, "1.25 1.75");
        rejects(check);
        publish(digest, 1, "1.25 1.75");
        rejects(check);
        publish(digest, 2, "1.25 1.5");
        rejects(check);
        if (tag == "WFAMG1") {
            auto reset = report;
            reset["iterations"] = 0;
            publish(digest, 0, "1.25 1.75");
            generation(work.root, tag + " " + digest, 2, reset, 0);
            rejects([&] { generation(work.root, tag + " " + digest, 2, reset, 2, 1); });
        }
    }
}

void convergence() {
    const Json done{{"converged", true}}, paused{{"converged", false}};
    const Fixture ramp("ramp"), constant("constant");
    Values initial;
    for (const auto& v : ramp.ref.rhs) initial.push_back(double(v));
    check_convergence(paused, initial, ramp.ref.scale());
    rejects([&] { check_convergence(done, initial, ramp.ref.scale()); });
    check_convergence(done, Values(11), constant.ref.scale());
    rejects([&] { check_convergence(paused, Values(11), constant.ref.scale()); });

    // Free node 1 on the anchored uniform line: the pointwise gate alone passes.
    Values field(41);
    for (int i = 1; i <= 40; ++i) field[i] = (i*7%19 - 9)/8.0;
    auto apply = [&] {
        Values result;
        for (int i = 1; i <= 40; ++i)
            result.push_back(field[i]-field[i-1] + (i < 40 ? field[i]-field[i+1] : 0));
        return result;
    };
    const auto rhs = apply();
    field[1] += 5e-9;
    auto residual = apply();
    for (size_t i = 0; i < rhs.size(); ++i) residual[i] -= rhs[i];
    rejects([&] { check_convergence(done, residual, l2(rhs)); });
}

void publications() {
    Workspace work;
    const std::string header = "WFSCHWARZ1 3 " + sha("constant") + " 0";
    const auto payload = header + "\n0\n0\n0\n";
    const auto original = sha(payload);
    for (auto name : {"split", "whole"}) {
        const auto dir = work.root / name;
        fs::create_directory(dir);
        auto publish = [&](const std::string& bytes) {
            write(dir / sha(bytes), bytes);
            write(dir / "CURRENT", sha(bytes));
        };
        publish(payload);
        check_publication(dir, original);
        publish(header + "\n0.0\n0\n0\n");
        require(decode(dir, header, 1).field == Values{0}, "equivalent decimal");
        rejects([&] { check_publication(dir, original); });
        write(dir / "CURRENT", original);
        write(dir / original, payload + " ");
        rejects([&] { check_publication(dir, original); });
    }
}

void receipt_keys() {
    rejects([] { parse_receipt(R"({"backend":"cuda","backend":"cpu"})"); });
    rejects([] { parse_receipt(R"({"backend":"cuda","\u0062ackend":"cpu"})"); });
    rejects([] { parse_receipt(R"({"data":[{"key":0,"k\u0065y":1}]})"); });
    rejects([] { parse_receipt(R"({"\u00e9":1,"e\u0301":2})"); });
    const auto valid = parse_receipt(R"({"a":[{"key":1},{"\u006bey":2}],"key":"\u00e9"})");
    require(valid.at("a").at(1).at("key") == 2 && valid.at("key") == "é", "receipt key scopes");
}

void tile_phase() {
    TilePhase reference;
    reference.observe(14, 1.25);
    reference.observe(30, -0.75);
    reference.observe(6, 0); // Zero phase weight.
    Values levels;
    for (int i = -6; i < 2; ++i) levels.push_back(i + 0.25);
    reference.check(0.25, levels);
    for (auto& v : levels) v += 0.125;
    rejects([&] { reference.check(0.375, levels); });
    rejects([&] { reference.check(0.25, levels); });
}

void tile_readers() {
    const Json shape = {9, 9, 128};
    Json field{{"shape", shape}, {"dtype", "float64"}, {"data", Values(tile_nodes, 1)}};
    Json stored{{"shape", shape}, {"dtype", "bool"}, {"data", std::vector<bool>(tile_nodes, true)}};
    Json observed = field, mask = stored;
    constexpr int hole = (1*9+1)*128 + 59;
    mask["data"][hole] = false;
    observed["data"][hole] = nullptr;
    auto check = [&] { check_views(field, stored, observed, mask); };
    check();
    for (auto view : {&field, &stored, &observed, &mask}) {
        const auto original = *view;
        (*view)["shape"] = {9, 128};
        rejects(check);
        (*view)["shape"] = shape;
        (*view)["dtype"] = view == &field || view == &observed ? "float32" : "uint8";
        rejects(check);
        *view = original;
    }
    observed["data"][0] = 0;
    rejects(check);
    observed["data"][0] = 1;
    mask = stored;
    rejects(check);
}

void tile_reports() {
    const char* key = "000-000-000|000-000-001";
    const Json pair{{"nodes", 2592}, {"p95_abs_dW", 0.002}, {"over_half_winding", 0}};
    const Json seams{{"pairs", {{key, pair}}}, {"worst_p95_abs_dW", 0.002}};
    check_seams(seams, 0.002, 2592, 0.0018);
    auto extra = seams;
    extra["pairs"]["extra"] = pair;
    rejects([&] { check_seams(extra, 0.002, 2592, 0.0018); });
    auto changed = seams;
    changed["worst_p95_abs_dW"] = 0.003;
    rejects([&] { check_seams(seams, 0.003, 2592, 0.0018); });
    for (double worst : {0.002, 0.003})
        rejects([&] { check_seams(changed, worst, 2592, 0.0018); });

    const Json before{{"signs", {1,-1}}, {"seams", seams}, {"observed_nodes", 10367},
                      {"stored_nodes", 10368}, {"geometry", {{"sheet_step", 1}}},
                      {"payloads", {{"observed.npy", "original"}}},
                      {"coefficients", {0.25,0.01,0,0,-0.25,-0.01,0,0}},
                      {"levels", {0.25,1.25}}, {"phase_offset", 0.25}};
    auto after = before;
    after["phase_offset"] = 0.250000001;
    compare_tiles(before, after);
    changed = seams;
    changed["pairs"][key]["nodes"] = 2591;
    for (auto [name, value] : std::vector<std::pair<std::string, Json>>{
             {"signs", {1,1}}, {"seams", changed}, {"observed_nodes", 10368}, {"stored_nodes", 10367},
             {"geometry", {{"sheet_step", 2}}}, {"payloads", {{"observed.npy", "shifted"}}},
             {"coefficients", {0.25,0,0,0,-0.25,-0.01,0,0}}, {"coefficients", {0,0.01,0,0,-0.25,-0.01,0,0}},
             {"levels", {0.25}}, {"levels", {0.25,NAN}}, {"phase_offset", INFINITY}}) {
        after = before;
        after[name] = value;
        rejects([&] { compare_tiles(before, after); });
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 3) {
        const auto original = parse_receipt(read(argv[1]));
        require(original.is_array() && original.size() == cases.size() && original == parse_receipt(read(argv[2])),
                "historical fixture comparison failed");
        for (size_t i = 0; i < cases.size(); ++i) {
            const Fixture fixture(cases[i]);
            const auto& row = original.at(i);
            require(row.at("case") == cases[i] && row.at("input_sha256") == sha(fixture.rows) &&
                    row.at("manifest_sha256") == sha(fixture.manifest) && row.at("frozen") == "PASS" &&
                    row.at("status") == "NOT_RUN" && row.at("checks") == Json::object() &&
                    row.at("max_native_vs_core").is_null() && row.at("worst_native_vs_core_zyx").is_null(),
                    "invalid frozen fixture receipt");
        }
        return 0;
    }
    require(argc == 1, "usage: oracle_test [historical.json current.json]");
    comparisons();
    checkpoints();
    solver_identity();
    final_generation();
    convergence();
    publications();
    receipt_keys();
    tile_phase();
    tile_readers();
    tile_reports();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
