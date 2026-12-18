// Paired time to an independently verified solution of the frozen Schwarz cases.
#include "paired.hpp"
#include <boost/multiprecision/cpp_int.hpp>

using namespace bench;
using Q = boost::multiprecision::cpp_rational;
using Field = std::array<Q, 12>;

double norm(const Field& values) {
    Q total = 0;
    for (const auto& v : values) total += v * v;
    return std::sqrt(double(total));
}

struct Oracle {
    bool coupled;
    Field exact{}, rhs{};
    double tolerance;

    // Assemble the free residual directly from physical edges, independently of WFROWS1.
    Field residual(const Field& field, Q& energy) const {
        Field r{};
        auto edge = [&](int i, int j, Q weight, Q target) {
            Q diff = target - (field[j] - field[i]);
            r[i] -= weight * diff;
            r[j] += weight * diff;
            energy += weight * diff * diff;
        };
        for (int i = 0; i < 12; ++i) {
            int x = i % 3, y = i / 3 % 2, z = i / 6;
            int w = 1 + x + 2 * y + z;
            if (x < 2) edge(i, i + 1, w + .5, .5);
            if (!y) edge(i, i + 3, w + 1, -1.5);
            if (!z) edge(i, i + 6, w + .5, 3.75);
        }
        if (coupled) {
            edge(1, 10, 2.5, 0);
            edge(4, 6, 2.5, 0);
            edge(1, 10, 2.5, 0);
            r[11] = 0;
        }
        r[0] = 0;
        return r;
    }

    Oracle(const Path& manifest, const Path& input, bool paired_edges) : coupled(paired_edges) {
        require(digest(manifest) == (coupled ?
            "c0506a123408f17b687a763de9b35c08eae5d44dbb1b50bfe2b2ac02d58842cc" :
            "e9eb984394a137de0fdb8f885eefb6b0d1fa6bd2b07dfdd888fbe78a5d7b39f3"), "oracle manifest drift");
        auto frozen = load(manifest);
        require(frozen.at("prepared_sha256") == digest(input), "prepared input drift");
        tolerance = frozen.at("field_atol");
        Field initial{};
        initial[0] = 1.25;
        if (coupled) initial[11] = -1.75;
        for (size_t i = 0; i < exact.size(); ++i)
            exact[i] = Q(frozen.at("exact_field").at(i).get<std::string>());
        Q energy = 0;
        require(exact[0] == initial[0] && (!coupled || exact[11] == initial[11]) &&
                residual(exact, energy) == Field{}, "invalid exact reference");
        rhs = residual(initial, energy);
    }

    Json compare(const Json& values) const {
        require(values.is_array() && values.size() == 12, "shape mismatch");
        Field field{}, errors{};
        int violations = 0;
        for (int i = 0; i < 12; ++i) {
            require(values[i].is_number(), "invalid field");
            field[i] = Q(values[i].get<double>());
            errors[i] = abs(field[i] - exact[i]);
            violations += errors[i] > tolerance;
        }
        require(!errors[0] && (!coupled || !errors[11]), "hard anchor differs");
        auto worst = std::max_element(errors.begin(), errors.end()) - errors.begin();
        std::sort(errors.begin(), errors.end());
        Q energy = 0;
        double defect = norm(residual(field, energy)), relative = defect / norm(rhs);
        return {{"status", !violations && relative <= 1e-12 ? "PASS" : "FAIL"},
                {"support", {{"union", 12}, {"lost", 0}, {"gained", 0}}},
                {"max", double(errors.back())}, {"worst_zyx", {worst / 6, worst / 3 % 2, worst % 3}},
                {"rms", norm(errors) / std::sqrt(12.)}, {"p50", double(errors[5])},
                {"p95", double(errors.back())}, {"p99", double(errors.back())},
                {"out_of_range", violations}, {"residual_norm", defect}, {"relative_residual", relative},
                {"energy", double(energy)}};
    }
};

void run_case(const Path& exe, const Path& root, std::string name, int width, const Path& harness) {
    auto fixtures = fs::canonical("tests/fixtures/oracle");
    auto source = fixtures / (name + ".rows"), manifest = fixtures / (name + ".json");
    Oracle oracle(manifest, source, name == "coupled");
    mkdir_new(root);
    auto info = host();
    info["timing"] = "native solve including publication, reload and in-process rational comparison, ns";
    Json spec{{"case", name}, {"warmups", 2}, {"pairs", 10}, {"seed", 723}, {"block_size", width},
              {"factor", 2}, {"budget", 512}, {"binary_sha256", digest(exe)}, {"input_sha256", digest(source)},
              {"harness_sha256", digest(harness)}, {"paired_sha256", digest("benchmarks/paired.hpp")},
              {"oracle_sha256", digest("benchmarks/coarse.cpp")}, {"manifest_sha256", digest(manifest)},
              {"host", info}, {"bootstrap_replicates", replicates}};
    publish(root / "protocol.json", spec);
    auto records = Json::array();
    for (auto& arm : schedule(spec)) {
        auto folder = root / arm.name();
        mkdir_new(folder);
        Strings cmd{exe, "--block-size", std::to_string(width)};
        bool candidate = arm.role == "candidate";
        if (candidate) cmd.insert(cmd.end(), {"--coarse-factor", "2"});
        cmd.insert(cmd.end(), {"solve", source, "session", "512"});
        auto row = arm.record();
        row["run"] = timed(cmd, folder, "solve", 60);
        auto start = Clock::now();
        require(row["run"]["returncode"] == 0 && row["run"]["timeout"] == false, "failed solve");
        auto receipt = load(folder / "solve.stdout");
        require(receipt.at("converged") == true && receipt.at("block_size") == width &&
                (candidate ? receipt.at("coarse_factor") == 2 : !receipt.contains("coarse_factor")),
                "unexpected method or convergence");
        auto check = oracle.compare(receipt.at("field"));
        require(check["status"] == "PASS", "independent verification failed");
        check["elapsed_ns"] = elapsed(start);
        row["check"] = check;
        row["receipt"] = receipt;
        records.push_back(row);
    }
    require(spec.at("binary_sha256") == digest(exe) && spec.at("input_sha256") == digest(source) &&
            spec.at("manifest_sha256") == digest(manifest), "input or executable changed");
    publish(root / "samples.json", records);
    auto report = summarize(spec, records);
    publish(root / "report.json", report);
    std::cout << name << ' ' << report.at("status").get<std::string>() << ' ' << report.at("metrics").at("q") << '\n';
}

#ifndef BENCH_TEST
int main(int argc, char** argv) try {
    require(argc == 3, "coarse BINARY NEW_FOLDER");
    auto exe = fs::canonical(argv[1]), root = fs::absolute(argv[2]);
    mkdir_new(root);
    run_case(exe, root / "ramp", "ramp", 5, argv[0]);
    run_case(exe, root / "coupled", "coupled", 4, argv[0]);
} catch (const std::exception& e) {
    return fail(e);
}
#endif
