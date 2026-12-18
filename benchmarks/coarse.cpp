// Paired time to an independently verified solution of the frozen Schwarz cases.
#include "paired.hpp"
#include "exact.hpp"
#include "schwarz.hpp"

using namespace bench;

SchwarzProblem coarse_problem(const oracle::Fixture& fixture, int width) {
    const auto& p = fixture.problem;
    return {oracle::sha(p.prepared(true)), p.size(), int(p.rows().size()), width};
}

void run_case(const Path& exe, const Path& root, std::string name, int width, const Path& harness) {
    auto fixtures = fs::canonical("tests/fixtures/oracle");
    auto source = fixtures / (name + ".rows"), manifest = fixtures / (name + ".json");
    const oracle::Fixture fixture(name);
    const auto problem = coarse_problem(fixture, width);
    require(digest(manifest) == (name == "coupled" ?
        "c0506a123408f17b687a763de9b35c08eae5d44dbb1b50bfe2b2ac02d58842cc" :
        "e9eb984394a137de0fdb8f885eefb6b0d1fa6bd2b07dfdd888fbe78a5d7b39f3"), "oracle manifest drift");
    mkdir_new(root);
    auto info = host();
    info["timing"] = "native solve including publication, reload and in-process rational comparison, ns";
    Json spec{{"case", name}, {"warmups", 2}, {"pairs", 10}, {"seed", 723}, {"block_size", width},
              {"factor", 2}, {"budget", 512}, {"binary_sha256", digest(exe)}, {"input_sha256", digest(source)},
              {"problem_sha256", problem.id}, {"harness_sha256", digest(harness)}, {"paired_sha256", digest("benchmarks/paired.hpp")},
              {"oracle_sha256", digest("tools/oracles/exact.cpp")}, {"manifest_sha256", digest(manifest)},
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
        problem.validate(receipt, candidate ? 2 : 0);
        require(receipt.at("converged") == true, "unexpected convergence");
        auto check = fixture.compare(receipt.at("field"));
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
