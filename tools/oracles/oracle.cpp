#include "exact.hpp"

#include <algorithm>
#include <iostream>

namespace {
using namespace oracle;

Json native(const fs::path& binary, const Fixture& fixture, bool resume) {
    Workspace work;
    const auto& p = fixture.problem;
    const auto identity = sha(p.prepared(true));
    const auto input = work.root / "input.rows";
    write(input, fixture.rows);
    auto run = [&](std::string op, std::string folder, std::string count = "") {
        Args args{binary.string(), op, input.string(), (work.root / folder).string()};
        if (!count.empty()) args.push_back(count);
        const auto r = work.invoke(args);
        require(read(input) == fixture.rows, "input changed");
        check_solver(r, "jacobi-pcg", identity, p.size(), p.rows().size());
        require(r.at("reason") == (r.at("converged").get<bool>() ? "converged" : "maxiter"),
                "inconsistent native stop reason");
        return r;
    };
    auto payload = [&](std::string folder, const Json& receipt, int budget) {
        auto state = saved(work.root / folder, identity, p, receipt.at("iterations"), budget);
        require(numbers(receipt.at("field"), p.size()) == state.field,
                "checkpoint and reported field differ");
        return state.payload;
    };
    const auto solved = run("solve", "continuous", "100");
    const auto bytes = payload("continuous", solved, 100);
    auto verified = run("verify", "continuous");
    require(payload("continuous", verified, 100) == bytes, "verify changed checkpoint bytes");
    auto check = [&](const Json& result) {
        for (auto key : {"field", "iterations", "converged"})
            require(verified.at(key) == result.at(key), "restart or persisted field differs");
    };
    check(solved);
    if (resume) {
        const auto partial = run("solve", "resumed", "1");
        require(partial.at("converged") == false && partial.at("iterations") == 1,
                "expected a single, incomplete iteration");
        payload("resumed", partial, 1);
        const auto restarted = run("resume", "resumed", "99");
        check(restarted);
        require(payload("resumed", restarted, 100) == bytes, "restart changed checkpoint bytes");
        const auto resumed = run("verify", "resumed");
        check(resumed);
        require(payload("resumed", resumed, 100) == bytes, "restart changed checkpoint bytes");
        require(payload("continuous", verified, 100) == bytes, "continuous checkpoint changed");
    }
    verified["checkpoint_sha256"] = sha(bytes);
    verified["binary_sha256"] = sha(read(binary));
    verified["resumed"] = resume;
    return verified;
}

Json run_case(const std::string& name, const fs::path& binary) {
    const Fixture f(name);
    Json result{{"case", name}, {"input_sha256", sha(f.rows)}, {"manifest_sha256", sha(f.manifest)},
                {"frozen", "PASS"}, {"checks", Json::object()}, {"max_native_vs_core", nullptr},
                {"worst_native_vs_core_zyx", nullptr}, {"status", "NOT_RUN"}};
    if (binary.empty()) return result;
    const auto receipt = native(fs::canonical(binary), f, name != "constant");
    auto metrics = f.compare(receipt.at("field"));
    const double residual = number(receipt.at("relative_residual"));
    const double energy = number(receipt.at("energy")), expected = number(metrics.at("energy"));
    if (receipt.at("converged") != true || residual < 0 || residual > rtol ||
        std::abs(energy - expected) > std::max(1e-20, rtol * std::max(std::abs(energy), expected)))
        metrics["status"] = "FAIL";
    result["status"] = metrics.at("status");
    result["checks"]["native"] = {{"metrics", metrics}, {"receipt", receipt}};
    return result;
}
} // namespace

int main(int argc, char** argv) {
    using namespace oracle;
    if (argc == 3 && std::string(argv[1]) == "--compare") {
        try {
            const Fixture fixture(argv[2]);
            const auto input = parse_receipt(std::string(std::istreambuf_iterator<char>(std::cin), {}));
            require(input.at("input_sha256") == sha(fixture.rows), "prepared input drift");
            const auto metrics = fixture.compare(input.at("field"));
            std::cout << metrics.dump() << '\n';
            return metrics.at("status") != "PASS";
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
    Args selected = cases;
    fs::path binary;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--native" && i+1 < argc) binary = argv[++i];
        else if (flag == "--case" && i+1 < argc &&
                 std::find(cases.begin(), cases.end(), argv[i+1]) != cases.end()) selected = {argv[++i]};
        else {
            std::cerr << "usage: oracle [--case ramp|coupled|constant] [--native binary] | --compare case\n";
            return 2;
        }
    }
    Json output = Json::array();
    bool failed = false;
    for (const auto& name : selected) {
        try {
            output.push_back(run_case(name, binary));
        } catch (const std::exception& e) {
            output.push_back({{"case", name}, {"status", "FAIL"}, {"error", e.what()}});
        }
        failed |= output.back().at("status") == "FAIL";
    }
    std::cout << output.dump() << '\n';
    return failed;
}
