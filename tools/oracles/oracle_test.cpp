#include "exact.hpp"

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
} // namespace

int main() try {
    comparisons();
    checkpoints();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
