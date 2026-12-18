// CPU V-cycle reference for the dyadic graphs of amg_oracle.py.
// The historical installed-Core comparison remains a separate qualification check.
#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>

namespace {
using namespace oracle;
using Shape = std::array<int, 3>;
using Sparse = std::vector<std::map<int, double>>;
using Indices = std::vector<int>;

Values product(const Sparse& a, const Values& x) {
    Values result(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        for (auto [j, value] : a[i]) result[i] += value * x[j];
    return result;
}

Values subtract(Values a, const Values& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
    return a;
}

Sparse project(const Sparse& a, const Sparse& p, int n) {
    Sparse coarse(n);
    for (size_t i = 0; i < a.size(); ++i) {
        std::map<int, double> image;
        for (auto [j, v] : a[i])
            for (auto [k, w] : p[j]) image[k] += v*w;
        for (auto [j, v] : p[i])
            for (auto [k, w] : image) coarse[j][k] += v*w;
    }
    return coarse;
}

Indices match(const Sparse& a, int seed) {
    const int n = int(a.size());
    Sparse edges(n);
    Values threshold(n);
    for (int i = 0; i < n; ++i) {
        for (auto [j, value] : a[i]) {
            if (i == j || value >= 0) continue;
            const double strength = -value / std::sqrt(a[i].at(i) * a[j].at(j));
            threshold[i] = std::max(threshold[i], 0.25 * strength);
            edges[i][j] = strength;
        }
    }
    Indices partner(n, -1);
    auto choose = [&](int i, bool join) {
        double best = -1;
        int choice = -1;
        for (auto [j, strength] : edges[i]) {
            if (strength < threshold[i] || (partner[j] >= 0) != join) continue;
            const auto hash = std::min(i, j)*2654435761LL + std::max(i, j)*97531LL + seed*7919;
            const double score = join ? strength : strength * (1 + (hash % 1000003)*(0.1/1000003));
            if (score >= best) {
                best = score;
                choice = j;
            }
        }
        return choice;
    };
    for (int pass = 0; pass < 6; ++pass) {
        Indices choice(n, -1);
        for (int i = 0; i < n; ++i)
            if (partner[i] < 0) choice[i] = choose(i, false);
        for (int i = 0; i < n; ++i)
            if (choice[i] >= 0 && choice[choice[i]] == i) partner[i] = choice[i];
    }
    Indices group(n);
    std::map<int, int> ids;
    for (int i = 0; i < n; ++i) {
        int j = partner[i] >= 0 ? i : choose(i, true);
        group[i] = j < 0 ? i : std::min(j, partner[j]);
        ids[group[i]] = 0;
    }
    int next = 0;
    for (auto& [root, id] : ids) id = next++;
    for (int& id : group) id = ids.at(id);
    return group;
}

Indices aggregate(const Sparse& a, int depth) {
    Sparse reduced = a;
    Indices group(a.size());
    std::iota(group.begin(), group.end(), 0);
    for (int pass = 0; pass < 3; ++pass) {
        const auto step = match(reduced, depth*10 + pass);
        for (int& id : group) id = step[id];
        if (pass < 2) {
            Sparse p(step.size());
            for (size_t i = 0; i < step.size(); ++i) p[i][step[i]] = 1;
            reduced = project(reduced, p, *std::max_element(step.begin(), step.end()) + 1);
        }
    }
    return group;
}

std::pair<double, double> bounds(const Sparse& a, const Values& scale) {
    // CPU Torch uniform float64 uses the low 53 bits of two MT19937 words.
    std::mt19937 rng(0);
    Values x(a.size());
    double limit = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const uint64_t hi = rng();
        x[i] = 0.5 + (((hi << 32) | rng()) & ((1ULL << 53) - 1))*0x1p-53;
        double sum = 0;
        for (auto [j, value] : a[i]) sum += std::abs(value);
        limit = std::max(limit, scale[i]*sum);
    }
    double omega = 0, estimate = 0;
    for (int step = 1; step <= 40; ++step) {
        auto y = product(a, x);
        for (size_t i = 0; i < x.size(); ++i) y[i] *= scale[i];
        const double length = l2(y);
        estimate = length / l2(x);
        if (step == 20) omega = (4.0 / 3) / estimate;
        for (size_t i = 0; i < x.size(); ++i) x[i] = y[i] / length;
    }
    return {omega, std::min(limit, 1.3*estimate)};
}

Values direct(const Sparse& a, const Values& b) {
    const auto n = b.size();
    std::vector<std::vector<long double>> rows(n, std::vector<long double>(n+1));
    for (size_t i = 0; i < n; ++i) {
        for (auto [j, value] : a[i]) {
            rows[i][j] += value/2;
            rows[j][i] += value/2;
        }
        rows[i][n] = b[i];
    }
    for (size_t i = 0; i < n; ++i) {
        const auto pivot = rows[i][i];
        require(pivot > 0, "invalid coarse system");
        for (size_t k = i; k <= n; ++k) rows[i][k] /= pivot;
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const auto c = rows[j][i];
            for (size_t k = i; k <= n; ++k) rows[j][k] -= c*rows[i][k];
        }
    }
    Values x(n);
    for (size_t i = 0; i < n; ++i) x[i] = double(rows[i][n]);
    return x;
}

Values cycle(const Sparse& a, const Values& b, int& levels) {
    const int depth = levels++;
    if (a.size() <= 64) return direct(a, b);
    const auto group = aggregate(a, depth);
    const int n = *std::max_element(group.begin(), group.end()) + 1;
    require(levels < 12 && n <= 0.9*a.size(), "insufficient coarsening");
    Values scale(a.size());
    for (size_t i = 0; i < a.size(); ++i) scale[i] = 1 / a[i].at(i);
    const auto [omega, upper] = bounds(a, scale);
    Sparse p(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        auto& row = p[i];
        for (auto [j, v] : a[i]) row[group[j]] += v;
        double maximum = 0, before = 0, after = 0;
        for (auto& [j, v] : row) {
            v = (j == group[i]) - v*(omega*scale[i]);
            maximum = std::max(maximum, std::abs(v));
            before += v;
        }
        std::erase_if(row, [maximum](auto entry) { return std::abs(entry.second) < 0.2*maximum; });
        for (auto [j, v] : row) after += v;
        if (after != 0)
            for (auto& [j, v] : row) v *= before / after;
    }
    auto smooth = [&](Values x) {
        const double theta = (upper + upper/30)/2, delta = (upper - upper/30)/2;
        const double sigma = theta/delta, rho = 1/sigma, next = 1/(2*sigma-rho);
        auto r = subtract(b, product(a, x));
        Values step(x.size());
        for (size_t i = 0; i < x.size(); ++i) step[i] = scale[i]*r[i]/theta;
        r = subtract(r, product(a, step));
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += step[i] + next*rho*step[i] + (2*next/delta)*scale[i]*r[i];
        return x;
    };
    auto x = smooth(Values(a.size()));
    const auto residual = subtract(b, product(a, x));
    Values restricted(n);
    for (size_t i = 0; i < a.size(); ++i)
        for (auto [j, v] : p[i]) restricted[j] += v * residual[i];
    const auto correction = product(p, cycle(project(a, p, n), restricted, levels));
    for (size_t i = 0; i < a.size(); ++i) x[i] += correction[i];
    return smooth(x);
}

Json probe(const std::string& exe, Shape shape, bool weighted, bool vectors) {
    const auto [nz, ny, nx] = shape;
    const int n = nz*ny*nx;
    Indices free(n, -1);
    Values expected(n), unknown;
    std::ostringstream source, canonical;
    canonical << std::setprecision(17);
    int count = 0;
    for (int i = 0; i < n; ++i) {
        expected[i] = ((i*7)%19 - 9)/8.0;
        if (i == 0 || (weighted && i%29 == 17)) {
            source << i << ' ' << Json(expected[i]) << '\n';
            canonical << i << ' ' << expected[i] << '\n';
        } else {
            free[i] = int(unknown.size());
            unknown.push_back(expected[i]);
        }
    }
    auto edge = [&](int i, int j, double weight) {
        const double target = expected[j] - expected[i];
        source << Json(weight) << ' ' << Json(target);
        canonical << weight << ' ' << target;
        for (auto* stream : {&source, &canonical}) *stream << " 2 " << i << " -1 " << j << " 1\n";
        ++count;
    };
    auto weight = [&](int i, int j) { return weighted ? 1 + (i%7 + j%7)/16.0 : 1; };
    for (int d = 0; d < 3; ++d) {
        const int stride = Shape{ny*nx, nx, 1}[d];
        for (int k = 0; k+1 < shape[d]; ++k)
            for (int i = 0; i < n; ++i)
                if (i / stride % shape[d] == k) edge(i, i+stride, weight(i, i+stride));
    }
    if (weighted)
        for (int i = 1; i < n/2; i += 17) edge(i, n-1-i, 2);
    std::ostringstream header;
    header << "WFROWS1 " << nz << ' ' << ny << ' ' << nx << ' ' << n-unknown.size() << ' '
           << count << '\n';
    const auto rows = header.str() + source.str();
    const auto identity = sha(header.str() + canonical.str());
    // Assemble a graph Laplacian from node neighbours, independently of the row stream.
    Sparse a(unknown.size());
    for (int i = 0; i < n; ++i) {
        if (free[i] < 0) continue;
        auto neighbour = [&](int j, double v) {
            a[free[i]][free[i]] += v;
            if (free[j] >= 0) a[free[i]][free[j]] -= v;
        };
        int stride = 1;
        for (int d = 2; d >= 0; --d) {
            int k = i / stride % shape[d];
            if (k > 0) neighbour(i-stride, weight(i, i-stride));
            if (k+1 < shape[d]) neighbour(i+stride, weight(i, i+stride));
            stride *= shape[d];
        }
        const int low = std::min(i, n-1-i);
        if (weighted && low < n/2 && low%17 == 1) neighbour(n-1-i, 2);
    }
    const auto rhs = product(a, unknown);
    int levels = 0;
    const auto direction = cycle(a, rhs, levels);
    Workspace work;
    write(work.root / "graph.rows", rows);
    auto invoke = [&](std::string action, std::string budget) {
        auto report = work.invoke({exe, "--amg", action, "graph.rows", "session", budget});
        require(read(work.root / "graph.rows") == rows, "input changed");
        check_solver(report, "amg-pcg", identity, n, count);
        require(report.at("amg_levels") == levels, "wrong AMG hierarchy");
        return report;
    };
    const auto start = invoke("solve", "0");
    require(start.at("iterations") == 0, "wrong initial cursor");
    const auto state = generation(work.root / "session", "WFAMG1 " + identity, n, start, 0);
    const double scale = l2(rhs);
    check_convergence(start, rhs, scale);
    double direction_error = 0, field_error = 0;
    for (int i = 0; i < n; ++i) {
        const int j = free[i];
        require(state.field[i] == (j < 0 ? expected[i] : 0), "wrong initial field");
        require(state.residual[i] == (j < 0 ? 0 : rhs[j]), "wrong initial residual");
        const double error = std::abs(state.direction[i] - (j < 0 ? 0 : direction[j]));
        require(error <= 1e-10, "AMG direction differs: node " + std::to_string(i));
        direction_error = std::max(direction_error, error);
    }
    const auto result = invoke("resume", "128");
    require(result.at("converged") == true, "failed to converge");
    const auto final = generation(work.root / "session", "WFAMG1 " + identity, n, result, 128,
                                  start.at("converged") == true ? 0 : 1);
    for (int i = 0; i < n; ++i) {
        if (free[i] < 0)
            require(!final.residual[i] && !final.direction[i], "invalid AMG checkpoint anchor");
        else unknown[free[i]] = final.field[i];
        const double error = std::abs(final.field[i] - expected[i]);
        require(error <= (free[i] < 0 ? 0 : 1e-8), "AMG field differs");
        field_error = std::max(field_error, error);
    }
    // The persisted PCG residual belongs to the recurrence, not the final field.
    check_convergence(result, subtract(rhs, product(a, unknown)), scale);
    Json output{{"shape", shape}, {"weighted_pairs", weighted}, {"levels", levels},
                {"iterations", result.at("iterations")}, {"direction_max_error", direction_error},
                {"field_max_error", field_error}};
    if (vectors) {
        output["initial"] = state.field;
        output["residual"] = state.residual;
        output["direction"] = state.direction;
        output["field"] = final.field;
    }
    return output;
}
} // namespace

int main(int argc, char** argv) try {
    using namespace oracle;
    const bool vectors = argc == 3 && std::string(argv[2]) == "--vectors";
    require(argc == 2 || vectors, "usage: amg_oracle binary [--vectors]");
    const auto exe = fs::canonical(argv[1]).string();
    Json results = Json::array();
    for (Shape shape : std::vector<Shape>{{1,1,41}, {1,1,129}, {5,9,11}, {8,9,13}, {16,16,16}, {16,16,32}})
        for (bool weighted : {false, true}) results.push_back(probe(exe, shape, weighted, vectors));
    const Json output{{"binary_sha256", sha(read(exe))}, {"cases", results}, {"status", "PASS"},
                      {"reference", "independent C++ V-cycle"}};
    std::cout << output.dump() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
