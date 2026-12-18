#include "exact.hpp"

#include <algorithm>
#include <iostream>
#include <numeric>

namespace {
using namespace oracle;

void blocks(const Exact& ref, Vector& field, int width) {
    for (int start = 0; start < int(field.size()); start += width) {
        std::vector<size_t> inside;
        for (size_t i = 0; i < ref.free.size(); ++i)
            if (ref.free[i] >= start && ref.free[i] < start + width) inside.push_back(i);
        Matrix system;
        for (size_t i : inside) {
            Q rhs = ref.rhs[i];
            Vector row;
            for (size_t j = 0; j < ref.free.size(); ++j) {
                if (ref.free[j] >= start && ref.free[j] < start + width) row.push_back(ref.matrix[i][j]);
                else rhs -= ref.matrix[i][j] * field[ref.free[j]];
            }
            row.push_back(rhs);
            system.push_back(std::move(row));
        }
        eliminate(system);
        for (size_t i = 0; i < inside.size(); ++i)
            field[ref.free[inside[i]]] = system[i].back();
    }
}

Q dot(const Vector& x, const Vector& y) {
    return std::inner_product(x.begin(), x.end(), y.begin(), Q(0));
}

// Evaluate the tensor hats on the free nodes, including truncated end intervals.
void coarse(const Problem& p, const Exact& ref, Vector& field, int factor) {
    Matrix basis;
    for (int i = 0; i < p.size(); ++i) {
        auto knot = p.point(i);
        bool selected = true;
        for (int d = 0; d < 3; ++d)
            if (knot[d] % factor && knot[d] != p.shape[d] - 1) selected = false;
        if (!selected) continue;
        Vector column;
        for (int node : ref.free) {
            const auto point = p.point(node);
            Q value = 1;
            for (int d = 0; d < 3; ++d) {
                const int k = knot[d], x = point[d];
                if (x == k) continue;
                const int edge = x < k ? ((k - 1) / factor) * factor : std::min(k + factor, p.shape[d] - 1);
                value *= std::max(Q(0), Q(edge - x) / (edge - k));
            }
            column.push_back(value);
        }
        if (dot(column, column) != 0) basis.push_back(std::move(column));
    }
    const auto residual = ref.residual(field);
    Matrix images, system;
    for (const auto& column : basis) {
        Vector image;
        for (const auto& row : ref.matrix) image.push_back(dot(row, column));
        images.push_back(std::move(image));
    }
    for (const auto& column : basis) {
        Vector row;
        for (const auto& image : images) row.push_back(dot(column, image));
        row.push_back(dot(column, residual));
        system.push_back(std::move(row));
    }
    eliminate(system);
    for (size_t i = 0; i < basis.size(); ++i)
        for (size_t j = 0; j < ref.free.size(); ++j)
            field[ref.free[j]] += basis[i][j] * system[i].back();
}

std::string check_schwarz(const fs::path& dir, const Json& report, const Problem& p,
                          int width, int factor, int budget, double scale) {
    const auto identity = sha(p.prepared(true));
    const auto rows = p.rows();
    check_solver(report, "multiplicative-schwarz", identity, p.size(), rows.size());
    const Json expected = factor ? Json(factor) : Json(nullptr);
    require(report.at("block_size") == width && report.at("blocks") == (p.size()+width-1)/width &&
            report.value("coarse_factor", Json(nullptr)) == expected, "Schwarz partition mismatch");
    std::string tag = factor ? "WFSCHWARZ2 " : "WFSCHWARZ1 ";
    tag += std::to_string(width);
    if (factor) tag += " " + std::to_string(factor);
    const auto state = generation(dir, tag + " " + identity, p.size(), report, budget);
    if (report.at("iterations") == 0)
        require(max_error(state.field, p.initial()) == 0, "wrong initial Schwarz field");
    // Schwarz publishes a fresh residual and Jacobi direction at every sweep.
    Values residual(p.size()), diagonal(p.size());
    for (auto [weight, target, i, j, sign] : rows) {
        const double flux = weight * (target - sign * (state.field[i] - state.field[j]));
        residual[i] += sign * flux;
        residual[j] -= sign * flux;
        diagonal[i] += weight;
        diagonal[j] += weight;
    }
    for (auto [i, value] : p.anchors) {
        require(state.field[i] == value, "invalid checkpoint anchor");
        residual[i] = 0;
    }
    for (int i = 0; i < p.size(); ++i)
        require(state.residual[i] == residual[i] && state.direction[i] == residual[i]/diagonal[i],
                "invalid Schwarz checkpoint vectors");
    check_convergence(report, residual, scale);
    return sha(state.payload);
}

Json run(const std::string& exe, const std::string& name, int width, int factor) {
    Workspace work;
    const Fixture f(name);
    write(work.root / "input.rows", f.rows);
    int split_cursor = 0;
    const double scale = f.ref.scale();
    auto invoke = [&](std::string action, std::string dir, int count = -1) {
        Args args{exe, "--block-size", std::to_string(width)};
        if (factor) args.insert(args.end(), {"--coarse-factor", std::to_string(factor)});
        args.insert(args.end(), {action, "input.rows", dir});
        if (count >= 0) args.push_back(std::to_string(count));
        auto report = work.invoke(args);
        require(read(work.root / "input.rows") == f.rows, "input changed");
        const int limit = (dir == "split" ? split_cursor : 0) + std::max(count, 0);
        auto digest = check_schwarz(work.root / dir, report, f.problem, width, factor, limit, scale);
        if (name == "constant") require(report.at("iterations") == 0, "unexpected constant sweep");
        if (dir == "split") split_cursor = report.at("iterations").get<int>();
        return std::pair{std::move(report), std::move(digest)};
    };
    auto field = f.problem.initial();
    auto report = invoke("solve", "split", 0).first;
    Values steps;
    while (steps.size() < 4 && !report.at("converged").get<bool>()) {
        if (factor) coarse(f.problem, f.ref, field, factor);
        blocks(f.ref, field, width);
        const auto prior = number(report.at("energy"));
        report = invoke("resume", "split", 1).first;
        require(number(report.at("energy")) <= prior, "increased energy");
        const Q error = max_error(report.at("field"), field);
        require(error <= Q(f.atol), "restricted dense solution differs");
        steps.push_back(double(error));
    }
    write(work.root / "split/.stage", "incomplete");
    std::string whole = "whole";
    auto published = invoke("resume", "split", 256 - int(steps.size()));
    require(published == invoke("solve", whole, 256), "initial sweep budget changed result");
    if (!published.first.at("converged").get<bool>()) {
        require(published.first.at("iterations") == 256, "incomplete pause cursor");
        published = invoke("resume", "split", 256);
        whole = "long";
        require(published == invoke("solve", whole, 512), "extended sweep budget changed result");
    }
    const auto& [final, pointer] = published;
    auto unchanged = [&] {
        check_publication(work.root / "split", pointer);
        check_publication(work.root / whole, pointer);
    };
    unchanged();
    const auto verified = invoke("verify", "split");
    unchanged();
    require(published == verified, "restart changed result");
    const Json expected_factor = factor ? Json(factor) : Json(nullptr);
    require(final.at("converged") == true, "incomplete Schwarz solve");
    auto result = f.compare(final.at("field"));
    require(result.at("status") == "PASS", "global residual or field failed");
    result.update({{"case", name}, {"width", width}, {"factor", expected_factor},
                   {"sweeps", final.at("iterations")}, {"first_sweep_errors", steps},
                   {"generation", pointer}});
    return result;
}

double interior(const std::string& exe, Json* transfer) {
    Workspace work;
    Problem p;
    p.shape = {3, 3, 5};
    p.anchors.emplace_back(44, -1.75);
    p.pairs = {{1, 43}, {6, 30}};
    const Exact ref(p);
    auto field = p.initial();
    coarse(p, ref, field, 3);
    blocks(ref, field, 1);
    const auto rows = p.prepared();
    write(work.root / "grid.rows", rows);
    const auto report = work.invoke({exe, "--spill-rows", "--workers", "4", "--coarse-factor", "3",
                                     "--block-size", "1", "solve", "grid.rows", "out", "1"});
    require(read(work.root / "grid.rows") == rows, "input changed");
    check_schwarz(work.root / "out", report, p, 1, 3, 1, ref.scale());
    require(report.at("iterations") == 1, "expected one interior sweep");
    const auto error = max_error(report.at("field"), field);
    require(error < Q(1) / 100000000000LL, "trilinear projection differs");
    if (transfer) {
        auto values = [](const Vector& v) {
            Values out;
            for (const auto& q : v) out.push_back(double(q));
            return out;
        };
        Json matrix = Json::array();
        for (const auto& row : ref.matrix) matrix.push_back(values(row));
        *transfer = {{"shape", p.shape}, {"free", ref.free}, {"field", report.at("field")},
                     {"matrix", matrix}, {"rhs", values(ref.rhs)}};
    }
    return double(error);
}
} // namespace

int main(int argc, char** argv) try {
    using namespace oracle;
    const bool transfer = argc == 3 && std::string(argv[2]) == "--transfer";
    require(argc == 2 || transfer, "usage: schwarz_oracle binary [--transfer]");
    const auto exe = fs::canonical(argv[1]).string();
    Json results = Json::array();
    for (auto [name, width] : std::vector<std::pair<std::string, int>>{
             {"constant", 3}, {"ramp", 5}, {"coupled", 4}, {"coupled", 5}})
        for (int factor : {0, 2}) results.push_back(run(exe, name, width, factor));
    Json output{{"binary_sha256", sha(read(exe))}, {"cases", results}, {"status", "PASS"}};
    output["interior_sweep_error"] = interior(exe, transfer ? &output["transfer"] : nullptr);
    std::cout << output.dump() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
