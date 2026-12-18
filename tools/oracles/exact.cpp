#include "exact.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace oracle {
namespace {
Problem problem_for(const std::string& name) {
    Problem p;
    if (name == "coupled") {
        p.anchors.emplace_back(11, -1.75);
        p.pairs = {{1, 10}, {4, 6}, {1, 10}};
    } else if (name == "constant") {
        p.gradient = {};
        p.anchors = {{0, 0}};
    } else require(name == "ramp", "unknown fixture");
    return p;
}

double norm(const Vector& values) {
    Q sum = 0;
    for (const auto& v : values) sum += v * v;
    return std::sqrt(double(sum));
}
} // namespace

int Problem::size() const {
    int n = 1;
    for (int extent : shape) {
        require(extent > 0 && extent <= 64 / n, "invalid dimensions");
        n *= extent;
    }
    return n;
}

Index Problem::point(int i) const {
    return {i / shape[2] / shape[1], i / shape[2] % shape[1], i % shape[2]};
}

Vector Problem::initial() const {
    Vector values(size());
    std::vector<bool> fixed(values.size());
    for (auto [i, value] : anchors) {
        require(i >= 0 && i < size() && std::isfinite(value), "invalid anchor");
        require(!fixed[i], "conflicting anchors");
        fixed[i] = true;
        values[i] = value;
    }
    return values;
}

std::vector<Row> Problem::rows() const {
    const auto weight = [&](int i) {
        const auto [z, y, x] = point(i);
        return 1 + x + 2*y + z;
    };
    std::vector<Row> out;
    for (int i = 0; i < size(); ++i) {
        const auto coords = point(i);
        int stride = 1;
        for (int axis = 0; axis < 3; ++axis) {
            const int dim = 2 - axis;
            if (coords[dim] + 1 < shape[dim]) {
                const int j = i + stride;
                out.push_back({(weight(i) + weight(j)) / 2.0, gradient[axis] * spacing[axis],
                               i, j, -1});
            }
            stride *= shape[dim];
        }
    }
    for (auto [i, j] : pairs) {
        require(i >= 0 && i < size() && j >= 0 && j < size() && i != j, "invalid pair");
        out.push_back({2.5, 0, i, j, 1});
    }
    return out;
}

std::string Problem::prepared(bool canonical) const {
    const auto equations = rows();
    std::ostringstream out;
    out << std::setprecision(17);
    out << "WFROWS1 " << shape[0] << ' ' << shape[1] << ' ' << shape[2]
        << ' ' << anchors.size() << ' ' << equations.size() << '\n';
    // Frozen source bytes retain decimal suffixes; the problem digest uses general format.
    auto emit = [&](double v) {
        out << v;
        if (!canonical && std::trunc(v) == v) out << ".0";
    };
    for (auto [i, value] : anchors) {
        out << i << ' ';
        emit(value);
        out << '\n';
    }
    for (auto [weight, target, i, j, sign] : equations) {
        emit(weight);
        out << ' ';
        if (sign == 1) emit(target);
        else out << target;
        out << " 2 " << i << ' ' << sign << ' ' << j << ' ' << -sign << '\n';
    }
    return out.str();
}

void eliminate(Matrix& aug) {
    for (size_t i = 0; i < aug.size(); ++i) {
        const Q pivot = aug[i][i];
        require(pivot > 0, "normal matrix is not positive definite");
        for (auto& value : aug[i]) value /= pivot;
        for (size_t j = 0; j < aug.size(); ++j) {
            if (i == j || !aug[j][i]) continue;
            const Q factor = aug[j][i];
            for (size_t k = i; k < aug[j].size(); ++k) aug[j][k] -= factor * aug[i][k];
        }
    }
}

Exact::Exact(const Problem& p) : field(p.initial()) {
    for (int i = 0; i < p.size(); ++i)
        if (std::none_of(p.anchors.begin(), p.anchors.end(), [i](auto a) { return i == a.first; }))
            free.push_back(i);
    const size_t n = free.size();
    matrix.assign(n, Vector(n));
    rhs.resize(n);
    // Project each incidence row onto the free variables before forming A and b.
    for (auto [weight, target, first, second, sign] : p.rows()) {
        Vector row(n);
        const Q adjusted = Q(target) - sign * (field[first] - field[second]);
        for (size_t i = 0; i < n; ++i)
            row[i] = sign * ((free[i] == first) - (free[i] == second));
        for (size_t i = 0; i < n; ++i) {
            if (!row[i]) continue;
            const Q scale = Q(weight) * row[i];
            rhs[i] += scale * adjusted;
            for (size_t j = 0; j < n; ++j) matrix[i][j] += scale * row[j];
        }
    }
    Matrix aug = matrix;
    for (size_t i = 0; i < n; ++i) {
        aug[i].resize(2*n + 1);
        aug[i][n + i] = 1;
        aug[i].back() = rhs[i];
    }
    eliminate(aug);
    for (size_t i = 0; i < n; ++i) {
        field[free[i]] = aug[i].back();
        Q sum = 0;
        for (size_t j = n; j < 2*n; ++j) sum += abs(aug[i][j]);
        inverse_norm = std::max(inverse_norm, sum);
    }
}

Vector Exact::residual(const Vector& values) const {
    Vector out = rhs;
    for (size_t i = 0; i < free.size(); ++i)
        for (size_t j = 0; j < free.size(); ++j)
            out[i] -= matrix[i][j] * values[free[j]];
    return out;
}

double Exact::scale() const {
    double length = norm(rhs);
    return length ? length : 1;
}

Fixture::Fixture(const std::string& name)
    : problem(problem_for(name)), ref(problem), rows(problem.prepared()),
      atol(double(ref.inverse_norm) * rtol * ref.scale()) {
    Json field = Json::array();
    for (const auto& q : ref.field) field.push_back(q.str());
    const Json expected{
        {"schema", "oracle/1"}, {"prepared_sha256", sha(rows)}, {"shape_zyx", problem.shape},
        {"spacing_xyz_um", problem.spacing}, {"gradient_xyz_turns_per_um",
          name == "constant" ? Json(Index{}) : Json(problem.gradient)},
        {"anchors", problem.anchors}, {"pairs", problem.pairs}, {"units", "turns"},
        {"mask", std::vector<bool>(ref.field.size(), true)}, {"exact_field", field},
        {"solver_rtol", rtol}, {"field_atol", atol}, {"field_rtol", 0.0}};
    manifest = expected.dump(2) + "\n";
    require(read(fs::path(FIXTURES) / (name + ".json")) == manifest, name + ": oracle manifest drift");
    require(read(fs::path(FIXTURES) / (name + ".rows")) == rows, name + ": prepared input drift");
}

Json Fixture::compare(const Values& values, Index shape, const std::string& units, const Json& mask) const {
    const auto n = ref.field.size();
    require(shape == problem.shape && units == "turns" && values.size() == n, "shape or units mismatch");
    require(mask == Json(std::vector<bool>(n, true)), "full-support mask mismatch");
    for (auto [i, v] : problem.anchors) require(values[i] == v, "hard anchor differs");
    Vector field, errors;
    int violations = 0;
    for (size_t i = 0; i < n; ++i) {
        require(std::isfinite(values[i]), "invalid field");
        field.emplace_back(values[i]);
        errors.push_back(abs(field.back() - ref.field[i]));
        if (errors.back() > Q(atol)) ++violations;
    }
    const auto worst = std::max_element(errors.begin(), errors.end()) - errors.begin();
    std::sort(errors.begin(), errors.end());
    auto percentile = [&](int p) { return double(errors[(n*p - 1) / 100]); };
    const double residual = norm(ref.residual(field));
    const double relative = residual / ref.scale();
    Q energy = 0;
    for (auto [weight, target, i, j, sign] : problem.rows()) {
        const Q discrepancy = sign * (field[i] - field[j]) - Q(target);
        energy += Q(weight) * discrepancy * discrepancy;
    }
    return {{"status", !violations && relative <= rtol ? "PASS" : "FAIL"},
            {"support", {{"union", n}, {"lost", 0}, {"gained", 0}}},
            {"max", double(errors.back())}, {"worst_zyx", problem.point(worst)},
            {"rms", norm(errors) / std::sqrt(n)}, {"p50", percentile(50)},
            {"p95", percentile(95)}, {"p99", percentile(99)}, {"out_of_range", violations},
            {"residual_norm", residual}, {"relative_residual", relative}, {"energy", double(energy)}};
}

Json Fixture::compare(const Json& values) const {
    return compare(numbers(values, ref.field.size()), problem.shape, "turns",
                   std::vector<bool>(ref.field.size(), true));
}

Checkpoint saved(const fs::path& dir, const std::string& identity, const Problem& p,
                 const Json& cursor, int budget) {
    require(cursor.is_number_integer() && cursor >= 0 && cursor <= budget, "invalid iteration cursor");
    auto checkpoint = decode(dir, "WFPCG1 " + identity + " " + cursor.dump(), p.size());
    for (auto [i, v] : p.anchors)
        require(checkpoint.field[i] == v && !checkpoint.residual[i] && !checkpoint.direction[i],
                "invalid checkpoint anchor");
    return checkpoint;
}

Q max_error(const Json& values, const Vector& expected) {
    auto field = numbers(values, expected.size());
    Q error = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const Q difference = abs(Q(field[i]) - expected[i]);
        error = std::max(error, difference);
    }
    return error;
}
} // namespace oracle
