#pragma once

#include "common.hpp"

#include <array>
#include <boost/multiprecision/cpp_int.hpp>

namespace oracle {
using Q = boost::multiprecision::cpp_rational;
using Vector = std::vector<Q>;
using Matrix = std::vector<Vector>;
using Index = std::array<int, 3>;
constexpr double rtol = 1e-12;
inline const Args cases{"ramp", "coupled", "constant"};

struct Row {
    double weight, target;
    int first, second, sign;
};
struct Problem {
    Index shape{2, 2, 3}, spacing{2, 3, 5};
    std::array<double, 3> gradient{0.25, -0.5, 0.75};
    std::vector<std::pair<int, double>> anchors{{0, 1.25}};
    std::vector<std::pair<int, int>> pairs;
    int size() const;
    Index point(int i) const;
    Vector initial() const;
    std::vector<Row> rows() const;
    std::string prepared(bool canonical = false) const;
};

void eliminate(Matrix& aug);
struct Exact {
    Vector field, rhs;
    std::vector<int> free;
    Matrix matrix;
    Q inverse_norm{};
    explicit Exact(const Problem& p);
    Vector residual(const Vector& values) const;
    double scale() const;
};
struct Fixture {
    Problem problem;
    Exact ref;
    std::string rows, manifest;
    double atol;
    explicit Fixture(const std::string& name);
    Json compare(const Values& values, Index shape, const std::string& units, const Json& mask) const;
    Json compare(const Json& values) const;
};
Checkpoint saved(const fs::path& dir, const std::string& identity, const Problem& p,
                 const Json& cursor, int budget);
Q max_error(const Json& values, const Vector& expected);
} // namespace oracle
