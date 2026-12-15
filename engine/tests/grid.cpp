#include "wf/grid.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
using namespace wf;

void check(bool value, const char* detail) {
    if (!value) throw std::runtime_error(detail);
}

template<class Error = std::invalid_argument, class F> void rejects(F operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("invalid operation succeeded");
}

void operators() {
    Vector weights{2, 4, 8};
    std::array<NodePair, 3> pairs{{{2, 0}, {2, 0}, {1, 1}}};
    GridOperator line({1, 1, 3}, weights, pairs, 0.5);
    weights[1] = 99;
    pairs[0] = {0, 1};
    const Vector f{0, 2, 5};
    check(line.gradient(f) == Vector{2, 3}, "line differences");
    check(line.adjoint(Vector{7, -4}) == Vector{-7, 11, -4}, "line transpose");
    check(line.diagonal() == Vector{4, 9, 7}, "duplicate and self pairs");
    check(line.matvec(f) == Vector{-11, -12, 23}, "weighted pair Laplacian");
    std::array<XYZ, 3> target{{{1, 3, 6}, {2, 4, 7}, {3, 5, 8}}};
    check(line.rhs(target, {2, 3, 4}) == Vector{-9, -21, 30}, "spacing and weight");
    GridOperator scalar({1, 1, 1}, Vector{1});
    check(scalar.gradient(Vector{7}).empty() && scalar.adjoint({}) == Vector{0},
          "singleton field");

    const GridOperator grid({2, 3, 4}, Vector(24, 2));
    Vector ramp(24);
    std::iota(ramp.begin(), ramp.end(), 0);
    auto g = grid.gradient(ramp);
    check(g.size() == 46 && g[0] == 12 && g[12] == 4 && g[28] == 1, "ZYX layout");
    Vector h(g.size());
    std::iota(h.begin(), h.end(), -16);
    const auto dual = grid.adjoint(h);
    check(std::inner_product(g.begin(), g.end(), h.begin(), 0.0) ==
          std::inner_product(ramp.begin(), ramp.end(), dual.begin(), 0.0), "adjoint identity");
    for (auto& entry : g) entry *= 2;
    check(grid.adjoint(g) == grid.matvec(ramp), "Laplacian factorization");
    check(grid.matvec(Vector(24, 42)) == Vector(24), "constant field");

    rejects([&] { GridOperator bad({0, 1, 3}, f); });
    rejects([&] { GridOperator bad({1, 1, 3}, f); });
    rejects([&] { GridOperator bad({std::size_t(-1), 2, 3}, f); });
    rejects([&] { GridOperator bad({1, 1, 3}, weights, pairs, -1); });
    pairs[0] = {0, 3};
    rejects([&] { GridOperator bad({1, 1, 3}, weights, pairs); });
    rejects([&] { line.gradient({}); });
    rejects([&] { line.adjoint(f); });
    rejects([&] { line.rhs(target, {1, 0, 2}); });
    rejects<std::overflow_error>([&] { line.matvec(Vector{0, 0, std::numeric_limits<double>::max()}); });
    rejects<std::overflow_error>([&] { scalar.gradient(Vector{NAN}); });
    rejects<std::underflow_error>([&] { scalar.matvec(Vector{std::numeric_limits<double>::denorm_min()}); });
}

void interpolation() {
    const PhysicalGrid cube{{2, 2, 2}, {0, 0, 0}, {2, 3, 4}};
    Vector field{0, 1, 10, 11, 100, 101, 110, 111};
    const XYZ high{2, 3, 4};
    bool support[] = {true, false, false, false, false, false, false, true};
    check(cube.interpolate(field, {1, 1.5, 2}) == 55.5, "trilinear midpoint");
    check(!cube.interpolate(field, {1, 1.5, 2}, support), "incomplete support");
    field[6] = NAN;
    check(cube.interpolate(field, high, support) == 111, "supported endpoint");
    check(!cube.interpolate(field, {1, 1.5, 2}), "interior NaN");
    check(!cube.point_stencil({NAN, 1, 2}), "invalid point");
    check(!cube.point_stencil({std::nextafter(2., 3.), 3, 4}), "outside upper bound");
    check(!cube.point_stencil({std::nextafter(2., 1.), 3, 4}, support), "inside upper bound");
    const auto stencil = cube.constraint_stencil({std::nextafter(0., 1.) * 2, 1.5, 2});
    check(stencil && (*stencil)[4].coefficient == 0, "rounded corner underflow");
    const auto small = cube.constraint_stencil({1e-20, 1.5, 2});
    check(small && (*small)[4].coefficient == 0x1p-53, "nonzero sub-lattice corner");
    double total = 0;
    for (auto term : *small) total += term.coefficient;
    check(total == 1, "partition of unity");
    // The physical endpoint is exact even though division rounds above 33.
    const PhysicalGrid translated{{32, 34, 34}, {22567.68, 33315.840000000004, 14791.68},
                                  {17.28, 17.28, 17.28}};
    XYZ endpoint{23137.920000000002, 33795.06780029992, 15080.501872644045};
    const auto terms = translated.point_stencil(endpoint).value();
    for (auto [node, weight] : terms)
        check(!weight || node % 34 == 33, "translated endpoint uses previous plane");
    endpoint[0] = std::nextafter(endpoint[0], INFINITY);
    check(!translated.point_stencil(endpoint), "one ulp above translated boundary");

    if constexpr (sizeof(std::size_t) >= 8) {
        auto huge = cube;
        huge.shape[2] = static_cast<std::size_t>((std::uint64_t{1} << 53) + 4);
        rejects([&] { huge.point_stencil({18014398509481992., 0, 0}); });
    }
    rejects([&] { cube.interpolate({}, high); });
    rejects([&] { cube.point_stencil(high, std::span(support, 4)); });
    rejects([&] { PhysicalGrid{{2, 1, 3}, {}, {1, 1, 1}}.point_stencil(high); });
}

// Print the actual operator outputs for the isolated scientific Python check.
void fixture() {
    std::cout << std::setprecision(17);
    auto emit = [](auto&& values) {
        for (auto value : values) std::cout << value << ' ';
        std::cout << '\n';
    };
    Vector field, weights;
    std::vector<XYZ> target;
    for (int i = 0; i < 24; ++i) {
        field.push_back((i * i % 23 - 7) / 13.);
        weights.push_back((i + 1) / 7.);
        target.push_back({i / 9., (3 - i) / 8., i % 5 - 1.5});
    }
    const std::array<NodePair, 4> pairs{{{0, 23}, {13, 5}, {13, 5}, {9, 9}}};
    ShapeZYX shape{3, 2, 4};
    GridOperator op(shape, weights, pairs, 0.375);
    emit(op.gradient(field));
    emit(op.edge_weights());
    emit(op.diagonal());
    emit(op.matvec(field));
    emit(op.rhs(target, {2.5, 0.125, 4.75}));
    PhysicalGrid grid{shape, {52375.68, 34888.32, 12985.92}, {8.64, 5.21, 14.3}};
    for (XYZ offset : {XYZ{1.51, 0.61, 0.87}, XYZ{3, 1, 2}, XYZ{2, 0, 1}}) {
        XYZ point;
        for (unsigned a = 0; a < 3; ++a) point[a] = grid.origin[a] + offset[a] * grid.spacing[a];
        if (offset[0] == 2) point[0] = std::nextafter(point[0], 0.);
        const auto stencil = grid.point_stencil(point).value();
        const auto constraint = grid.constraint_stencil(point).value();
        emit(point);
        for (auto t : stencil) std::cout << t.index << ' ';
        std::cout << '\n';
        for (auto t : stencil) std::cout << t.coefficient << ' ';
        std::cout << '\n';
        for (auto t : constraint) std::cout << t.coefficient << ' ';
        std::cout << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--fixture") fixture();
    else if (argc == 1) {
        operators();
        interpolation();
    } else return 2;
}
