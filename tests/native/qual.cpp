#include "wf/qual.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using namespace wf::flow;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Callable>
void rejects(Callable action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid Qual arguments accepted");
}

const Geometry geo{{1.,2.,3.}, {1.,1.5,2.}};

double sq(double x) { return x*x; }

Array fixture(std::size_t z, std::size_t y, std::size_t x) {
    return {{2,z,y,x}, std::vector<double>(2*z*y*x), "<f4"};
}

void check_rows(const QualResult& q, std::size_t rows, const Array& p) {
    check(q.weights.shape == std::vector<std::size_t>{rows}, "Qual weight shape");
    check(q.nodes.shape == std::vector<std::size_t>{rows,16}, "Qual node shape");
    check(q.nodes.dtype == "<i8" && q.nodes.shape == q.coefficients.shape,
          "Qual constraint descriptors");
    check(q.nodes.data.size() == rows*16 && q.coefficients.data.size() == rows*16 &&
          q.weights.data.size() == rows, "Qual constraint buffer lengths");
    for (std::size_t i = 0; i < rows; ++i) {
        check(q.weights.data[i] == 2.5, "Qual row weight");
        Vec delta{};
        double partition[2]{};
        for (int j = 0; j < 16; ++j) {
            const auto k = i*16+j;
            const double node = q.nodes.data[k];
            check(node >= 0 && node < p.data.size()/2 && node == std::trunc(node),
                  "Qual stencil node");
            const auto w = q.coefficients.data[k];
            check(j < 8 ? w >= 0 : w <= 0, "Qual corner sign");
            partition[j/8] += w;
            auto idx = static_cast<std::size_t>(node);
            for (int d = 0; d < 3; ++d) {
                const auto n = p.shape[3-d];
                delta[d] += w * (idx%n) * geo.spacing[d];
                idx /= n;
            }
        }
        check(partition[0] == 1 && partition[1] == -1, "Qual exact constant nullspace");
        const double length = std::hypot(delta[0],delta[1],delta[2]);
        check(length > 0 && length <= 1.+1.e-11, "Qual physical sampling step");
    }
}

void straight() {
    // A single z-directed fibre. Each trilinear sample is centred in X and Y.
    // All seed, curve and row counts use a frozen reference run.
    auto p = fixture(64,32,32);
    for (int i = 0; i < 64*32*32; ++i)
        p.data[i] = std::exp(-(sq(i%32-14.5)+sq(i/32%32-14.5))/10.);
    const auto q = qual_constraints(p, geo, 2.5);
    check(q.seeds == 15 && q.curves == 1, "straight fibre coverage");
    check_rows(q, 152, p);
    check(q.nodes.data[0] == 1486 && q.nodes.data.back() == 63983, "ZYX cell centres");
    for (int k = 0; k < 8; ++k) check(q.coefficients.data[k] == .125, "initial midpoint");
    double chord = 0;
    for (std::size_t i = 0; i < q.nodes.data.size(); ++i) {
        const auto node = static_cast<std::size_t>(q.nodes.data[i]);
        check(node%32 >= 14 && node%32 <= 15 && node/32%32 >= 14 && node/32%32 <= 15,
              "straight fibre drift");
        chord -= q.coefficients.data[i] * (node/1024);
    }
    check(std::abs(chord-60) < 1.e-10, "straight fibre support");
    // An extreme anisotropy would exceed the explicit row budget.
    auto stretched = geo;
    stretched.spacing[2] = 1.e9;
    try {
        qual_constraints(p, stretched);
        throw std::runtime_error("Qual oversized interpolation accepted");
    } catch (const std::length_error&) {}
}

void crossing() {
    // Odd extents keep a fringe outside the complete pooling cells.
    auto p = fixture(65,33,35);
    constexpr int cells = 65*33*35;
    for (int i = 0; i < cells; ++i) {
        const int z = i/(33*35), y = i/35%33, x = i%35;
        p.data[i] = std::exp(-(sq(y-14.5+2*std::sin(.1*z))+sq(x-14.5+z*.07))/10.);
        p.data[cells+i] = std::exp(-(sq(z-34.2-.1*x)+sq(y-18.5))/10.);
    }
    const auto q = qual_constraints(p, geo, 2.5, 2);
    check(q.seeds == 45 && q.curves == 2, "two-family curved traces");
    check_rows(q, 184, p);
    check(q.nodes.data[0] == 2814 && q.nodes.data.back() == 44586, "curve endpoints");
    check(std::abs(q.coefficients.data[0]-.41827561) < 1.e-7, "curved stencil");
    const auto again = qual_constraints(p, geo, 2.5, 2);
    check(q.coefficients.data == again.coefficients.data && q.nodes.data == again.nodes.data,
          "deterministic global seed order");
}

void factor_four() {
    auto p = fixture(128,48,48);
    for (int i = 0; i < 128*48*48; ++i)
        p.data[i] = std::exp(-(sq(i%48-17.5)+sq(i/48%48-17.5))/40.);
    const auto q = qual_constraints(p, geo, 2.5, 4);
    check(q.seeds == 15 && q.curves == 1, "quarter-resolution trace");
    check_rows(q, 266, p);
    check(q.nodes.data[0] == 7745, "factor-four centre offset");
}

void validation() {
    auto p = fixture(5,4,6);
    const auto empty = qual_constraints(p, geo);
    check_rows(empty, 0, p);
    check(!empty.curves && !empty.seeds, "empty field produced fibres");
    rejects([&] { qual_constraints(p, geo, -1); });
    rejects([&] { qual_constraints(p, geo, 1, 3); });
    rejects([&] { qual_constraints(p, geo, 1, 4); });
    rejects([&] { qual_constraints(p, {{0,0,0},{1,0,1}}); });
    rejects([&] { qual_constraints({{2,257,4,4},{}}, geo); });
    p.data.back() = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { qual_constraints(p, geo); });
    p.data.back() = 1.001;
    rejects([&] { qual_constraints(p, geo); });
    p.data.pop_back();
    rejects([&] { qual_constraints(p, geo); });
    p.shape[0] = 3;
    rejects([&] { qual_constraints(p, geo); });
}

} // namespace

int main() {
    validation();
    straight();
    crossing();
    factor_four();
}
