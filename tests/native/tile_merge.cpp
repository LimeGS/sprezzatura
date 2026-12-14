#include "wf/tile_merge.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace wf::flow;
using Index = std::size_t;
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double value, double target, double tol, const char* message) {
    check(std::isfinite(value) && std::abs(value - target) <= tol, message);
}
template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid tile input accepted");
}
template<class F> Array cube(Shape s, F f) {
    Array a{{s.begin(),s.end()}, {}};
    for (Index z = 0; z < s[0]; ++z)
        for (Index y = 0; y < s[1]; ++y)
            for (Index x = 0; x < s[2]; ++x)
                a.data.push_back(f(double(z),double(y),double(x)));
    return a;
}
Array filled(Shape shape, double value) {
    return cube(shape, [=](double, double, double) { return value; });
}

void analytic() {
    // Same independent dense least-squares fixture as tools/tiles_oracle.py.
    // Different local bases produce different X slopes despite equal drift.
    Shape shape{9,9,128}, tile_shape{9,9,80};
    auto truth = [](double x) { return 2.125 - x / 16; };
    auto drift = [](double z, double y, double x) {
        return 0.25 + (z-4)/1024 - (y-4)/512 + (x-63.5)/16384;
    };
    std::vector<Tile> tiles;
    for (Index i = 0; i < 2; ++i) {
        auto start = 48*i;
        auto field = cube(tile_shape, [&](double z, double y, double local_x) {
            double x = local_x + start;
            return (i ? -1 : 1)*truth(x) + drift(z,y,x);
        });
        auto mask = filled(tile_shape, 1);
        mask.data[800+59-start] = 0;
        if (i) mask.data[0] = 0;
        tiles.push_back({{0,0,start}, std::move(field), std::move(mask)});
    }
    auto prior = cube({5,5,65}, [&](double, double, double x) { return truth(2*x); });
    auto phase = cube(shape, [&](double, double, double x) {
        return static_cast<float>(0.5 + 0.5*std::cos(2*std::numbers::pi*(truth(x) - 0.25)));
    });
    Geometry geometry{{1,-2,7},{2,2,2}};
    MergeOptions options;
    options.prior_geometry = Geometry{geometry.origin,{4,4,4}};
    options.phase = &phase;
    auto result = merge_tiles(tiles, shape, geometry, prior, 16, options);
    check(result.components == 1 && !result.frustrated && result.pairs == 1, "bad graph");
    check(result.signs == std::vector<int>{1,-1}, "prior did not orient reversed field");
    check(result.anchors == std::vector<std::string>{"coarse","coarse"}, "prior unused");
    check(result.observed == 10367 && result.stored == 10368, "changed coverage");
    check(!result.mask.data[1280+59] && result.mask.data[48], "changed hole or union");
    check(result.seams.size() == 1 && result.seams[0].nodes == 2592, "lost seam samples");
    check(result.seams[0].over_half == 0 && result.seams[0].over_four == 0, "bad seam count");
    near(result.worst_p95_abs_dW, 0.002, 1e-12, "bad seam percentile");
    check(result.worst_rms_before > 0.49 && result.worst_rms_after < 0.003, "bad join residual");
    // Frozen NumPy augmented least-squares coefficients, with an absolute
    // 1e-7 turn bound on coefficients and 3e-7 turn bound on the field.
    const double fit[2][4]{
        { 0.24995804423190782,  0.0036343374907542025, -0.007277398680198931,  0.001251257143967423},
        {-0.24995804423073778, -0.0036343374907541956,  0.007277398680198924, -0.0012512541065024536},
    };
    for (Index i = 0; i < 2; ++i) for (Index k = 0; k < 4; ++k)
        near(result.affine[i][k], fit[i][k], 1e-7, "affine coefficient changed");
    double worst = 0;
    auto reference = cube(shape, [&](double z, double y, double x) {
        double a = drift(z,y,x), b = -a;
        auto tilt = [&](const double* c, double cx) {
            return c[0] + c[1]*(z-4)/4 + c[2]*(y-4)/4 + c[3]*(x-cx)/39.5;
        };
        double t = std::clamp((x-47.5)/32, 0.0, 1.0);
        return truth(x) + (1-t)*(a-tilt(fit[0], 39.5)) + t*(b-tilt(fit[1], 87.5));
    });
    for (Index i = 0; i < result.stored; ++i) {
        double error = std::abs(result.field.data[i] - reference.data[i]);
        check(error <= 3e-7, "bad corrected field");
        worst = std::max(worst, error);
    }
    check(result.levels.size() == 8 && result.phase_offset, "missing phase levels");
    near(*result.phase_offset, 0.24826754153154942, 1e-7, "phase mismatch");
    near(result.concentration, 0.49999683295068237, 2e-7, "phase concentration mismatch");
    near(result.levels.front(), -6 + *result.phase_offset, 1e-10, "first level");
    near(result.levels.back(), 1 + *result.phase_offset, 1e-10, "last level");
    auto repeat = merge_tiles(tiles, shape, geometry, prior, 16, options);
    check(result.field.data == repeat.field.data && result.affine == repeat.affine,
          "nondeterministic tile output");
    auto no_prior = merge_tiles(tiles, shape, geometry, {}, 16);
    check(no_prior.signs == std::vector<int>{-1,1}, "planar axis sign mismatch");
    check(no_prior.anchors.front() == "planar_axis", "wrong orientation fallback");
    std::cout << "affine oracle max_abs_turns=" << worst << '\n';
}

void biased_chain() {
    // Starts are off the sampling lattice. Constant errors must leave only
    // the common mean, even when the degree of the central tile is larger.
    Shape shape{9,9,120};
    const double offsets[]{-0.2,0.3,0.1};
    std::vector<Tile> tiles;
    for (Index i = 0; i < 3; ++i) {
        Index start = i*35;
        auto grid = cube({9,9,50}, [&](double z, double y, double x) {
            return (x + start)/32 + y/16 + z/8 + offsets[i];
        });
        tiles.push_back({{0,0,start}, std::move(grid), {}});
    }
    MergeOptions opts;
    opts.align_signs = false;
    auto joined = merge_tiles(tiles, shape, {}, {}, 7, opts);
    check(joined.pairs == 2 && joined.seams.size() == 2, "bad chain graph");
    near(joined.worst_rms_before, 0.5, 1e-10, "bad uncorrected seam");
    check(joined.worst_rms_after < 1e-6, "poor fit");
    auto prior = cube(shape, [](double z, double y, double x) { return x/32 + y/16 + z/8; });
    opts.join = "coarse";
    opts.coarse_sigma_mm = 0.014;
    auto smooth = merge_tiles(tiles, shape, {}, prior, 7, opts);
    check(smooth.pairs == 0 && smooth.signs == std::vector<int>{1,1,1}, "unexpected coarse fit");
    for (Index i = 0; i < prior.data.size(); ++i) {
        near(joined.field.data[i], prior.data[i] + 0.2/3, 1e-6, "common level lost");
        near(smooth.field.data[i], prior.data[i], 1e-10, "coarse drift survived");
    }
    opts.join = "none";
    auto uncorrected = merge_tiles(tiles, shape, {}, {}, 7, opts);
    check(uncorrected.pairs == 0 && uncorrected.worst_p95_abs_dW >= 0.5, "wrong raw blend");
    auto i = 38U;
    near(uncorrected.field.data[i], prior.data[i] - 0.2 + 0.5 * 3.5/15, 1e-12, "wrong ramp");
}

void disconnected_and_holes() {
    auto left = cube({5,5,9}, [](double, double, double x) { return -x; });
    auto right = cube({5,5,9}, [](double, double, double x) { return 2*x; });
    auto mask = filled({5,5,9}, 1);
    left.data[7] = NAN;
    mask.data[7] = 0;
    Shape shape{5,5,23};
    auto m = merge_tiles({{{0,0,0},left,mask}, {{0,0,14},right,{}}},shape,{}, {},3);
    check(m.components == 2 && m.pairs == 0 && m.seams.empty(), "disconnected component merge");
    check(m.stored == 449 && m.observed == 449, "missing node count");
    check(!m.mask.data[7] && !m.mask.data[9] && m.mask.data[14], "hole mask not retained");
    check(m.anchors == std::vector<std::string>{"radial_xy","radial_xy"}, "radial anchor");
    check(m.signs == std::vector<int>{1,1}, "radial sign");
    auto constant = filled({2,2,2}, 4.0);
    auto seam = merge_tiles({{{},constant,{}}, {{},filled({2,2,2},0),{}}}, {2,2,2}, {}, {}, 0);
    check(seam.seams[0].over_half == 8 && seam.seams[0].over_four == 8 &&
          seam.worst_p95_abs_dW == 4 && seam.pairs == 0, "last open histogram bin");
    check(seam.anchors.front() == "canonical", "flat fallback anchor");
    near(seam.field.data[0], 2, 1e-12, "wrong blend of two same-size grids");
}

void frustrated_triangle() {
    // Three non-collinear gradients with pairwise negative dot products.
    // The strongest edge is between tile zero and tile one.
    Shape shape{9,9,9};
    auto a = cube(shape, [](double, double, double x) { return x; });
    auto b = cube(shape, [](double, double y, double x) { return -2*x+y; });
    auto c = cube(shape, [](double, double y, double x) { return -x-3*y; });
    auto result = merge_tiles({{{},a,{}},{{},b,{}},{{},c,{}}}, shape, {}, {}, 3);
    check(result.components == 1 && result.pairs == 3 && result.frustrated == 1,
          "incorrect frustrated edge accounting");
    check(result.signs[0] == -result.signs[1] && result.signs[0] == -result.signs[2],
          "strong negative edges not preserved");
}

void sparse_chain() {
    std::vector<Tile> tiles;
    constexpr Index count = 257;
    for (Index i = 0; i < count; ++i) {
        auto a = cube({5,5,32}, [&](double, double, double x) {
            return (i%2 ? -1 : 1) * ((16*i + x)/64 + (i%3)*0.125);
        });
        tiles.push_back({{0,0,16*i},std::move(a),{}});
    }
    auto result = merge_tiles(tiles, {5,5,16*(count+1)}, {}, {}, 8);
    check(result.components == 1 && result.frustrated == 0 && result.pairs == count-1,
          "sparse chain disconnected");
    for (Index i = 0; i < count; ++i)
        check(result.signs[i] == (i%2 ? -1 : 1), "chain sign changed");
    check(result.worst_p95_abs_dW <= 0.002, "sparse chain seam mismatch");
}

void invalid_inputs() {
    Shape shape{2,3,4};
    auto a = filled(shape, 1);
    auto run = [&](Tile tile, MergeOptions opts = {}) { merge_tiles({tile},shape,{}, {},1,opts); };
    rejects([&]{ merge_tiles({},shape,{}, {},0); });
    rejects([&]{ run({{0,0,1},a,{}}); });
    rejects([&]{ run({{Index(-1),0,0},a,{}}); });
    rejects([&]{ run({{},a,filled(shape,0.5)}); });
    rejects([&]{ run({{},a,filled({3,2,4},1)}); });
    rejects([&]{ run({{},a,{}},MergeOptions{.join = "unsupported"}); });
    rejects([&]{ run({{},a,{}},MergeOptions{.join = "coarse"}); });
    rejects([&]{ merge_tiles({{{},a,{}}},shape,{},filled({3,2,4},1),1); });
    rejects([&]{ merge_tiles({{{},a,{}}},shape,Geometry{{},{1,0,1}}, {},1); });
    rejects([&]{ merge_tiles({{{},a,{}}},{Index(-1),3,4},{}, {},1); });
    rejects([&]{ merge_tiles({{{},a,{}}},shape,{}, {},Index(-1)); });
    rejects([&]{ run({{},filled(shape, NAN),{}}); });
    rejects([&]{ run({{},filled(shape, NAN),filled(shape, 0)}); });
    rejects([&]{ run({{},filled(shape, INFINITY),filled(shape, 0)}); });
    a.data.pop_back();
    rejects([&]{ run({{},a,{}}); });
    a.shape = {3,4};
    rejects([&]{ run({{},a,{}}); });
}
} // namespace

int main() {
    analytic();
    biased_chain();
    disconnected_and_holes();
    frustrated_triangle();
    sparse_chain();
    invalid_inputs();
}
