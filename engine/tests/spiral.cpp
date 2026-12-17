#include "wf/spiral.hpp"
#include "../src/workflow/spiral_packed.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <utility>

using namespace wf::flow;

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class F>
void reject(F call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted invalid projection");
}

SpiralOptions options() {
    SpiralOptions o;
    o.umbilicus = {{0,0,0},{0.5,0,2}};
    o.columns = 12;
    o.rows = 3;
    o.smoothing_um = 80;
    return o;
}

Vec point(const SpiralOptions& o, std::size_t c, double radius, double z) {
    const auto angle = 2 * std::numbers::pi * (c + 0.5) / o.columns + o.seam_radians;
    return {0.25*z + radius*std::cos(angle), radius*std::sin(angle), z};
}

void strip(Mesh& mesh, const SpiralOptions& o, double radius, std::size_t first, std::size_t last,
           double bottom = 0, double top = 2) {
    for (auto c = first; c <= last; ++c) {
        const auto i = mesh.vertices.size();
        mesh.vertices.push_back(point(o, c, radius, bottom));
        mesh.vertices.push_back(point(o, c, radius, top));
        if (c == first) continue;
        mesh.faces.push_back({i-2,i,i+1});
        mesh.faces.push_back({i-2,i+1,i-1});
    }
}

void verify(const SpiralOptions& o, const Grid& g, double radius, std::size_t hole=999) {
    check(g.xyz.shape == decltype(g.xyz.shape){o.rows,o.columns,3}, "XYZ grid shape");
    check(g.normals.shape == g.xyz.shape &&
          g.mask.shape == decltype(g.mask.shape){o.rows,o.columns}, "normal or mask shape");
    for (std::size_t row = 0; row < o.rows; ++row) {
        for (std::size_t col = 0; col < o.columns; ++col) {
            auto i = row*o.columns + col;
            const auto p = point(o, col, radius, o.z_start + row * o.z_step);
            if (col == hole) {
                check(!g.mask.data[i] && std::isnan(g.xyz.data[i*3])
                    && std::isnan(g.normals.data[i*3]), "filled unsupported column");
                continue;
            }
            check(g.mask.data[i] == 1, "missing surface");
            const auto n = g.normals.data.data() + 3*i;
            for (int j=0; j<3; ++j)
                check(std::abs(g.xyz.data[3*i+j]-p[j]) < 1e-9, "incorrect position");
            check(std::abs(std::hypot(n[0],n[1],n[2])-1) < 1e-12, "nonunit normal");
            check(n[0]*(p[0]-0.25*p[2])+n[1]*p[1] > 0, "inward normal");
        }
    }
}

// Height outside the observed rows cannot influence which fold wins.
// A reference with nearest-edge padding switches to the outer sheet at Z=3.
void folded_projection() {
    auto o = options();
    o.umbilicus = {{-4,0,-16},{5,0,20}};
    o.columns = 32;
    o.smoothing_um = 4;
    Mesh mesh;
    strip(mesh,o,110,0,31,0,4);
    strip(mesh,o,180,0,31,1,6);
    for (auto [start, height] : {std::pair{0,7}, {0,20}, {-13,20}, {-4,16}}) {
        o.rows = height;
        o.z_start = start;
        const auto g = spiral_grid(mesh,o);
        for (int r=0; r<height; ++r) for (std::size_t c=0; c<o.columns; ++c) {
            const int z = start+r;
            const auto i = r*o.columns+c;
            if (z<0 || z>6) {
                check(!g.mask.data[i] && std::isnan(g.xyz.data[3*i]), "filled empty margin");
                continue;
            }
            const auto expected = point(o,c,z<3 ? 110 : 180,z);
            check(g.mask.data[i] == 1, "missing fold sample");
            for (int k=0; k<3; ++k)
                check(std::abs(g.xyz.data[3*i+k]-expected[k]) < 1e-9, "wrong folded sheet");
        }
    }
}

// An independent direct DFT exercises odd and even lengths, every radix,
// the Nyquist bin and the sign of the asymmetric spectrum.
void fft_reference() {
    using namespace spiral_fft;
    check(padded_length(13) == 15 && padded_length(17) == 18, "incorrect real FFT padding");
    reject([] { (void)padded_length(0); });
    reject([] { (void)RealPlan(7); });
    reject([] { (void)PackedPlan(15); });
    for (Size n : {1024,1200,10240,27000,131072}) {
        PackedPlan plan(n);
        Spectrum x(n), scratch(n);
        x[7] = 1.;
        plan.transform(x,scratch,true);
        for (Size k = 0; k <= n/2; ++k) {
            auto expected = std::polar(1.,-2*std::numbers::pi*((7*k)%n)/n);
            check(std::abs(x[k]-expected) < 1e-13, "packed FFT shifted impulse");
        }
        plan.transform(x,scratch,false);
        for (Size j = 0; j < n; ++j)
            check(std::abs(x[j]/double(n)-double(j==7)) < 1e-14, "packed FFT inverse");
    }
    for (Size n : {3,4,5,8,15,18,20,27,32,45,60,64,75,128}) {
        RealPlan plan(n);
        Spectrum x(n), scratch(n);
        for (Size j = 0; j < n; ++j) x[j] = 1.0 / (j+1) - double(j%3)/5;
        const auto input = x;
        plan.transform(x, scratch, true);
        for (Size k = 0; k < n; ++k) {
            C expected{};
            for (Size j = 0; j < n; ++j)
                expected += input[j] * std::polar(1.0,-2*std::numbers::pi*((k*j)%n)/n);
            check(std::abs(x[k]-expected) < 1e-12, "real FFT disagrees with direct DFT");
        }
        plan.transform(x, scratch, false);
        for (Size j = 0; j < n; ++j)
            check(std::abs(x[j]/double(n)-input[j]) < 1e-14, "real FFT inverse");
    }
}

void run() {
    fft_reference();
    folded_projection();
    auto o = options();
    Mesh mesh;
    strip(mesh, o, 200, 0, 11);
    verify(o, spiral_grid(mesh, o), 200);
    for (auto& f : mesh.faces) std::swap(f[1], f[2]);
    verify(o, spiral_grid(mesh, o), 200);
    strip(mesh, o, 100, 3, 6);
    verify(o, spiral_grid(mesh, o), 200);
    o.smoothing_um = 0;
    verify(o, spiral_grid(mesh, o), 200);
    o.min_radius = 150;
    verify(o, spiral_grid(mesh, o), 200);
    o.min_radius = 0;
    o.min_area_mm2 = 0.001;
    verify(o, spiral_grid(mesh, o), 200);
    o.max_radius = 150;
    reject([&] { spiral_grid(mesh, o); });

    o = options();
    o.seam_radians = 0.23;
    o.rows = 2;
    o.z_start = 0.5;
    Mesh split;
    strip(split, o, 100, 0, 4);
    strip(split, o, 100, 6, 11);
    // This bridge crosses the open cut. It may never fill the central gap.
    split.faces.push_back({0,1,21});
    split.faces.push_back({0,21,20});
    verify(o, spiral_grid(split, o), 100, 5);

    // Resume the native hit cursor across the 65,536-record boundary.
    auto large = options();
    large.columns = 258;
    large.rows = 258;
    large.z_step = 2.0 / (large.rows-1);
    large.smoothing_um = 0;
    Mesh cylinder;
    strip(cylinder, large, 200, 0, large.columns-1);
    verify(large, spiral_grid(cylinder, large), 200);

    reject([&] { spiral_grid({},o); });
    o.max_radius = 90;
    reject([&] { spiral_grid(split,o); });
    o.min_radius = 95;
    reject([&] { validate_spiral(o); });
    o = options();
    o.umbilicus[1][2] = 0;
    reject([&] { validate_spiral(o); });
    o.umbilicus[1][2] = 1;
    reject([&] { validate_spiral(o); });
    o = options();
    o.columns = 65537;
    reject([&] { validate_spiral(o); });
    o = options();
    mesh.faces[0][0] = mesh.vertices.size();
    reject([&] { spiral_grid(mesh,o); });
    mesh.vertices[0] = {0,0,0};
    reject([&] { spiral_grid(mesh,o); });
}

void wide_smoothed_fold() {
    wf::flow::Mesh mesh;
    constexpr std::size_t nx = 48;
    constexpr std::size_t nz = 16;
    const auto add_strip = [&](double radius, double t_min, double t_max) {
        const std::size_t base = mesh.vertices.size();
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = -5.0 + 14.0 * static_cast<double>(iz);
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double alpha = static_cast<double>(ix) / static_cast<double>(nx - 1);
                const double t = t_min + alpha * (t_max - t_min);
                const double denom = 1.0 + t * t;
                const double cx = (1.0 - t * t) / denom;
                const double sy = (2.0 * t) / denom;
                mesh.vertices.push_back({radius * cx, radius * sy, z});
                if (ix > 0 && iz > 0) {
                    const std::size_t k = base + iz * nx + ix;
                    mesh.faces.push_back({k - nx - 1, k - nx, k});
                    mesh.faces.push_back({k - nx - 1, k, k - 1});
                }
            }
        }
    };
    add_strip(300.0, 0.12, 1.15);
    add_strip(500.0, 0.75, 2.40);

    wf::flow::SpiralOptions opts;
    opts.umbilicus = {{0.0, 0.0, -5.0}, {0.0, 0.0, 205.0}};
    opts.columns = 512;
    opts.rows = 40;
    opts.z_start = 0.0;
    opts.z_step = 5.0;
    opts.seam_radians = 0.0;
    opts.smoothing_um = 60.0;

    const auto first = spiral_grid(mesh, opts);
    const auto second = spiral_grid(mesh, opts);
    check(first.mask.shape == std::vector<std::size_t>{40, 512}, "wide fold mask shape");
    check(first.mask.data == second.mask.data, "wide fold deterministic mask");
    for (std::size_t i = 0; i < first.mask.data.size(); ++i) {
        if (first.mask.data[i] > 0.0) {
            for (std::size_t d = 0; d < 3; ++d) {
                check(first.xyz.data[3 * i + d] == second.xyz.data[3 * i + d], "wide fold deterministic xyz");
                check(first.normals.data[3 * i + d] == second.normals.data[3 * i + d], "wide fold deterministic normal");
            }
        } else {
            for (std::size_t d = 0; d < 3; ++d) {
                const double a = first.xyz.data[3 * i + d];
                const double b = second.xyz.data[3 * i + d];
                check(a != a && b != b, "wide fold NaN on masked out pixel");
            }
        }
    }
    double min_r2 = 1e18;
    double max_r2 = 0.0;
    const std::size_t mid_row = 20 * opts.columns;
    for (std::size_t col = 0; col < opts.columns; ++col) {
        const std::size_t idx = mid_row + col;
        if (first.mask.data[idx] > 0.0) {
            const double x = first.xyz.data[3 * idx + 0];
            const double y = first.xyz.data[3 * idx + 1];
            const double r2 = x * x + y * y;
            min_r2 = std::min(min_r2, r2);
            max_r2 = std::max(max_r2, r2);
        }
    }
    check(min_r2 < 320.0 * 320.0 && max_r2 > 480.0 * 480.0, "wide fold spans inner and outer radii");
}
} // namespace

int main() {
    try {
        run();
        wide_smoothed_fold();
    }
    catch (const std::exception& ex) { std::cerr << ex.what() << '\n'; return 1; }
    return 0;
}
