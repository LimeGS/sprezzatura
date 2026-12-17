#include "wf/slim_cpu.hpp"
#include "wf/mesh.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

using namespace wf::flow;

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected, double limit = 1e-10) {
    check(std::isfinite(actual) && std::abs(actual-expected) <= limit, "SLIM numerical comparison");
}
template<class F>
void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("missing SLIM rejection");
}
Mesh example() {
    return {{{0,0,0},{1,0,0},{0.9,1.1,0.2},{0,1.3,0}},{{0,1,2},{0,2,3}},
            {{0,0},{1.38,0.1},{1.2,0.6},{0.05,1.0}}};
}

void oracle() {
    // Historical cuDSS fixture from independent local SVD and dense normal equations.
    const std::vector<double> energy{8.07089892927445,8.014762154452423,8.00365967332941,
        8.000913047621221,8.00022814777928,8.000057030418418,8.000014257346923,
        8.00000356435816,8.000000891100262};
    Mesh m = example();
    const auto one = refine_slim(m,1,0);
    check(!one.converged && one.iterations == 1 && one.accepted == 1 && !one.metric_pass,
          "single-step status");
    near(one.final_energy,energy.front());
    near(m.uv[1][0],1.042663656405947);
    near(m.uv[2][1],1.132522956641862);
    rejects([&]{ rasterize(m,16,16); });
    m = example();
    const auto report = refine_slim(m,200,1e-6);
    check(report.iterations == 9 && report.accepted == 9 && !report.clipped &&
          !report.backtracks && report.converged && report.metric_pass, "stopping status");
    check(report.history.size() == 10, "energy record length");
    for (std::size_t i = 0; i < energy.size(); ++i) near(report.history[i+1],energy[i]);
    near(m.uv[0][1],0.027287021441459,1e-9);
    near(m.uv[2][0],0.930489974364395,1e-9);
    near(m.uv[3][1],1.327537580868022,1e-9);
    const auto grid = rasterize(m,12,15);
    check(std::count(grid.mask.data.begin(),grid.mask.data.end(),1.0) > 100,"lost sheet");
    auto second = example();
    check(refine_slim(second,200,1e-6).history == report.history &&
          second.uv == m.uv, "nondeterministic SLIM");
}

void search() {
    auto m = example();
    m.uv = {{-0.105,1.529},{-1.179,2.044},{-1.680,2.142},{0.292,-2.477}};
    const auto clipped = refine_slim(m,5,0);
    check(clipped.clipped == 1 && clipped.iterations == 5 && !clipped.converged &&
          clipped.final_energy < clipped.initial_energy, "missing flip bound");
    m.uv = {{1.315,1.972},{2.39,1.842},{-1.151,2.699},{2.344,1.422}};
    const auto search = refine_slim(m,5,0);
    check(search.backtracks == 1 && search.iterations == 5 && !search.converged &&
          search.final_energy < search.initial_energy, "missing backtrack");

    Mesh plane{{{0,0,0},{1,0,0},{0,1,0}},{{0,1,2}},{{0,0},{1,0},{0,1}}};
    const auto result = refine_slim(plane,10,1e-6);
    check(result.converged && result.metric_pass && result.accepted == 0 &&
          result.iterations == 2 && result.backtracks == 24, "stationary sheet changed");
    near(result.final_energy,8);
}

Mesh sheet(int width, int height, bool warped = false, bool perforated = false) {
    Mesh m;
    const auto stride = std::size_t(width);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const double radius = width/3.0;
            const double r = radius + (warped ? 0.48*std::sin(0.35*x)*std::cos(0.54*y) : 0);
            m.vertices.push_back({r*std::sin(x/radius),double(y),r*std::cos(x/radius)});
            m.uv.push_back({1.21*x+0.09*y,0.83*y+0.07*std::sin(0.8*x)});
            if (!x || !y) continue;
            if (perforated && std::abs(x-1-width/2) <= 2 && std::abs(y-1-height/2) <= 1)
                continue;
            const auto k = m.vertices.size()-1;
            m.faces.push_back({k-stride-1,k-stride,k-1});
            m.faces.push_back({k-stride,k,k-1});
        }
    if (perforated) {
        std::vector<std::size_t> index(m.vertices.size(),0);
        for (auto face : m.faces)
            for (auto i : face) index[i] = 1;
        std::size_t used = 0;
        for (std::size_t i = 0; i < index.size(); ++i) {
            if (!index[i]) continue;
            m.vertices[used] = m.vertices[i];
            m.uv[used] = m.uv[i];
            index[i] = used++;
        }
        m.vertices.resize(used);
        m.uv.resize(used);
        for (auto& face : m.faces)
            for (auto& i : face) i = index[i];
    }
    return m;
}

void cylinder() {
    auto m = sheet(18,17);
    auto report = refine_slim(m,200,1e-6);
    check(report.converged && report.metric_pass,"cylinder convergence");
    near(report.final_energy,8,1e-5);
    m.uv.clear();
    seed_lscm(m);
    report = refine_slim(m,3,0);
    check(report.iterations == 3 && !report.converged && report.metric_pass,"seed convergence");
    near(report.final_energy,8,1e-10);
    m = sheet(23,19,true,true);
    report = refine_slim(m,12,0);
    check(report.accepted == 12 && report.final_energy < report.initial_energy &&
          !report.metric_pass,"perforated sheet metric gate");
    rejects([&]{ rasterize(m,23,19); });
}

void rolled(const Path& library) {
    auto m = sheet(97,97,true);
    check(m.vertices.size() == 9409 && m.faces.size() == 18432,"rolled sheet fixture");
    const auto result = library.empty() ? refine_slim(m,12,0) : refine_cudss(m,12,0,library);
    near(result.final_energy,8.00051277984696,1e-8);
    check(result.iterations == 12 && result.accepted == 12 && !result.converged &&
          result.metric_pass && !result.clipped && !result.backtracks,"rolled sheet convergence");
}

void invalid() {
    auto m = example();
    const auto previous = m.uv;
    rejects([&]{ refine_slim(m,0,1e-6); });
    rejects([&]{ refine_slim(m,10'001,0); });
    rejects([&]{ refine_slim(m,1,-1); });
    rejects([&]{ refine_slim(m,1,std::numeric_limits<double>::quiet_NaN()); });
    rejects([&]{ refine_cudss(m,2,0,"relative-library.so"); });
    rejects([&]{ refine_cudss(m,2,0,"/missing/sprezzatura/slim.so"); });
    check(previous == m.uv,"invalid settings modified UVs");
    std::swap(m.uv[0],m.uv[1]);
    auto inverted = m.uv;
    rejects([&]{ refine_slim(m,2,0); });
    check(inverted == m.uv,"failed SLIM modified UVs");
    m.uv.clear();
    rejects([&]{ refine_slim(m,1,0); });
}

void multi_component_determinism() {
    wf::flow::Mesh base;
    constexpr std::size_t nx = 24;
    constexpr std::size_t ny = 24;
    for (std::size_t comp = 0; comp < 2; ++comp) {
        const std::size_t offset = base.vertices.size();
        const double x_shift = 40.0 * static_cast<double>(comp);
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const double px = static_cast<double>(x) - 11.5;
                const double py = static_cast<double>(y) - 11.5;
                const double z = 0.28 * (px * px - py * py) / (25.0 + px * px + py * py);
                base.vertices.push_back({static_cast<double>(x) + x_shift, static_cast<double>(y), z});
                base.uv.push_back({1.25 * static_cast<double>(x) + 0.12 * static_cast<double>(y) + x_shift,
                                   0.82 * static_cast<double>(y) + 0.08 * static_cast<double>(x)});
                if (x == 0 || y == 0) continue;
                const std::size_t k = offset + y * nx + x;
                base.faces.push_back({k - nx - 1, k - nx, k - 1});
                base.faces.push_back({k - nx, k, k - 1});
            }
        }
    }
    check(base.vertices.size() > 1000, "multi-component SLIM vertex count");
    auto first = base;
    auto second = base;
    const auto rep1 = wf::flow::refine_slim(first, 8, 0.0);
    const auto rep2 = wf::flow::refine_slim(second, 8, 0.0);
    check(rep1.accepted == 8 && rep2.accepted == 8, "multi-component SLIM accepted all 8 steps");
    check(rep1.history.size() == 9 && rep1.history == rep2.history, "multi-component SLIM deterministic history");
    check(first.uv == second.uv, "multi-component SLIM deterministic UVs");
    check(rep1.final_energy < rep1.initial_energy, "multi-component SLIM reduced energy");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--rolled") {
            rolled({});
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--cudss") {
            check(Path(argv[2]).is_absolute(),"expected absolute path to cuDSS backend");
            auto m = example();
            auto result = refine_cudss(m,200,1e-6,argv[2]);
            check(result.converged && result.iterations == 9 && result.metric_pass,"cuDSS convergence");
            near(result.final_energy,8.000000891100262,1e-8);
            rolled(argv[2]);
            return 0;
        }
        check(argc == 1,"unexpected arguments");
        oracle();
        search();
        cylinder();
        invalid();
        multi_component_determinism();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
