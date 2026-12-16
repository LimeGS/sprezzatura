// Offline diagnostic for the mesh stage of a Winding replay. The mesh survives
// a failed UV gate. Do not write a chart or a workflow receipt from this probe.
#include "wf/mesh.hpp"
#include "wf/slim_cpu.hpp"
#include "wf/surface_charts.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {
using namespace wf::flow;
constexpr double limit = 0.02 + 1e-10;

Vec cross(const Vec& a, const Vec& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}

double norm(const Vec& v) { return std::hypot(v[0], v[1], v[2]); }

struct Stats {
    std::size_t faces{}, over{};
    double area{}, p95{};
    Vec low{}, high{};
};

// Measure the full PCG solution in place. Solving LSCM again for each island
// would change the residual stopping rule. Match mesh.cpp's UV-to-XYZ metric.
Stats measure(const Mesh& mesh, const FaceList& ids) {
    if (ids.empty()) throw std::runtime_error("empty mesh");
    Stats s;
    s.low = s.high = mesh.vertices[mesh.faces[ids.front()][0]];
    std::vector<double> errors;
    errors.reserve(ids.size());
    for (auto i : ids) {
        const auto& f = mesh.faces[i];
        const auto& p = mesh.uv[f[0]];
        const auto& q = mesh.uv[f[1]];
        const auto& r = mesh.uv[f[2]];
        const double ax = q[0]-p[0], ay = q[1]-p[1], bx = r[0]-p[0], by = r[1]-p[1];
        const double det = ax*by - ay*bx;
        Vec e{}, d{}, u{}, v{};
        for (std::size_t k = 0; k < 3; ++k) {
            for (auto j : f) {
                s.low[k] = std::min(s.low[k], mesh.vertices[j][k]);
                s.high[k] = std::max(s.high[k], mesh.vertices[j][k]);
            }
            e[k] = mesh.vertices[f[1]][k] - mesh.vertices[f[0]][k];
            d[k] = mesh.vertices[f[2]][k] - mesh.vertices[f[0]][k];
            u[k] = (e[k]*by - d[k]*ay)/det;
            v[k] = (d[k]*ax - e[k]*bx)/det;
        }
        s.area += norm(cross(e,d))/2;
        const auto dot = [](const Vec& a, const Vec& b) {
            return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
        };
        const double uu = dot(u,u), vv = dot(v,v);
        const double largest = std::sqrt(0.5*(uu + vv + std::hypot(uu-vv, 2*dot(u,v))));
        const double smallest = norm(cross(u,v))/largest;
        const double error = std::max(std::abs(largest-1), std::abs(smallest-1));
        if (!std::isfinite(error) || !std::isfinite(s.area)) throw std::runtime_error("nonfinite metric");
        errors.push_back(error);
        if (error > limit) ++s.over;
    }
    s.faces = errors.size();
    std::sort(errors.begin(), errors.end());
    const double pos = 0.95*static_cast<double>(s.faces-1);
    const auto lo = static_cast<std::size_t>(pos);
    s.p95 = std::lerp(errors[lo], errors[std::min(lo+1,s.faces-1)], pos-static_cast<double>(lo));
    return s;
}

void print(const Stats& s) {
    const auto xyz = [](const Vec& v) { std::cout << '[' << v[0] << ',' << v[1] << ',' << v[2] << ']'; };
    std::cout << R"({"faces":)" << s.faces << R"(,"above_limit":)" << s.over
              << R"(,"area_um2":)" << s.area << R"(,"p95":)" << s.p95 << R"(,"min_xyz_um":)";
    xyz(s.low);
    std::cout << R"(,"max_xyz_um":)";
    xyz(s.high);
    std::cout << '}';
}
} // namespace

int main(int argc, char** argv) try {
    const bool slim = argc == 3 && std::string_view(argv[2]) == "--slim";
    if (argc != 2 && !slim) throw std::invalid_argument("usage: winding_uv_probe mesh.obj [--slim]");
    auto mesh = wf::flow::read_obj(argv[1]);
    wf::flow::seed_lscm(mesh);
    if (slim) wf::flow::refine_slim(mesh, 200, 1e-6);
    const bool pass = wf::flow::check_chart(mesh, false);
    wf::flow::FaceList ids(mesh.faces.size());
    std::iota(ids.begin(), ids.end(), std::size_t{0});
    const Stats all = measure(mesh, ids);
    if ((all.p95 <= limit) != pass) throw std::runtime_error("probe disagrees with native distortion gate");
    const auto groups = wf::flow::face_components(mesh, ids);
    std::cout << std::setprecision(17) << std::boolalpha << R"({"method":")" << (slim ? "slim" : "lscm")
              << R"(","metric_pass":)" << pass << R"(,"all":)";
    print(all);
    std::cout << R"(,"components":[)";
    for (std::size_t i = 0; i < groups.size(); ++i) {
        if (i) std::cout << ',';
        print(measure(mesh, groups[i]));
    }
    std::cout << "]}\n";
    return pass ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
