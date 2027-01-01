#include "wf/slim_cpu.hpp"
#include "wf/mesh.hpp"
#include "../src/workflow/chart_detail.hpp"
#include "../src/workflow/slim_report.hpp"
#include "../backends/cuda/slim/fibre_anderson.hpp"
#include "../backends/cuda/slim/fibre_stop.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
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

void fibre_stopping() {
    using wf::slim_probe::FibreStop;
    const double area2[] = {0.5, 1.5};
    FibreStop normal(area2, 2);
    check(normal.accepted(0, 128.00001, 128.0, 1e-5), "ordinary relative stop at 16x ideal");
    check(FibreStop::stationary(0.0, 8.0), "exact stationary point rejected");
    check(!FibreStop::stationary(1.0, 8.0), "nonstationary failed step marked converged");
    check(!FibreStop::stationary(std::numeric_limits<double>::infinity(), 8.0), "invalid gradient accepted");
    FibreStop outlier(area2, 2);
    for (unsigned i = 0; i < 19; ++i)
        check(!outlier.accepted(i, 1e9 - i, 1e9 - i - 1, 1e-5), "early outlier stop");
    check(!outlier.accepted(19, 1e9 - 19, 1e8, 1e-5), "large decrease should reset streak");
    check(!outlier.accepted(20, 1e8, 1e8 - 1, 1e-5), "streak did not reset");
    check(!outlier.accepted(21, 1e8 - 1, 1e8 - 2, 1e-5), "short streak");
    check(outlier.accepted(22, 1e8 - 2, 1e8 - 3, 1e-5), "persistent small changes");
}

void fibre_anderson() {
    using wf::slim_probe::FibreAnderson;
    using wf::slim_probe::kAaM;
    using wf::slim_probe::solve_small_spd;

    // Direct linear solver checks: SPD, pivoting, singular, non-finite, and bounds.
    {
        const double A[4] = {4.0, 1.0, 1.0, 3.0};
        const double b[2] = {1.0, 2.0};
        double x[2]{};
        check(solve_small_spd(2, A, b, x), "2x2 SPD solve failed");
        near(x[0], 1.0 / 11.0, 1e-12);
        near(x[1], 7.0 / 11.0, 1e-12);

        const double pivot_A[4] = {0.0, 2.0, 1.0, 1.0};
        const double pivot_b[2] = {4.0, 3.0};
        check(solve_small_spd(2, pivot_A, pivot_b, x), "pivoted 2x2 solve failed");
        near(x[0], 1.0, 1e-12);
        near(x[1], 2.0, 1e-12);

        const double singular[4] = {1.0, 2.0, 2.0, 4.0};
        check(!solve_small_spd(2, singular, b, x), "singular system should fail");

        const double nan_A[4] = {1.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0};
        check(!solve_small_spd(2, nan_A, b, x), "non-finite matrix should fail");
        const double inf_b[2] = {std::numeric_limits<double>::infinity(), 1.0};
        check(!solve_small_spd(2, A, inf_b, x), "non-finite rhs should fail");
        check(!solve_small_spd(0, A, b, x), "zero size should fail");
        check(!solve_small_spd(kAaM + 1, A, b, x), "oversized system should fail");
    }

    struct HostAaOps {
        std::vector<double> uv, cand, g_cur, g_prev, t_prev;
        std::vector<std::vector<double>> dg, dt;
        std::vector<double> target;
        double flip_step = 1.0;
        double sv = 1.0;
        bool override_energy = false;
        double forced_energy = 0.0;
        int begin_calls = 0;
        int energy_calls = 0;

        explicit HostAaOps(std::size_t dim)
            : uv(dim, 0.0), cand(dim, 0.0), g_cur(dim, 0.0), g_prev(dim, 0.0), t_prev(dim, 0.0),
              dg(static_cast<std::size_t>(kAaM), std::vector<double>(dim, 0.0)),
              dt(static_cast<std::size_t>(kAaM), std::vector<double>(dim, 0.0)),
              target(dim, 0.0) {}

        static double vec_dot(const std::vector<double>& a, const std::vector<double>& b) {
            return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
        }
        double quad_energy(const std::vector<double>& x) const {
            double e = 0.0;
            for (std::size_t i = 0; i < x.size(); ++i) {
                const double d = x[i] - target[i];
                e += 0.5 * d * d;
            }
            return e;
        }
        void record_diff(int slot) {
            const auto s = static_cast<std::size_t>(slot);
            for (std::size_t i = 0; i < uv.size(); ++i) {
                dg[s][i] = g_cur[i] - g_prev[i];
                dt[s][i] = uv[i] - t_prev[i];
            }
        }
        void save_prev() {
            g_prev = g_cur;
            t_prev = uv;
        }
        double dot_dg_g(int si) const { return vec_dot(dg[static_cast<std::size_t>(si)], g_cur); }
        double dot_dg_dg(int si, int sj) const {
            return vec_dot(dg[static_cast<std::size_t>(si)], dg[static_cast<std::size_t>(sj)]);
        }
        void begin_candidate() {
            ++begin_calls;
            cand = uv;
        }
        void axpy_sub_dt(int si, double gamma) {
            const auto& v = dt[static_cast<std::size_t>(si)];
            for (std::size_t i = 0; i < cand.size(); ++i) cand[i] -= gamma * v[i];
        }
        double candidate_flip_step() const { return flip_step; }
        double candidate_energy(double& min_sv) {
            ++energy_calls;
            min_sv = sv;
            return override_energy ? forced_energy : quad_energy(cand);
        }
        void accept_candidate() { std::swap(uv, cand); }
    };

    // Normal AA(5) steps, uncontaminated t_prev, and circular wraparound past kAaM.
    {
        HostAaOps ops(8);
        ops.uv = {10.0, -9.0, 8.0, -7.0, 6.0, -5.0, 4.0, -3.0};
        const std::vector<double> rates = {0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80};
        FibreAnderson aa;
        int accepted_count = 0;
        for (int iter = 0; iter < 8; ++iter) {
            std::vector<double> x_prev = ops.uv;
            for (std::size_t i = 0; i < ops.uv.size(); ++i) {
                ops.uv[i] = x_prev[i] - rates[i] * x_prev[i];
                ops.g_cur[i] = ops.uv[i] - x_prev[i];
            }
            const std::vector<double> g_of_xk = ops.uv;
            double e_next = ops.quad_energy(ops.uv);
            const double e_before_aa = e_next;
            const bool acc = aa.step(e_next, ops);
            check(ops.t_prev == g_of_xk, "AA contaminated t_prev with extrapolated iterate");
            if (iter == 0) {
                check(!acc && aa.has_prev() && aa.history_size() == 0, "first AA step must only seed history");
            } else {
                check(aa.history_size() == std::min(iter, kAaM), "unexpected AA history size");
                check(aa.head() == iter % kAaM, "unexpected AA circular head");
                if (acc) {
                    ++accepted_count;
                    check(e_next < e_before_aa && aa.rejects() == 0, "accepted AA step must lower energy");
                }
            }
        }
        check(accepted_count >= 5, "normal AA(5) steps should accept acceleration across wraparound");
    }

    // Singular (zero-trace) and non-finite Gram systems.
    {
        HostAaOps ops(2);
        FibreAnderson aa;
        ops.uv = {1.0, 2.0};
        ops.g_cur = {0.5, -0.5};
        double e = 10.0;
        check(!aa.step(e, ops), "seed step should not accelerate");

        // Identical g_cur -> dg == 0 -> tr == 0.
        const auto uv_before = ops.uv;
        check(!aa.step(e, ops), "zero-trace Gram system should reject");
        check(ops.begin_calls == 0 && ops.uv == uv_before && e == 10.0 && aa.rejects() == 1,
              "zero-trace rejection state");

        // Non-finite dot product.
        ops.g_cur = {std::numeric_limits<double>::quiet_NaN(), 0.0};
        check(!aa.step(e, ops), "non-finite Gram dot product should reject");
        check(ops.begin_calls == 0 && aa.rejects() == 2, "non-finite rejection state");
    }

    // L1 norm safeguard (l1 > 20.0).
    {
        HostAaOps ops(2);
        FibreAnderson aa;
        ops.uv = {2.0, 0.0};
        ops.g_cur = {1.0, 0.0};
        double e = 10.0;
        aa.step(e, ops);

        // dg = {0.04, 0}, g_cur = {1.04, 0} => gamma = 26.0 > 20.0.
        ops.uv = {1.9, 0.0};
        ops.g_cur = {1.04, 0.0};
        check(!aa.step(e, ops), "l1 > 20 safeguard should reject");
        check(ops.begin_calls == 0 && aa.rejects() == 1, "l1 safeguard must skip candidate");
    }

    // Flip rejection, singular-value rejection, non-decreasing energy rejection, and 3-rejection reset.
    {
        HostAaOps ops(2);
        FibreAnderson aa;
        ops.uv = {4.0, 0.0};
        ops.g_cur = {-1.0, 0.0};
        double e = 8.0;
        aa.step(e, ops);

        // Rejection 1: flip step < 1.0 (must not evaluate energy).
        ops.uv = {3.0, 0.0};
        ops.g_cur = {-0.75, 0.0};
        ops.flip_step = 0.5;
        e = ops.quad_energy(ops.uv);
        check(!aa.step(e, ops), "flip-bound violation should reject");
        check(ops.energy_calls == 0 && aa.rejects() == 1 && aa.has_prev(), "flip rejection state");

        // Rejection 2: non-positive singular value even with lower energy.
        ops.flip_step = 1.0;
        ops.sv = 0.0;
        ops.override_energy = true;
        ops.forced_energy = 0.01;
        ops.uv = {2.25, 0.0};
        ops.g_cur = {-0.5625, 0.0};
        e = ops.quad_energy(ops.uv);
        check(!aa.step(e, ops), "non-positive min singular value should reject");
        check(ops.energy_calls == 1 && aa.rejects() == 2 && aa.has_prev(), "sv rejection state");

        // Rejection 3: energy does not decrease -> triggers 3-rejection history reset.
        ops.sv = 1.0;
        ops.forced_energy = e;
        ops.uv = {1.6875, 0.0};
        ops.g_cur = {-0.421875, 0.0};
        check(!aa.step(e, ops), "non-decreasing energy should reject");
        check(!aa.has_prev() && aa.history_size() == 0 && aa.head() == 0 && aa.rejects() == 0,
              "three consecutive rejections must reset AA history");

        // Next step reseeds cleanly without extrapolating.
        ops.override_energy = false;
        ops.uv = {1.2, 0.0};
        ops.g_cur = {-0.3, 0.0};
        e = ops.quad_energy(ops.uv);
        check(!aa.step(e, ops) && aa.has_prev() && aa.history_size() == 0,
              "post-reset step should reseed history");
    }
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

Mesh flip_seed() {
    auto m = example();
    m.uv = {{-0.105,1.529},{-1.179,2.044},{-1.680,2.142},{0.292,-2.477}};
    return m;
}

Mesh backtrack_seed() {
    auto m = example();
    m.uv = {{1.315,1.972},{2.39,1.842},{-1.151,2.699},{2.344,1.422}};
    return m;
}

void search() {
    auto m = flip_seed();
    const auto clipped = refine_slim(m,5,0);
    check(clipped.clipped == 1 && clipped.iterations == 5 && !clipped.converged &&
          clipped.final_energy < clipped.initial_energy, "missing flip bound");
    m = backtrack_seed();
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

void compare_slim(const Mesh& reference, const SlimReport& cpu,
                  const Mesh& actual, const SlimReport& device) {
    check(cpu.iterations == device.iterations && cpu.accepted == device.accepted &&
          cpu.clipped == device.clipped && cpu.backtracks == device.backtracks &&
          cpu.converged == device.converged && cpu.metric_pass == device.metric_pass,
          "SLIM decisions differ");
    check(cpu.history.size() == device.history.size() &&
          reference.uv.size() == actual.uv.size(), "SLIM result size differs");
    for (std::size_t i = 0; i < cpu.history.size(); ++i)
        near(device.history[i]/cpu.history[i],1,1e-8);
    // Both validated charts start at zero on each axis.
    double span = 1;
    for (const auto& uv : reference.uv) span = std::max({span,uv[0],uv[1]});
    for (std::size_t i = 0; i < reference.uv.size(); ++i)
        near(std::hypot(reference.uv[i][0]-actual.uv[i][0],
                        reference.uv[i][1]-actual.uv[i][1]),0,1e-8*span);
}

void comparison_checks() {
    auto m = example();
    const auto cpu = refine_slim(m,200,1e-6);
    compare_slim(m,cpu,m,cpu);
    auto mismatch = [&](const Mesh& mesh, const SlimReport& report) {
        try {
            compare_slim(m,cpu,mesh,report);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("SLIM comparison accepted altered output");
    };
    auto altered = cpu;
    ++altered.backtracks;
    mismatch(m,altered);
    altered = cpu;
    altered.history[1] *= 1.001;
    mismatch(m,altered);
    auto shifted = m;
    shifted.uv[1][0] += 1e-5;
    mismatch(shifted,cpu);
}

SlimReport compare_device(std::string_view name, Mesh seed, std::size_t steps,
                          double rtol, const Path& library) {
    auto reference = seed;
    auto direct = seed;
    const auto cpu = refine_slim(reference,steps,rtol);
    const auto device = refine_cudss(direct,steps,rtol,library);
    compare_slim(reference,cpu,direct,device);
    const auto repeat = refine_cudss(seed,steps,rtol,library);
    compare_slim(direct,device,seed,repeat);
    check(std::memcmp(device.history.data(),repeat.history.data(),
                      device.history.size()*sizeof(double)) == 0,
          "nondeterministic cuDSS energy history");
    for (std::size_t i = 0; i < direct.uv.size(); ++i)
        check(std::memcmp(direct.uv[i].data(),seed.uv[i].data(),2*sizeof(double)) == 0,
              "nondeterministic cuDSS coordinates");
    std::cout << name << " faces=" << direct.faces.size() << " steps=" << device.iterations
              << " backtracks=" << device.backtracks << " clipped=" << device.clipped
              << " energy=" << device.final_energy << '\n';
    return device;
}

void rolled(const Path& library) {
    auto m = sheet(97,97,true);
    check(m.vertices.size() == 9409 && m.faces.size() == 18432,"rolled sheet fixture");
    const auto result = library.empty() ? refine_slim(m,12,0) :
                                         compare_device("rolled-sheet",m,12,0,library);
    near(result.final_energy,8.00051277984696,1e-8);
    check(result.iterations == 12 && result.accepted == 12 && !result.converged &&
          result.metric_pass && !result.clipped && !result.backtracks,"rolled sheet convergence");
}

void resident_report() {
    // Host contract only. Four vertices, two faces and five distinct edges.
    // Hand-counted buffers in tests/integration/cudss_direct.py, without trace.
    double uv[]{0,0.25,1,0,1,1,0.25,1};
    wf_slim_output_v1 out{};
    out.uv = uv;
    out.uv_capacity = 8;
    out.iterations = out.analyses = out.factorizations = out.accepted = 1;
    out.nnz = 32;
    out.upload_bytes = 868;
    out.array_bytes = 1476;
    out.download_bytes = 88;
    out.compile_s = 0.1;
    out.setup_s = out.iteration_s = 0.25;
    out.seconds = 0.5;
    const auto seed = example();
    const auto chart = detail::check_chart_details(seed,false);
    const auto validate = [&](const auto& report) {
        slim::check_report(report,seed.vertices.size(),seed.faces.size(),chart.edges,2);
    };
    validate(out);
    auto reject = [&](auto change) {
        auto bad = out;
        change(bad);
        rejects([&] { validate(bad); });
    };
    reject([](auto& bad) { ++bad.upload_bytes; });
    reject([](auto& bad) { --bad.download_bytes; });
    reject([](auto& bad) { --bad.array_bytes; });
    reject([](auto& bad) { --bad.uv_capacity; });
    reject([](auto& bad) { ++bad.factorizations; });
    reject([](auto& bad) { ++bad.analyses; });
    reject([](auto& bad) { bad.trace = bad.uv; });
    reject([](auto& bad) { bad.trace_capacity = 1; });
    reject([](auto& bad) { bad.assembly_s = std::numeric_limits<double>::infinity(); });
    reject([](auto& bad) { bad.compile_s = 0; });
    reject([](auto& bad) { bad.setup_s = bad.seconds + 1; });
    reject([](auto& bad) { bad.iteration_s = -1; });
    reject([](auto& bad) { bad.host_setup_s = bad.setup_s + 1; });
    reject([](auto& bad) { bad.assembly_s = bad.iteration_s + 1; });
    reject([](auto& bad) { bad.factor_s = bad.iteration_s + 1; });
    reject([](auto& bad) { bad.search_s = bad.iteration_s + 1; });
    reject([](auto& bad) { // Self-consistent byte counts for the wrong sparsity.
        bad.nnz = 33;
        bad.upload_bytes = 880;
        bad.array_bytes = 1496;
    });
    reject([](auto& bad) { // An accepted step can reject at most 11 trials.
        bad.backtracks = 12;
        bad.download_bytes = 184;
    });
    out.backtracks = 11;
    out.download_bytes = 176;
    validate(out);
    // Energy alone cannot detect a translated output.
    for (int axis : {0,1}) {
        for (int i=axis; i<8; i+=2) uv[i] += 1;
        rejects([&] { validate(out); });
        for (int i=axis; i<8; i+=2) uv[i] -= 1;
    }
    uv[7] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { validate(out); });
    uv[7] = 1;
    out.iterations = out.factorizations = 2;
    out.accepted = 0;
    out.backtracks = 24;
    out.download_bytes = 280;
    validate(out);
    reject([](auto& bad) { // A stationary step must exhaust all 12 trials.
        --bad.backtracks;
        bad.download_bytes -= 8;
    });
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
            compare_device("two-triangles-one-step",example(),1,0,argv[2]);
            const auto result = compare_device("two-triangles-converged",example(),200,1e-6,argv[2]);
            check(result.converged && result.iterations == 9 && result.metric_pass,"cuDSS convergence");
            near(result.final_energy,8.000000891100262,1e-8);
            check(compare_device("flip-bound",flip_seed(),5,0,argv[2]).clipped == 1,
                  "missing cuDSS flip bound");
            check(compare_device("backtrack",backtrack_seed(),5,0,argv[2]).backtracks == 1,
                  "missing cuDSS backtrack");
            check(compare_device("cylinder",sheet(18,17),200,1e-6,argv[2]).converged,
                  "cuDSS cylinder convergence");
            compare_device("perforated",sheet(23,19,true,true),12,0,argv[2]);
            rolled(argv[2]);
            return 0;
        }
        check(argc == 1,"unexpected arguments");
        fibre_stopping();
        fibre_anderson();
        resident_report();
        comparison_checks();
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
