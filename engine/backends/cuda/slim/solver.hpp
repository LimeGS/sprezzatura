#pragma once

#include "slim.h"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace wf::slim_probe {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Mesh {
    int n, nf;
    std::vector<double> grad, area;
    std::vector<int> offsets, refs, rows, cols, csr, rhs_offsets, rhs_refs;
    double total_area = 0;
};

void solve_device(const wf_slim_input_v1&, const Mesh&, wf_slim_output_v1&, Clock::time_point);

// The numerical control flow is shared with the CPU kernel tests. The device
// implementation keeps the solution and both UV buffers resident between steps.
template<class Backend>
void iterate(const wf_slim_input_v1& input, const Mesh& mesh, wf_slim_output_v1& result,
             Clock::time_point start, Backend& backend) {
    auto check_deadline = [&] {
        if (elapsed(start) > input.timeout_s) throw std::runtime_error("SLIM time limit exceeded");
    };
    check_deadline();
    const auto initial = backend.initial_energy() / mesh.total_area;
    if (!(initial > 0 && std::isfinite(initial))) throw std::runtime_error("invalid initial energy");
    result.history[0] = initial;
    backend.assemble();
    backend.analyze();
    ++result.analyses;
    result.setup_s = elapsed(start);
    const auto loop_start = Clock::now();
    for (int i = 0; i < input.max_iterations; ++i) {
        check_deadline();
        const auto before = result.history[i];
        auto mark = Clock::now();
        if (i) backend.assemble();
        result.assembly_s += elapsed(mark);
        mark = Clock::now();
        backend.solve();
        ++result.factorizations;
        result.factor_s += elapsed(mark);
        mark = Clock::now();
        double step = backend.bound();
        if (!(step > 0 && step <= 1)) throw std::runtime_error("invalid flip bound");
        if (step < 1) ++result.clipped;
        double after = before;
        for (int attempt = 0; attempt < 12; ++attempt) {
            check_deadline();
            const double candidate = backend.trial(step) / mesh.total_area;
            if (candidate > 0 && candidate < before) {
                backend.accept();
                ++result.accepted;
                after = candidate;
                break;
            }
            step *= 0.5;
            ++result.backtracks;
        }
        result.search_s += elapsed(mark);
        result.history[++result.iterations] = after;
        if (i >= 1 && (before - after) / before < input.tolerance) {
            result.converged = 1;
            break;
        }
    }
    backend.finish();
    check_deadline();
    result.iteration_s = elapsed(loop_start);
}
}  // namespace wf::slim_probe
