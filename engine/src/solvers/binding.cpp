#include "wf/solver.h"
#include "wf/prepared.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

extern "C" int wf_solve_rows_v1(const char* data, size_t length, size_t budget,
                                size_t width, size_t workers, size_t factor, int amg,
                                double* field, size_t capacity, wf_report_v1* result) {
    if (!result) return 1;
    *result = {};
    try {
        if (!data || !field || (amg != 0 && amg != 1) || (amg && width) ||
            (!width && (factor || workers != 1)))
            throw std::invalid_argument("invalid solver buffers or strategy");
        auto problem = wf::Problem::parse({data, length});
        if (problem.nodes() > capacity)
            throw std::invalid_argument("insufficient field capacity");
        if (width) problem.partition(width, workers, factor);
        if (amg) problem.use_amg();
        const auto state = problem.advance(problem.initial(), budget);
        const auto report = problem.verify(state);
        result->nodes = problem.nodes();
        result->rows = problem.rows();
        result->iterations = state.iterations;
        result->amg_levels = amg ? problem.amg_levels() : 0;
        result->residual_norm = report.residual_norm;
        result->relative_residual = report.relative_residual;
        result->energy = report.energy;
        result->rtol = wf::tolerance;
        result->converged = report.converged;
        std::snprintf(result->problem_sha256, sizeof result->problem_sha256, "%s", problem.digest().c_str());
        std::copy(state.field.begin(), state.field.end(), field);
        return 0;
    } catch (const std::exception& error) {
        std::snprintf(result->error, sizeof result->error, "%s", error.what());
    } catch (...) {
        std::snprintf(result->error, sizeof result->error, "unknown native failure");
    }
    return 1;
}
