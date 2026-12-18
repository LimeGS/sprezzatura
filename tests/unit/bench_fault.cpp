// Inject one bad intermediate SDK result between a valid warm-up and final solve.
#include "wf/field.h"
#include <cstdlib>
#include <dlfcn.h>
#include <string_view>

extern "C" int wf_field_solve_v1(const wf_field_input_v1* input, double* output, size_t capacity,
                                 wf_field_report_v1* report, char error[256]) {
    static auto lib = dlopen(std::getenv("BENCH_SOLVER"), RTLD_NOW | RTLD_LOCAL);
    static auto solve = reinterpret_cast<decltype(&wf_field_solve_v1)>(dlsym(lib, "wf_field_solve_v1"));
    if (!lib || !solve) std::abort();
    static int run = 0;
    bool corrupt = input->maxiter == 4000 && ++run == 2;
    double old = corrupt ? output[capacity - 1] : 0;
    int status = solve(input, output, capacity, report, error);
    if (!status && corrupt)
        output[capacity - 1] = std::string_view(std::getenv("BENCH_FAULT")) == "partial" ? old : 1000000;
    return status;
}
