#include "wf/relations.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected robust relation weight");
}
}

int main() {
    // Three grouped observations have residuals 0, 2, 100. Their profiled
    // Huber score is zero at 2. The last observation is absolute.
    size_t offsets[] = {0, 1, 2, 3, 5}, columns[] = {0, 1, 2, 0, 1};
    double data[] = {1, 1, 1, 1, -1}, weights[] = {1, 1, 1, 3}, targets[] = {0, 0, 0, 2};
    int64_t groups[] = {8, 8, 8, -1};
    double x[] = {0, 2, 100}, factors[4]{}, effective[4]{};
    wf_field_input_v1 p{};
    p.nodes = 3;
    p.device = -1;
    p.rows = 4;
    p.nnz = 5;
    p.indptr = offsets;
    p.indices = columns;
    p.data = data;
    p.targets = targets;
    p.row_weights = weights;
    p.groups = groups;
    char error[256];
    auto call = [&](const double* center = nullptr, size_t count = 0, double delta = 2, size_t capacity = 4) {
        int result = wf_robust_weights_v1(&p, x, 3, delta, center, count, effective, factors, capacity, error);
        check(bool(result) == bool(error[0]));
        return result == 0;
    };
    check(call());
    check(factors[0] == 1 && factors[1] == 1 && factors[2] == 1. / 49);
    check(factors[3] == .5 && effective[3] == 1.5 && effective[2] == factors[2]);
    double center[] = {1, 0, 0, 1};
    check(call(center, 4));
    check(factors[0] == 1 && factors[1] == 1 && factors[2] == .02 && effective[3] == 1.5);
    center[0] = 0;
    center[2] = 1;
    check(call(center, 4));
    check(factors[0] == .02 && factors[1] == 1. / 49 && factors[2] == 1);
    center[2] = 0;
    check(call(center, 4) && factors[2] == .02);
    weights[2] = 0;
    check(call() && effective[2] == 0 && factors[2] == 2. / 99);
    check(!call(center, 3) && !call(nullptr, 4) && !call(nullptr, 0, 0) && !call(nullptr, 0, 1, 3));
    center[0] = 1;
    center[1] = 2;
    center[2] = 1;
    check(call(center, 4)); // weighted mean is 26
    check(factors[0] == 2. / 26 && factors[1] == 2. / 24 && factors[2] == 2. / 74);
    check(effective[2] == 0 && effective[3] == 1.5);
    center[0] = std::numeric_limits<double>::infinity();
    check(!call(center, 4));
    center[0] = -1;
    check(!call(center, 4));
    columns[4] = 0;
    check(!call());
    columns[4] = 1;
    p.rows = p.nnz = 0;
    check(wf_robust_weights_v1(&p, x, 3, 2, nullptr, 0, nullptr, nullptr, 0, nullptr) == 0);
    x[0] = std::numeric_limits<double>::quiet_NaN();
    check(!call());
}
