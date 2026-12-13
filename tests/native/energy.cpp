#include "wf/energy.h"

#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void exercise() {
    char error[256]{};
    constexpr double free = std::numeric_limits<double>::quiet_NaN();
    const double current[]{0, 1, 2, 3}, weights[]{1, 1, 1, 1}, fixed[]{0, free, free, free};
    const double target[]{1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0};
    wf_field_input_v1 field{};
    field.shape_zyx[0] = field.shape_zyx[1] = 1;
    field.nodes = field.shape_zyx[2] = 4;
    for (double& h : field.spacing_xyz) h = 1;
    field.initial = current;
    field.fixed = fixed;
    field.target_xyz = target;
    field.weights = weights;
    field.rtol = 1e-9;
    wf_energy_box_v1 box{{1, 1, 4}, {}, {}, {1, 1, 4}};
    wf_energy_check_v1 state{};
    wf_energy_reactions_v1 empty{};
    check(!wf_energy_check_crop_v1(&field, &field, &box, &empty, &state, error), error);
    check(state.anchors == 1 && state.converged && state.norm == 0 && state.upper < 1e-12 &&
          state.lower > 0.99 && state.lower <= 1, "ramp enclosure");
    uint8_t exact[4]{1, 0, 0, 0};
    double delta[4]{};
    check(wf_energy_residual_v1(&field, exact, delta, 3, error), "accepted short residual");
    check(!wf_energy_residual_v1(&field, exact, delta, 4, error), error);
    for (double value : delta) check(value == 0, "ramp residual");

    wf_energy_update_v1 result{};
    double core[]{9, 0, 0, 0};
    check(wf_energy_finish_v1(&field, &box, nullptr, 1, 0, core, exact, delta, 3, &result, error),
          "accepted short core");
    check(!wf_energy_finish_v1(&field, &box, nullptr, 1, 0, core, exact, delta, 4, &result, error), error);
    check(result.decision == 3 && result.has_exact && result.normal_upper >= 3 &&
          result.step == 0 && result.change == 0, "accepted an uphill update");
    for (unsigned i = 0; i < 4; ++i)
        check(exact[i] && core[i] == current[i] && delta[i] == 0, "retained baseline");

    // Original weighted group with repeated slots. Its center is -3/2.
    const int64_t nodes[]{2, 2, 0, 0}, groups[]{5, 5};
    const double coeff[]{0.25, 0.75, 1, 0}, mass[]{3, 1}, goals[]{0, 0};
    wf_energy_rows_v1 rows{2, 2, nodes, groups, coeff, mass, goals, 0, nullptr, nullptr};
    int64_t keys[4]{};
    size_t count{};
    check(wf_energy_keys_v1(&rows, keys, 3, &count, error), "short reaction keys");
    check(!wf_energy_keys_v1(&rows, keys, 4, &count, error), error);
    check(count == 2 && keys[0] == 0 && keys[1] == 2, "incorrect stencil inventory");
    const double values[]{0, 2};
    double intervals[4]{};
    check(wf_energy_reaction_v1(&rows, keys, 1, values, intervals, error), "missing grouped node");
    check(!wf_energy_reaction_v1(&rows, keys, count, values, intervals, error), error);
    check(intervals[0] <= 1.5 && intervals[1] >= 1.5 && intervals[2] <= -1.5 && intervals[3] >= -1.5,
          "weighted-group reaction enclosure");
    box.end[2] = 1;
    field.nodes = field.shape_zyx[2] = 2;
    check(wf_energy_finish_v1(&field, &box, &rows, 1, 0, core, exact, delta, 1, &result, error),
          "missing exterior values");
    box.end[2] = 2;
    check(wf_energy_finish_v1(&field, &box, nullptr, 1, 0, core, exact, delta, 2, &result, error),
          "guarded crop without halo");
}
}  // namespace

int main() {
    try {
        exercise();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "energy: %s\n", e.what());
        return 1;
    }
}
