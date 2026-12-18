#include "wf/restrict.h"

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
using Index = std::int64_t;

void check(bool valid, const char* detail) {
    if (!valid) throw std::runtime_error(detail);
}

void gather() {
    char error[256]{};
    const Index shape[] = {2, 3, 5};
    const Index flat[] = {29, 1, 29, 4};
    Index keys[12], starts[5], order[4], local[4];
    size_t count = 0;
    check(!wf_node_plan_v1(shape, 2, flat, 4, keys, starts, order, local, &count, error), error);
    check(count == 3 && starts[2] == 2 && starts[3] == 4 &&
              order[2] == 0 && order[3] == 2 && local[3] == 1,
          "edge chunk or duplicate gather offsets");
    const Index huge[] = {1, 2, std::numeric_limits<Index>::max()};
    check(wf_node_plan_v1(huge, 1, flat, 4, keys, starts, order, local, &count, error) && *error,
          "accepted overflowing domain");
    check(!wf_node_plan_v1(shape, 1, nullptr, 0, nullptr, starts, nullptr, nullptr, &count, error)
              && !count && starts[0] == 0, "empty gather");
}

void stencil() {
    char error[256]{};
    const Index repeated[] = {1, 1, 1, 2, 2, 2};
    const double original[] = {1e20, 1, -1e20, 0, 2, -1};
    double folded[6];
    check(!wf_stencil_fold_v1(3, 2, 3, repeated, original, folded, error), error);
    check(folded[0] == 1 && folded[1] == 0 && folded[2] == 0 &&
              folded[3] == 0 && folded[4] == 1 && folded[5] == 0, "wrong repeated slot");
    check(wf_stencil_fold_v1(3, 1, 2, repeated, original, folded, error), "inexact fold");
    check(wf_stencil_fold_v1(2, 2, 3, repeated, original, folded, error), "invalid node");
    const Index lo[] = {0, 0, 1}, hi[] = {1, 1, 4};
    const Index nodes[] = {3, 1, 9, 8, 0, 0}, groups[] = {9, 9, -1};
    const double coeff[] = {0.25, 0.75, 2, 1, 1, 0}, weight[] = {1, 1, 2}, target[] = {5, 3, 0};
    wf_stencils_v1 source{{1, 1, 10}, 3, 2, nodes, coeff, coeff, weight, target, groups,
                          0, nullptr, nullptr};
    wf_stencil_plan_v1* raw = nullptr;
    wf_stencil_view_v1 view{};
    check(!wf_stencil_plan_create_v1(&source, lo, hi, &raw, &view, error), error);
    std::unique_ptr<wf_stencil_plan_v1, decltype(&wf_stencil_plan_free_v1)>
        plan(raw, wf_stencil_plan_free_v1);
    check(view.nnz == 2 && view.rows == 2 && view.exterior == 2 &&
              view.indices[0] == 0 && view.indices[1] == 2 && view.data[0] == 0.75 &&
              view.indptr[2] == 2 && view.groups[0] == 0 && view.groups[1] == 0,
          "incorrect restriction or missing exterior-only member");
    const double values[] = {2, 7};
    double out[2];
    check(!wf_stencil_targets_v1(2, 2, target, 2, view.outside_slots,
                                 view.outside_coefficients, values, out, error), error);
    check(out[0] == 5 && out[1] == -8, "shifted exterior target");
    const Index bad[] = {2, 2};
    check(wf_stencil_targets_v1(2, 2, target, 2, bad, view.outside_coefficients, values,
                                out, error) && *error, "accepted overlapping slots");
    const Index offsets[] = {0, 3, 2};
    int gauge = 0;
    check(wf_constraint_gauge_v1(2, 0, 2, offsets, coeff, weight, groups, &gauge, error) && *error,
          "accepted malformed gauge offsets");
}

void gauge() {
    char error[256]{};
    const Index groups[] = {-1, -1};
    const double coeff[] = {1, std::numeric_limits<double>::quiet_NaN()}, weight[] = {1, 1};
    int anchored = 0;
    check(wf_constraint_gauge_v1(2, 1, 2, nullptr, coeff, weight, groups, &anchored, error) && *error,
          "accepted invalid coefficient after absolute witness");
    const auto original = std::fegetround();
    if (original != -1 && !std::fesetround(FE_DOWNWARD)) {
        const auto status = wf_constraint_gauge_v1(1, 1, 1, nullptr, coeff, weight, groups,
                                                   &anchored, error);
        check(!std::fesetround(original), "cannot restore rounding mode");
        check(status && *error, "accepted directed rounding for gauge");
    }
    check(!wf_constraint_gauge_v1(1, 1, 1, nullptr, coeff, weight, groups, &anchored, error)
              && anchored, "lost gauge with round-to-nearest");
}

void fp32_gauge() {
    char error[256]{};
    const Index labels[] = {-1, -1}, grouped[] = {42, 42}, offsets[] = {0, 1, 2};
    const double data[] = {1, -1 + std::ldexp(1.0, -30)};
    const double centered[] = {1, 1 + std::ldexp(1.0, -30)};
    const double weights[] = {1, 1};
    int anchored = 0;
    check(!wf_constraint_gauge_v1(1, 2, 2, nullptr, data, weights, labels, &anchored, error) &&
              anchored, "FP64 absolute gauge");
    check(wf_constraint_gauge_fp32_v1(1, 2, 2, nullptr, data, weights, labels, &anchored, error) &&
              *error, "lost FP32 plain gauge accepted");
    check(wf_constraint_gauge_fp32_v1(2, 0, 2, offsets, centered, weights, grouped, &anchored, error) &&
              *error, "lost FP32 group gauge accepted");
    const double same[] = {1, 1};
    check(!wf_constraint_gauge_fp32_v1(2, 0, 2, offsets, same, weights, grouped, &anchored, error) &&
              !anchored, "invariant group needs no witness");
    check(!wf_constraint_gauge_fp32_v1(2, 0, 2, offsets, data, weights, grouped, &anchored, error) &&
              anchored, "reliable group witness rejected");
}

void stack() {
    char error[256]{};
    const Index offsets[] = {0, 2, 2, 3}, labels[] = {0, 0, -1}, rows[] = {1, 2};
    wf_row_layout_v1 layout{3, 3, 2, offsets, labels, rows};
    Index csr[7], groups[6], exterior[4];
    check(!wf_stencil_stack_v1(&layout, &layout, csr, groups, exterior, error), error);
    check(csr[4] == 5 && csr[5] == 5 && csr[6] == 6 && groups[3] == 1 && groups[4] == 1 &&
              groups[5] == -1 && exterior[2] == 4 && exterior[3] == 5,
          "combined constraints lost row locations or group namespaces");
    auto invalid = layout;
    invalid.rows = std::numeric_limits<size_t>::max();
    check(wf_stencil_stack_v1(&layout, &invalid, csr, groups, exterior, error) && *error,
          "accepted oversized row inventory");
    invalid = layout;
    const Index wrong[] = {0, 3};
    invalid.exterior_rows = wrong;
    check(wf_stencil_stack_v1(&layout, &invalid, csr, groups, exterior, error) && *error,
          "accepted invalid exterior row");
}
}  // namespace

int main() {
    gather();
    stencil();
    gauge();
    fp32_gauge();
    stack();
}
