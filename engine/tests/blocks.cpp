#include "wf/blocks.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
void check(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

void exercise() {
    char error[256]{};
    check(wf_engine_abi_v1() == 1, "engine ABI");
    const int64_t visit[]{0, 1, 2};
    wf_block_geometry_v1 grid{{1,1,7}, 3, 3, visit, 1, 1};
    const size_t lo[]{0,0,2}, hi[]{1,1,7};
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    double field[]{2,3,4,5,6}, fixed[5]{};
    const double delta[]{1,1,1,1,1}, anchors[]{nan,nan,42,nan,nan};
    check(!wf_prepare_crop_v1(&grid, lo, hi, 5, anchors, delta, field, fixed, error), error);
    check(field[0] == 2 && field[1] == 4 && field[2] == 4 && field[4] == 7, "coarse ownership");
    check(fixed[0] == 2 && std::isnan(fixed[1]) && fixed[2] == 42 && std::isnan(fixed[4]), "halo or anchor");
    check(wf_prepare_crop_v1(&grid, lo, hi, 4, anchors, delta, field, fixed, error), "short field");
    grid.visit_count = 2;
    check(wf_prepare_crop_v1(&grid, lo, hi, 5, anchors, delta, field, fixed, error), "short visit table");
    grid.visit_count = 3;
    const int64_t flat[]{0, 4, 3, 3, 1};
    int64_t destinations[5], zyx[15];
    size_t count{};
    check(!wf_exterior_v1(&grid, 5, flat, nullptr, field, &count, destinations, zyx, error), error);
    check(count == 3 && destinations[0] == 1 && destinations[2] == 3 && field[0] == 0 &&
          zyx[2] == 4 && zyx[5] == 3 && zyx[8] == 3, "duplicate exterior and auto gauge");
    check(!wf_apply_exterior_v1(5, field, count, destinations, delta, error), error);
    check(field[1] == 5 && field[3] == 7, "exterior interpolation");
    const int64_t bad[]{-1};
    check(wf_exterior_v1(&grid, 1, bad, nullptr, field, &count, destinations, zyx, error), "negative index");
    const int64_t ids[]{1,4}, local[]{1,2,4}, order[]{1,2,0};
    const double data[]{7,11};
    check(!wf_gather_fixed_v1(2, ids, data, 3, local, order, 5, field, error), error);
    check(field[0] == 11 && field[1] == 7 && std::isnan(field[2]), "fixed node gather");
    grid.shape[0] = SIZE_MAX;
    check(wf_prepare_crop_v1(&grid, lo, hi, 5, anchors, delta, field, fixed, error), "shape overflow");

    wf_block_progress_v1 state{1,0,0,0,0,1,0};
    check(wf_record_block_v1(&state, 1, 0, 2, 1, 0, 0, 4, 1, error), "nonconvergence accepted");
    check(!wf_record_block_v1(&state, 1, 0, 2, 1, 0, 1, 4, 0.25, error), error);
    check(wf_record_block_v1(&state, 1, 0, 2, 1, 1, 0, 1, 1, error), "duplicate commit");
    check(!wf_record_block_v1(&state, 1, 1, 2, 1, 1, 0, 2, 1, error), error);
    check(state.anchors_checked && state.nonconverged == 1 && state.damped == 1 &&
          state.largest_change == 4 && state.minimum_step == 0.25, "sweep stats");
    check(!wf_record_block_v1(&state, 2, 0, 2, 1, 1, 0, 1, 1, error), error);
    check(state.sweep == 2 && state.next_block == 1 && state.largest_change == 1 && !state.damped, "restart");
}
}  // namespace

int main() {
    try {
        exercise();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "block engine: %s\n", e.what());
        return 1;
    }
}
