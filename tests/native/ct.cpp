#include "wf/ct.h"
#include <cmath>
#include <limits>

int main() {
    size_t shape[] = {2, 2, 2};
    uint16_t ct[] = {0, 1, 10, 11, 100, 101, 110, 111};
    uint8_t support[] = {1, 1, 1, 1, 1, 1, 1, 0};
    double origin[] = {0, 0, 0}, spacing[] = {2, 3, 4};
    double xyz[] = {1, 1.5, 2}, normal[] = {0, 0, 1}, offsets[] = {-2, 0, 2, 3};
    float values[4];
    uint8_t valid[4];
    auto run = [&](const uint8_t* mask) {
        return wf_ct_stack_v1(ct, WF_U16, shape, mask, origin, spacing, xyz, normal,
                              1, offsets, 4, values, valid);
    };
    if (run(nullptr) || values[0] != 5.5 || values[1] != 55.5 || values[2] != 105.5 ||
        !valid[0] || !valid[1] || !valid[2] || valid[3] || !std::isnan(values[3])) return 1;
    if (run(support) || !valid[0] || valid[1] || valid[2] || !std::isnan(values[1])) return 2;
    normal[2] = 0;
    if (!run(nullptr)) return 3;
    normal[2] = 1;
    shape[2] = std::numeric_limits<size_t>::max();
    if (!run(nullptr)) return 4;
    return 0;
}
