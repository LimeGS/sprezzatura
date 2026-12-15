#include "wf/ct.h"
#include <cmath>
#include <limits>

namespace {
struct Source {
    size_t calls = 0;
    bool fail = false;
    bool touched_next = false;
};

int read_ramp(void* context, const size_t* lo, const size_t* hi, double* out) {
    auto& source = *static_cast<Source*>(context);
    ++source.calls;
    if (source.fail) return 1;
    for (size_t a = 0; a < 3; ++a)
        if (lo[a] >= hi[a] || hi[a] - lo[a] > 33) return 1;
    if (hi[2] > 32) source.touched_next = true;
    for (size_t z = lo[0]; z < hi[0]; ++z)
        for (size_t y = lo[1]; y < hi[1]; ++y)
            for (size_t x = lo[2]; x < hi[2]; ++x)
                *out++ = 100.0 * z + 10.0 * y + x;
    return 0;
}
} // namespace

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

    // The full volume cannot fit in size_t. Sampling along Z, with
    // anisotropic spacing, requires just one x-column on the integer edge.
    Source source;
    shape[0] = shape[1] = shape[2] = 1ULL << 30;
    size_t chunks[] = {16, 32, 32};
    auto gather = [&] {
        return wf_ct_crop_stack_v1(read_ramp, &source, shape, chunks, origin, spacing,
                                   xyz, normal, 1, offsets, 4, values, valid);
    };
    xyz[0] = 62;
    if (gather() || source.touched_next || source.calls != 4 ||
        values[0] != 36 || values[1] != 86 || values[2] != 136 || values[3] != 161)
        return 5;
    xyz[0] = 63;
    if (gather() || !source.touched_next || !valid[1] || values[1] != 86.5) return 6;
    source.fail = true;
    source.calls = 0;
    if (gather() != 2 || source.calls != 1) return 7;
    chunks[1] = 0;
    if (gather() != 1 || source.calls != 1) return 8;
    chunks[1] = 32;
    xyz[0] = std::numeric_limits<double>::quiet_NaN();
    if (gather() || source.calls != 1 || valid[0] || !std::isnan(values[0])) return 9;
    return 0;
}
