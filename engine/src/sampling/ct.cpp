#include "wf/ct.h"

#include <cmath>
#include <limits>

namespace {
using std::isfinite;

template <typename T>
int sample(const T* ct, const size_t* shape, const uint8_t* support,
           const double* origin, const double* spacing, const double* xyz,
           const double* normals, size_t pixels, const double* offsets, size_t layers,
           float* values, uint8_t* valid) {
    size_t bytes = sizeof(T);
    for (size_t a = 0; a < 3; ++a) {
        if (shape[a] < 2 || shape[a] > std::numeric_limits<size_t>::max() / bytes ||
            !isfinite(origin[a]) || !isfinite(spacing[a]) || spacing[a] <= 0)
            return 1;
        bytes *= shape[a];
    }
    for (size_t d = 0; d < layers; ++d)
        if (!isfinite(offsets[d])) return 1;
    for (size_t i = 0; i < pixels; ++i) {
        const double* p = xyz + 3 * i;
        const double* n = normals + 3 * i;
        const bool covered = isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
        if (covered) {
            const auto norm = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
            if (!isfinite(norm) || std::abs(norm - 1.0) > 1e-7) return 1;
        }
        for (size_t d = 0; d < layers; ++d) {
            const size_t j = d * pixels + i;
            valid[j] = 0;
            values[j] = std::numeric_limits<float>::quiet_NaN();
            if (!covered) continue;
            size_t lower[3];
            double fraction[3];
            bool observed = true;
            for (size_t a = 0; a < 3; ++a) {
                const auto axis = 2 - a; // map XYZ world to ZYX array
                const double v = (p[axis] + offsets[d] * n[axis] - origin[axis]) / spacing[axis];
                if (!isfinite(v) || v < 0 || v > static_cast<double>(shape[a] - 1)) {
                    observed = false;
                    break;
                }
                lower[a] = static_cast<size_t>(v);
                fraction[a] = v - static_cast<double>(lower[a]);
            }
            if (!observed) continue;

            double sum = 0;
            for (unsigned corner = 0; corner < 8; ++corner) {
                double weight = 1;
                size_t index = 0;
                for (unsigned a = 0; a < 3; ++a) {
                    const unsigned hi = (corner >> (2 - a)) & 1U;
                    weight *= hi ? fraction[a] : 1 - fraction[a];
                    if (weight == 0) break; // upper boundary may have no next voxel
                    if (lower[a] + hi >= shape[a]) return 1;
                    index = index * shape[a] + lower[a] + hi;
                }
                if (weight == 0) continue;
                if ((support && !support[index]) || !isfinite(ct[index])) {
                    observed = false;
                    break;
                }
                sum += weight * static_cast<double>(ct[index]);
            }
            if (observed && isfinite(sum) && std::abs(sum) <= std::numeric_limits<float>::max()) {
                values[j] = static_cast<float>(sum);
                valid[j] = 1;
            }
        }
    }
    return 0;
}
} // namespace

extern "C" int wf_ct_stack_v1(const void* ct, int type, const size_t* shape,
                               const uint8_t* support, const double* origin,
                               const double* spacing, const double* xyz, const double* normals,
                               size_t pixels, const double* offsets, size_t layers,
                               float* values, uint8_t* valid) {
    if (!ct || !shape || !origin || !spacing || !xyz || !normals || !offsets ||
        !values || !valid || !pixels || !layers || pixels > 64000000 / layers)
        return 1;
    auto run = [&]<typename T>() {
        return sample(static_cast<const T*>(ct), shape, support, origin, spacing,
                      xyz, normals, pixels, offsets, layers, values, valid);
    };
    switch (type) {
        case WF_U8: return run.operator()<uint8_t>();
        case WF_U16: return run.operator()<uint16_t>();
        case WF_F32: return run.operator()<float>();
        case WF_F64: return run.operator()<double>();
        default: return 1;
    }
}
