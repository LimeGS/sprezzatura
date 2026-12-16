#include "wf/ct.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using std::isfinite;
using Index = std::array<size_t, 3>;

struct Stencil {
    Index lower;
    std::array<double, 3> fraction;
};

bool request(const size_t* shape, const double* origin, const double* spacing,
             const double* xyz, const double* normals, size_t pixels,
             const double* offsets, size_t layers, float* values, uint8_t* valid) {
    if (!shape || !origin || !spacing || !xyz || !normals || !offsets ||
        !values || !valid || !pixels || !layers || pixels > 64000000 / layers)
        return false;
    for (size_t a = 0; a < 3; ++a) {
        if (shape[a] < 2 || !isfinite(origin[a]) || !isfinite(spacing[a]) ||
            spacing[a] <= 0) return false;
    }
    for (size_t d = 0; d < layers; ++d)
        if (!isfinite(offsets[d])) return false;
    for (size_t i = 0; i < pixels; ++i) {
        const auto* p = xyz + 3 * i;
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2])) continue;
        const auto* n = normals + 3 * i;
        const auto norm = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
        if (!isfinite(norm) || std::abs(norm - 1.0) > 1e-7) return false;
    }
    std::fill_n(values, pixels * layers, std::numeric_limits<float>::quiet_NaN());
    std::fill_n(valid, pixels * layers, 0);
    return true;
}

bool locate(Stencil& s, const size_t* shape, const double* origin, const double* spacing,
            const double* p, const double* n, double offset) {
    for (size_t a = 0; a < 3; ++a) {
        const auto axis = 2 - a; // map XYZ world to ZYX array
        const double v = (p[axis] + offset * n[axis] - origin[axis]) / spacing[axis];
        if (!isfinite(v) || v < 0 || v > static_cast<double>(shape[a] - 1)) return false;
        s.lower[a] = static_cast<size_t>(v);
        s.fraction[a] = v - static_cast<double>(s.lower[a]);
    }
    return true;
}

template <typename T>
void interpolate(const T* ct, const size_t* shape, const uint8_t* support,
                 const Stencil& s, float& value, uint8_t& valid) {
    double sum = 0;
    for (unsigned corner = 0; corner < 8; ++corner) {
        double weight = 1;
        size_t index = 0;
        for (unsigned a = 0; a < 3; ++a) {
            const unsigned hi = (corner >> (2 - a)) & 1U;
            weight *= hi ? s.fraction[a] : 1 - s.fraction[a];
            if (weight == 0) break; // upper boundary may have no next voxel
            if (s.lower[a] + hi >= shape[a]) return;
            index = index * shape[a] + s.lower[a] + hi;
        }
        if (weight == 0) continue;
        if ((support && !support[index]) || !isfinite(ct[index])) return;
        sum += weight * static_cast<double>(ct[index]);
    }
    if (isfinite(sum) && std::abs(sum) <= std::numeric_limits<float>::max()) {
        value = static_cast<float>(sum);
        valid = 1;
    }
}

// Group on both chunk endpoints. An exact point at the end of a chunk must
// never trigger a read of a missing forward neighbour. The spatial cell
// further bounds each box even for source chunks much larger than 32.
constexpr size_t side = 32;
constexpr size_t batch = 65536;
struct Query {
    std::array<size_t, 9> key;
    Stencil s;
    size_t output;

    size_t upper(size_t a) const { return s.lower[a] + (s.fraction[a] > 0); }
};

bool gather(wf_ct_read_v1 read, void* context, std::vector<Query>& queries,
            double* crop, float* values, uint8_t* valid) {
    std::sort(queries.begin(), queries.end(), [](const Query& a, const Query& b) {
        return a.key < b.key;
    });
    for (size_t first = 0, end = 0; first < queries.size(); first = end) {
        Index lo = queries[first].s.lower, hi{}, shape{};
        end = first;
        while (end < queries.size() && queries[first].key == queries[end].key) {
            const Query& q = queries[end++];
            for (size_t a = 0; a < 3; ++a) {
                lo[a] = std::min(lo[a], q.s.lower[a]);
                hi[a] = std::max(hi[a], q.upper(a) + 1);
            }
        }
        if (read(context, lo.data(), hi.data(), crop)) return false;
        for (size_t a = 0; a < 3; ++a) shape[a] = hi[a] - lo[a];
        for (size_t k = first; k < end; ++k) {
            auto& q = queries[k];
            for (size_t a = 0; a < 3; ++a) q.s.lower[a] -= lo[a];
            interpolate(crop, shape.data(), nullptr, q.s, values[q.output], valid[q.output]);
        }
    }
    return true;
}
} // namespace

extern "C" int wf_ct_stack_v1(const void* ct, int type, const size_t* shape,
                               const uint8_t* support, const double* origin,
                               const double* spacing, const double* xyz, const double* normals,
                               size_t pixels, const double* offsets, size_t layers,
                               float* values, uint8_t* valid) {
    if (!ct || !request(shape, origin, spacing, xyz, normals, pixels, offsets, layers,
                        values, valid)) return 1;
    auto run = [&]<typename T>() {
        size_t bytes = sizeof(T);
        for (size_t a = 0; a < 3; ++a) {
            if (shape[a] > std::numeric_limits<size_t>::max() / bytes) return 1;
            bytes *= shape[a];
        }
        for (size_t i = 0; i < pixels; ++i) {
            for (size_t d = 0; d < layers; ++d) {
                Stencil s;
                const auto j = d * pixels + i;
                if (locate(s, shape, origin, spacing, xyz + 3*i, normals + 3*i, offsets[d]))
                    interpolate(static_cast<const T*>(ct), shape, support, s, values[j], valid[j]);
            }
        }
        return 0;
    };
    switch (type) {
        case WF_U8: return run.operator()<uint8_t>();
        case WF_U16: return run.operator()<uint16_t>();
        case WF_F32: return run.operator()<float>();
        case WF_F64: return run.operator()<double>();
        default: return 1;
    }
}

extern "C" int wf_ct_crop_stack_v1(wf_ct_read_v1 read, void* context,
                                    const size_t* shape, const size_t* chunks,
                                    const double* origin, const double* spacing,
                                    const double* xyz, const double* normals, size_t pixels,
                                    const double* offsets, size_t layers,
                                    float* values, uint8_t* valid) {
    if (!read || !chunks || !request(shape, origin, spacing, xyz, normals, pixels,
                                     offsets, layers, values, valid)) return 1;
    for (size_t a = 0; a < 3; ++a)
        if (!chunks[a] || shape[a] > (1ULL << 52)) return 1;
    try {
        std::vector<Query> queries;
        queries.reserve(std::min(batch, pixels));
        std::vector<double> crop((side+1)*(side+1)*(side+1));
        for (size_t start = 0; start < pixels; start += batch) {
            for (size_t d = 0; d < layers; ++d) {
                queries.clear();
                for (size_t i = start; i < std::min(pixels, start + batch); ++i) {
                    Query q;
                    if (!locate(q.s, shape, origin, spacing, xyz + 3*i, normals + 3*i, offsets[d]))
                        continue;
                    q.output = d * pixels + i;
                    for (size_t a = 0; a < 3; ++a) {
                        q.key[a] = q.upper(a) / chunks[a];
                        q.key[a+3] = q.s.lower[a] / chunks[a];
                        q.key[a+6] = q.s.lower[a] / side;
                    }
                    queries.push_back(q);
                }
                if (!gather(read, context, queries, crop.data(), values, valid)) return 2;
            }
        }
    } catch (...) {
        return 3; // No exceptions cross the C ABI.
    }
    return 0;
}
