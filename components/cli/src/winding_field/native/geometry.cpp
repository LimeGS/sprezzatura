// Bounded winding-field surface and spiral kernels. The private ABI uses
// contiguous ZYX tiles, flat int64 indices and world-space XYZ triples.
// C++20, binary64 arithmetic, no fast math or multiply-add contraction.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using Index = std::int64_t;
using Byte = std::uint8_t;

enum Status { ok, invalid, rounded_node, underflow, overflow };
constexpr auto index_limit = std::numeric_limits<Index>::max();
constexpr auto exact_limit = Index{1} << 52;

bool volume_shape(const Index *n) {
    return n && n[0] >= 2 && n[1] >= 2 && n[2] >= 2 &&
           n[0] <= index_limit / n[1] / n[2] / Index(sizeof(double));
}

bool triples(Index size) {
    return size >= 0 && size <= index_limit / 3 / Index(sizeof(double));
}
} // namespace

extern "C" int wf_geometry_abi() noexcept { return 1; }

// Preserve the range over all valid samples; only complete cells can contribute
// to the shifted marching-cubes surface. The mask lives at their high corner.
extern "C" int wf_geometry_prepare(const Index *n, const double *values, const Byte *valid,
                                    Byte *mask, double *range, int *active) noexcept {
    if (!volume_shape(n) || !values || !valid || !mask || !range || !active) return invalid;
    const Index row = n[2], plane = n[1] * row;
    double low = std::numeric_limits<double>::infinity(), high = -low;
    bool found = false;
    for (Index z = 0, i = 0; z < n[0]; ++z)
        for (Index y = 0; y < n[1]; ++y)
            for (Index x = 0; x < n[2]; ++x, ++i) {
                mask[i] = 0;
                if (!valid[i]) continue;
                const double value = values[i];
                if (!std::isfinite(value)) return invalid;
                low = std::min(low, value);
                high = std::max(high, value);
                if (x && y && z) {
                    const bool cell = (valid[i - 1] != 0) & (valid[i - row] != 0) &
                        (valid[i - row - 1] != 0) & (valid[i - plane] != 0) &
                        (valid[i - plane - 1] != 0) & (valid[i - plane - row] != 0) &
                        (valid[i - plane - row - 1] != 0);
                    mask[i] = cell;
                    found |= cell;
                }
            }
    *active = found;
    range[0] = low;
    range[1] = high;
    return ok;
}

extern "C" int wf_geometry_shift(const Index *n, const double *values, const Byte *valid,
                                  double level, float *out) noexcept {
    if (!volume_shape(n) || !values || !valid || !out || !std::isfinite(level)) return invalid;
    bool lost = false;
    const Index count = n[0] * n[1] * n[2];
    for (Index i = 0; i < count; ++i) {
        out[i] = valid[i] ? float(values[i] - level) : 0.0f;
        if (!std::isfinite(out[i])) return overflow;
        if (valid[i] && out[i] == 0 && values[i] != level) lost = true;
    }
    return lost ? underflow : ok;
}

// MC uses binary32 for topology. Reconstruct edge crossings from original
// field values before welding. An ambiguous rounded node triggers subdivision
// or a different traversal of the same single cell in the caller.
extern "C" int wf_geometry_vertices(
    const Index *n, const double *values, const Index *low, double level,
    const double *origin, const double *spacing, const double *vertices, Index count,
    Byte *kind, Index *coord, double *position, double *world) noexcept {
    if (!volume_shape(n) || !values || !low || !std::isfinite(level) || !origin || !spacing ||
        !vertices || !triples(count) || !kind || !coord || !position || !world) return invalid;
    const Index stride[] = {n[1] * n[2], n[2], 1};
    for (int d = 0; d < 3; ++d) {
        if (low[d] > index_limit - n[d] || !std::isfinite(origin[d]) ||
            !std::isfinite(spacing[d])) return invalid;
    }
    for (Index i = 0; i < count; ++i) {
        const Index off = 3 * i;
        Index base[3], flat = 0;
        int fractional = 0, axis = 0;
        for (int d = 0; d < 3; ++d) {
            const double v = vertices[off + d];
            if (!(v >= 0 && v <= double(n[d] - 1))) return invalid;
            base[d] = Index(v);
            flat += base[d] * stride[d];
            if (v != double(base[d])) {
                axis = d;
                ++fractional;
            }
            coord[off + d] = 0;
            position[off + d] = v + double(low[d]);
        }
        kind[i] = 4; // multi-axis interior vertex, keyed by position
        if (fractional < 2) {
            const double a = values[flat];
            if (!fractional && a != level) return rounded_node;
            for (int d = 0; d < 3; ++d) {
                coord[off + d] = low[d] + base[d];
                position[off + d] = double(coord[off + d]);
            }
            kind[i] = 0;
            if (fractional && a != level) {
                if (base[axis] + 1 >= n[axis]) return invalid;
                const double b = values[flat + stride[axis]];
                if (!std::isfinite(a) || !std::isfinite(b) || b == a) return invalid;
                if (b == level) {
                    position[off + axis] = double(++coord[off + axis]);
                } else {
                    kind[i] = Byte(axis + 1);
                    position[off + axis] += (level - a) / (b - a);
                }
            }
        }
        for (int d = 0; d < 3; ++d)
            world[off + d] = origin[d] + position[off + 2 - d] * spacing[d];
    }
    return ok;
}

// Stream accepted triangle/node pairs only. cursor = (face, next cell in
// its bounding rectangle), so even a single large face can span many calls.
// Enumeration order is face, then row, then column, including shared edges.
extern "C" int wf_geometry_hits(
    const double *vertices, const double *u, const double *w, Index nv, const Index *faces,
    Index nf, Index nth, double eps, Index *cursor, Index capacity, Index *indices,
    double *points, Index *written) noexcept {
    if (!vertices || !u || !w || !faces || !cursor || !indices || !points || !written ||
        !triples(nv) || !triples(nf) || nth < 1 || nth > 65536 || !(eps >= 0 && eps < 1) ||
        cursor[0] < 0 || cursor[0] > nf || cursor[1] < 0 ||
        !triples(capacity) || !capacity) return invalid;
    *written = 0;
    Index &face = cursor[0], &cell = cursor[1];
    for (; face < nf; ++face, cell = 0) {
        const Index *f = faces + 3 * face;
        for (int j = 0; j < 3; ++j) {
            if (f[j] < 0 || f[j] >= nv || !(std::abs(u[f[j]]) <= exact_limit) ||
                !(std::abs(w[f[j]]) <= exact_limit)) return invalid;
        }
        const double u0 = u[f[0]], u1 = u[f[1]], u2 = u[f[2]];
        const double w0 = w[f[0]], w1 = w[f[1]], w2 = w[f[2]];
        const auto [umin, umax] = std::minmax({u0, u1, u2});
        if (umax - umin > double(nth) / 2) continue; // open theta cut
        const auto [wmin, wmax] = std::minmax({w0, w1, w2});
        const Index c0 = std::max<Index>(Index(std::ceil(umin - eps)), 0);
        const Index c1 = std::min<Index>(Index(std::floor(umax + eps)), nth - 1);
        const Index q0 = Index(std::ceil(wmin - eps)), q1 = Index(std::floor(wmax + eps));
        if (c1 < c0 || q1 < q0) continue;
        const Index nc = c1 - c0 + 1, nq = q1 - q0 + 1;
        if (nq > index_limit / 3 / Index(sizeof(double)) / nth) return invalid;
        const double a1 = w1 - w2, b1 = u2 - u1, a2 = w2 - w0, b2 = u0 - u2;
        const double det = a1 * b2 + b1 * (w0 - w2);
        if (std::abs(det) <= 1e-12) continue;
        for (; cell < nc * nq; ++cell) {
            if (*written == capacity) return ok;
            const Index cc = c0 + cell % nc, qq = q0 + cell / nc;
            const double du = double(cc) - u2, dw = double(qq) - w2;
            const double l1 = (a1 * du + b1 * dw) / det;
            if (l1 < -eps) continue;
            const double l2 = (a2 * du + b2 * dw) / det, l3 = 1.0 - l1 - l2;
            if (l2 < -eps || l3 < -eps) continue;
            const Index out = 3 * (*written)++;
            indices[out] = face;
            indices[out + 1] = cc;
            indices[out + 2] = qq;
            for (int d = 0; d < 3; ++d)
                points[out + d] = l1 * vertices[3 * f[0] + d] + l2 * vertices[3 * f[1] + d] +
                                  l3 * vertices[3 * f[2] + d];
        }
    }
    return ok;
}

// Stable priority at folds: nearest reference radius, then greatest connected
// component area, then the earliest triangle in the original candidate stream.
extern "C" int wf_geometry_resolve(
    Index count, const Index *node, const Index *order, const double *radius,
    const double *rank, Index cells, const double *reference, const double *points,
    double *xyz) noexcept {
    if (!triples(count) || !triples(cells) || !node || !order || !radius || !rank ||
        !reference || !points || !xyz) return invalid;
    Index previous = -1, best = -1;
    double distance = 0;
    for (Index k = 0; k < count; ++k) {
        const Index i = order[k];
        if (i < 0 || i >= count) return invalid;
        const Index j = node[i];
        if (j < 0 || j >= cells || j < previous) return invalid;
        const double error = std::abs(radius[i] - reference[j]);
        if (j != previous || error < distance || (error == distance && rank[i] > rank[best])) {
            previous = j;
            best = i;
            distance = error;
            std::copy_n(points + 3 * i, 3, xyz + 3 * j);
        }
    }
    return ok;
}

// The angular fallback is grouped by column before it reaches this kernel.
// Values are a private working copy. Each selection stays within one column.
extern "C" int wf_geometry_medians(Index count, double *values, Index groups,
                                    const Index *start, double *median) noexcept {
    if (!values || !start || !median || !triples(count) || groups < 1 ||
        groups > count || start[0] != 0) return invalid;
    for (Index k = 0; k < groups; ++k) {
        const Index lo = start[k], hi = k + 1 < groups ? start[k + 1] : count;
        if (lo < 0 || lo >= hi || hi > count) return invalid;
        const Index mid = lo + (hi - lo) / 2;
        for (Index i = lo; i < hi; ++i)
            if (!std::isfinite(values[i])) return invalid;
        std::nth_element(values + lo, values + mid, values + hi);
        median[k] = values[mid];
        if ((hi - lo) % 2 == 0) {
            const double lower = *std::max_element(values + lo, values + mid);
            median[k] = (lower + values[mid]) / 2;
        }
    }
    return ok;
}

// Only original, occupied rows can anchor a repair. A repaired row cannot
// propagate interpolation across a gap of two or more missing rows.
extern "C" int wf_geometry_seams(Index rows, Index cols, const Byte *valid,
                                  const Byte *occupied, double max_jump, double *xyz,
                                  Byte *eligible, Byte *filled) noexcept {
    if (!valid || !occupied || !xyz || !eligible || !filled || rows < 0 || cols < 0 ||
        (cols && rows > index_limit / 3 / Index(sizeof(double)) / cols) ||
        std::isnan(max_jump)) return invalid;
    std::fill_n(filled, rows * cols, Byte{0});
    for (Index r = 0; r < rows; ++r) {
        eligible[r] = r && r + 1 < rows && !occupied[r] && occupied[r - 1] && occupied[r + 1];
        if (!eligible[r]) continue;
        for (Index j = 0; j < cols; ++j) {
            const Index i = r * cols + j;
            if (!valid[i - cols] || !valid[i + cols]) continue;
            const double *a = xyz + 3 * (i - cols), *b = xyz + 3 * (i + cols);
            const double dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
            if (std::sqrt(dx * dx + dy * dy + dz * dz) > max_jump) continue;
            for (int d = 0; d < 3; ++d) xyz[3 * i + d] = (a[d] + b[d]) / 2;
            filled[i] = 1;
        }
    }
    return ok;
}
