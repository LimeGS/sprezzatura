#pragma once
// Shared raster quad triangulation and triangle-connected component builder
// for multi-turn face filtering, cut evaluation, and distortion checks.

#include <cstddef>
#include <numeric>
#include <vector>

namespace raster_topology {

using Index = std::size_t;

// Visit all active triangles on a rows x cols raster using the canonical
// quad-diagonal tie-break rule:
//   - If top-left (a) and bottom-right (e) are both active, split along (a, e)
//     into (b, a, e) and (d, a, e).
//   - Otherwise, split along (b, d) into (a, b, d) and (e, b, d).
// The visitor is invoked with (i, j, k) only when all three vertices are active,
// with vertex i at the right-angle corner of the raster triangle.
template <typename Active, typename Visitor>
inline void for_each_raster_triangle(Index rows, Index cols, Active&& is_active, Visitor&& on_triangle) {
    auto emit = [&](Index i, Index j, Index k) {
        if (is_active(i) && is_active(j) && is_active(k)) {
            on_triangle(i, j, k);
        }
    };
    for (Index r = 0; r + 1 < rows; ++r) {
        for (Index c = 0; c + 1 < cols; ++c) {
            const Index a = r * cols + c;
            const Index b = a + 1;
            const Index d = a + cols;
            const Index e = d + 1;
            if (is_active(a) && is_active(e)) {
                emit(b, a, e);
                emit(d, a, e);
            } else {
                emit(a, b, d);
                emit(e, b, d);
            }
        }
    }
}

struct TriangleComponents {
    std::vector<Index> parent;
    std::vector<bool> in_face;

    Index find(Index x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    Index find(Index x) const {
        while (parent[x] != x) {
            x = parent[x];
        }
        return x;
    }

    void unite(Index a, Index b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[b] = a;
    }
};

template <typename Active>
inline TriangleComponents build_triangle_components(Index rows, Index cols, Active&& is_active) {
    const Index n = rows * cols;
    TriangleComponents comp;
    comp.parent.resize(n);
    std::iota(comp.parent.begin(), comp.parent.end(), Index{0});
    comp.in_face.assign(n, false);

    for_each_raster_triangle(rows, cols, is_active, [&](Index i, Index j, Index k) {
        comp.in_face[i] = comp.in_face[j] = comp.in_face[k] = true;
        comp.unite(i, j);
        comp.unite(j, k);
    });
    return comp;
}

} // namespace raster_topology
