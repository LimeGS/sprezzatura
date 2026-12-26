#include "wf/disk.hpp"
#include "wf/mesh.hpp"
#include "chart_detail.hpp"
#include "mesh_detail.hpp"
#include "surface_cuda_loader.hpp"
#include "surface_pool.hpp"
#include "surface_solver.hpp"
#include "system_error.hpp"
#include "slabs_detail.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

namespace wf::flow {
namespace {
using Index = std::size_t;
using Face = std::array<Index, 3>;
using Edge = std::array<Index, 2>;
using UV = std::array<double, 2>;
constexpr Index absent = std::numeric_limits<Index>::max();
constexpr std::uint32_t absent32 = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kGlobalBit = 0x8000'0000u;
constexpr Index vertex_limit = 1'000'000, face_limit = 2'000'000;
constexpr Index pixel_limit = 16'000'000;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

template <Index N>
bool finite(const std::array<double, N>& v) {
    return std::all_of(v.begin(), v.end(), [](double d) { return std::isfinite(d); });
}

template <Index N>
std::array<double, N> diff(std::array<double, N> a, const std::array<double, N>& b) {
    for (Index i = 0; i < N; ++i) a[i] -= b[i];
    return a;
}

Vec cross(const Vec& a, const Vec& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}

double dot(const Vec& a, const Vec& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

double norm(const Vec& a) { return std::hypot(a[0], a[1], a[2]); }
double norm(const UV& a) { return std::hypot(a[0], a[1]); }
double det(const UV& a, const UV& b) { return a[0]*b[1] - a[1]*b[0]; }

Vec unit(Vec a) {
    const double length = norm(a);
    require(length > 0 && std::isfinite(length), "invalid surface normal");
    for (double& v : a) v /= length;
    return a;
}

Vec normal(const Mesh& mesh, const Face& f) {
    const auto& v = mesh.vertices;
    return cross(diff(v[f[1]], v[f[0]]), diff(v[f[2]], v[f[0]]));
}

Edge edge(Index a, Index b) { return {std::min(a,b), std::max(a,b)}; }

class Components {
public:
    explicit Components(Index n) : parent(n) {
        for (Index i = 0; i < n; ++i) parent[i] = static_cast<std::uint32_t>(i);
    }

    Index root(Index idx) {
        std::uint32_t i = static_cast<std::uint32_t>(idx);
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }

    void join(Index a, Index b) {
        std::uint32_t ra = static_cast<std::uint32_t>(root(a));
        std::uint32_t rb = static_cast<std::uint32_t>(root(b));
        if (ra > rb) std::swap(ra, rb);
        parent[rb] = ra;
    }

private:
    std::vector<std::uint32_t> parent;
};

struct Topology {
    std::vector<Edge> edges;
    std::vector<Index> component;
    std::vector<bool> boundary;
};

struct HalfEdgeRec {
    std::uint32_t u;
    std::uint32_t v;
    std::uint32_t corner;
};

// The half-edge opposite a corner connects its two neighbouring fans. Both
// corners of each interior edge must join their opposite face's matching
// corners. Edge counts alone miss a bow tie touching at a single vertex.
Topology topology(const Mesh& mesh, detail::ScopedPool* pool = nullptr) {
    auto run_chunks = [&](Index count, Index grain, auto&& fn) {
        if (pool) pool->parallel_chunks(count, grain, fn);
        else detail::parallel_chunks(count, grain, fn);
    };
    const Index n = mesh.vertices.size(), m = mesh.faces.size();
    require(n >= 3 && n <= vertex_limit && m > 0 && m <= face_limit, "mesh size out of range");
    const Vec* vp = mesh.vertices.data();
    const Face* fp = mesh.faces.data();
    run_chunks(n, 32768, [&](Index, Index, Index beg, Index end) {
        for (Index i = beg; i < end; ++i) require(finite(vp[i]), "nonfinite mesh vertex");
    });

    std::vector<HalfEdgeRec> unsorted(3 * m);
    HalfEdgeRec* urp = unsorted.data();
    run_chunks(m, 8192, [&](Index, Index, Index beg, Index end) {
        for (Index i = beg; i < end; ++i) {
            const Face& f = fp[i];
            require(f[0] < n && f[1] < n && f[2] < n, "out-of-range vertex index");
            const Vec e1{vp[f[1]][0] - vp[f[0]][0], vp[f[1]][1] - vp[f[0]][1], vp[f[1]][2] - vp[f[0]][2]};
            const Vec e2{vp[f[2]][0] - vp[f[0]][0], vp[f[2]][1] - vp[f[0]][1], vp[f[2]][2] - vp[f[0]][2]};
            const double cx = e1[1] * e2[2] - e1[2] * e2[1];
            const double cy = e1[2] * e2[0] - e1[0] * e2[2];
            const double cz = e1[0] * e2[1] - e1[1] * e2[0];
            const double area2_sq = cx * cx + cy * cy + cz * cz;
            require(area2_sq > 0.0 && std::isfinite(area2_sq), "degenerate mesh triangle");
            const std::uint32_t fi3 = static_cast<std::uint32_t>(3 * i);
            for (std::uint32_t j = 0; j < 3; ++j) {
                const Index a = f[j], b = f[(j + 1) % 3];
                const std::uint32_t u = static_cast<std::uint32_t>(a < b ? a : b);
                const std::uint32_t v = static_cast<std::uint32_t>(a < b ? b : a);
                urp[3 * i + j] = {u, v, fi3 + j};
            }
        }
    });

    // 1-pass counting sort by u (each vertex has ~3 outgoing edges u < v), then tiny per-u sort!
    std::vector<std::uint32_t> u_ptr(n + 1, 0);
    std::uint32_t* upp = u_ptr.data();
    const Index nr = 3 * m;
    for (Index i = 0; i < nr; ++i) ++upp[urp[i].u + 1];
    for (Index i = 0; i < n; ++i) upp[i + 1] += upp[i];
    std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(n));
    std::uint32_t* ucp = u_cur.data();
    std::vector<HalfEdgeRec> records(nr);
    HalfEdgeRec* rp = records.data();
    for (Index i = 0; i < nr; ++i) {
        const HalfEdgeRec rec = urp[i];
        rp[ucp[rec.u]++] = rec;
    }
    run_chunks(n, 4096, [&](Index, Index, Index beg, Index end) {
        for (Index u = beg; u < end; ++u) {
            const std::uint32_t b = upp[u];
            const std::uint32_t e = upp[u + 1];
            if (e - b > 1) {
                std::sort(rp + b, rp + e, [](const HalfEdgeRec& a, const HalfEdgeRec& b_rec) {
                    return a.v < b_rec.v || (a.v == b_rec.v && a.corner < b_rec.corner);
                });
            }
        }
    });

    Components components(n), fans(nr);
    Topology result;
    result.boundary.resize(n);
    result.edges.reserve(std::min<Index>(nr, nr / 2 + n));

    for (Index p = 0; p < nr;) {
        const std::uint32_t u = rp[p].u;
        const std::uint32_t v = rp[p].v;
        components.join(u, v);
        result.edges.push_back({u, v});
        if (p + 1 < nr && rp[p + 1].u == u && rp[p + 1].v == v) {
            require(p + 2 >= nr || rp[p + 2].u != u || rp[p + 2].v != v, "nonmanifold mesh edge");
            const std::uint32_t k = rp[p].corner;
            const std::uint32_t r = rp[p + 1].corner;
            const std::uint32_t k_face = k / 3, k_off = k % 3;
            const std::uint32_t r_face = r / 3, r_off = r % 3;
            const Index kb = fp[r_face][(r_off + 1) % 3];
            require(fp[k_face][k_off] == kb, "inconsistent triangle winding");
            require(fp[k_face][(k_off + 2) % 3] != fp[r_face][(r_off + 2) % 3],
                    "duplicate triangle");
            fans.join(k, 3 * r_face + (r_off + 1) % 3);
            fans.join(3 * k_face + (k_off + 1) % 3, r);
            p += 2;
        } else {
            result.boundary[u] = result.boundary[v] = true;
            ++p;
        }
    }

    std::vector<std::uint32_t> fan(n, absent32);
    std::uint32_t* fanp = fan.data();
    for (std::uint32_t i = 0; i < nr; ++i) {
        const auto index = fp[i / 3][i % 3];
        const std::uint32_t representative = static_cast<std::uint32_t>(fans.root(i));
        require(fanp[index] == absent32 || fanp[index] == representative, "nonmanifold vertex fan");
        fanp[index] = representative;
    }
    result.component.resize(n);
    Index* compp = result.component.data();
    for (std::uint32_t i = 0; i < n; ++i) {
        require(fanp[i] != absent32, "unreferenced vertex");
        compp[i] = components.root(i);
    }
    return result;
}

struct Intersection {
    std::uint8_t tier = 0; // 0 = cur_horiz (z), 1 = nxt_horiz (z+1), 2 = vertical row (z->z+1)
    Index key_a = 0;       // flat: idx4 in [0, 4*plane) or row-slot; fallback: ordered node id a
    Index key_b = 0;       // flat: unused (0); fallback: ordered node id b
    Vec xyz{};
};

bool same_intersection(const Intersection& a, const Intersection& b) noexcept {
    return a.tier == b.tier && a.key_a == b.key_a && a.key_b == b.key_b;
}

template <class EmitVertex, class EmitFace>
void extract_cell_impl(const std::vector<double>& data, const Geometry& g, double level,
                       Index nx, const std::array<Index, 8>& ids, Index x, Index y, Index z_global,
                       bool flat_mode, Index base_id, EmitVertex&& emit_vertex, EmitFace&& emit_face) {
    // Freudenthal decomposition. Opposite cell faces have the same
    // diagonal in neighbouring cells, including across Z slices.
    constexpr unsigned tetra[6][4] = {
        {0,1,3,7}, {0,1,5,7}, {0,2,3,7}, {0,2,6,7}, {0,4,5,7}, {0,4,6,7}
    };
    std::array<Vec, 8> pos{};
    for (unsigned k = 0; k < 8; ++k) {
        const Shape point{x + (k & 1u), y + ((k >> 1) & 1u), z_global + ((k >> 2) & 1u)};
        for (Index i = 0; i < 3; ++i)
            pos[k][i] = g.origin[i] + g.spacing[i] * static_cast<double>(point[i]);
    }
    for (const auto& tet : tetra) {
        unsigned low[4], high[4], nl = 0, nh = 0;
        for (unsigned k : tet) {
            if (data[ids[k]] <= level) low[nl++] = k;
            else high[nh++] = k;
        }
        if (!nl || !nh) continue;
        auto cut = [&](unsigned l, unsigned h) -> Intersection {
            const unsigned a = low[l], b = high[h];
            if (data[ids[a]] == level) {
                if (flat_mode) {
                    const std::uint8_t tier = static_cast<std::uint8_t>((a >> 2) & 1u);
                    const Index vy = y + ((a >> 1) & 1u);
                    const Index vx = x + (a & 1u);
                    return {tier, (vy * nx + vx) << 2, 0, pos[a]};
                }
                const Index first = base_id + ids[a];
                return {0, first, first, pos[a]};
            }
            // Always interpolate from the low endpoint. This also fixes
            // the order of rounding on each shared edge.
            const long double base = data[ids[a]];
            const double t = (static_cast<long double>(level) - base) / (data[ids[b]] - base);
            require(t > 0 && t < 1, "unresolved level crossing");
            Vec p{};
            for (Index k = 0; k < 3; ++k) p[k] = std::lerp(pos[a][k], pos[b][k], t);
            require(p != pos[a] && p != pos[b], "level crossing rounded to a lattice endpoint");
            if (flat_mode) {
                const unsigned lo_c = std::min(a, b);
                const unsigned hi_c = std::max(a, b);
                const unsigned d = hi_c ^ lo_c;
                const std::uint8_t tier = (d & 4u) ? std::uint8_t{2}
                                                   : static_cast<std::uint8_t>((lo_c >> 2) & 1u);
                const Index vy = y + ((lo_c >> 1) & 1u);
                const Index vx = x + (lo_c & 1u);
                return {tier, ((vy * nx + vx) << 2) | (d & 3u), 0, p};
            }
            const auto e = edge(base_id + ids[a], base_id + ids[b]);
            return {1, e[0], e[1], p};
        };
        const Vec uphill = diff(pos[high[0]], pos[low[0]]);
        auto add = [&](const Intersection& a, const Intersection& b, const Intersection& c) {
            if (same_intersection(a, b) || same_intersection(b, c) || same_intersection(c, a)) return;
            const auto area = cross(diff(b.xyz, a.xyz), diff(c.xyz, a.xyz));
            const double sign = dot(area, uphill);
            require(std::isfinite(sign) && sign != 0, "unresolved level triangle");
            std::uint32_t va = emit_vertex(a);
            std::uint32_t vb = emit_vertex(b);
            std::uint32_t vc = emit_vertex(c);
            if (sign < 0) std::swap(vb, vc);
            emit_face(va, vb, vc);
        };
        if (nl == 1) add(cut(0, 0), cut(0, 1), cut(0, 2));
        else if (nh == 1) add(cut(0, 0), cut(1, 0), cut(2, 0));
        else {
            const auto a = cut(0, 0), b = cut(0, 1), c = cut(1, 1), d = cut(1, 0);
            if (norm(diff(a.xyz, c.xyz)) <= norm(diff(b.xyz, d.xyz))) {
                add(a, b, c);
                add(a, c, d);
            } else {
                add(a, b, d);
                add(b, c, d);
            }
        }
    }
}

std::size_t mix64(std::uint64_t a, std::uint64_t b) noexcept {
    std::uint64_t h = a * 0x9e3779b97f4a7c15ULL;
    h ^= b + 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return static_cast<std::size_t>(h);
}

std::uint32_t fallback_lookup_or_insert(slabs::Builder& b, Index key_a, Index key_b, const Vec& xyz) {
    if (b.fallback_table.empty() || (b.fallback_count + 1) * 2 >= b.fallback_table.size()) {
        std::vector<slabs::Builder::FallbackEntry> old;
        old.swap(b.fallback_table);
        const std::size_t cap = old.empty() ? 1024 : old.size() * 2;
        b.fallback_table.assign(cap, {absent, absent, absent32});
        const std::size_t mask = cap - 1;
        for (const auto& e : old) {
            if (e.val == absent32) continue;
            std::size_t pos = mix64(e.key_a, e.key_b) & mask;
            while (b.fallback_table[pos].val != absent32) pos = (pos + 1) & mask;
            b.fallback_table[pos] = e;
        }
    }
    const std::size_t mask = b.fallback_table.size() - 1;
    std::size_t pos = mix64(key_a, key_b) & mask;
    while (true) {
        auto& entry = b.fallback_table[pos];
        if (entry.val == absent32) {
            require(b.mesh.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
            const auto v = static_cast<std::uint32_t>(b.mesh.vertices.size());
            b.mesh.vertices.push_back(xyz);
            entry = {key_a, key_b, v};
            ++b.fallback_count;
            return v;
        }
        if (entry.key_a == key_a && entry.key_b == key_b) return entry.val;
        pos = (pos + 1) & mask;
    }
}

void fallback_prune(slabs::Builder& b, Index boundary) {
    if (b.fallback_table.empty()) return;
    std::vector<slabs::Builder::FallbackEntry> kept;
    kept.reserve(b.fallback_count);
    for (const auto& e : b.fallback_table) {
        if (e.val != absent32 && e.key_a >= boundary) kept.push_back(e);
    }
    std::size_t cap = 1024;
    while (cap < kept.size() * 2 + 1) cap *= 2;
    b.fallback_table.assign(cap, {absent, absent, absent32});
    b.fallback_count = 0;
    const std::size_t mask = cap - 1;
    for (const auto& e : kept) {
        std::size_t pos = mix64(e.key_a, e.key_b) & mask;
        while (b.fallback_table[pos].val != absent32) pos = (pos + 1) & mask;
        b.fallback_table[pos] = e;
        ++b.fallback_count;
    }
}
} // namespace

void slabs::Builder::append(const Array& field, const Array& mask, const Geometry& geometry,
                            double level, Index first_z) {
    const auto& s = field.shape;
    require(s.size() == 3 && std::isfinite(level), "expected a ZYX field and a finite level");
    require(finite(geometry.origin) && finite(geometry.spacing), "nonfinite field geometry");
    Index nodes = 1;
    for (Index i = 0; i < 3; ++i) {
        require(geometry.spacing[i] > 0, "field spacing must be positive");
        require(s[i] >= 2 && s[i] <= field.data.size() / nodes, "invalid ZYX dimensions");
        nodes *= s[i];
    }
    const bool full = mask.shape.empty() && mask.data.empty();
    require(nodes == field.data.size() && (full || (mask.shape == s && mask.data.size() == nodes)),
            "field or support length mismatch");
    detail::parallel_chunks(nodes, 32768, [&](Index, Index, Index beg, Index end) {
        for (Index i = beg; i < end; ++i) {
            if (!full) require(mask.data[i] == 0 || mask.data[i] == 1, "invalid support bit");
            if (full || mask.data[i]) require(std::isfinite(field.data[i]), "nonfinite supported field");
        }
    });
    const Index nz = s[0], ny = s[1], nx = s[2];
    const Index plane = ny * nx;
    require(first_z <= (absent - nodes) / plane, "slab address overflow");

    const Index z_cells = nz - 1;
    const Index base_id = first_z * plane;
    constexpr Index kDensePlaneLimit = 4'194'304;
    const bool use_dense = plane <= kDensePlaneLimit;

    if (!use_dense) {
        if (dense_seam) {
            for (const auto idx : seam_touched) seam_horiz[idx] = absent32;
            seam_touched.clear();
            dense_seam = false;
        }
        if (first_z != expected_z) {
            fallback_table.clear();
            fallback_count = 0;
        }
        for (Index z = 0; z < z_cells; ++z) {
            for (Index y = 0; y + 1 < ny; ++y) {
                for (Index x = 0; x + 1 < nx; ++x) {
                    const Index lo = z * plane + y * nx + x, hi = lo + plane;
                    const std::array<Index, 8> ids{lo, lo + 1, lo + nx, lo + nx + 1,
                                                   hi, hi + 1, hi + nx, hi + nx + 1};
                    bool low = false, high = false, valid = true;
                    for (Index id : ids) {
                        if (!full && !mask.data[id]) {
                            valid = false;
                            break;
                        }
                        if (field.data[id] <= level) low = true;
                        else high = true;
                    }
                    if (!valid || !low || !high) continue;
                    extract_cell_impl(
                        field.data, geometry, level, nx, ids, x, y, first_z + z, false, base_id,
                        [&](const Intersection& p) -> std::uint32_t {
                            return fallback_lookup_or_insert(*this, p.key_a, p.key_b, p.xyz);
                        },
                        [&](std::uint32_t va, std::uint32_t vb, std::uint32_t vc) {
                            require(mesh.faces.size() < face_limit, "mesh exceeds face limit");
                            mesh.faces.push_back({va, vb, vc});
                        });
                }
            }
        }
        fallback_prune(*this, (first_z + z_cells) * plane);
        expected_z = first_z + z_cells;
        expected_ny = ny;
        expected_nx = nx;
        return;
    }

    if (!dense_seam || ny != expected_ny || nx != expected_nx) {
        seam_horiz.assign(4 * plane, absent32);
        seam_touched.clear();
        dense_seam = true;
        fallback_table.clear();
        fallback_count = 0;
    } else if (first_z != expected_z) {
        for (const auto idx : seam_touched) seam_horiz[idx] = absent32;
        seam_touched.clear();
    }

    const Index grain_z = std::max<Index>(2, 65536 / std::max<Index>(1, plane));
    const Index nt = detail::surface_threads(z_cells, grain_z);

    if (nt <= 1) {
        std::vector<std::uint32_t> nxt_horiz(4 * plane, absent32);
        std::vector<std::uint32_t> nxt_touched;
        std::vector<std::uint32_t> vert0(4 * nx, absent32);
        std::vector<std::uint32_t> vert1(4 * nx, absent32);
        std::vector<std::uint32_t> cur_horiz = std::move(seam_horiz);
        std::vector<std::uint32_t> cur_touched = std::move(seam_touched);
        cur_horiz.resize(4 * plane, absent32);

        for (Index z = 0; z < z_cells; ++z) {
            std::fill(vert0.begin(), vert0.end(), absent32);
            std::fill(vert1.begin(), vert1.end(), absent32);
            for (Index y = 0; y + 1 < ny; ++y) {
                const Index row_base = y * nx;
                for (Index x = 0; x + 1 < nx; ++x) {
                    const Index lo = z * plane + row_base + x, hi = lo + plane;
                    const std::array<Index, 8> ids{lo, lo + 1, lo + nx, lo + nx + 1,
                                                   hi, hi + 1, hi + nx, hi + nx + 1};
                    bool low = false, high = false, valid = true;
                    for (Index id : ids) {
                        if (!full && !mask.data[id]) {
                            valid = false;
                            break;
                        }
                        if (field.data[id] <= level) low = true;
                        else high = true;
                    }
                    if (!valid || !low || !high) continue;
                    extract_cell_impl(
                        field.data, geometry, level, nx, ids, x, y, first_z + z, true, base_id,
                        [&](const Intersection& p) -> std::uint32_t {
                            if (p.tier == 0) {
                                std::uint32_t& slot = cur_horiz[p.key_a];
                                if (slot == absent32) {
                                    require(mesh.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
                                    slot = static_cast<std::uint32_t>(mesh.vertices.size());
                                    mesh.vertices.push_back(p.xyz);
                                    cur_touched.push_back(static_cast<std::uint32_t>(p.key_a));
                                }
                                return slot;
                            }
                            if (p.tier == 1) {
                                std::uint32_t& slot = nxt_horiz[p.key_a];
                                if (slot == absent32) {
                                    require(mesh.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
                                    slot = static_cast<std::uint32_t>(mesh.vertices.size());
                                    mesh.vertices.push_back(p.xyz);
                                    nxt_touched.push_back(static_cast<std::uint32_t>(p.key_a));
                                }
                                return slot;
                            }
                            const Index local_off = p.key_a - (row_base << 2);
                            const bool next_row = local_off >= (nx << 2);
                            std::uint32_t& slot = (next_row ? vert1 : vert0)[next_row ? local_off - (nx << 2)
                                                                                     : local_off];
                            if (slot == absent32) {
                                require(mesh.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
                                slot = static_cast<std::uint32_t>(mesh.vertices.size());
                                mesh.vertices.push_back(p.xyz);
                            }
                            return slot;
                        },
                        [&](std::uint32_t va, std::uint32_t vb, std::uint32_t vc) {
                            require(mesh.faces.size() < face_limit, "mesh exceeds face limit");
                            mesh.faces.push_back({va, vb, vc});
                        });
                }
                std::swap(vert0, vert1);
                std::fill(vert1.begin(), vert1.end(), absent32);
            }
            for (const auto idx : cur_touched) cur_horiz[idx] = absent32;
            cur_touched.clear();
            cur_horiz.swap(nxt_horiz);
            cur_touched.swap(nxt_touched);
        }
        seam_horiz = std::move(cur_horiz);
        seam_touched = std::move(cur_touched);
        expected_z = first_z + z_cells;
        expected_ny = ny;
        expected_nx = nx;
        return;
    }

    struct SeamRef {
        std::uint32_t idx4;
        std::uint32_t local_v;
    };
    struct ChunkOut {
        std::vector<Vec> vertices;
        std::vector<std::array<std::uint32_t, 3>> faces;
        std::vector<SeamRef> lo_seam;
        std::vector<SeamRef> hi_seam;
    };
    std::vector<ChunkOut> chunks(nt);
    detail::parallel_chunks(z_cells, grain_z, [&](Index tid, Index, Index z_beg, Index z_end) {
        ChunkOut& out = chunks[tid];
        std::vector<std::uint32_t> cur_horiz(4 * plane, absent32);
        std::vector<std::uint32_t> nxt_horiz(4 * plane, absent32);
        std::vector<std::uint32_t> cur_touched;
        std::vector<std::uint32_t> nxt_touched;
        std::vector<std::uint32_t> vert0(4 * nx, absent32);
        std::vector<std::uint32_t> vert1(4 * nx, absent32);

        if (tid == 0 && !seam_touched.empty()) {
            cur_touched.reserve(seam_touched.size());
            for (const auto idx : seam_touched) {
                cur_horiz[idx] = seam_horiz[idx] | kGlobalBit;
                cur_touched.push_back(idx);
            }
        }

        for (Index z = z_beg; z < z_end; ++z) {
            const bool at_lo_seam = (tid > 0 && z == z_beg);
            const bool at_hi_seam = (z + 1 == z_end);
            std::fill(vert0.begin(), vert0.end(), absent32);
            std::fill(vert1.begin(), vert1.end(), absent32);
            for (Index y = 0; y + 1 < ny; ++y) {
                const Index row_base = y * nx;
                for (Index x = 0; x + 1 < nx; ++x) {
                    const Index lo = z * plane + row_base + x, hi = lo + plane;
                    const std::array<Index, 8> ids{lo, lo + 1, lo + nx, lo + nx + 1,
                                                   hi, hi + 1, hi + nx, hi + nx + 1};
                    bool low = false, high = false, valid = true;
                    for (Index id : ids) {
                        if (!full && !mask.data[id]) {
                            valid = false;
                            break;
                        }
                        if (field.data[id] <= level) low = true;
                        else high = true;
                    }
                    if (!valid || !low || !high) continue;
                    extract_cell_impl(
                        field.data, geometry, level, nx, ids, x, y, first_z + z, true, base_id,
                        [&](const Intersection& p) -> std::uint32_t {
                            if (p.tier == 0) {
                                std::uint32_t& slot = cur_horiz[p.key_a];
                                if (slot == absent32) {
                                    require(out.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
                                    slot = static_cast<std::uint32_t>(out.vertices.size());
                                    out.vertices.push_back(p.xyz);
                                    cur_touched.push_back(static_cast<std::uint32_t>(p.key_a));
                                    if (at_lo_seam) {
                                        out.lo_seam.push_back({static_cast<std::uint32_t>(p.key_a), slot});
                                    }
                                }
                                return slot;
                            }
                            if (p.tier == 1) {
                                std::uint32_t& slot = nxt_horiz[p.key_a];
                                if (slot == absent32) {
                                    require(out.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
                                    slot = static_cast<std::uint32_t>(out.vertices.size());
                                    out.vertices.push_back(p.xyz);
                                    nxt_touched.push_back(static_cast<std::uint32_t>(p.key_a));
                                }
                                return slot;
                            }
                            const Index local_off = p.key_a - (row_base << 2);
                            const bool next_row = local_off >= (nx << 2);
                            std::uint32_t& slot = (next_row ? vert1 : vert0)[next_row ? local_off - (nx << 2)
                                                                                     : local_off];
                            if (slot == absent32) {
                                require(out.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
                                slot = static_cast<std::uint32_t>(out.vertices.size());
                                out.vertices.push_back(p.xyz);
                            }
                            return slot;
                        },
                        [&](std::uint32_t va, std::uint32_t vb, std::uint32_t vc) {
                            require(out.faces.size() < face_limit, "mesh exceeds face limit");
                            out.faces.push_back({va, vb, vc});
                        });
                }
                std::swap(vert0, vert1);
                std::fill(vert1.begin(), vert1.end(), absent32);
            }
            if (at_hi_seam) {
                out.hi_seam.reserve(nxt_touched.size());
                for (const auto idx : nxt_touched) out.hi_seam.push_back({idx, nxt_horiz[idx]});
            }
            for (const auto idx : cur_touched) cur_horiz[idx] = absent32;
            cur_touched.clear();
            cur_horiz.swap(nxt_horiz);
            cur_touched.swap(nxt_touched);
        }
    });

    Index total_new_f = 0;
    for (const auto& c : chunks) total_new_f += c.faces.size();
    require(mesh.faces.size() + total_new_f <= face_limit, "mesh exceeds face limit");
    mesh.faces.reserve(mesh.faces.size() + total_new_f);

    std::vector<std::uint32_t> remap;
    for (Index tid = 0; tid < nt; ++tid) {
        const ChunkOut& ch = chunks[tid];
        if (tid == 0) {
            const Index base_v = mesh.vertices.size();
            require(base_v + ch.vertices.size() <= vertex_limit, "mesh exceeds vertex limit");
            mesh.vertices.insert(mesh.vertices.end(), ch.vertices.begin(), ch.vertices.end());
            auto resolve0 = [&](std::uint32_t r) -> Index {
                return (r & kGlobalBit) ? static_cast<Index>(r & ~kGlobalBit)
                                        : base_v + static_cast<Index>(r);
            };
            for (const auto& f : ch.faces) {
                mesh.faces.push_back({resolve0(f[0]), resolve0(f[1]), resolve0(f[2])});
            }
            for (const auto idx : seam_touched) seam_horiz[idx] = absent32;
            seam_touched.clear();
            seam_touched.reserve(ch.hi_seam.size());
            for (const auto& sref : ch.hi_seam) {
                seam_horiz[sref.idx4] = static_cast<std::uint32_t>(resolve0(sref.local_v));
                seam_touched.push_back(sref.idx4);
            }
            continue;
        }
        remap.assign(ch.vertices.size(), absent32);
        for (const auto& sref : ch.lo_seam) {
            const std::uint32_t prev = seam_horiz[sref.idx4];
            if (prev != absent32) remap[sref.local_v] = prev;
        }
        for (Index lv = 0; lv < ch.vertices.size(); ++lv) {
            if (remap[lv] != absent32) continue;
            require(mesh.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
            remap[lv] = static_cast<std::uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back(ch.vertices[lv]);
        }
        for (const auto& f : ch.faces) {
            mesh.faces.push_back({remap[f[0]], remap[f[1]], remap[f[2]]});
        }
        for (const auto idx : seam_touched) seam_horiz[idx] = absent32;
        seam_touched.clear();
        seam_touched.reserve(ch.hi_seam.size());
        for (const auto& sref : ch.hi_seam) {
            seam_horiz[sref.idx4] = remap[sref.local_v];
            seam_touched.push_back(sref.idx4);
        }
    }
    expected_z = first_z + z_cells;
    expected_ny = ny;
    expected_nx = nx;
}

Mesh slabs::Builder::finish() {
    require(!mesh.faces.empty(), "level has no supported crossings");
    for (const auto idx : seam_touched) seam_horiz[idx] = absent32;
    seam_touched.clear();
    seam_horiz.clear();
    fallback_table.clear();
    fallback_count = 0;
    expected_z = 0;
    expected_ny = 0;
    expected_nx = 0;
    dense_seam = false;
    topology(mesh);
    return std::move(mesh);
}

Mesh extract_mesh(const Array& field, const Array& mask, const Geometry& geometry, double level) {
    slabs::Builder builder;
    builder.append(field, mask, geometry, level, 0);
    return builder.finish();
}

Array guard_surface_cells(const Array& field, const Array& mask, const Geometry& geometry,
                          double max_cell_span, const Array& target,
                          std::optional<double> min_target_cosine, std::size_t* excised) {
    require(field.shape.size() == 3 && field.shape[0] > 0 && field.shape[1] > 0 && field.shape[2] > 0 &&
            field.data.size() / field.shape[0] / field.shape[1] == field.shape[2] &&
            field.data.size() == field.shape[0] * field.shape[1] * field.shape[2],
            "surface cell guard requires a ZYX field");
    const Index nz = field.shape[0], ny = field.shape[1], nx = field.shape[2];
    const bool empty_mask = mask.shape.empty() && mask.data.empty();
    require(empty_mask || (mask.shape == field.shape && mask.data.size() == field.data.size()),
            "surface cell guard mask must match the field");
    require(std::isfinite(max_cell_span) && max_cell_span >= 0 &&
            (max_cell_span > 0 || min_target_cosine.has_value()),
            "surface cell guard requires a positive span or min_target_cosine");
    if (min_target_cosine) {
        require(std::isfinite(*min_target_cosine) && *min_target_cosine >= -1.0 && *min_target_cosine <= 1.0,
                "min_target_cosine must lie in [-1, 1]");
        require(target.shape == std::vector<Index>{nz, ny, nx, 3} &&
                target.data.size() == 3 * field.data.size(),
                "surface cell guard target must have shape [Z,Y,X,3]");
        require(finite(geometry.spacing) && geometry.spacing[0] > 0 &&
                geometry.spacing[1] > 0 && geometry.spacing[2] > 0,
                "surface cell guard requires positive finite spacing");
    }
    const Index total = field.data.size();
    Array out{field.shape, std::vector<double>(total)};
    detail::parallel_chunks(total, 32768, [&](Index, Index, Index beg, Index end) {
        for (Index k = beg; k < end; ++k) {
            const double mv = empty_mask ? 1.0 : mask.data[k];
            if (!empty_mask) require(mv == 0 || mv == 1, "invalid support bit");
            if (mv != 0) require(std::isfinite(field.data[k]), "nonfinite supported field");
            out.data[k] = mv;
        }
    });
    if (nz < 2 || ny < 2 || nx < 2) {
        if (excised) *excised = 0;
        return out;
    }

    std::vector<char> cut(total, 0);
    const Index plane = ny * nx;
    const Index z_cells = nz - 1;
    const Index grain_z = std::max<Index>(1, 32768 / std::max<Index>(1, plane));
    const Index nt = detail::surface_threads(z_cells, grain_z);
    std::vector<std::vector<char>> lo_seams(nt);
    std::vector<std::vector<char>> hi_seams(nt);
    if (nt > 1) {
        for (Index t = 0; t < nt; ++t) {
            if (t > 0) lo_seams[t].assign(plane, 0);
            if (t + 1 < nt) hi_seams[t].assign(plane, 0);
        }
    }

    const double inv_4dx = min_target_cosine ? 1.0 / (4.0 * geometry.spacing[0]) : 0.0;
    const double inv_4dy = min_target_cosine ? 1.0 / (4.0 * geometry.spacing[1]) : 0.0;
    const double inv_4dz = min_target_cosine ? 1.0 / (4.0 * geometry.spacing[2]) : 0.0;
    const double min_cos = min_target_cosine.value_or(0.0);
    const bool use_cos = min_target_cosine.has_value();

    detail::parallel_chunks(z_cells, grain_z, [&](Index tid, Index n_threads, Index z_beg, Index z_end) {
        char* const lo_seam = (n_threads > 1 && tid > 0) ? lo_seams[tid].data() : nullptr;
        char* const hi_seam = (n_threads > 1 && tid + 1 < n_threads) ? hi_seams[tid].data() : nullptr;
        for (Index z = z_beg; z < z_end; ++z) {
            const Index z0_base = z * plane;
            const Index z1_base = z0_base + plane;
            char* const cut_z0 = (z == z_beg && lo_seam) ? lo_seam : (cut.data() + z0_base);
            char* const cut_z1 = (z + 1 == z_end && hi_seam) ? hi_seam : (cut.data() + z1_base);

            for (Index y = 0; y + 1 < ny; ++y) {
                const Index r0 = y * nx;
                const Index r1 = r0 + nx;
                for (Index x = 0; x + 1 < nx; ++x) {
                    const Index p0 = z0_base + r0 + x;
                    const Index p1 = z1_base + r0 + x;
                    const Index p2 = z0_base + r1 + x;
                    const Index p3 = z1_base + r1 + x;
                    const std::array<Index, 8> corners{p0, p1, p2, p3, p0 + 1, p1 + 1, p2 + 1, p3 + 1};
                    if (!(out.data[corners[0]] && out.data[corners[1]] && out.data[corners[2]] && out.data[corners[3]] &&
                          out.data[corners[4]] && out.data[corners[5]] && out.data[corners[6]] && out.data[corners[7]])) {
                        continue;
                    }
                    const std::array<double, 8> v{
                        field.data[corners[0]], field.data[corners[1]], field.data[corners[2]], field.data[corners[3]],
                        field.data[corners[4]], field.data[corners[5]], field.data[corners[6]], field.data[corners[7]]
                    };
                    const double lo = std::min({v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]});
                    const double hi = std::max({v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]});
                    bool bad = max_cell_span > 0 && (hi - lo > max_cell_span);
                    if (!bad && use_cos) {
                        double tx = 0, ty = 0, tz = 0;
                        for (Index c = 0; c < 8; ++c) {
                            const Index tbase = 3 * corners[c];
                            const double a = target.data[tbase];
                            const double b = target.data[tbase + 1];
                            const double d = target.data[tbase + 2];
                            require(std::isfinite(a) && std::isfinite(b) && std::isfinite(d),
                                    "nonfinite target in surface cell guard");
                            tx += a;
                            ty += b;
                            tz += d;
                        }
                        tx *= 0.125;
                        ty *= 0.125;
                        tz *= 0.125;
                        const double tn = std::hypot(tx, ty, tz);
                        if (tn > 0) {
                            const double gx = ((v[4] - v[0]) + (v[5] - v[1]) + (v[6] - v[2]) + (v[7] - v[3])) * inv_4dx;
                            const double gy = ((v[2] - v[0]) + (v[3] - v[1]) + (v[6] - v[4]) + (v[7] - v[5])) * inv_4dy;
                            const double gz = ((v[1] - v[0]) + (v[3] - v[2]) + (v[5] - v[4]) + (v[7] - v[6])) * inv_4dz;
                            const double gn = std::hypot(gx, gy, gz);
                            if (!(std::isfinite(gn) && gn > 0) || (gx * tx + gy * ty + gz * tz) < min_cos * gn * tn)
                                bad = true;
                        }
                    }
                    if (!bad) continue;
                    cut_z0[r0 + x] = 1;
                    cut_z0[r0 + x + 1] = 1;
                    cut_z0[r1 + x] = 1;
                    cut_z0[r1 + x + 1] = 1;
                    cut_z1[r0 + x] = 1;
                    cut_z1[r0 + x + 1] = 1;
                    cut_z1[r1 + x] = 1;
                    cut_z1[r1 + x + 1] = 1;
                }
            }
        }
    });

    if (nt > 1) {
        for (Index t = 0; t < nt; ++t) {
            const Index z_beg = (z_cells * t) / nt;
            const Index z_end = (z_cells * (t + 1)) / nt;
            if (!lo_seams[t].empty()) {
                char* dst = cut.data() + z_beg * plane;
                const char* src = lo_seams[t].data();
                for (Index p = 0; p < plane; ++p) dst[p] = static_cast<char>(dst[p] | src[p]);
            }
            if (!hi_seams[t].empty()) {
                char* dst = cut.data() + z_end * plane;
                const char* src = hi_seams[t].data();
                for (Index p = 0; p < plane; ++p) dst[p] = static_cast<char>(dst[p] | src[p]);
            }
        }
    }

    const Index count_nt = detail::surface_threads(total, 65536);
    std::vector<Index> counts(count_nt, 0);
    detail::parallel_chunks(total, 65536, [&](Index tid, Index, Index beg, Index end) {
        Index local = 0;
        for (Index k = beg; k < end; ++k) {
            if (cut[k] && out.data[k] != 0) {
                out.data[k] = 0;
                ++local;
            }
        }
        counts[tid] = local;
    });
    const Index total_cut = std::accumulate(counts.begin(), counts.end(), Index{0});
    if (excised) *excised = total_cut;
    return out;
}

Array guard_jumps(const Array& field, const Array& mask, double max_cell_span, std::size_t* excised) {
    require(std::isfinite(max_cell_span) && max_cell_span > 0, "jump guard span must be finite and positive");
    return guard_surface_cells(field, mask, Geometry{}, max_cell_span, {}, std::nullopt, excised);
}

namespace {
bool is_ascii_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

std::string_view next_obj_token(std::string_view& sv) noexcept {
    while (!sv.empty() && is_ascii_space(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    if (sv.empty()) return {};
    Index n = 0;
    while (n < sv.size() && !is_ascii_space(static_cast<unsigned char>(sv[n]))) ++n;
    const std::string_view tok = sv.substr(0, n);
    sv.remove_prefix(n);
    return tok;
}

Index obj_index(std::string_view token, Index count) {
    long long k = 0;
    const auto end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, k);
    const auto n = static_cast<long long>(count);
    require(parsed.ec == std::errc{} && parsed.ptr == end && k != 0 && k <= n && k >= -n,
            "invalid or out-of-bounds OBJ index");
    return static_cast<Index>(k > 0 ? k - 1 : n + k);
}

double coordinate(std::string_view& sv) {
    std::string_view token = next_obj_token(sv);
    require(!token.empty(), "expected finite OBJ number");
    if (token.front() == '+') {
        token.remove_prefix(1);
        require(!token.empty() && token.front() != '-' && token.front() != '+',
                "expected finite OBJ number");
    }
    double d = 0;
    const char* end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, d);
    require(parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(d),
            "expected finite OBJ number");
    return d;
}

void no_extra(std::string_view& sv) {
    require(next_obj_token(sv).empty(), "invalid OBJ record or non-triangular face");
}

struct File {
    std::string name;
    std::FILE* handle = nullptr;
    explicit File(const Path& path) : name(path.string() + ".XXXXXX") {
        const int fd = mkstemp(name.data());
        wf::sys::require_io(fd >= 0, "cannot stage OBJ");
        handle = fdopen(fd, "w");
        if (!handle) {
            close(fd);
            unlink(name.c_str());
            throw std::runtime_error("cannot open OBJ stream");
        }
        (void)std::setvbuf(handle, nullptr, _IOFBF, 1 << 20);
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() {
        if (handle) (void)std::fclose(handle);
        unlink(name.c_str());
    }
    void publish(const Path& path) {
        wf::sys::require_io(!std::ferror(handle) && std::fflush(handle) == 0 && fsync(fileno(handle)) == 0,
                            "failed to flush OBJ");
        const int code = std::fclose(handle);
        handle = nullptr;
        require(!code && link(name.c_str(), path.c_str()) == 0, "OBJ output already exists or not writable");
    }
};
} // namespace

Mesh read_obj(const Path& path) {
    require(std::filesystem::is_regular_file(path), "expected a regular OBJ up to 512 MiB");
    const std::uintmax_t raw_size = std::filesystem::file_size(path);
    require(raw_size <= 512ULL * 1024ULL * 1024ULL, "expected a regular OBJ up to 512 MiB");
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    require(fp != nullptr, "cannot read OBJ");
    struct CloseGuard {
        std::FILE* f = nullptr;
        explicit CloseGuard(std::FILE* ptr) : f(ptr) {}
        CloseGuard(const CloseGuard&) = delete;
        CloseGuard& operator=(const CloseGuard&) = delete;
        ~CloseGuard() { if (f) (void)std::fclose(f); }
    } close_guard(fp);

    Mesh mesh;
    std::vector<UV> texture;
    std::vector<Index> assigned;
    const Index approx_verts = std::min<Index>(vertex_limit, static_cast<Index>(raw_size / 64));
    mesh.vertices.reserve(approx_verts);
    assigned.reserve(approx_verts);
    mesh.faces.reserve(std::min<Index>(face_limit, approx_verts * 2));

    Index normals = 0;
    bool textured = false, plain = false;

    constexpr Index kMaxObjLineBytes = 8191;
    const Index chunk_bytes = detail::surface_address_constrained() ? (64 * 1024) : (1024 * 1024);
    std::vector<char> buf(chunk_bytes);
    Index filled = 0;
    bool eof = false;

    auto parse_line = [&](std::string_view sv) {
        const auto hash = sv.find('#');
        if (hash != std::string_view::npos) sv = sv.substr(0, hash);
        const std::string_view key = next_obj_token(sv);
        if (key.empty()) return;
        if (key == "v") {
            require(mesh.vertices.size() < vertex_limit, "OBJ exceeds vertex limit");
            const double x = coordinate(sv);
            const double y = coordinate(sv);
            const double z = coordinate(sv);
            mesh.vertices.push_back({x, y, z});
            assigned.push_back(absent);
        } else if (key == "vt") {
            require(texture.size() < vertex_limit, "OBJ exceeds UV limit");
            const double u = coordinate(sv);
            const double v = coordinate(sv);
            texture.push_back({u, v});
        } else if (key == "vn") {
            require(++normals <= 3 * face_limit, "OBJ exceeds normal limit");
            const double nx_v = coordinate(sv);
            const double ny_v = coordinate(sv);
            const double nz_v = coordinate(sv);
            unit({nx_v, ny_v, nz_v});
        } else if (key == "f") {
            require(mesh.faces.size() < face_limit, "OBJ exceeds triangle limit");
            Face f{};
            for (Index& index : f) {
                const std::string_view text = next_obj_token(sv);
                require(!text.empty(), "truncated OBJ face");
                const auto first = text.find('/');
                index = obj_index(text.substr(0, first), mesh.vertices.size());
                if (first == std::string_view::npos) {
                    plain = true;
                    continue;
                }
                const auto second = text.find('/', first + 1);
                if (second != std::string_view::npos) obj_index(text.substr(second + 1), normals);
                if (second == first + 1) {
                    plain = true;
                    continue;
                }
                const auto uv = obj_index(text.substr(first + 1, second - first - 1), texture.size());
                require(assigned[index] == absent || texture[assigned[index]] == texture[uv],
                        "OBJ UV seams need duplicated vertices");
                assigned[index] = uv;
                textured = true;
            }
            require(!(plain && textured), "inconsistent OBJ texture indexing");
            mesh.faces.push_back(f);
        } else if (key == "g" || key == "o" || key == "s" || key == "usemtl" || key == "mtllib") {
            return; // Never resolve external material paths.
        } else {
            throw std::invalid_argument("unsupported OBJ record");
        }
        no_extra(sv);
    };

    while (!eof || filled > 0) {
        if (!eof) {
            require(filled < buf.size(), "OBJ read failed or line too long");
            const Index got = std::fread(buf.data() + filled, 1, buf.size() - filled, fp);
            if (got == 0) {
                require(!std::ferror(fp), "OBJ read failed or line too long");
                eof = true;
            }
            filled += got;
        }
        if (filled == 0) break;
        const char* cur = buf.data();
        const char* const end = cur + filled;
        while (cur < end) {
            const void* nl_ptr = std::memchr(cur, '\n', static_cast<Index>(end - cur));
            if (!nl_ptr && !eof) {
                require(static_cast<Index>(end - cur) <= kMaxObjLineBytes, "OBJ read failed or line too long");
                break;
            }
            const char* const line_end = nl_ptr ? static_cast<const char*>(nl_ptr) : end;
            const Index line_len = static_cast<Index>(line_end - cur);
            require(line_len <= kMaxObjLineBytes, "OBJ read failed or line too long");
            require(std::memchr(cur, '\0', line_len) == nullptr, "NUL in OBJ");
            parse_line(std::string_view(cur, line_len));
            cur = nl_ptr ? (line_end + 1) : end;
        }
        const Index rem = static_cast<Index>(end - cur);
        if (rem > 0 && cur != buf.data()) std::memmove(buf.data(), cur, rem);
        filled = rem;
    }
    topology(mesh);
    if (textured) {
        mesh.uv.reserve(assigned.size());
        for (Index i : assigned) mesh.uv.push_back(texture.at(i));
    }
    return mesh;
}

namespace {
char* append_double(char* dst, char* end, double val) {
    const auto res = std::to_chars(dst, end, val);
    if (res.ec != std::errc{}) throw std::runtime_error("OBJ float format overflow");
    return res.ptr;
}

char* append_uint(char* dst, char* end, Index val) {
    const auto res = std::to_chars(dst, end, val);
    if (res.ec != std::errc{}) throw std::runtime_error("OBJ integer format overflow");
    return res.ptr;
}

void write_obj_impl(const Path& path, const Mesh& mesh, bool prevalidated) {
    if (!prevalidated) topology(mesh);
    const bool textured = !mesh.uv.empty();
    require(!textured || mesh.uv.size() == mesh.vertices.size(), "wrong number of texture coordinates");
    for (const auto& uv : mesh.uv) require(finite(uv), "invalid UV coordinates");
    File output(path);

    auto emit_chunked = [&](Index total, Index grain, auto&& format_range) {
        const Index nt = detail::surface_threads(total, grain);
        if (nt <= 1) {
            std::string chunk;
            format_range(0, total, chunk);
            if (!chunk.empty()) {
                wf::sys::require_io(std::fwrite(chunk.data(), 1, chunk.size(), output.handle) == chunk.size(),
                                    "could not write OBJ");
            }
            return;
        }
        std::vector<std::string> parts(nt);
        detail::parallel_chunks(total, grain, [&](Index tid, Index, Index beg, Index end) {
            format_range(beg, end, parts[tid]);
        });
        for (const auto& part : parts) {
            if (!part.empty()) {
                wf::sys::require_io(std::fwrite(part.data(), 1, part.size(), output.handle) == part.size(),
                                    "could not write OBJ");
            }
        }
    };

    emit_chunked(mesh.vertices.size(), 16384, [&](Index beg, Index end, std::string& out) {
        out.resize((end - beg) * 96);
        char* p = out.data();
        char* const lim = p + out.size();
        for (Index i = beg; i < end; ++i) {
            const auto& v = mesh.vertices[i];
            p[0] = 'v';
            p[1] = ' ';
            p = append_double(p + 2, lim, v[0]);
            *p++ = ' ';
            p = append_double(p, lim, v[1]);
            *p++ = ' ';
            p = append_double(p, lim, v[2]);
            *p++ = '\n';
        }
        out.resize(static_cast<Index>(p - out.data()));
    });

    if (textured) {
        emit_chunked(mesh.uv.size(), 16384, [&](Index beg, Index end, std::string& out) {
            out.resize((end - beg) * 68);
            char* p = out.data();
            char* const lim = p + out.size();
            for (Index i = beg; i < end; ++i) {
                const auto& u = mesh.uv[i];
                p[0] = 'v';
                p[1] = 't';
                p[2] = ' ';
                p = append_double(p + 3, lim, u[0]);
                *p++ = ' ';
                p = append_double(p, lim, u[1]);
                *p++ = '\n';
            }
            out.resize(static_cast<Index>(p - out.data()));
        });
    }

    emit_chunked(mesh.faces.size(), 32768, [&](Index beg, Index end, std::string& out) {
        out.resize((end - beg) * (textured ? 54 : 32));
        char* p = out.data();
        char* const lim = p + out.size();
        for (Index i = beg; i < end; ++i) {
            const auto& f = mesh.faces[i];
            *p++ = 'f';
            for (Index k = 0; k < 3; ++k) {
                const Index id = f[k] + 1;
                *p++ = ' ';
                p = append_uint(p, lim, id);
                if (textured) {
                    *p++ = '/';
                    p = append_uint(p, lim, id);
                }
            }
            *p++ = '\n';
        }
        out.resize(static_cast<Index>(p - out.data()));
    });

    output.publish(path);
}
} // namespace

void detail::write_validated_obj(const Path& path, const Mesh& mesh) {
    write_obj_impl(path, mesh, true);
}

void write_obj(const Path& path, const Mesh& mesh) {
    write_obj_impl(path, mesh, false);
}

namespace {
// Each triangle contributes |sum_j c_j (u_j + i v_j)|^2, with c_j
// the complex edge opposite j divided by the square root of twice its
// physical area. A similarity transform of the triangle has zero energy.
struct Equation {
    Face f{};
    std::array<UV, 3> c{};
    Equation() = default;
    explicit Equation(const Mesh& mesh, Face face) : f(face) {
        const auto& p = mesh.vertices;
        const Vec e = diff(p[f[1]],p[f[0]]), d = diff(p[f[2]],p[f[0]]);
        const double length = norm(e), area2 = norm(cross(e,d));
        const double scale = 1/std::sqrt(area2);
        const double x = dot(e,d)/length, y = area2/length;
        c = {UV{(x-length)*scale, y*scale}, UV{-x*scale,-y*scale}, UV{length*scale,0}};
        for (const UV& z : c) require(finite(z), "ill-conditioned LSCM triangle");
    }
    void apply(const std::vector<UV>& input, std::vector<UV>& output) const {
        double a = 0, b = 0;
        for (Index j = 0; j < 3; ++j) {
            const auto [x,y] = c[j];
            const auto [u,v] = input[f[j]];
            a += x*u - y*v;
            b += y*u + x*v;
        }
        for (Index j = 0; j < 3; ++j) {
            const auto [x,y] = c[j];
            output[f[j]][0] += x*a + y*b;
            output[f[j]][1] += x*b - y*a;
        }
    }
};

double inner(const std::vector<UV>& a, const std::vector<UV>& b) {
    long double sum = 0;
    for (Index i = 0; i < a.size(); ++i)
        sum += a[i][0]*b[i][0]+a[i][1]*b[i][1];
    return static_cast<double>(sum);
}

// Each connected component has an independent similarity ambiguity. Choose
// two deterministic boundary pins by double sweep, factor the sparse Hermitian
// normal equations via Nested-Dissection LDL*, and fall back to Jacobi PCG if
// direct solves or iterative refinement fail to meet target residual.
std::vector<UV> parameterize(const Mesh& mesh, const Topology& topo,
                             detail::ScopedPool* pool = nullptr) {
    const Index n = mesh.vertices.size();
    const auto& v = mesh.vertices;
    std::vector<Index> pin(n, absent);
    for (Index i = 0; i < n; ++i)
        if (topo.boundary[i]) pin[topo.component[i]] = i;
    auto furthest = [&](const std::vector<Index>& start) {
        std::vector<Index> other(n, absent);
        std::vector<double> longest(n);
        for (Index i = 0; i < n; ++i) {
            if (!topo.boundary[i]) continue;
            const auto c = topo.component[i];
            const double length = norm(diff(v[start[c]], v[i]));
            if (length > longest[c]) {
                other[c] = i;
                longest[c] = length;
            }
        }
        return other;
    };
    for (Index i = 0; i < n; ++i)
        require(pin[topo.component[i]] != absent, "closed surface requires an explicit cut before flattening");
    pin = furthest(pin);
    for (Index i = 0; i < n; ++i)
        require(pin[topo.component[i]] != absent, "no distinct boundary pins");
    const auto end = furthest(pin);
    std::vector<UV> uv(n);
    std::vector<bool> fixed(n);
    for (Index i = 0; i < n; ++i) {
        if (topo.component[i] != i) continue;
        require(end[i] != absent, "no second pin");
        fixed[pin[i]] = fixed[end[i]] = true;
        uv[end[i]][0] = norm(diff(v[pin[i]], v[end[i]]));
    }
    std::vector<Equation> terms;
    terms.resize(mesh.faces.size(), Equation{});
    const Face* fp_p = mesh.faces.data();
    Equation* tp_p = terms.data();
    detail::ScopedPool local_pool(pool ? 1 : 16);
    detail::ScopedPool* use_pool = pool ? pool : &local_pool;
    use_pool->parallel_chunks(mesh.faces.size(), 4096, [&](Index, Index, Index beg, Index end_i) {
        for (Index fi = beg; fi < end_i; ++fi) tp_p[fi] = Equation(mesh, fp_p[fi]);
    });
    std::vector<double> diagonal(n);
    double* diagp = diagonal.data();
    for (const Equation& term : terms) {
        for (Index j = 0; j < 3; ++j) {
            const auto [x, y] = term.c[j];
            diagp[term.f[j]] += x * x + y * y;
        }
    }
    for (double d : diagonal) require(std::isfinite(d) && d > 0, "singular UV diagonal");

    std::vector<UV> r(n), product(n);
    auto apply = [&](const std::vector<UV>& x) {
        std::fill(product.begin(), product.end(), UV{});
        const UV* xp = x.data();
        UV* pp = product.data();
        const Index nf = terms.size();
        for (Index fi = 0; fi < nf; ++fi) {
            const Equation& eq = tp_p[fi];
            const auto [x0, y0] = eq.c[0]; const auto [u0, v0] = xp[eq.f[0]];
            const auto [x1, y1] = eq.c[1]; const auto [u1, v1] = xp[eq.f[1]];
            const auto [x2, y2] = eq.c[2]; const auto [u2, v2] = xp[eq.f[2]];
            const double a = (x0 * u0 - y0 * v0) + (x1 * u1 - y1 * v1) + (x2 * u2 - y2 * v2);
            const double b = (y0 * u0 + x0 * v0) + (y1 * u1 + x1 * v1) + (y2 * u2 + x2 * v2);
            pp[eq.f[0]][0] += x0 * a + y0 * b; pp[eq.f[0]][1] += x0 * b - y0 * a;
            pp[eq.f[1]][0] += x1 * a + y1 * b; pp[eq.f[1]][1] += x1 * b - y1 * a;
            pp[eq.f[2]][0] += x2 * a + y2 * b; pp[eq.f[2]][1] += x2 * b - y2 * a;
        }
        for (Index i = 0; i < n; ++i) if (fixed[i]) pp[i] = {};
    };
    auto residual = [&] {
        apply(uv);
        for (Index i = 0; i < n; ++i) r[i] = {-product[i][0], -product[i][1]};
        return inner(r, r);
    };
    const double initial = residual();
    require(std::isfinite(initial) && initial > 0, "invalid LSCM initial residual");
    const double target = 1e-24 * initial;

    std::vector<Index> free_id(n, absent);
    std::vector<Index> free_verts;
    free_verts.reserve(n);
    for (Index i = 0; i < n; ++i) {
        if (!fixed[i]) {
            free_id[i] = free_verts.size();
            free_verts.push_back(i);
        }
    }
    const Index n_free = free_verts.size();
    if (n_free > 0) {
        std::vector<Edge> free_edges;
        free_edges.reserve(topo.edges.size());
        for (const auto [a, b] : topo.edges) {
            if (!fixed[a] && !fixed[b]) free_edges.push_back({free_id[a], free_id[b]});
        }
        detail::SymbolicCholesky sym;
        sym.analyze(n_free, free_edges);
        detail::HermitianCholesky chol;
        chol.prepare(sym, use_pool);
        const std::uint32_t* inv_p = sym.inv_perm.data();
        const Index* fidp = free_id.data();
        // Column-grouped parallel scatter by new_col: 100% disjoint writes, L1-local supernode lookup!
        struct ColTerm {
            std::uint32_t new_row;
            double re;
            double im;
        };
        constexpr std::uint32_t kAbsent32 = std::numeric_limits<std::uint32_t>::max();
        const Index nf_eq = terms.size();
        std::vector<std::uint32_t> col_ptr(n_free + 1, 0);
        std::uint32_t* cptr = col_ptr.data();
        for (Index fi = 0; fi < nf_eq; ++fi) {
            const Equation& term = tp_p[fi];
            const Index f0 = fidp[term.f[0]], f1 = fidp[term.f[1]], f2 = fidp[term.f[2]];
            const std::uint32_t n0 = (f0 != absent) ? inv_p[f0] : kAbsent32;
            const std::uint32_t n1 = (f1 != absent) ? inv_p[f1] : kAbsent32;
            const std::uint32_t n2 = (f2 != absent) ? inv_p[f2] : kAbsent32;
            if (n0 != kAbsent32) ++cptr[n0 + 1];
            if (n1 != kAbsent32) ++cptr[n1 + 1];
            if (n2 != kAbsent32) ++cptr[n2 + 1];
            if (n0 != kAbsent32 && n1 != kAbsent32) ++cptr[(n0 < n1 ? n0 : n1) + 1];
            if (n0 != kAbsent32 && n2 != kAbsent32) ++cptr[(n0 < n2 ? n0 : n2) + 1];
            if (n1 != kAbsent32 && n2 != kAbsent32) ++cptr[(n1 < n2 ? n1 : n2) + 1];
        }
        for (Index c = 0; c < n_free; ++c) cptr[c + 1] += cptr[c];
        std::vector<std::uint32_t> col_cur(col_ptr.begin(), col_ptr.begin() + static_cast<std::ptrdiff_t>(n_free));
        std::uint32_t* ccur = col_cur.data();
        std::vector<ColTerm> col_terms(cptr[n_free]);
        ColTerm* ctp = col_terms.data();
        for (Index fi = 0; fi < nf_eq; ++fi) {
            const Equation& term = tp_p[fi];
            for (Index j = 0; j < 3; ++j) {
                const Index fj = fidp[term.f[j]];
                if (fj == absent) continue;
                const auto [xj, yj] = term.c[j];
                const std::uint32_t nj = inv_p[fj];
                ctp[ccur[nj]++] = {nj, xj * xj + yj * yj, 0.0};
                for (Index k = j + 1; k < 3; ++k) {
                    const Index fk = fidp[term.f[k]];
                    if (fk == absent) continue;
                    const auto [xk, yk] = term.c[k];
                    const std::uint32_t nk = inv_p[fk];
                    const double re = xj * xk + yj * yk;
                    const double im = xj * yk - yj * xk;
                    if (nj > nk) ctp[ccur[nk]++] = {nj, re, im};
                    else ctp[ccur[nj]++] = {nk, re, -im};
                }
            }
        }
        use_pool->parallel_chunks(n_free, 1024, [&](Index, Index, Index cbeg, Index cend) {
            for (Index c = cbeg; c < cend; ++c) {
                const std::uint32_t b = cptr[c], e = cptr[c + 1];
                if (b == e) continue;
                if (e - b > 1) {
                    std::sort(ctp + b, ctp + e, [](const ColTerm& a, const ColTerm& b_t) {
                        return a.new_row < b_t.new_row;
                    });
                }
                const auto cu = static_cast<std::uint32_t>(c);
                std::uint32_t p = b;
                while (p < e) {
                    const std::uint32_t r_cur = ctp[p].new_row;
                    double sr = ctp[p].re, si = ctp[p].im;
                    ++p;
                    while (p < e && ctp[p].new_row == r_cur) {
                        sr += ctp[p].re;
                        si += ctp[p].im;
                        ++p;
                    }
                    chol.set_slot(sym.lower_slot(r_cur, cu), {sr, si});
                }
            }
        });
        if (chol.factor()) {
            std::vector<std::complex<double>> rhs_free(n_free), sol_free(n_free);
            for (Index fi = 0; fi < n_free; ++fi) {
                const Index vi = free_verts[fi];
                rhs_free[fi] = {r[vi][0], r[vi][1]};
            }
            chol.solve_into(rhs_free, sol_free);
            for (Index fi = 0; fi < n_free; ++fi) {
                uv[free_verts[fi]] = {sol_free[fi].real(), sol_free[fi].imag()};
            }
            double res = residual();
            if (std::isfinite(res) && res <= target) return uv;
            if (std::isfinite(res)) {
                struct Compensated {
                    double hi = 0.0;
                    double lo = 0.0;
                    void add(double x_val) noexcept {
                        const double sum_s = hi + x_val;
                        const double d_hi = sum_s - hi;
                        lo += (hi - (sum_s - d_hi)) + (x_val - d_hi);
                        const double sum_t = sum_s + lo;
                        lo -= (sum_t - sum_s);
                        hi = sum_t;
                    }
                    void add_prod(double a_val, double b_val) noexcept {
                        const double prod = a_val * b_val;
                        const double err = std::fma(a_val, b_val, -prod);
                        add(prod);
                        add(err);
                    }
                    void add_prod_dd(double c_val, Compensated val) noexcept {
                        add_prod(c_val, val.hi);
                        add(c_val * val.lo);
                    }
                    double value() const noexcept { return hi + lo; }
                };
                std::vector<std::array<Compensated, 2>> uv_dd(n);
                for (Index i = 0; i < n; ++i) {
                    uv_dd[i] = {Compensated{uv[i][0], 0.0}, Compensated{uv[i][1], 0.0}};
                }
                std::vector<std::array<Compensated, 2>> acc_dd(n);
                struct FaceDD {
                    std::array<std::array<Compensated, 2>, 3> v{};
                };
                const Index nf_eq = terms.size();
                std::vector<FaceDD> face_dd(nf_eq);
                auto residual_dd = [&]() {
                    const auto* uv_dd_p = uv_dd.data();
                    FaceDD* fdd_p = face_dd.data();
                    use_pool->parallel_chunks(nf_eq, 2048, [&](Index, Index, Index beg, Index end_i) {
                        for (Index fi = beg; fi < end_i; ++fi) {
                            const auto& eq = tp_p[fi];
                            Compensated a_re, b_im;
                            for (Index j = 0; j < 3; ++j) {
                                const auto [cx, cy] = eq.c[j];
                                const auto& z_uv = uv_dd_p[eq.f[j]];
                                a_re.add_prod_dd(cx, z_uv[0]);
                                a_re.add_prod_dd(-cy, z_uv[1]);
                                b_im.add_prod_dd(cy, z_uv[0]);
                                b_im.add_prod_dd(cx, z_uv[1]);
                            }
                            FaceDD out_f;
                            for (Index j = 0; j < 3; ++j) {
                                const auto [cx, cy] = eq.c[j];
                                out_f.v[j][0].add_prod_dd(cx, a_re);
                                out_f.v[j][0].add_prod_dd(cy, b_im);
                                out_f.v[j][1].add_prod_dd(cx, b_im);
                                out_f.v[j][1].add_prod_dd(-cy, a_re);
                            }
                            fdd_p[fi] = out_f;
                        }
                    });
                    std::fill(acc_dd.begin(), acc_dd.end(), std::array<Compensated, 2>{});
                    auto* acc_p = acc_dd.data();
                    for (Index fi = 0; fi < nf_eq; ++fi) {
                        const auto& eq = tp_p[fi];
                        const auto& fdd = fdd_p[fi];
                        for (Index j = 0; j < 3; ++j) {
                            auto& dst = acc_p[eq.f[j]];
                            dst[0].add(fdd.v[j][0].hi);
                            dst[0].add(fdd.v[j][0].lo);
                            dst[1].add(fdd.v[j][1].hi);
                            dst[1].add(fdd.v[j][1].lo);
                        }
                    }
                    for (Index i = 0; i < n; ++i) {
                        if (fixed[i]) {
                            r[i] = {0.0, 0.0};
                        } else {
                            r[i] = {-acc_p[i][0].value(), -acc_p[i][1].value()};
                        }
                    }
                    return inner(r, r);
                };
                res = residual_dd();
                for (int ref = 0; ref < 3 && std::isfinite(res) && res > target; ++ref) {
                    for (Index fi = 0; fi < n_free; ++fi) {
                        const Index vi = free_verts[fi];
                        rhs_free[fi] = {r[vi][0], r[vi][1]};
                    }
                    chol.solve_into(rhs_free, sol_free);
                    for (Index fi = 0; fi < n_free; ++fi) {
                        const Index vi = free_verts[fi];
                        uv_dd[vi][0].add(sol_free[fi].real());
                        uv_dd[vi][1].add(sol_free[fi].imag());
                    }
                    res = residual_dd();
                }
                for (Index fi = 0; fi < n_free; ++fi) {
                    const Index vi = free_verts[fi];
                    uv[vi] = {uv_dd[vi][0].value(), uv_dd[vi][1].value()};
                }
                if (std::isfinite(res) && res <= target) return uv;
            }
            if (!(std::isfinite(res) && res < initial)) {
                for (Index vi : free_verts) uv[vi] = {0.0, 0.0};
            }
            if (residual() <= target) return uv;
        }
    }

    std::vector<UV> direction(n), z(n);
    double previous = 0;
    for (Index iteration = 0; iteration < std::min<Index>(16'384, 4 * n + 32); ++iteration) {
        for (Index i = 0; i < n; ++i)
            z[i] = {r[i][0] / diagonal[i], r[i][1] / diagonal[i]};
        const double rz = inner(r, z);
        require(std::isfinite(rz) && rz > 0, "invalid LSCM residual");
        const double beta = previous == 0 ? 0 : rz / previous;
        for (Index i = 0; i < n; ++i)
            for (Index a = 0; a < 2; ++a) direction[i][a] = z[i][a] + beta * direction[i][a];
        apply(direction);
        const double curvature = inner(direction, product);
        require(std::isfinite(curvature) && curvature > 0, "singular LSCM system");
        const double alpha = rz / curvature;
        for (Index i = 0; i < n; ++i)
            for (Index a = 0; a < 2; ++a) {
                uv[i][a] += alpha * direction[i][a];
                r[i][a] -= alpha * product[i][a];
            }
        previous = rz;
        if (inner(r, r) <= target) {
            if (residual() <= target) return uv;
            previous = 0;
        }
    }
    throw std::runtime_error("LSCM solver did not converge");
}

struct Bounds {
    bool metric_pass = false;
    UV lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
    void include(const UV& p) {
        for (Index i = 0; i < 2; ++i) {
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    }
    bool touches(const Bounds& b) const {
        return lo[0] <= b.hi[0] && lo[1] <= b.hi[1] && hi[0] >= b.lo[0] && hi[1] >= b.lo[1];
    }
    UV span() const { return diff(hi, lo); }
};

void pack_charts(const Mesh& mesh, const Topology& topo, std::vector<UV>& uv) {
    // Restore physical units per chart with the axis-independent unique
    // edge-length ratio. Rotate the most axis-aligned edge to +U.
    struct Chart {
        double spatial = 0, planar = 0, score = -1, offset = 0;
        UV direction{};
        Bounds bounds;
    };
    const Index nv = uv.size();
    std::vector<Index> comp_slot(nv, absent);
    std::vector<Chart> charts;
    const Index* cp = topo.component.data();
    for (Index i = 0; i < nv; ++i) {
        const Index c = cp[i];
        if (comp_slot[c] == absent) {
            comp_slot[c] = charts.size();
            charts.emplace_back();
        }
    }
    const Vec* vp = mesh.vertices.data();
    UV* uvp = uv.data();
    Chart* chp = charts.data();
    const Index* cslot = comp_slot.data();
    for (const auto [a, b] : topo.edges) {
        Chart& chart = chp[cslot[cp[a]]];
        const Vec d = diff(vp[b], vp[a]);
        const UV e = diff(uvp[b], uvp[a]);
        const double world = norm(d), length = norm(e);
        require(length > 0 && std::isfinite(length), "singular UV edge");
        chart.spatial += world;
        chart.planar += length;
        for (Index j = 0; j < 3; ++j) {
            const double score = std::abs(d[j]) / world - static_cast<double>(j) * 1e-6;
            if (score > chart.score) {
                chart.score = score;
                const double sign = d[j] < 0 ? -1.0 : 1.0;
                chart.direction = {sign * e[0] / length, sign * e[1] / length};
            }
        }
    }
    for (Index i = 0; i < nv; ++i) {
        Chart& chart = chp[cslot[cp[i]]];
        const auto [x, y] = uvp[i];
        const auto [a, b] = chart.direction;
        const double scale = chart.spatial / chart.planar;
        uvp[i] = {(a * x + b * y) * scale, (a * y - b * x) * scale};
        require(finite(uvp[i]), "invalid UV transform");
        chart.bounds.include(uvp[i]);
    }
    double next = 0;
    for (auto& chart : charts) {
        chart.offset = next;
        const UV span = chart.bounds.span();
        next += span[0] + 0.01 * std::max(span[0], span[1]);
    }
    for (Index i = 0; i < nv; ++i) {
        const Chart& chart = chp[cslot[cp[i]]];
        uvp[i] = diff(uvp[i], chart.bounds.lo);
        uvp[i][0] += chart.offset;
    }
}

std::optional<double> try_distortion(const Mesh& mesh, const Face& f, const std::vector<UV>& uv,
                                     double tolerance, const char** reason = nullptr) {
    const UV a = diff(uv[f[1]], uv[f[0]]), b = diff(uv[f[2]], uv[f[0]]);
    const double area = det(a, b);
    if (!(std::isfinite(area) && area > tolerance)) {
        if (reason) *reason = "collapsed or inverted UV triangle";
        return std::nullopt;
    }
    const Vec e = diff(mesh.vertices[f[1]], mesh.vertices[f[0]]);
    const Vec d = diff(mesh.vertices[f[2]], mesh.vertices[f[0]]);
    Vec u{}, v{};
    for (Index i = 0; i < 3; ++i) {
        u[i] = (e[i] * b[1] - d[i] * a[1]) / area;
        v[i] = (d[i] * a[0] - e[i] * b[0]) / area;
    }
    // Singular values of the 3x2 UV-to-world Jacobian from J^T J.
    const double uu = dot(u, u), uv_dot = dot(u, v), vv = dot(v, v);
    const double largest = std::sqrt(0.5 * (uu + vv + std::hypot(uu - vv, 2 * uv_dot)));
    const double smallest = norm(cross(u, v)) / largest;
    if (!(std::isfinite(largest) && std::isfinite(smallest) && smallest > 0)) {
        if (reason) *reason = "ill-conditioned UV Jacobian";
        return std::nullopt;
    }
    return std::max(std::abs(largest - 1), std::abs(smallest - 1));
}

double distortion(const Mesh& mesh, const Face& f, const std::vector<UV>& uv, double tolerance) {
    const char* reason = "invalid UV Jacobian";
    const auto value = try_distortion(mesh, f, uv, tolerance, &reason);
    if (!value.has_value()) {
        require(false, reason);
        return 0.0;
    }
    return *value;
}

inline int side(const UV& a, const UV& b, const UV& p) noexcept {
    const double dx1 = b[0] - a[0], dy1 = b[1] - a[1];
    const double dx2 = p[0] - a[0], dy2 = p[1] - a[1];
    const double p1 = dx1 * dy2, p2 = dy1 * dx2;
    const double turn = p1 - p2;
    const double err = 1e-12 * (std::abs(p1) + std::abs(p2));
    if (turn > err) return 1;
    if (turn < -err) return -1;
    const long double x = a[0], y = a[1];
    const long double lturn = (static_cast<long double>(b[0]) - x) * (static_cast<long double>(p[1]) - y) -
                              (static_cast<long double>(b[1]) - y) * (static_cast<long double>(p[0]) - x);
    return (lturn > 0) - (lturn < 0);
}

inline bool includes(const Face& f, Index i) noexcept { return f[0] == i || f[1] == i || f[2] == i; }

// Inputs are consistently oriented CCW. Shared edges put adjacent faces
// in opposite open half-planes. All other contacts are forbidden unless
// the faces share the corresponding endpoint in the original mesh.
inline bool conflict(const Face& a, const Face& b, const UV* uv) noexcept {
    const Index a0 = a[0], a1 = a[1], a2 = a[2];
    const Index b0 = b[0], b1 = b[1], b2 = b[2];
    const unsigned shared =
        static_cast<unsigned>(a0 == b0 || a0 == b1 || a0 == b2) +
        static_cast<unsigned>(a1 == b0 || a1 == b1 || a1 == b2) +
        static_cast<unsigned>(a2 == b0 || a2 == b1 || a2 == b2);
    if (shared >= 2) return shared == 3;

    // Exact open-half-plane 2D SAT fast disjoint filter (zero false negatives for CCW triangles).
    if (shared == 1) {
        Index va0 = a0, va1 = a1, va2 = a2;
        if (a1 == b0 || a1 == b1 || a1 == b2) { va0 = a1; va1 = a2; va2 = a0; }
        else if (a2 == b0 || a2 == b1 || a2 == b2) { va0 = a2; va1 = a0; va2 = a1; }
        Index vb1 = b1, vb2 = b2;
        if (b1 == va0) { vb1 = b2; vb2 = b0; }
        else if (b2 == va0) { vb1 = b0; vb2 = b1; }
        const UV& pv = uv[va0];
        const UV& pa1 = uv[va1];
        const UV& pa2 = uv[va2];
        const UV& pb1 = uv[vb1];
        const UV& pb2 = uv[vb2];
        if (side(pv, pa1, pb1) < 0 && side(pv, pa1, pb2) < 0) return false;
        if (side(pv, pa2, pb1) > 0 && side(pv, pa2, pb2) > 0) return false;
        if (side(pv, pb1, pa1) < 0 && side(pv, pb1, pa2) < 0) return false;
        if (side(pv, pb2, pa1) > 0 && side(pv, pb2, pa2) > 0) return false;
    } else {
        const UV& pa0 = uv[a0]; const UV& pa1 = uv[a1]; const UV& pa2 = uv[a2];
        const UV& pb0 = uv[b0]; const UV& pb1 = uv[b1]; const UV& pb2 = uv[b2];
        if (side(pa0, pa1, pb0) < 0 && side(pa0, pa1, pb1) < 0 && side(pa0, pa1, pb2) < 0) return false;
        if (side(pa1, pa2, pb0) < 0 && side(pa1, pa2, pb1) < 0 && side(pa1, pa2, pb2) < 0) return false;
        if (side(pa2, pa0, pb0) < 0 && side(pa2, pa0, pb1) < 0 && side(pa2, pa0, pb2) < 0) return false;
        if (side(pb0, pb1, pa0) < 0 && side(pb0, pb1, pa1) < 0 && side(pb0, pb1, pa2) < 0) return false;
        if (side(pb1, pb2, pa0) < 0 && side(pb1, pb2, pa1) < 0 && side(pb1, pb2, pa2) < 0) return false;
        if (side(pb2, pb0, pa0) < 0 && side(pb2, pb0, pa1) < 0 && side(pb2, pb0, pa2) < 0) return false;
    }

    auto contains = [&](const Face& f, Index i) noexcept {
        if (i == f[0] || i == f[1] || i == f[2]) return false;
        const UV& pi = uv[i];
        if (side(uv[f[0]], uv[f[1]], pi) < 0) return false;
        if (side(uv[f[1]], uv[f[2]], pi) < 0) return false;
        if (side(uv[f[2]], uv[f[0]], pi) < 0) return false;
        return true;
    };
    if (contains(b, a0) || contains(b, a1) || contains(b, a2)) return true;
    if (contains(a, b0) || contains(a, b1) || contains(a, b2)) return true;
    for (Index i = 0; i < 3; ++i) {
        const Index ai = a[i], aj = a[(i + 1) % 3];
        const UV& p = uv[ai], q = uv[aj];
        for (Index j = 0; j < 3; ++j) {
            const Index bi = b[j], bj = b[(j + 1) % 3];
            if (shared == 1 && (ai == bi || ai == bj || aj == bi || aj == bj)) continue;
            const UV& s = uv[bi], t = uv[bj];
            if (side(p, q, s) * side(p, q, t) < 0 && side(s, t, p) * side(s, t, q) < 0) return true;
        }
    }
    return false;
}

// Rectangular hierarchy prevents quadratic work for long, narrow charts.
// Exhausting the candidate budget never certifies an unchecked chart.
class OverlapCheck {
    struct Box2 {
        double lo0 = INFINITY, lo1 = INFINITY, hi0 = -INFINITY, hi1 = -INFINITY;
        void include(const UV& p) noexcept {
            if (p[0] < lo0) lo0 = p[0];
            if (p[1] < lo1) lo1 = p[1];
            if (p[0] > hi0) hi0 = p[0];
            if (p[1] > hi1) hi1 = p[1];
        }
        void merge(const Box2& o) noexcept {
            if (o.lo0 < lo0) lo0 = o.lo0;
            if (o.lo1 < lo1) lo1 = o.lo1;
            if (o.hi0 > hi0) hi0 = o.hi0;
            if (o.hi1 > hi1) hi1 = o.hi1;
        }
    };
    struct Node {
        Box2 box;
        Index begin = 0, end = 0, left = absent, right = absent;
    };
    const Face* faces_p;
    const UV* uv_p;
    std::vector<Node> nodes;
    std::vector<Index> order;
    std::vector<Box2> boxes;
    std::vector<Box2> p_boxes;
    std::vector<Face> p_faces;
    std::vector<std::array<double, 2>> mids;

    Index split_range(Index begin, Index end) {
        Box2 box;
        const Index* op = order.data();
        const Box2* bp = boxes.data();
        for (Index i = begin; i < end; ++i) box.merge(bp[op[i]]);
        const Index axis = (box.hi1 - box.lo1) > (box.hi0 - box.lo0);
        const Index mid = (begin + end) / 2;
        const auto* mp = mids.data();
        std::nth_element(order.begin() + static_cast<std::ptrdiff_t>(begin),
                         order.begin() + static_cast<std::ptrdiff_t>(mid),
                         order.begin() + static_cast<std::ptrdiff_t>(end),
                         [mp, axis](Index a, Index b) { return mp[a][axis] < mp[b][axis]; });
        return mid;
    }

    Index build_into(std::vector<Node>& dst, Index begin, Index end) {
        const Index location = dst.size();
        dst.push_back({{}, begin, end, absent, absent});
        Box2 box;
        const Index* op = order.data();
        const Box2* bp = boxes.data();
        for (Index i = begin; i < end; ++i) box.merge(bp[op[i]]);
        dst[location].box = box;
        if (end - begin > 8) {
            const Index axis = (box.hi1 - box.lo1) > (box.hi0 - box.lo0);
            const Index mid = (begin + end) / 2;
            const auto* mp = mids.data();
            std::nth_element(order.begin() + static_cast<std::ptrdiff_t>(begin),
                             order.begin() + static_cast<std::ptrdiff_t>(mid),
                             order.begin() + static_cast<std::ptrdiff_t>(end),
                             [mp, axis](Index a, Index b) { return mp[a][axis] < mp[b][axis]; });
            const Index left = build_into(dst, begin, mid);
            const Index right = build_into(dst, mid, end);
            dst[location].left = left;
            dst[location].right = right;
        }
        return location;
    }

    void check_leaf_self(const Node& n, Index budget, Index& local_pairs) const {
        const Box2* pbp = p_boxes.data();
        const Face* pfp = p_faces.data();
        for (Index i = n.begin; i < n.end; ++i) {
            const Box2 bi = pbp[i];
            const Face fi = pfp[i];
            for (Index j = i + 1; j < n.end; ++j) {
                const Box2& bj = pbp[j];
                if (bi.lo0 > bj.hi0 || bi.hi0 < bj.lo0 ||
                    bi.lo1 > bj.hi1 || bi.hi1 < bj.lo1) continue;
                require(++local_pairs <= budget, "UV overlap check budget exceeded");
                require(!conflict(fi, pfp[j], uv_p), "overlapping or touching nonlocal UV triangles");
            }
        }
    }

    void check_leaf_pair(const Node& na, const Node& nb, Index budget, Index& local_pairs) const {
        const Box2* pbp = p_boxes.data();
        const Face* pfp = p_faces.data();
        for (Index i = na.begin; i < na.end; ++i) {
            const Box2 bi = pbp[i];
            if (bi.lo0 > nb.box.hi0 || bi.hi0 < nb.box.lo0 ||
                bi.lo1 > nb.box.hi1 || bi.hi1 < nb.box.lo1) continue;
            const Face fi = pfp[i];
            for (Index j = nb.begin; j < nb.end; ++j) {
                const Box2& bj = pbp[j];
                if (bi.lo0 > bj.hi0 || bi.hi0 < bj.lo0 ||
                    bi.lo1 > bj.hi1 || bi.hi1 < bj.lo1) continue;
                require(++local_pairs <= budget, "UV overlap check budget exceeded");
                require(!conflict(fi, pfp[j], uv_p), "overlapping or touching nonlocal UV triangles");
            }
        }
    }

    void traverse_pair(Index a_idx, Index b_idx, Index budget, Index& local_pairs) const {
        const Node* np = nodes.data();
        struct Pair { Index a, b; };
        Pair stack[128];
        int top = 0;
        stack[top++] = {a_idx, b_idx};
        while (top > 0) {
            const auto [ai, bi] = stack[--top];
            const Node& na = np[ai];
            const Node& nb = np[bi];
            if (na.box.lo0 > nb.box.hi0 || na.box.hi0 < nb.box.lo0 ||
                na.box.lo1 > nb.box.hi1 || na.box.hi1 < nb.box.lo1) continue;
            const bool a_leaf = (na.left == absent);
            const bool b_leaf = (nb.left == absent);
            if (a_leaf && b_leaf) {
                check_leaf_pair(na, nb, budget, local_pairs);
            } else if (a_leaf) {
                stack[top++] = {ai, nb.right};
                stack[top++] = {ai, nb.left};
            } else if (b_leaf) {
                stack[top++] = {na.right, bi};
                stack[top++] = {na.left, bi};
            } else {
                const Index sa = na.end - na.begin;
                const Index sb = nb.end - nb.begin;
                if (sa >= sb) {
                    stack[top++] = {na.right, bi};
                    stack[top++] = {na.left, bi};
                } else {
                    stack[top++] = {ai, nb.right};
                    stack[top++] = {ai, nb.left};
                }
            }
        }
    }

    void traverse_self(Index root_idx, Index budget, Index& local_pairs) const {
        const Node* np = nodes.data();
        Index stack[64];
        int top = 0;
        stack[top++] = root_idx;
        while (top > 0) {
            const Node& n = np[stack[--top]];
            if (n.left == absent) {
                check_leaf_self(n, budget, local_pairs);
            } else {
                traverse_pair(n.left, n.right, budget, local_pairs);
                stack[top++] = n.right;
                stack[top++] = n.left;
            }
        }
    }
public:
    OverlapCheck(const std::vector<Face>& f, const std::vector<UV>& t, detail::ScopedPool* pool = nullptr)
        : faces_p(f.data()), uv_p(t.data()), order(f.size()), boxes(f.size()),
          p_boxes(f.size()), p_faces(f.size()), mids(f.size()) {
        const Index nf = f.size();
        auto run_chunks = [&](Index count, Index grain, auto&& fn) {
            if (pool) pool->parallel_chunks(count, grain, fn);
            else detail::parallel_chunks(count, grain, fn);
        };
        Index* op = order.data();
        Box2* bp = boxes.data();
        auto* mp = mids.data();
        run_chunks(nf, 8192, [&](Index, Index, Index beg, Index end) {
            for (Index i = beg; i < end; ++i) {
                op[i] = i;
                Box2 b;
                const Face& fi = faces_p[i];
                b.include(uv_p[fi[0]]);
                b.include(uv_p[fi[1]]);
                b.include(uv_p[fi[2]]);
                bp[i] = b;
                mp[i] = {0.5 * (b.lo0 + b.hi0), 0.5 * (b.lo1 + b.hi1)};
            }
        });
        std::array<Index, 8> sub_roots{};
        const bool par_bvh = (nf >= 4096 && pool && pool->size() >= 2);
        if (par_bvh) {
            // Parallel top-3-level split + 8 parallel subtree builds!
            Index cuts[9];
            cuts[0] = 0;
            cuts[8] = nf;
            cuts[4] = split_range(0, nf);
            pool->run(2, [&](Index tid, Index) {
                if (tid == 0) cuts[2] = split_range(cuts[0], cuts[4]);
                else cuts[6] = split_range(cuts[4], cuts[8]);
            });
            pool->run(4, [&](Index tid, Index) {
                const Index b = cuts[tid * 2];
                const Index e = cuts[tid * 2 + 2];
                cuts[tid * 2 + 1] = split_range(b, e);
            });
            std::array<std::vector<Node>, 8> sub_nodes;
            const Index act = std::min<Index>(8, pool->size());
            pool->run(act, [&](Index tid, Index n_act) {
                for (Index s = tid; s < 8; s += n_act) {
                    sub_nodes[s].reserve((cuts[s + 1] - cuts[s]) / 3 + 16);
                    build_into(sub_nodes[s], cuts[s], cuts[s + 1]);
                }
            });
            Index total_nodes = 7;
            for (Index s = 0; s < 8; ++s) total_nodes += sub_nodes[s].size();
            nodes.reserve(total_nodes);
            nodes.resize(7);
            nodes[0] = {{}, 0, nf, 1, 2};
            nodes[1] = {{}, cuts[0], cuts[4], 3, 4};
            nodes[2] = {{}, cuts[4], cuts[8], 5, 6};
            for (Index s = 0; s < 8; ++s) {
                const Index base = nodes.size();
                sub_roots[s] = base;
                for (const Node& sn : sub_nodes[s]) {
                    Node copy = sn;
                    if (copy.left != absent) copy.left += base;
                    if (copy.right != absent) copy.right += base;
                    nodes.push_back(copy);
                }
                Node& parent = nodes[3 + (s >> 1)];
                if ((s & 1) == 0) { parent.left = base; parent.begin = cuts[s]; }
                else { parent.right = base; parent.end = cuts[s + 1]; }
            }
            for (Index k = 7; k-- > 0;) {
                nodes[k].box = nodes[nodes[k].left].box;
                nodes[k].box.merge(nodes[nodes[k].right].box);
            }
        } else {
            nodes.reserve(nf / 3 + 16);
            build_into(nodes, 0, nf);
        }
        // Reorder boxes & faces into contiguous spatial BVH leaf order!
        Box2* pbp = p_boxes.data();
        Face* pfp = p_faces.data();
        run_chunks(nf, 8192, [&](Index, Index, Index beg, Index end) {
            for (Index k = beg; k < end; ++k) {
                const Index orig = op[k];
                pbp[k] = bp[orig];
                pfp[k] = faces_p[orig];
            }
        });
        const Index budget = std::max<Index>(2'000'000, 32 * nf);
        if (par_bvh) {
            // BVH self-collision across 8 independent subtrees + 28 cross-subtree pairs (zero redundant root walks!).
            struct Task { Index a, b; bool is_self; };
            std::vector<Task> tasks;
            tasks.reserve(36);
            for (Index s = 0; s < 8; ++s) tasks.push_back({sub_roots[s], sub_roots[s], true});
            for (Index i = 0; i < 8; ++i) {
                const Box2& bi = nodes[sub_roots[i]].box;
                for (Index j = i + 1; j < 8; ++j) {
                    const Box2& bj = nodes[sub_roots[j]].box;
                    if (bi.lo0 > bj.hi0 || bi.hi0 < bj.lo0 ||
                        bi.lo1 > bj.hi1 || bi.hi1 < bj.lo1) continue;
                    tasks.push_back({sub_roots[i], sub_roots[j], false});
                }
            }
            const Index nt = std::min<Index>(tasks.size(), pool->size());
            std::vector<Index> pair_counts(nt, 0);
            std::atomic<Index> next_t{0};
            pool->run(nt, [&](Index tid, Index) {
                Index local = 0;
                for (;;) {
                    const Index ti = next_t.fetch_add(1, std::memory_order_relaxed);
                    if (ti >= tasks.size()) break;
                    const Task& tk = tasks[ti];
                    if (tk.is_self) traverse_self(tk.a, budget, local);
                    else traverse_pair(tk.a, tk.b, budget, local);
                }
                pair_counts[tid] = local;
            });
            const Index total_pairs = std::accumulate(pair_counts.begin(), pair_counts.end(), Index{0});
            require(total_pairs <= budget, "UV overlap check budget exceeded");
        } else {
            Index total_pairs = 0;
            traverse_self(0, budget, total_pairs);
            require(total_pairs <= budget, "UV overlap check budget exceeded");
        }
    }
};

Bounds validate_uv(const Mesh& mesh, const std::vector<UV>& uv, bool strict = true,
                   detail::ScopedPool* pool = nullptr,
                   const detail::SurfaceCudaPlugin* cuda_plugin = nullptr) {
    require(mesh.vertices.size() == uv.size(), "missing per-vertex UVs");
    Bounds box;
    for (const UV& p : uv) {
        require(finite(p), "nonfinite UV");
        box.include(p);
    }
    const UV span = box.span();
    require(finite(span) && span[0] > 0 && span[1] > 0, "invalid chart extent");
    const double eps = 1e-10 * std::max({1.0, span[0], span[1]});
    const Index nf = mesh.faces.size();
    std::vector<double> errors(nf);
    detail::ScopedPool local_pool(pool ? 1 : 16);
    detail::ScopedPool* use_pool = pool ? pool : &local_pool;
    use_pool->parallel_chunks(nf, 8192, [&](Index, Index, Index beg, Index end) {
        for (Index i = beg; i < end; ++i) errors[i] = distortion(mesh, mesh.faces[i], uv, eps * eps);
    });
    const double position = 0.95 * static_cast<double>(nf - 1);
    const Index lo = static_cast<Index>(position);
    const Index hi = std::min(lo + 1, nf - 1);
    std::nth_element(errors.begin(), errors.begin() + static_cast<std::ptrdiff_t>(lo), errors.end());
    const double vlo = errors[lo];
    const double vhi = (hi == lo) ? vlo
                                  : *std::min_element(errors.begin() + static_cast<std::ptrdiff_t>(hi), errors.end());
    const double p95 = std::lerp(vlo, vhi, position - static_cast<double>(lo));
    box.metric_pass = p95 <= 0.02 + 1e-10;
    require(!strict || box.metric_pass, "UV 95th percentile metric distortion exceeds two percent");
    if (cuda_plugin && cuda_plugin->overlap_check) {
        const Index nv = mesh.vertices.size();
        std::vector<std::int32_t> h_faces(nf * 3);
        std::vector<double> h_uv(nv * 2);
        for (Index i = 0; i < nf; ++i) {
            h_faces[3 * i + 0] = static_cast<std::int32_t>(mesh.faces[i][0]);
            h_faces[3 * i + 1] = static_cast<std::int32_t>(mesh.faces[i][1]);
            h_faces[3 * i + 2] = static_cast<std::int32_t>(mesh.faces[i][2]);
        }
        for (Index i = 0; i < nv; ++i) {
            h_uv[2 * i + 0] = uv[i][0];
            h_uv[2 * i + 1] = uv[i][1];
        }
        wf_cuda_overlap_in_v1 oin{};
        oin.struct_size = sizeof(oin);
        oin.device = -1;
        oin.nv = nv;
        oin.nf = nf;
        oin.faces = h_faces.data();
        oin.uv = h_uv.data();
        oin.pair_budget = std::max<std::uint64_t>(2'000'000ULL, 32ULL * nf);
        wf_cuda_overlap_out_v1 oout{};
        oout.struct_size = sizeof(oout);
        char err[512]{};
        if (cuda_plugin->overlap_check(&oin, &oout, err, sizeof(err)) != 0) {
            err[sizeof(err) - 1] = '\0';
            throw std::runtime_error(std::string("GPU LBVH overlap check failed: ") + err);
        }
        require(!oout.has_overlap, "overlapping UV triangles");
        require(!oout.budget_exceeded, "UV overlap check budget exceeded");
    } else {
        OverlapCheck check(mesh.faces, uv, use_pool);
    }
    return box;
}

Grid raster(const Mesh& mesh, const Bounds& box, Index w, Index h, double pitch, Array* rows = nullptr) {
    require(w >= 2 && h >= 2 && w <= pixel_limit / h, "invalid or excessive raster shape");
    require(std::isfinite(pitch) && pitch > 0, "invalid raster pitch");
    std::vector<Vec> normals(mesh.vertices.size());
    for (const Face& f : mesh.faces) {
        const auto raw = normal(mesh, f);
        for (Index i : f)
            for (Index j = 0; j < 3; ++j) normals[i][j] += raw[j];
    }
    detail::parallel_chunks(normals.size(), 16384, [&](Index, Index, Index beg, Index end) {
        for (Index i = beg; i < end; ++i) normals[i] = unit(normals[i]);
    });
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Index pixels = h * w;
    Grid grid{
        {{h, w, 3}, std::vector<double>(3 * pixels)},
        {{h, w, 3}, std::vector<double>(3 * pixels)},
        {{h, w}, std::vector<double>(pixels, 0.0), "|b1"}
    };
    detail::parallel_chunks(3 * pixels, 65536, [&](Index, Index, Index beg, Index end) {
        std::fill(grid.xyz.data.begin() + beg, grid.xyz.data.begin() + end, nan);
        std::fill(grid.normals.data.begin() + beg, grid.normals.data.begin() + end, nan);
    });
    if (rows) {
        *rows = {{h, w}, std::vector<double>(pixels), "<i8"};
        detail::parallel_chunks(pixels, 65536, [&](Index, Index, Index beg, Index end) {
            std::fill(rows->data.begin() + beg, rows->data.begin() + end, -1.0);
        });
    }

    struct ActiveFace {
        Index face_id;
        Index start_x, last_x, start_y, last_y;
        UV local_base, a, b;
        double area;
    };
    constexpr Index kStripRows = 64;
    const Index num_strips = (h + kStripRows - 1) / kStripRows;
    std::vector<ActiveFace> active;
    active.reserve(mesh.faces.size());
    std::vector<std::vector<Index>> strips(num_strips);

    for (Index fi = 0; fi < mesh.faces.size(); ++fi) {
        const Face& f = mesh.faces[fi];
        Bounds bounds;
        for (Index i : f) bounds.include(mesh.uv[i]);
        const auto start = [&](Index axis) {
            return static_cast<Index>(std::max(0.0, std::ceil((bounds.lo[axis] - box.lo[axis]) / pitch - 1e-9)));
        };
        const auto stop = [&](Index axis, Index dim) {
            return std::min(dim - 1, static_cast<Index>(std::floor((bounds.hi[axis] - box.lo[axis]) / pitch + 1e-9)));
        };
        const Index sx = start(0), lx = stop(0, w), sy = start(1), ly = stop(1, h);
        if (sx > lx || sy > ly) continue;
        const auto& base = mesh.uv[f[0]];
        // Subtract the chart origin before adding the sample displacement.
        // Otherwise a large UV translation can round adjacent samples to the
        // same point even when all three triangle vertices are distinct.
        const UV local_base = diff(base, box.lo);
        const auto a = diff(mesh.uv[f[1]], base), b = diff(mesh.uv[f[2]], base);
        const double area = det(a, b);
        const Index rec_idx = active.size();
        active.push_back({fi, sx, lx, sy, ly, local_base, a, b, area});
        const Index s0 = sy / kStripRows;
        const Index s1 = ly / kStripRows;
        for (Index s = s0; s <= s1; ++s) strips[s].push_back(rec_idx);
    }

    const Index nt = detail::surface_threads(num_strips, 1);
    std::vector<Index> covered_counts(nt, 0);
    detail::parallel_chunks(num_strips, 1, [&](Index tid, Index, Index sbeg, Index send) {
        Index local_covered = 0;
        const auto& xyz = mesh.vertices;
        for (Index s = sbeg; s < send; ++s) {
            const Index strip_y0 = s * kStripRows;
            const Index strip_y1 = std::min(h, strip_y0 + kStripRows);
            for (const Index rec_idx : strips[s]) {
                const ActiveFace& af = active[rec_idx];
                const Face& f = mesh.faces[af.face_id];
                const Index ry0 = std::max(af.start_y, strip_y0);
                const Index ry1 = std::min(af.last_y + 1, strip_y1);
                for (Index row = ry0; row < ry1; ++row) {
                    const double qy = pitch * static_cast<double>(row) - af.local_base[1];
                    for (Index col = af.start_x; col <= af.last_x; ++col) {
                        const UV q{pitch * static_cast<double>(col) - af.local_base[0], qy};
                        const double u = det(q, af.b) / af.area, v = det(af.a, q) / af.area;
                        Vec bary{1 - u - v, u, v};
                        require(finite(bary), "invalid barycentric weights");
                        if (*std::min_element(bary.begin(), bary.end()) < -1e-9) continue;
                        // Edge tolerance admits small negative weights. Extrapolation
                        // can move the TIFXYZ origin beyond the CT and invalidate a
                        // whole row. Interpolate in the triangle's convex hull.
                        for (auto& weight : bary) weight = std::max(0., weight);
                        const double ab = bary[0] + bary[1];
                        const double along = ab > 0 ? bary[1] / ab : 0.;
                        const double toward = bary[2] / (ab + bary[2]);
                        Vec position{}, direction{};
                        for (Index k = 0; k < 3; ++k) {
                            const double edge_v = std::lerp(xyz[f[0]][k], xyz[f[1]][k], along);
                            position[k] = std::lerp(edge_v, xyz[f[2]][k], toward);
                            for (Index j = 0; j < 3; ++j)
                                direction[k] += bary[j] * normals[f[j]][k];
                        }
                        require(finite(position), "unrepresentable interpolated position");
                        direction = unit(direction);
                        const Index p = row * w + col;
                        for (Index k = 0; k < 3; ++k) {
                            const Index i = 3 * p + k;
                            if (grid.mask.data[p]) {
                                require(std::abs(grid.xyz.data[i] - position[k]) <= 1e-8 &&
                                        std::abs(grid.normals.data[i] - direction[k]) <= 1e-8,
                                        "shared pixel disagrees in XYZ or normal");
                            } else {
                                grid.xyz.data[i] = position[k];
                                grid.normals.data[i] = direction[k];
                            }
                        }
                        if (!grid.mask.data[p]) {
                            if (rows) rows->data[p] = static_cast<double>(af.face_id);
                            ++local_covered;
                        }
                        grid.mask.data[p] = 1;
                    }
                }
            }
        }
        covered_counts[tid] = local_covered;
    });

    const Index covered = std::accumulate(covered_counts.begin(), covered_counts.end(), Index{0});
    require(covered > 0, "raster has no covered pixels");
    return grid;
}

void solve_lscm(Mesh& mesh, bool strict) {
    (void)detail::flatten_validated(mesh, strict);
}
} // namespace

detail::ValidatedChart detail::flatten_validated(Mesh& mesh, bool strict) {
    detail::ScopedPool pool(16);
    const auto topo = topology(mesh, &pool);
    auto uv = parameterize(mesh, topo, &pool);
    pack_charts(mesh, topo, uv);
    const Bounds box = validate_uv(mesh, uv, strict, &pool);
    mesh.uv = std::move(uv);
    return {box.lo, box.hi, box.metric_pass};
}

detail::ValidatedChart detail::check_chart_bounds(const Mesh& mesh, bool enforce_distortion,
                                                  detail::ScopedPool* pool) {
    const Bounds box = validate_uv(mesh, mesh.uv, enforce_distortion, pool);
    return {box.lo, box.hi, box.metric_pass};
}

Grid detail::rasterize_validated(const Mesh& mesh, const ValidatedChart& vc,
                                 std::size_t width, std::size_t height) {
    require(width > 1 && height > 1, "raster needs at least two rows and columns");
    const Bounds box{vc.metric_pass, vc.lo, vc.hi};
    const UV span = box.span();
    return raster(mesh, box, width, height, std::max(span[0] / (width - 1), span[1] / (height - 1)));
}

Grid detail::rasterize_validated(const Mesh& mesh, const ValidatedChart& vc, double pitch) {
    require(std::isfinite(pitch) && pitch > 0, "invalid raster pitch");
    const Bounds box{vc.metric_pass, vc.lo, vc.hi};
    const auto dim = [&](double extent) {
        const double cells = std::ceil(extent / pitch);
        require(cells >= 1 && cells < pixel_limit, "raster exceeds pixel limit");
        return static_cast<Index>(cells) + 1;
    };
    return raster(mesh, box, dim(box.span()[0]), dim(box.span()[1]), pitch, nullptr);
}

void seed_lscm(Mesh& mesh) { solve_lscm(mesh, false); }
void flatten(Mesh& mesh) { solve_lscm(mesh, true); }

namespace {
void solve_lscm_cuda(Mesh& mesh, const Path& surface_cuda_library,
                     const std::string& precision, bool strict) {
    detail::SurfaceCudaPlugin plugin(surface_cuda_library);
    require(plugin.lscm != nullptr, "GPU surface plugin missing wf_cuda_lscm_v1");
    detail::ScopedPool pool(16);
    const auto topo = topology(mesh, &pool);
    const Index n = mesh.vertices.size();
    const Index nf = mesh.faces.size();
    const auto& v = mesh.vertices;
    std::vector<Index> pin(n, absent);
    for (Index i = 0; i < n; ++i)
        if (topo.boundary[i]) pin[topo.component[i]] = i;
    auto furthest = [&](const std::vector<Index>& start) {
        std::vector<Index> other(n, absent);
        std::vector<double> longest(n);
        for (Index i = 0; i < n; ++i) {
            if (!topo.boundary[i]) continue;
            const auto c = topo.component[i];
            const double length = norm(diff(v[start[c]], v[i]));
            if (length > longest[c]) { other[c] = i; longest[c] = length; }
        }
        return other;
    };
    for (Index i = 0; i < n; ++i)
        require(pin[topo.component[i]] != absent, "closed surface requires an explicit cut before flattening");
    pin = furthest(pin);
    for (Index i = 0; i < n; ++i)
        require(pin[topo.component[i]] != absent, "no distinct boundary pins");
    const auto end = furthest(pin);
    std::vector<std::int32_t> pin_verts;
    std::vector<double> pin_uv;
    for (Index i = 0; i < n; ++i) {
        if (topo.component[i] != i) continue;
        require(end[i] != absent, "no second pin");
        pin_verts.push_back(static_cast<std::int32_t>(pin[i]));
        pin_uv.push_back(0.0); pin_uv.push_back(0.0);
        pin_verts.push_back(static_cast<std::int32_t>(end[i]));
        pin_uv.push_back(norm(diff(v[pin[i]], v[end[i]]))); pin_uv.push_back(0.0);
    }
    std::vector<double> h_verts(n * 3), h_out_uv(n * 2);
    std::vector<std::int32_t> h_faces(nf * 3);
    for (Index i = 0; i < n; ++i) {
        h_verts[3 * i + 0] = v[i][0];
        h_verts[3 * i + 1] = v[i][1];
        h_verts[3 * i + 2] = v[i][2];
    }
    for (Index fi = 0; fi < nf; ++fi) {
        h_faces[3 * fi + 0] = static_cast<std::int32_t>(mesh.faces[fi][0]);
        h_faces[3 * fi + 1] = static_cast<std::int32_t>(mesh.faces[fi][1]);
        h_faces[3 * fi + 2] = static_cast<std::int32_t>(mesh.faces[fi][2]);
    }
    wf_cuda_lscm_in_v1 lin{};
    lin.struct_size = sizeof(lin);
    lin.device = -1;
    lin.precision_mode = detail::parse_surface_precision(precision);
    lin.nv = n;
    lin.nf = nf;
    lin.vertices = h_verts.data();
    lin.faces = h_faces.data();
    lin.num_pins = static_cast<std::uint32_t>(pin_verts.size());
    lin.pin_vertices = pin_verts.data();
    lin.pin_uv = pin_uv.data();
    wf_cuda_lscm_out_v1 lout{};
    lout.struct_size = sizeof(lout);
    lout.out_uv = h_out_uv.data();
    char err[512]{};
    if (plugin.lscm(&lin, &lout, err, sizeof(err)) != 0) {
        err[sizeof(err) - 1] = '\0';
        throw std::runtime_error(std::string("GPU LSCM failed: ") + err);
    }
    std::vector<UV> uv(n);
    for (Index i = 0; i < n; ++i) uv[i] = {h_out_uv[2 * i], h_out_uv[2 * i + 1]};
    pack_charts(mesh, topo, uv);
    (void)validate_uv(mesh, uv, strict, &pool, &plugin);
    mesh.uv = std::move(uv);
}
} // namespace

void seed_lscm_cuda(Mesh& mesh, const Path& surface_cuda_library, const std::string& precision) {
    solve_lscm_cuda(mesh, surface_cuda_library, precision, false);
}

void flatten_cuda(Mesh& mesh, const Path& surface_cuda_library, const std::string& precision) {
    solve_lscm_cuda(mesh, surface_cuda_library, precision, true);
}

bool check_chart_cuda(const Mesh& mesh, const Path& surface_cuda_library, bool enforce_distortion) {
    detail::SurfaceCudaPlugin plugin(surface_cuda_library);
    detail::ScopedPool pool(16);
    (void)topology(mesh, &pool);
    return validate_uv(mesh, mesh.uv, enforce_distortion, &pool, &plugin).metric_pass;
}

std::vector<double> lscm_face_stretch(const Mesh& disk) {
    const auto topo = topology(disk);
    require(std::all_of(topo.component.begin(), topo.component.end(),
                        [&](Index c) { return c == topo.component[0]; }),
            "expected one connected component");
    auto uv = parameterize(disk, topo);
    pack_charts(disk, topo, uv);
    Bounds box;
    for (const UV& p : uv) {
        require(finite(p), "nonfinite UV");
        box.include(p);
    }
    const UV span = box.span();
    require(finite(span) && span[0] > 0 && span[1] > 0, "invalid chart extent");
    const double eps = 1e-10 * std::max({1.0, span[0], span[1]});
    std::vector<double> stretch;
    stretch.reserve(disk.faces.size());
    for (const auto& f : disk.faces) {
        const auto d = try_distortion(disk, f, uv, eps * eps);
        stretch.push_back(d ? *d : std::numeric_limits<double>::infinity());
    }
    return stretch;
}
// Keep a spanning tree of the face adjacency graph. Its complement is
// a cut graph. Prune interior leaves so ordinary disks need no seams.
Disk cut_component(const Mesh& source) {
    const Index n=source.vertices.size(), m=source.faces.size();
    const auto topo=topology(source);
    require(std::all_of(topo.component.begin(),topo.component.end(),
                        [](Index id){ return id==0; }),"expected one connected component");
    const auto next=[](Index k){ return k/3*3+(k+1)%3; };
    const auto vertex=[&](Index k){ return source.faces[k/3][k%3]; };
    std::vector<Index> across(m*3,absent);
    {
        std::vector<Index> first(topo.edges.size(),absent);
        for (Index i=0;i<3*m;++i) {
            const auto e=edge(vertex(i),vertex(next(i)));
            auto& j=first[std::lower_bound(topo.edges.begin(),topo.edges.end(),e)-topo.edges.begin()];
            if (j==absent) j=i;
            else { across[i]=j; across[j]=i; }
        }
    }
    Components corners(m*3);
    const auto glue=[&](Index i){
        const auto j=across[i];
        corners.join(i,next(j));
        corners.join(next(i),j);
    };
    const bool closed=std::none_of(topo.boundary.begin(),topo.boundary.end(),[](bool b){return b;});
    const bool disk=!closed && n+m==topo.edges.size()+1;
    if (!disk) {
        std::vector<bool> seen(m), seam(3*m,true);
        std::vector<Index> queue{0};
        seen[0]=true;
        for (Index k=0;k<queue.size();++k) {
            for (Index j=0;j<3;++j) {
                const Index i=3*queue[k]+j, other=across[i];
                if (other==absent || seen[other/3]) continue;
                glue(i);
                seam[i]=seam[other]=false;
                seen[other/3]=true;
                queue.push_back(other/3);
            }
        }
        require(queue.size()==m,"disconnected triangle fans");
        // XOR of incident edge IDs identifies the last one at a leaf.
        std::vector<Index> degree(n), incident(n);
        Index remaining=0;
        for (Index i=0;i<3*m;++i) if (seam[i] && across[i]!=absent && i<across[i]) {
            ++remaining;
            for (Index v:{vertex(i),vertex(next(i))}) { ++degree[v]; incident[v]^=i; }
        }
        queue.clear();
        for (Index v=0;v<n;++v) if (degree[v]==1 && !topo.boundary[v]) queue.push_back(v);
        // Leave at least two consecutive edges on a sphere. One alone
        // would have coincident endpoints on both sides of the seam.
        for (Index k=0;k<queue.size() && (!closed || remaining>2);++k) {
            const Index v=queue[k];
            if (degree[v]!=1) continue;
            const Index i=incident[v];
            glue(i);
            --remaining;
            for (Index w:{vertex(i),vertex(next(i))}) {
                incident[w]^=i;
                if (--degree[w]==1 && !topo.boundary[w]) queue.push_back(w);
            }
        }
    }
    Disk result;
    auto& mesh=result.mesh;
    mesh.vertices=source.vertices;
    mesh.faces=source.faces;
    result.parent.resize(n);
    std::iota(result.parent.begin(),result.parent.end(),0);
    if (!disk) {
        std::vector<Index> copy(3*m,absent);
        std::vector<bool> used(n);
        for (Index i=0;i<3*m;++i) {
            const auto v=vertex(i);
            auto& idx=copy[corners.root(i)];
            if (idx==absent) {
                idx=v;
                if (used[v]) {
                    require(mesh.vertices.size()<vertex_limit,"cut exceeds mesh capacity");
                    idx=mesh.vertices.size();
                    mesh.vertices.push_back(source.vertices[v]);
                    result.parent.push_back(v);
                }
                used[v]=true;
            }
            mesh.faces[i/3][i%3]=idx;
        }
    }
    const auto after=topology(mesh);
    require(mesh.vertices.size()+m==after.edges.size()+1,"cut did not yield a disk");
    std::vector<Index> successor(mesh.vertices.size(),absent);
    for (Index i=0;i<3*m;++i) {
        if (across[i]!=absent && (disk || (corners.root(i)==corners.root(next(across[i])) &&
            corners.root(next(i))==corners.root(across[i])))) continue;
        auto& target=successor[mesh.faces[i/3][i%3]];
        require(target==absent,"ambiguous disk boundary");
        target=mesh.faces[i/3][next(i)%3];
    }
    const auto count=static_cast<Index>(std::count(after.boundary.begin(),after.boundary.end(),true));
    require(count>=3,"missing disk boundary");
    const auto first=static_cast<Index>(std::find(after.boundary.begin(),after.boundary.end(),true)-after.boundary.begin());
    Index v=first;
    do {
        require(v<successor.size() && result.boundary.size()<count,"invalid disk loop");
        result.boundary.push_back(v);
        v=successor[v];
    } while (v!=first);
    require(result.boundary.size()==count,"multiple boundary loops after cut");
    return result;
}

detail::ChartCheck detail::check_chart_details(const Mesh& mesh, bool enforce_distortion,
                                               detail::ScopedPool* pool) {
    detail::ScopedPool local_pool(pool ? 1 : 16);
    detail::ScopedPool* use_pool = pool ? pool : &local_pool;
    const auto edges = topology(mesh, use_pool).edges.size();
    return {edges, validate_uv(mesh, mesh.uv, enforce_distortion, use_pool).metric_pass};
}

bool check_chart(const Mesh& mesh, bool enforce_distortion) {
    return detail::check_chart_details(mesh, enforce_distortion).metric_pass;
}

Grid rasterize(const Mesh& mesh, std::size_t width, std::size_t height) {
    require(width > 1 && height > 1, "raster needs at least two rows and columns");
    topology(mesh);
    const auto box = validate_uv(mesh, mesh.uv);
    const UV span = box.span();
    return raster(mesh, box, width, height, std::max(span[0] / (width - 1), span[1] / (height - 1)));
}

static Grid pitched(const Mesh& mesh, double pitch, Array* rows) {
    require(std::isfinite(pitch) && pitch > 0, "invalid raster pitch");
    topology(mesh);
    const auto box = validate_uv(mesh, mesh.uv);
    const auto dim = [&](double extent) {
        const double cells = std::ceil(extent / pitch);
        require(cells >= 1 && cells < pixel_limit, "raster exceeds pixel limit");
        return static_cast<Index>(cells) + 1;
    };
    return raster(mesh, box, dim(box.span()[0]), dim(box.span()[1]), pitch, rows);
}

Grid rasterize(const Mesh& mesh, double pitch) {
    return pitched(mesh, pitch, nullptr);
}

Grid rasterize_faces(const Mesh& mesh, double pitch, Array& face_rows) {
    return pitched(mesh, pitch, &face_rows);
}

} // namespace wf::flow
