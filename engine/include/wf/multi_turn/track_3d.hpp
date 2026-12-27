#pragma once
// Two independent continuations through the registered CT. Never edit the
// audited TIFXYZ or use a cut, a patch label or an inferred mask as evidence.
#include "wf/multi_turn/turn_maps.hpp"
#include "wf/grid.hpp"
#include "wf/pipeline.hpp"
#include "wf/sampling.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/surface_audit.hpp"
#include "wf/volume_source.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <unordered_map>

namespace track_3d {
using namespace wf::flow;
using turn_maps::Index;
using turn_maps::number;
using turn_cut::difference;
using turn_cut::length;

constexpr int radius = 48, states = 2 * radius + 1;
constexpr double anchor_radius = 4, max_link = 1.85;
constexpr Index max_pixels = 4'000'000, max_voxels = 128'000'000;
// Maximum |dot(t_H, t_V)| allowed for distinct H/V families (angle >= 30 deg).
constexpr double kMaxCollinearCos = 0.8660254037844386;

inline void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
inline Vec vec(const Json& a) {
    return {a.array().at(0).number(), a.array().at(1).number(), a.array().at(2).number()};
}
inline Vec midpoint(Vec a, Vec b) {
    return {(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2};
}
inline double dot(Vec a, Vec b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

inline Path resolve_manifest_path(const Path& base_dir, const std::string& raw) {
    const Path p(raw);
    return p.is_relative() ? (base_dir / p) : p;
}

inline void require_volume_pin_spec(const Json& src, const char* msg) {
    check(src.is_object(), msg);
    if (!src.has("url")) {
        check(src.has("path") && src.has("sha256"), msg);
    } else {
        check(src.has("zarr_json_sha256") || src.has("zarray_sha256") || src.has("metadata_sha256"), msg);
    }
}

struct Volume {
    wf::PhysicalGrid grid;
    Array values;
    Json remote_receipt;
    Volume(const Json& src, const Json& geometry, const Path& base_dir = ".",
           const VolumeDefaults& defaults = {},
           const detail::StatusBatchTransport* test_transport = nullptr) {
        const VolumeSource vs = VolumeSource::open_spec(
            src, "multi_turn_volume", base_dir, defaults, {.pin_local = false}, test_transport);
        const auto& s = vs.shape();
        check(s.size() == 3 && s[0] >= 2 && s[1] >= 2 && s[2] >= 2 && s[0] <= max_voxels / s[1] / s[2],
              "TRACK_3D needs a rank-three crop of at most 128 million voxels");
        grid = {{s[0], s[1], s[2]}, vec(geometry.at("origin_xyz")), vec(geometry.at("spacing_xyz"))};
        values = vs.load_all();
        vs.verify_pin();
        remote_receipt = vs.remote_receipt_json();
    }
    double operator()(Vec p) const { return grid.interpolate(values.data, p).value_or(NAN); }

    // Exact 8-corner trilinear mask support matching surface_audit semantics.
    std::pair<double, bool> stencil_support(Vec p) const {
        const double fx = (p[0] - grid.origin[0]) / grid.spacing[0];
        const double fy = (p[1] - grid.origin[1]) / grid.spacing[1];
        const double fz = (p[2] - grid.origin[2]) / grid.spacing[2];
        const Index nz = values.shape[0], ny = values.shape[1], nx = values.shape[2];
        if (!(std::isfinite(fx) && std::isfinite(fy) && std::isfinite(fz)) ||
            fx < 0.0 || fy < 0.0 || fz < 0.0 ||
            fx > double(nx - 1) || fy > double(ny - 1) || fz > double(nz - 1)) {
            return {0.0, false};
        }
        const Index ix = std::min(static_cast<Index>(fx), nx - 2);
        const Index iy = std::min(static_cast<Index>(fy), ny - 2);
        const Index iz = std::min(static_cast<Index>(fz), nz - 2);
        const double ux = fx - double(ix), uy = fy - double(iy), uz = fz - double(iz);
        double wsum = 0.0;
        bool all_obs = true;
        for (Index dz = 0; dz < 2; ++dz) {
            const double wz = dz ? uz : 1.0 - uz;
            for (Index dy = 0; dy < 2; ++dy) {
                const double wy = dy ? uy : 1.0 - uy;
                for (Index dx = 0; dx < 2; ++dx) {
                    const double wx = dx ? ux : 1.0 - ux;
                    const double w = wx * wy * wz;
                    if (w == 0.0) continue;
                    const double v = values.data[((iz + dz) * ny + (iy + dy)) * nx + (ix + dx)];
                    if (v > 0.0) wsum += w;
                    else all_obs = false;
                }
            }
        }
        return {all_obs ? 1.0 : std::min(wsum, double(std::nextafter(1.f, 0.f))), all_obs};
    }

    SupportClass support_class(Vec p) const {
        const auto [w, all_obs] = stencil_support(p);
        return classify_support(w, all_obs);
    }

    // Exact streaming 3D DDA traversal across all grid planes with no length cap.
    // On each cell subsegment the trilinear interpolant is cubic; its four Bernstein
    // coefficients give a conservative lower bound over the whole subsegment.
    bool material(Vec p, Vec q, double floor) const {
        const auto sample = [&](double t) {
            return (*this)({std::lerp(p[0], q[0], t), std::lerp(p[1], q[1], t), std::lerp(p[2], q[2], t)}) - floor;
        };
        double a = sample(0.0);
        if (!(a >= 0.0)) return false;

        double next_t[3]{2.0, 2.0, 2.0};
        double dt[3]{2.0, 2.0, 2.0};
        for (Index d = 0; d < 3; ++d) {
            const double ca = (p[d] - grid.origin[d]) / grid.spacing[d];
            const double cb = (q[d] - grid.origin[d]) / grid.spacing[d];
            if (!std::isfinite(ca) || !std::isfinite(cb)) return false;
            const double diff = cb - ca;
            if (std::abs(diff) <= 1e-12) continue;
            dt[d] = 1.0 / std::abs(diff);
            const double first_plane = diff > 0.0 ? std::floor(ca) + 1.0 : std::ceil(ca) - 1.0;
            double t0 = (first_plane - ca) / diff;
            if (t0 <= 1e-12) t0 += dt[d];
            next_t[d] = (t0 < 1.0) ? t0 : 2.0;
        }

        double lo = 0.0;
        while (lo < 1.0 - 1e-12) {
            const double hi = std::min({1.0, next_t[0], next_t[1], next_t[2]});
            if (hi > lo + 1e-12) {
                const double b = sample(hi);
                if (!(b >= 0.0)) return false;
                const double x = sample(std::lerp(lo, hi, 1.0 / 3.0));
                const double y = sample(std::lerp(lo, hi, 2.0 / 3.0));
                if (!(18.0 * x - 9.0 * y - 5.0 * a + 2.0 * b >= 0.0 &&
                      18.0 * y - 9.0 * x - 5.0 * b + 2.0 * a >= 0.0))
                    return false;
                a = b;
                lo = hi;
            } else {
                lo = hi;
            }
            for (Index d = 0; d < 3; ++d) {
                if (next_t[d] <= hi + 1e-12) {
                    next_t[d] += dt[d];
                    if (!(next_t[d] < 1.0)) next_t[d] = 2.0;
                }
            }
        }
        if (!(sample(1.0) >= 0.0)) return false;
        return true;
    }
};

struct Ray {
    Vec p{}, n{};
    int anchors = 0;
    bool valid = false;
    bool covered = false;
    Vec n3{}, anchor_t_v{}, anchor_t_h{};
    Vec point(double offset) const {
        return {p[0] + n[0] * offset, p[1] + n[1] * offset, p[2]};
    }
};

struct Fibres {
    struct Sample { Vec p, t; int family; Index line, vertex; };
    using Key = std::array<long, 3>;
    std::map<Key, std::vector<Sample>> bins;
    std::unordered_map<Index, std::vector<Sample>> by_line;
    double scale, floor, strong, median;
    Index h = 0, v = 0;
    Key key(Vec p) const {
        return {std::lround(p[0] / scale), std::lround(p[1] / scale), std::lround(p[2] / scale)};
    }
    Fibres(const Volume& ct, const Path& path, double minimum = 0)
        : scale(ct.grid.spacing[0] * anchor_radius) {
        std::vector<double> density;
        // Stream polylines through crop bbox + H/V stratified reservoir so whole-scroll
        // streams (>200k curves) work seamlessly on local crops without crashing.
        std::ifstream in(path, std::ios::binary);
        check(bool(in), "Cannot open SPZFIBR1 fibre stream");
        char magic[8]{};
        check(bool(in.read(magic, 8)) && std::memcmp(magic, "SPZFIBR1", 8) == 0, "Invalid SPZFIBR1 header");
        const double pad = scale * 2.0;
        const double x0 = ct.grid.origin[0] - pad;
        const double x1 = ct.grid.origin[0] + double(ct.values.shape[2] - 1) * ct.grid.spacing[0] + pad;
        const double y0 = ct.grid.origin[1] - pad;
        const double y1 = ct.grid.origin[1] + double(ct.values.shape[1] - 1) * ct.grid.spacing[1] + pad;
        const double z0 = ct.grid.origin[2] - pad;
        const double z1 = ct.grid.origin[2] + double(ct.values.shape[0] - 1) * ct.grid.spacing[2] + pad;

        constexpr Index kCapPerFamily = 100000;
        std::array<std::vector<FibrePolyline>, 2> strata;
        std::array<Index, 2> seen{0, 0};
        std::array<Pcg64, 2> rng{Pcg64{0}, Pcg64{1}};
        std::vector<float> buf;
        while (true) {
            std::uint8_t fam = 0;
            if (!in.read(reinterpret_cast<char*>(&fam), 1)) {
                check(in.eof() && !in.bad(), "Failed to read SPZFIBR1 stream");
                break;
            }
            check(fam == 0 || fam == 1, "Invalid SPZFIBR1 family byte");
            std::uint32_t n = 0;
            check(bool(in.read(reinterpret_cast<char*>(&n), 4)) && n >= 2 && n <= 16'000'000,
                  "Invalid SPZFIBR1 polyline length");
            buf.resize(Index(n) * 3);
            check(bool(in.read(reinterpret_cast<char*>(buf.data()),
                               static_cast<std::streamsize>(buf.size() * sizeof(float)))),
                  "Truncated SPZFIBR1 coordinates");
            FibrePolyline line;
            line.family = fam;
            line.points_um.resize(n);
            double lx = 1e300, hx = -1e300, ly = 1e300, hy = -1e300, lz = 1e300, hz = -1e300;
            for (Index i = 0; i < n; ++i) {
                const Vec pt{
                    ct.grid.origin[0] + double(buf[3 * i + 0]) * ct.grid.spacing[0],
                    ct.grid.origin[1] + double(buf[3 * i + 1]) * ct.grid.spacing[1],
                    ct.grid.origin[2] + double(buf[3 * i + 2]) * ct.grid.spacing[2],
                };
                lx = std::min(lx, pt[0]); hx = std::max(hx, pt[0]);
                ly = std::min(ly, pt[1]); hy = std::max(hy, pt[1]);
                lz = std::min(lz, pt[2]); hz = std::max(hz, pt[2]);
                line.points_um[i] = pt;
            }
            if (hx < x0 || lx > x1 || hy < y0 || ly > y1 || hz < z0 || lz > z1) continue;
            const Index fidx = fam == 0 ? 0 : 1;
            const Index s_cnt = ++seen[fidx];
            auto& bucket = strata[fidx];
            if (bucket.size() < kCapPerFamily) {
                bucket.push_back(std::move(line));
            } else {
                const auto slot = rng[fidx].below(s_cnt);
                if (slot < kCapPerFamily) bucket[slot] = std::move(line);
            }
        }

        Index id = 0;
        for (const auto& bucket : strata) {
            for (const auto& line : bucket) {
                ++id;
                const auto& pts = line.points_um;
                std::vector<Sample> line_samples;
                line_samples.reserve(pts.size());
                for (Index i = 0; i < pts.size(); ++i) {
                    const auto p = pts[i];
                    const double x = ct(p);
                    if (!std::isfinite(x)) continue;
                    auto t = difference(pts[std::min(i + 1, pts.size() - 1)], pts[i ? i - 1 : 0]);
                    const double norm = length(t);
                    if (!(norm > 0)) continue;
                    for (auto& u : t) u /= norm;
                    ++(line.family ? h : v);
                    density.push_back(x);
                    Sample s{p, t, line.family, id, i};
                    bins[key(p)].push_back(s);
                    line_samples.push_back(s);
                }
                if (line_samples.size() >= 2) by_line.emplace(id, std::move(line_samples));
            }
        }
        check(h && v && density.size() >= 100, "Insufficient registered H/V samples");
        std::sort(density.begin(), density.end());
        if (minimum > 0.0) {
            // Respect explicit calibrated CT floor (allowing both upward and downward overrides
            // relative to bright Ridge-crest fibre percentiles).
            floor = minimum;
            const auto first = std::lower_bound(density.begin(), density.end(), floor);
            const auto size = density.end() - first;
            check(size >= 100, "Insufficient H/V samples above the CT floor");
            strong = first[size / 20];
            median = first[size / 2];
        } else {
            // Unbiased material floor: estimate air/background vs fibre-crest valley so
            // Ridge crest intensities do not bias ct_floor above the sheet body.
            const double p01_fib = density[density.size() / 100];
            median = density[density.size() / 2];
            std::vector<double> bg;
            const Index stride = std::max<Index>(1, ct.values.data.size() / 16384);
            bg.reserve(16384);
            for (Index i = 0; i < ct.values.data.size(); i += stride) {
                const double v_ct = ct.values.data[i];
                if (std::isfinite(v_ct)) bg.push_back(v_ct);
            }
            double auto_floor = p01_fib;
            if (bg.size() >= 64) {
                std::sort(bg.begin(), bg.end());
                const double air_p20 = bg[bg.size() / 5];
                if (air_p20 < p01_fib && median > air_p20) {
                    const double valley = 0.5 * (air_p20 + p01_fib);
                    auto_floor = std::min(p01_fib, std::max(valley, 0.25 * median));
                }
            }
            floor = auto_floor;
            const auto first = std::lower_bound(density.begin(), density.end(), floor);
            const auto size = density.end() - first;
            check(size >= 100, "Insufficient H/V samples above the CT floor");
            strong = first[size / 20];
            median = first[size / 2];
        }
        check(floor > 0, "Nonpositive material threshold. Set TRACK_CT_FLOOR from calibrated CT");
        check(median > floor, "No CT contrast at H/V samples");
    }

    int anchor(const Volume& ct, Vec p, Vec normal, Vec* out_tv = nullptr, Vec* out_th = nullptr) const {
        if (!(ct(p) >= strong)) return 0;
        const auto [x, y, z] = key(p);
        int bits = 0;
        double best_d[2]{scale + 1.0, scale + 1.0};
        Vec best_t[2]{};
        for (long i = x - 1; i <= x + 1; ++i)
            for (long j = y - 1; j <= y + 1; ++j)
                for (long k = z - 1; k <= z + 1; ++k) {
                    const auto it = bins.find({i, j, k});
                    if (it == bins.end()) continue;
                    for (const auto& s : it->second) {
                        const double d = length(difference(p, s.p));
                        if (d > scale || d >= best_d[s.family]) continue;
                        if (std::abs(dot(normal, s.t)) <= .5 && ct.material(p, s.p, floor)) {
                            best_d[s.family] = d;
                            best_t[s.family] = s.t;
                            bits |= (1 << s.family);
                        }
                    }
                }
        // Reject collinear / duplicate H and V fibres claiming opposite families (P1-08).
        if (bits == 3 && std::abs(dot(best_t[0], best_t[1])) > kMaxCollinearCos) {
            bits = (best_d[0] <= best_d[1]) ? 1 : 2;
        }
        if (out_tv && (bits & 1)) *out_tv = best_t[0];
        if (out_th && (bits & 2)) *out_th = best_t[1];
        return bits;
    }

    // Check whether an uninterrupted multi-segment polyline physically bridges from
    // an incoming flank column (c <= c_lo) across a contact to an outgoing flank (c >= c_hi)
    // along the tracked points at row r (independent of W).
    bool has_bridging_polyline(Index r, Index c_lo, Index c_hi, Index cols,
                               const std::vector<Ray>& rays, const Array& offset,
                               const Volume& ct, double pitch) const {
        if (c_lo >= c_hi) return false;
        const double tol = 1.5 * pitch;
        std::set<Index> left_lines;
        const Index start_c = c_lo >= 2 ? c_lo - 2 : 0;
        for (Index c = start_c; c <= c_lo; ++c) {
            const Index i = r * cols + c;
            if (!std::isfinite(offset.data[i])) continue;
            const Vec p = rays[i].point(offset.data[i]);
            const auto [kx, ky, kz] = key(p);
            for (long a = kx - 1; a <= kx + 1; ++a)
                for (long b = ky - 1; b <= ky + 1; ++b)
                    for (long d = kz - 1; d <= kz + 1; ++d) {
                        const auto it = bins.find({a, b, d});
                        if (it == bins.end()) continue;
                        for (const auto& s : it->second) {
                            if (length(difference(p, s.p)) <= tol && ct.material(p, s.p, floor))
                                left_lines.insert(s.line);
                        }
                    }
        }
        if (left_lines.empty()) return false;
        const Index end_c = std::min(cols - 1, c_hi + 2);
        for (Index line_id : left_lines) {
            const auto it = by_line.find(line_id);
            if (it == by_line.end()) continue;
            const auto& pts = it->second;
            Index match_lo = SIZE_MAX, match_hi = SIZE_MAX;
            Vec p_lo{}, p_hi{};
            for (Index vi = 0; vi < pts.size(); ++vi) {
                for (Index c = start_c; c <= c_lo; ++c) {
                    const Index i = r * cols + c;
                    if (!std::isfinite(offset.data[i])) continue;
                    const Vec p = rays[i].point(offset.data[i]);
                    if (length(difference(p, pts[vi].p)) <= tol && ct.material(p, pts[vi].p, floor)) {
                        match_lo = vi;
                        p_lo = p;
                        break;
                    }
                }
                if (match_lo != SIZE_MAX) break;
            }
            if (match_lo == SIZE_MAX) continue;
            for (Index vi = 0; vi < pts.size(); ++vi) {
                for (Index c = c_hi; c <= end_c; ++c) {
                    const Index i = r * cols + c;
                    if (!std::isfinite(offset.data[i])) continue;
                    const Vec p = rays[i].point(offset.data[i]);
                    if (length(difference(p, pts[vi].p)) <= tol && ct.material(p, pts[vi].p, floor)) {
                        match_hi = vi;
                        p_hi = p;
                        break;
                    }
                }
                if (match_hi != SIZE_MAX) break;
            }
            if (match_hi == SIZE_MAX || match_lo == match_hi) continue;
            const Index va = std::min(match_lo, match_hi), vb = std::max(match_lo, match_hi);
            // Require >= 2 segments and true longitudinal progress across the flanks (prevents a
            // vertical Z-aligned V-fibre on a narrow pinch from falsely bridging across columns).
            if (vb - va < 2) continue;
            const Vec flank_vec = difference(p_hi, p_lo);
            const double flank_sq = dot(flank_vec, flank_vec);
            if (!(flank_sq > 0.0)) continue;
            const Vec span_vec = difference(pts[vb].p, pts[va].p);
            if (std::abs(dot(span_vec, flank_vec)) < 0.5 * flank_sq) continue;
            bool intact = true;
            for (Index v = va; v < vb; ++v) {
                if (pts[v + 1].vertex != pts[v].vertex + 1 ||
                    dot(pts[v].t, pts[v + 1].t) < 0.75 ||
                    !ct.material(pts[v].p, pts[v + 1].p, floor)) {
                    intact = false;
                    break;
                }
            }
            if (intact) return true;
        }
        return false;
    }
};

struct Choice {
    double cost = INFINITY;
    int offset = 0;
};
using Branches = std::array<Choice, 3>;

inline Branches shortlist(const double* costs) {
    Branches result{};
    for (auto& slot : result) {
        for (int d = 0; d < states; ++d) {
            if (!(costs[d] < slot.cost)) continue;
            bool near = false;
            for (const auto& other : result) {
                if (&other == &slot) break;
                if (std::abs(d - radius - other.offset) <= 2) near = true;
            }
            if (!near) slot = {costs[d], d - radius};
        }
    }
    return result;
}

struct Match {
    Choice left, right;
    double cost = INFINITY;
    bool ambiguous = false;
};

inline Match reconcile(const Branches& l, const Branches& r, const Volume& ct, const Ray& ray, double floor) {
    Match best;
    double second = INFINITY;
    for (auto a : l)
        for (auto b : r) {
            const double total = a.cost + b.cost + .5 * std::abs(a.offset - b.offset);
            if (!std::isfinite(total) || std::abs(a.offset - b.offset) > 2 ||
                !ct.material(ray.point(a.offset), ray.point(b.offset), floor))
                continue;
            if (total < best.cost) best = {a, b, total, false};
        }
    if (!std::isfinite(best.cost)) return best;
    if (!ct.material(ray.point(l[0].offset), ray.point(r[0].offset), floor) ||
        !ct.material(ray.point(l[0].offset), ray.point(best.left.offset), floor) ||
        !ct.material(ray.point(r[0].offset), ray.point(best.right.offset), floor)) {
        best.ambiguous = true;
        return best;
    }
    for (auto a : l)
        for (auto b : r) {
            const double total = a.cost + b.cost + .5 * std::abs(a.offset - b.offset);
            if (!(total < second) || std::abs(a.offset - b.offset) > 2 ||
                std::abs(a.offset + b.offset - best.left.offset - best.right.offset) <= 4)
                continue;
            if (ct.material(ray.point(a.offset), ray.point(b.offset), floor) &&
                !ct.material(ray.point(best.left.offset), ray.point(a.offset), floor))
                second = total;
        }
    best.ambiguous = second <= best.cost + 1.;
    return best;
}

enum Evidence : unsigned {
    no_path = 1,
    diverged = 2,
    between_bands = 4,
    competing = 8,
    weak = 16,
    unobserved = 32,
    alternative = 64,
    rejected = 128
};

inline bool bracketed(const Volume& ct, const Ray& ray, double floor) {
    for (int side : {-1, 1}) {
        int count = 0;
        for (int k = 2; k <= radius && count < 3; ++k)
            count = ct(ray.point(side * k)) >= floor ? count + 1 : 0;
        if (count < 3) return false;
    }
    return true;
}

inline Array sweep(const std::vector<Ray>& rays, Index rows, Index cols, double pitch,
                   const Volume& ct, double floor, double median, bool reverse,
                   std::vector<Branches>* options = nullptr) {
    Array result{{rows, cols}, std::vector<double>(rows * cols, NAN)};
    std::vector<double> prev(rows * states, INFINITY), next(prev);
    for (Index step = 0; step < cols; ++step) {
        const Index c = reverse ? cols - 1 - step : step;
        std::fill(next.begin(), next.end(), INFINITY);
        for (Index r = 0; r < rows; ++r) {
            const Index i = r * cols + c;
            const Ray& ray = rays[i];
            if (!ray.valid) continue;
            if (ray.anchors) {
                next[r * states + radius] = 0;
                result.data[i] = 0;
                if (options) (*options)[i][0] = {0, 0};
                continue;
            }
            if (!step) continue;
            double winner = INFINITY;
            for (int d = 0; d < states; ++d) {
                const Vec p = ray.point(d - radius);
                const double x = ct(p);
                if (!(x >= floor)) continue;
                double best = INFINITY;
                for (Index y = r ? r - 1 : r; y <= std::min(rows - 1, r + 1); ++y) {
                    const Ray& other = rays[y * cols + (reverse ? c + 1 : c - 1)];
                    for (int k = std::max(0, d - 1); k <= std::min(states - 1, d + 1); ++k) {
                        const double cost = prev[y * states + k] + (r != y ? .75 : 0) + (k != d ? .5 : 0);
                        if (!(cost < best)) continue;
                        const Vec q = other.point(k - radius);
                        const double span = length(difference(p, q)) / pitch;
                        if (span < .5 || span > max_link || !(ct(midpoint(p, q)) >= floor)) continue;
                        if (options && !ct.material(p, q, floor)) continue;
                        best = cost;
                    }
                }
                double cost = best + .05 + std::max(0., (median - x) / (median - floor)) + .01 * std::abs(d - radius);
                next[r * states + d] = cost;
                if (cost < winner) {
                    winner = cost;
                    result.data[i] = d - radius;
                }
            }
            if (options) (*options)[i] = shortlist(next.data() + r * states);
        }
        prev.swap(next);
    }
    return result;
}

inline bool same_turn(const Volume& field, const Ray& ray, Vec q, const turn_cut::Axis& axis,
                      double step, double phase) {
    const double w = field(ray.p) / step;
    if (!std::isfinite(w)) return false;
    const double t = axis.angle_turns(ray.p);
    const double k = std::round(w - phase - axis.h * t);
    if (k < axis.first || k > axis.last) return false;
    const double target = k + phase + axis.h * (t + std::remainder(axis.angle_turns(q) - t, 1.));
    return std::abs(field(q) / step - target) < .5;
}

inline void neighbors(Index i, Index cols, Index n, auto visit) {
    if (i % cols) visit(i - 1);
    if (i % cols + 1 < cols) visit(i + 1);
    if (i >= cols) visit(i - cols);
    if (i + cols < n) visit(i + cols);
}

// 4-connected pixel component filter (retained for unit test compatibility).
inline void retain_supported(Array& code, const std::vector<Ray>& rays) {
    const Index n = rays.size();
    std::vector<bool> seen(n);
    std::vector<Index> component;
    for (Index i = 0; i < n; ++i) {
        if (seen[i] || code.data[i] != 1) continue;
        int families = 0;
        component.assign(1, i);
        seen[i] = true;
        for (Index k = 0; k < component.size(); ++k) {
            families |= rays[component[k]].anchors;
            neighbors(component[k], code.shape[1], n, [&](Index j) {
                if (seen[j] || code.data[j] != 1) return;
                component.push_back(j);
                seen[j] = true;
            });
        }
        if (families != 3 || component.size() < 3)
            for (auto j : component) code.data[j] = 7;
    }
}

// Delivered-triangulation component filter (P1-04 & P1-08): only vertices connected by
// actual delivered triangles can share H/V support; 1-pixel filaments cannot bridge families.
inline Index retain_supported_faces(Array& code, const std::vector<Ray>& rays) {
    const Index rows = code.shape[0], cols = code.shape[1], n = rows * cols;
    std::vector<Index> parent(n);
    std::vector<bool> in_face(n, false);
    for (Index i = 0; i < n; ++i) parent[i] = i;
    auto find_r = [&](Index x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](Index a, Index b) {
        a = find_r(a);
        b = find_r(b);
        if (a != b) parent[b] = a;
    };
    auto add_tri = [&](Index i, Index j, Index k) {
        if (code.data[i] != 1 || code.data[j] != 1 || code.data[k] != 1) return;
        in_face[i] = in_face[j] = in_face[k] = true;
        unite(i, j);
        unite(j, k);
    };
    for (Index r = 0; r + 1 < rows; ++r) {
        for (Index c = 0; c + 1 < cols; ++c) {
            const Index a = r * cols + c, b = a + 1, d = a + cols, e = d + 1;
            if (code.data[a] == 1 && code.data[e] == 1) {
                add_tri(b, a, e);
                add_tri(d, a, e);
            } else {
                add_tri(a, b, d);
                add_tri(e, b, d);
            }
        }
    }
    std::unordered_map<Index, int> comp_fam;
    std::unordered_map<Index, Index> comp_cnt;
    for (Index i = 0; i < n; ++i) {
        if (code.data[i] != 1) continue;
        if (!in_face[i]) {
            code.data[i] = 7;
            continue;
        }
        const Index r = find_r(i);
        comp_fam[r] |= rays[i].anchors;
        ++comp_cnt[r];
    }
    Index removed = 0;
    for (Index i = 0; i < n; ++i) {
        if (code.data[i] != 1) continue;
        const Index r = find_r(i);
        if (comp_fam[r] != 3 || comp_cnt[r] < 3) {
            code.data[i] = 7;
            ++removed;
        }
    }
    return removed;
}

inline bool has_triangle(const Array& live, Index i) {
    const Index cols = live.shape[1], n = live.data.size();
    for (int dy : {-1, 1})
        for (int dx : {-1, 1}) {
            if ((dy < 0 ? i < cols : i + cols >= n) || (dx < 0 ? !(i % cols) : i % cols + 1 == cols)) continue;
            const Index a = dx < 0 ? i - 1 : i + 1, b = dy < 0 ? i - cols : i + cols, d = dx < 0 ? b - 1 : b + 1;
            if ((live.data[a] == 1) + (live.data[b] == 1) + (live.data[d] == 1) >= 2) return true;
        }
    return false;
}

inline void prune(Array& code, const std::vector<Ray>& rays, const Array* fixed = nullptr) {
    const Index n = rays.size(), cols = code.shape[1];
    std::vector<unsigned char> reached(n), landed(fixed ? code.shape[0] : 0);
    bool removed;
    do {
        retain_supported(code, rays);
        std::fill(reached.begin(), reached.end(), 0);
        for (const int direction : {1, 2})
            for (Index step = 0; step < cols; ++step) {
                const Index c = direction == 1 ? step : cols - 1 - step;
                std::fill(landed.begin(), landed.end(), 0);
                for (Index i = c; i < n; i += cols) {
                    if (code.data[i] != 1) continue;
                    bool path = false;
                    if (step) {
                        const Index j = direction == 1 ? i - 1 : i + 1;
                        path = (reached[j] & direction) ||
                               (i >= cols && (reached[j - cols] & direction) &&
                                (code.data[j] == 1 || code.data[i - cols] == 1)) ||
                               (i + cols < n && (reached[j + cols] & direction) &&
                                (code.data[j] == 1 || code.data[i + cols] == 1));
                    }
                    if (path || rays[i].anchors) reached[i] |= direction;
                    if (fixed && path) landed[i / cols] = 1;
                }
                if (fixed)
                    for (Index row = 0; row < landed.size(); ++row)
                        if (landed[row]) {
                            for (int sign : {-1, 1}) {
                                Index j = row * cols + c;
                                for (int k = 0; k < 3; ++k) {
                                    if (sign < 0 ? j < cols : j + cols >= n) break;
                                    j = sign < 0 ? j - cols : j + cols;
                                    if (code.data[j] != 1) break;
                                    reached[j] |= direction;
                                }
                            }
                        }
            }
        removed = false;
        for (Index i = 0; i < n; ++i)
            if (code.data[i] == 1 && (reached[i] != 3 || (fixed && fixed->data[i] != 1 && !has_triangle(code, i)))) {
                code.data[i] = 8;
                removed = true;
            }
    } while (removed);
}

// Detect physical sheet-contact / pinch / sub-half-turn spacing ambiguity zones directly
// from the CT normal profiles (independent of W smoothness) and withhold contact regions
// that lack an uninterrupted multi-segment fibre polyline bridging both flanks (P0-1 / P1-01).
inline Index veto_unbridged_contacts(Array& code, Array& flags, Array& risk, const Array& offset,
                                     const std::vector<Ray>& rays, const Volume& ct, const Volume& field,
                                     const Fibres& fibres, double step, double pitch) {
    const Index rows = code.shape[0], cols = code.shape[1], n = rows * cols;
    constexpr int kScan = 24;
    struct Profile {
        int width = 0;
        int min_gap = 999;
        bool sub_half_turn_neighbor = false;
        bool valid = false;
    };
    std::vector<Profile> prof(n);
    for (Index i = 0; i < n; ++i) {
        if (code.data[i] != 1 || !std::isfinite(offset.data[i])) continue;
        const Ray& ray = rays[i];
        const double d0 = offset.data[i];
        const Vec p0 = ray.point(d0);
        if (!(ct(p0) >= fibres.floor)) continue;
        // Measure bright run containing d0.
        int lo = 0, hi = 0;
        while (lo > -kScan && ct(ray.point(d0 + lo - 1)) >= fibres.floor) --lo;
        while (hi < kScan && ct(ray.point(d0 + hi + 1)) >= fibres.floor) ++hi;
        auto& pr = prof[i];
        pr.valid = true;
        pr.width = hi - lo + 1;
        const double w0 = field(p0) / step;
        // Scan outward on both sides for adjacent bright runs (width >= 2 voxels).
        for (int dir : {-1, 1}) {
            int s = (dir < 0 ? lo - 1 : hi + 1);
            int dark = 0;
            while (std::abs(s) <= kScan && ct(ray.point(d0 + s)) < fibres.floor) {
                ++dark;
                s += dir;
            }
            if (std::abs(s) > kScan) continue;
            int nb_start = s, nb_len = 0;
            while (std::abs(s) <= kScan && ct(ray.point(d0 + s)) >= fibres.floor) {
                ++nb_len;
                s += dir;
            }
            if (nb_len >= 2) {
                pr.min_gap = std::min(pr.min_gap, dark);
                const double nb_center = d0 + double(nb_start) + 0.5 * double(dir * (nb_len - 1));
                const double w_nb = field(ray.point(nb_center)) / step;
                if (std::isfinite(w0) && std::isfinite(w_nb) && std::abs(w_nb - w0) < 0.60) {
                    pr.sub_half_turn_neighbor = true;
                }
            }
        }
    }

    std::vector<bool> contact(n, false);
    for (Index r = 0; r < rows; ++r) {
        // Compute robust baseline sheet thickness along this row.
        std::vector<int> widths;
        widths.reserve(cols);
        for (Index c = 0; c < cols; ++c) {
            const auto& pr = prof[r * cols + c];
            if (pr.valid) widths.push_back(pr.width);
        }
        if (widths.empty()) continue;
        std::sort(widths.begin(), widths.end());
        const int base_w = widths[widths.size() / 4]; // 25th percentile = unmerged single-sheet width

        // Detect pinch-in / pinch-out transitions (adjacent band gap <= 3 voxels vanishing into
        // a merged slab, or sub-half-turn neighbor separation, or thickened merged run).
        std::vector<bool> near_pinch(cols, false);
        for (Index c = 0; c < cols; ++c) {
            const auto& pr = prof[r * cols + c];
            if (!pr.valid) continue;
            if (pr.sub_half_turn_neighbor || pr.min_gap <= 2) {
                near_pinch[c] = true;
            }
            if (c > 0 && prof[r * cols + c - 1].valid) {
                const auto& prev = prof[r * cols + c - 1];
                // Bifurcation / Y-junction: narrow air gap suddenly disappears or appears.
                if ((prev.min_gap <= 3 && pr.min_gap > 12) || (pr.min_gap <= 3 && prev.min_gap > 12)) {
                    near_pinch[c] = true;
                    near_pinch[c - 1] = true;
                }
            }
        }
        // Bridge contiguous merged intervals bracketed by pinch-in and pinch-out along row r.
        Index c = 0;
        while (c < cols) {
            if (!near_pinch[c]) {
                ++c;
                continue;
            }
            Index c_end = c;
            // Extend through merged slab (no nearby separate band or thickened run) until pinch-out.
            Index scan = c + 1;
            while (scan < cols) {
                const auto& pr = prof[r * cols + scan];
                if (near_pinch[scan]) {
                    c_end = scan;
                    ++scan;
                    continue;
                }
                if (pr.valid && (pr.min_gap > 12 || pr.width >= base_w + 2)) {
                    // Scan across arbitrarily wide merged slabs (e.g. 233+ cols) until pinch-out.
                    Index look = scan;
                    bool found_close = false;
                    while (look < cols) {
                        if (near_pinch[look]) {
                            found_close = true;
                            c_end = look;
                            scan = look + 1;
                            break;
                        }
                        if (!prof[r * cols + look].valid ||
                            (prof[r * cols + look].min_gap <= 12 && prof[r * cols + look].width <= base_w + 1))
                            break;
                        ++look;
                    }
                    if (found_close) continue;
                }
                break;
            }
            // Also widen by 1 column on each side of a detected contact.
            const Index lo_c = c > 0 ? c - 1 : 0;
            const Index hi_c = std::min(cols - 1, c_end + 1);
            // Arbitrate using uninterrupted multi-segment fibre polyline bridging [lo_c, hi_c].
            const bool bridged = (lo_c > 0 && hi_c + 1 < cols) &&
                                 fibres.has_bridging_polyline(r, lo_c - 1, hi_c + 1, cols, rays, offset, ct, pitch);
            if (!bridged) {
                for (Index k = lo_c; k <= hi_c; ++k) contact[r * cols + k] = true;
            }
            c = c_end + 1;
        }
    }

    Index vetoed = 0;
    for (Index i = 0; i < n; ++i) {
        if (contact[i] && code.data[i] == 1) {
            code.data[i] = 9;
            flags.data[i] = double(static_cast<unsigned>(flags.data[i]) | competing);
            risk.data[i] = 1.0;
            ++vetoed;
        }
    }
    return vetoed;
}

// Detect gradual cumulative unwrapped winding-residual drift across unanchored row stretches
// even when every single local transition stays within same_layer (< 0.25 turns/step).
// Uses incremental remainder unwrapping to avoid +-0.5 wrap-around false positives (P1-D).
inline Index veto_gradual_drift(Array& code, Array& flags, Array& risk, const Array& offset,
                                const std::vector<Ray>& rays, const Volume& ct, const Volume& field,
                                const Fibres& fibres, const turn_cut::Axis& axis, double step,
                                double phase, double pitch) {
    const Index rows = code.shape[0], cols = code.shape[1];
    Index vetoed = 0;
    for (Index r = 0; r < rows; ++r) {
        Index c = 0;
        while (c < cols) {
            const Index idx0 = r * cols + c;
            if (code.data[idx0] != 1 || !std::isfinite(offset.data[idx0]) || rays[idx0].anchors) {
                ++c;
                continue;
            }
            const Index start = c;
            double acc = 0.0, min_acc = 0.0, max_acc = 0.0, prev_u = NAN;
            bool ok = true;
            auto step_u = [&](Index idx) -> bool {
                if (code.data[idx] != 1 || !std::isfinite(offset.data[idx])) return false;
                const Vec p = rays[idx].point(offset.data[idx]);
                const double w = field(p) / step;
                if (!std::isfinite(w)) return false;
                const double t = axis.angle_turns(p);
                const double u = w - phase - axis.h * t;
                if (std::isfinite(prev_u)) {
                    acc += std::remainder(u - prev_u, 1.0);
                    min_acc = std::min(min_acc, acc);
                    max_acc = std::max(max_acc, acc);
                }
                prev_u = u;
                return true;
            };
            if (start > 0) step_u(r * cols + start - 1);
            while (c < cols) {
                const Index idx = r * cols + c;
                if (code.data[idx] != 1 || !std::isfinite(offset.data[idx]) || rays[idx].anchors) break;
                if (!step_u(idx)) {
                    ok = false;
                    ++c;
                    break;
                }
                ++c;
            }
            const Index end = c; // exclusive
            if (ok && end < cols) step_u(r * cols + end);
            if (ok && end > start + 2 && (max_acc - min_acc) >= 0.35) {
                const bool bridged = (start > 0 && end < cols) &&
                                     fibres.has_bridging_polyline(r, start - 1, end, cols, rays, offset, ct, pitch);
                if (!bridged) {
                    for (Index k = start; k < end; ++k) {
                        const Index idx = r * cols + k;
                        code.data[idx] = 9;
                        flags.data[idx] = double(static_cast<unsigned>(flags.data[idx]) | competing);
                        risk.data[idx] = 1.0;
                        ++vetoed;
                    }
                }
            }
        }
    }
    return vetoed;
}

inline void regularize(Array& offset, const Array& left, const Array& right,
                       const std::vector<Ray>& rays, const Volume& ct, double floor) {
    std::vector<Index> active;
    for (Index i = 0; i < rays.size(); ++i) {
        if (!std::isfinite(offset.data[i]) || rays[i].anchors) continue;
        active.push_back(i);
    }
    const auto initial = offset.data;
    auto next = initial;
    for (int pass = 0; pass < 48; ++pass) {
        for (Index i : active) {
            const double d = offset.data[i];
            double sum = 0, weight = .12;
            neighbors(i, offset.shape[1], rays.size(), [&](Index j) {
                if (std::abs(initial[i] - initial[j]) <= 1.5) {
                    sum += offset.data[j];
                    ++weight;
                }
            });
            const auto [lo, hi] = std::minmax(left.data[i], right.data[i]);
            const double x = std::clamp(sum / weight, hi - 2, lo + 2);
            const double trial = std::clamp(x, d - .5, d + .5);
            next[i] = ct(rays[i].point(trial)) >= floor ? trial : d;
        }
        next.swap(offset.data);
    }
}

inline bool safe_face(Vec a, Vec b, Vec ref_a, Vec ref_b, double pitch, double limit = 1.10) {
    const double aa = dot(a, a), bb = dot(b, b), ab = dot(a, b);
    const double gap = std::hypot(aa - bb, 2 * ab);
    return aa + bb + gap < 2 * pitch * pitch * limit * limit &&
           aa + bb - gap > 2 * pitch * pitch / (limit * limit) &&
           dot(a, ref_a) * dot(b, ref_b) > dot(a, ref_b) * dot(b, ref_a);
}

inline bool same_layer(Vec p, Vec q, double w, double v, const turn_cut::Axis& axis, double phase) {
    const double t = axis.angle_turns(p);
    const double dt = std::remainder(axis.angle_turns(q) - t, 1.);
    return std::abs(v - w - axis.h * dt) < .25 &&
           std::round(w - phase - axis.h * t) == std::round(v - phase - axis.h * (t + dt));
}

inline bool compatible_at(Index i, const Array& live, const auto& point, const std::vector<Ray>& rays,
                          const std::vector<double>& winding, const turn_cut::Axis& axis, double phase,
                          const Volume& ct, double floor, double pitch, double limit) {
    const Index cols = live.shape[1], n = rays.size();
    const Vec p = point(i);
    auto link = [&](Index a, Index b) {
        return same_layer(point(a), point(b), winding[a], winding[b], axis, phase) &&
               std::abs(dot(rays[a].n, rays[b].n)) >= .94 * pitch * pitch &&
               ct.material(point(a), point(b), floor);
    };
    bool ok = true;
    neighbors(i, cols, n, [&](Index j) {
        if (!ok || live.data[j] != 1) return;
        const auto delta = difference(point(j), p);
        const double span = length(delta) / pitch;
        ok = span > 1 / limit && span < limit && dot(delta, difference(rays[j].p, rays[i].p)) > 0 && link(i, j);
    });
    if (!ok) return false;
    auto face = [&](Index a, Index b, Index c) {
        return safe_face(difference(point(b), point(a)), difference(point(c), point(a)),
                         difference(rays[b].p, rays[a].p), difference(rays[c].p, rays[a].p), pitch, limit);
    };
    for (int dy : {-1, 1})
        for (int dx : {-1, 1}) {
            if ((dy < 0 ? i < cols : i + cols >= n) || (dx < 0 ? !(i % cols) : i % cols + 1 == cols)) continue;
            const Index a = dx < 0 ? i - 1 : i + 1, b = dy < 0 ? i - cols : i + cols, d = dx < 0 ? b - 1 : b + 1;
            const bool x = live.data[a] == 1, y = live.data[b] == 1;
            if (x && y && (!face(i, a, b) || !link(a, b))) return false;
            if (live.data[d] == 1 && (x || y)) {
                if (!link(i, d) || (x && !face(a, i, d)) || (y && !face(b, i, d))) return false;
            }
        }
    return true;
}

inline bool compatible(Index i, const Array& live, const Array& offset, const std::vector<Ray>& rays,
                       const std::vector<double>& winding, const turn_cut::Axis& axis, double phase,
                       const Volume& ct, double floor, double pitch, double limit) {
    auto point = [&](Index j) { return rays[j].point(offset.data[j]); };
    return compatible_at(i, live, point, rays, winding, axis, phase, ct, floor, pitch, limit);
}

inline Array recover(Array& code, Array& offset, Array& risk, const Array& flags,
                     const Array& left, const Array& right, const std::vector<Ray>& rays,
                     const Volume& ct, const Fibres& fibres, const Volume& field,
                     const turn_cut::Axis& axis, double step, double phase, double limit) {
    const Index n = rays.size();
    Array live = code, provenance{code.shape, std::vector<double>(n, 0)};
    std::vector<double> winding(n, NAN);
    std::array<std::vector<Index>, 3> order;
    for (Index i = 0; i < n; ++i) {
        const auto& ray = rays[i];
        const double reason = code.data[i];
        if (reason != 1 && reason != 2 && reason != 6 && reason != 7 && reason != 8) continue;
        if (reason != 1) {
            const auto bits = static_cast<unsigned>(flags.data[i]);
            if ((bits & (competing | between_bands | diverged | alternative)) ||
                (!ray.anchors && (bits & unobserved)))
                continue;
            if (!(ct(ray.p) >= fibres.floor) || !same_turn(field, ray, ray.p, axis, step, phase)) continue;
            auto compatible_arrival = [&](double d) {
                return !std::isfinite(d) || (std::abs(d) <= 2 && ct.material(ray.p, ray.point(d), fibres.floor));
            };
            if (!compatible_arrival(left.data[i]) || !compatible_arrival(right.data[i])) continue;
            offset.data[i] = 0;
            order[ray.anchors ? 0 : (bits & weak) ? 2 : 1].push_back(i);
        }
        const auto p = ray.point(offset.data[i]);
        winding[i] = field(p) / step;
    }
    for (const auto& group : order)
        for (Index i : group) {
            if (compatible(i, live, offset, rays, winding, axis, phase, ct, fibres.floor, axis.pitch, limit))
                live.data[i] = 1;
        }
    prune(live, rays, &code);
    for (Index i = 0; i < n; ++i) {
        if (code.data[i] == 1) {
            check(live.data[i] == 1, "Recovery lost an accepted sample");
        } else if (live.data[i] == 1) {
            provenance.data[i] = code.data[i];
            code.data[i] = 1;
            risk.data[i] = rays[i].anchors ? 0.
                                           : (static_cast<unsigned>(flags.data[i]) & (weak | no_path)) ? .75 : .5;
        }
    }
    return provenance;
}

#include "wf/multi_turn/paired_bands.hpp"

struct DistortionStats {
    Index triangles = 0;
    Index triangulated_pixels = 0;
    Index triangulated_components = 0;
    Index longest_continuous_cols = 0;
    double p50 = NAN;
    double p95 = NAN;
    double p99 = NAN;
    double max_val = NAN;
};

inline DistortionStats save_distortion(const Array& flat, const Array& image, double pitch) {
    const auto cols = image.shape[1], n = image.data.size();
    auto at = [](const Array& a, Index i) -> Vec {
        return {a.data[i * 3], a.data[i * 3 + 1], a.data[i * 3 + 2]};
    };
    Array distortion = image;
    std::fill(distortion.data.begin(), distortion.data.end(), NAN);
    std::vector<double> face_vals;
    std::vector<bool> in_face(n, false);
    std::vector<Index> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](Index x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](Index a, Index b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    };
    auto triangle = [&](Index i, Index j, Index k) {
        if (!std::isfinite(image.data[i]) || !std::isfinite(image.data[j]) || !std::isfinite(image.data[k])) return;
        const auto a = difference(at(flat, j), at(flat, i)), b = difference(at(flat, k), at(flat, i));
        const double aa = dot(a, a), bb = dot(b, b), delta = std::hypot(aa - bb, 2 * dot(a, b));
        const double worst = std::max(std::sqrt((aa + bb + delta) / 2) / pitch, pitch / std::sqrt((aa + bb - delta) / 2)) - 1;
        check(std::isfinite(worst) && worst < .10, "Invalid flattened triangle");
        face_vals.push_back(worst);
        for (Index id : {i, j, k}) {
            distortion.data[id] = std::fmax(distortion.data[id], worst);
            in_face[id] = true;
        }
        unite(i, j);
        unite(j, k);
    };
    for (Index i = 0; i + cols + 1 < n; ++i)
        if (i % cols + 1 < cols) {
            const Index b = i + 1, c = i + cols + 1, d = i + cols;
            if (std::isfinite(image.data[i]) && std::isfinite(image.data[c])) {
                triangle(b, i, c);
                triangle(d, i, c);
            } else {
                triangle(i, b, d);
                triangle(c, b, d);
            }
        }
    save_array("track_flat_distortion.npy", distortion, "<f4");
    turn_maps::heat("track_flat_distortion.png", distortion, .02, .1);
    DistortionStats st;
    st.triangles = face_vals.size();
    std::unordered_map<Index, std::pair<Index, Index>> comp_cols;
    for (Index i = 0; i < n; ++i) {
        if (!in_face[i]) continue;
        ++st.triangulated_pixels;
        const Index r = find(i);
        const Index col = i % cols;
        auto [it, ins] = comp_cols.emplace(r, std::make_pair(col, col));
        if (!ins) {
            it->second.first = std::min(it->second.first, col);
            it->second.second = std::max(it->second.second, col);
        }
    }
    st.triangulated_components = comp_cols.size();
    for (const auto& [r, span] : comp_cols) {
        st.longest_continuous_cols = std::max(st.longest_continuous_cols, span.second - span.first + 1);
    }
    if (!face_vals.empty()) {
        std::sort(face_vals.begin(), face_vals.end());
        auto pct = [&](Index p) { return face_vals[(face_vals.size() * p - 1) / 100]; };
        st.p50 = pct(50);
        st.p95 = pct(95);
        st.p99 = pct(99);
        st.max_val = face_vals.back();
    }
    return st;
}

inline Index flatten(const Array& xyz, const Array& raster, const Array& risk,
                     const std::vector<Ray>& rays, const Volume& ct, double floor,
                     const Volume& field, const turn_cut::Axis& axis, double step, double phase,
                     const Array* recovered, double limit, DistortionStats* out_stats = nullptr) {
    const auto rows = raster.shape[0], cols = raster.shape[1], n = rows * cols;
    const double pitch = axis.pitch;
    Array flat = xyz, image = raster;
    Array uv{{rows, cols, 2}, std::vector<double>(2 * n, NAN)};
    auto at = [](const Array& a, Index i) -> Vec {
        return {a.data[i * 3], a.data[i * 3 + 1], a.data[i * 3 + 2]};
    };
    std::vector<Index> interior;
    for (Index i = 0; i < n; ++i)
        if (std::isfinite(image.data[i])) {
            uv.data[2 * i] = i % cols;
            uv.data[2 * i + 1] = i / cols;
            if (i < cols || i + cols >= n || !(i % cols) || i % cols + 1 == cols ||
                rays[i].anchors || risk.data[i] >= .75)
                continue;
            bool intact = true;
            for (Index j : {i - cols, i, i + cols})
                for (Index k = j - 1; k <= j + 1; ++k)
                    if (!std::isfinite(image.data[k]) || risk.data[k] >= .75) intact = false;
            if (intact) interior.push_back(i);
        }
    for (int pass = 0; pass < 12; ++pass) {
        for (Index pos = 0; pos < interior.size(); ++pos) {
            const Index i = interior[pass % 2 ? interior.size() - 1 - pos : pos];
            const Index ring[] = {i + 1, i + cols + 1, i + cols, i + cols - 1,
                                  i - 1, i - cols - 1, i - cols, i - cols + 1};
            const Vec here = at(flat, i);
            const auto energy = [&](Vec p, Vec* grad) {
                double loss = 0;
                for (int k = 0; k < 8; ++k) {
                    const Index j = ring[k];
                    const double w = (1 - risk.data[i]) * (1 - risk.data[j]);
                    const Vec delta = difference(p, at(flat, j));
                    const double len = length(delta), goal = pitch * (k % 2 ? std::numbers::sqrt2 : 1.);
                    const double err = (len - goal) / goal;
                    loss += w * err * err;
                    if (grad && len > 0)
                        for (Index d = 0; d < 3; ++d) (*grad)[d] += w * err * delta[d] / (goal * len);
                }
                return loss;
            };
            Vec g{};
            const double start = energy(here, &g);
            const double du = dot(g, difference(at(xyz, i + 1), at(xyz, i - 1))) / 2;
            const double dv = dot(g, difference(at(xyz, i + cols), at(xyz, i - cols))) / 2;
            if (std::hypot(du, dv) < 1.e-6) continue;
            for (double alpha : {.4, .15, .05}) {
                const double bound = .2 * (1 - risk.data[i]);
                const auto u = std::clamp(uv.data[2 * i] - (i % cols) - alpha * du, -bound, bound);
                const auto v = std::clamp(uv.data[2 * i + 1] - (i / cols) - alpha * dv, -bound, bound);
                const auto base = at(xyz, i);
                const Index a = u < 0 ? i - 1 : i + 1, b = v < 0 ? i - cols : i + cols;
                const double w = u * v > 0 ? std::min(std::abs(u), std::abs(v)) : 0.;
                const auto x = at(xyz, a), y = at(xyz, b), z = at(xyz, u < 0 ? i - cols - 1 : i + cols + 1);
                Vec p = base;
                for (Index d = 0; d < 3; ++d)
                    p[d] += (std::abs(u) - w) * (x[d] - base[d]) + (std::abs(v) - w) * (y[d] - base[d]) +
                            w * (z[d] - base[d]);
                if (!(energy(p, nullptr) < start) || !ct.material(base, p, floor) ||
                    (ct(rays[i].p) >= floor && !ct.material(rays[i].p, p, floor)) ||
                    !same_turn(field, rays[i], p, axis, step, phase))
                    continue;
                auto added = [&](Index j) { return recovered && recovered->data[j] != 0; };
                auto link = [&](Index j) {
                    const auto q = at(flat, j);
                    return ct.material(p, q, floor) &&
                           (!(added(i) || added(j)) || same_layer(p, q, field(p) / step, field(q) / step, axis, phase));
                };
                auto face = [&](Index j, Index k, Index l) {
                    auto vertex = [&](Index id) { return id == i ? p : at(flat, id); };
                    return safe_face(difference(vertex(k), vertex(j)), difference(vertex(l), vertex(j)),
                                     difference(rays[k].p, rays[j].p), difference(rays[l].p, rays[j].p), pitch,
                                     added(j) || added(k) || added(l) ? limit : 1.10);
                };
                bool safe = true;
                for (int k = 0; safe && k < 8; k += 2) {
                    const Index j = ring[k], l = ring[(k + 2) % 8], diag = ring[k + 1];
                    safe = link(j) && link(diag) && face(i, j, l) && face(j, i, diag) && face(l, i, diag);
                }
                if (!safe) continue;
                uv.data[2 * i] = (i % cols) + u;
                uv.data[2 * i + 1] = (i / cols) + v;
                std::copy(p.begin(), p.end(), flat.data.begin() + 3 * i);
                image.data[i] = ct(p);
                break;
            }
        }
    }
    Index moved = 0;
    for (Index i : interior) moved += uv.data[2 * i] != i % cols || uv.data[2 * i + 1] != i / cols;
    const auto st = save_distortion(flat, image, pitch);
    if (out_stats) *out_stats = st;
    save_array("track_source_uv.npy", uv);
    save_array("track_flat_xyz_um.npy", flat);
    save_array("track_flat_ct.npy", image, "<f4");
    return moved;
}

inline auto read_guide(const Json& m, const Path& manifest, Index rows, Index cols, double pitch,
                       const Volume& ct, const Fibres& fibres, std::vector<Vec>* normals = nullptr) {
    const Index n = rows * cols;
    std::vector<Ray> rays(n);
    Index covered = 0, h = 0, v = 0;
    for (const auto& tile : m.at("sheets").array()) {
        const auto dir = manifest.parent_path() / tile.at("tifxyz").str();
        check(artifact_hash(dir) == tile.at("sha256").str(), "Tracking tile hash mismatch");
        const auto grid = read_tifxyz(dir);
        const auto y = tile.at("row_range").array().at(0).size_value();
        const auto x = tile.at("col_range").array().at(0).size_value();
        const auto w = grid.mask.shape.at(1);
        check(x < cols && y < rows && w <= cols - x && grid.mask.shape.at(0) <= rows - y, "Invalid tracking tile");
        for (Index j = 0; j < grid.mask.data.size(); ++j) {
            if (!grid.mask.data[j] || (x && j % w == 0) || (y && j / w == 0)) continue;
            auto& ray = rays[(y + j / w) * cols + x + j % w];
            Vec normal;
            for (Index d = 0; d < 3; ++d) {
                ray.p[d] = grid.xyz.data[3 * j + d];
                normal[d] = grid.normals.data[3 * j + d];
            }
            ray.n3 = normal;
            if (normals) normals->at((y + j / w) * cols + x + j % w) = normal;
            ++covered;
            ray.covered = true;
            const double norm = std::hypot(normal[0], normal[1]);
            if (norm < .5) continue;
            ray.valid = true;
            ray.n = {normal[0] * pitch / norm, normal[1] * pitch / norm, 0};
            ray.anchors = fibres.anchor(ct, ray.p, normal, &ray.anchor_t_v, &ray.anchor_t_h);
            h += bool(ray.anchors & 2);
            v += bool(ray.anchors & 1);
        }
    }
    check(covered == m.at("covered_pixels").size_value(), "Incomplete tracking grid");
    check(h && v, "No local tracking anchors for one or both fibre families");
    return std::make_tuple(std::move(rays), covered, h, v);
}

inline void track(const Path& manifest, bool guard = false, double minimum = 0, bool recovery = false,
                  double recovery_limit = .02, bool pairs = false) {
    check(!pairs || recovery, "Paired tracking requires recovery");
    check(recovery_limit == .02 || recovery_limit == .06, "Expected a recovery limit of 0.02 or 0.06");
    check(!recovery || guard, "Recovery requires guarded tracking");
    const auto m = read_json(manifest);
    const Index rows = m.at("grid_shape").array().at(0).size_value();
    const Index cols = m.at("grid_shape").array().at(1).size_value();
    check(rows && cols && rows <= max_pixels / cols && rows <= 16384, "TRACK_3D needs a small atlas crop");
    const Path base_dir = std::filesystem::absolute(manifest).parent_path();
    const VolumeDefaults vol_defaults = parse_volume_defaults(m, base_dir);
    const Path fibres_path = resolve_manifest_path(base_dir, m.at("fibres").at("path").str());
    check(artifact_hash(fibres_path) == m.at("fibres").at("sha256").str(), "Tracking source hash mismatch");
    require_volume_pin_spec(m.at("ct"), "Tracking source hash mismatch");
    require_volume_pin_spec(m.at("field"), "Tracking source hash mismatch");
    std::optional<Volume> mask;
    if (guard) {
        require_volume_pin_spec(m.at("mask"), "Tracking mask hash mismatch");
        mask.emplace(m.at("mask"), m.at("grid"), base_dir, vol_defaults);
    }
    const turn_cut::Axis axis(m);
    const auto turn = parse_turn(m.at("turn"));
    const double phase = turn_level(0, turn), step = m.at("sheet_step").number();
    const Volume ct(m.at("ct"), m.at("ct_grid"), base_dir, vol_defaults);
    const Volume field(m.at("field"), m.at("grid"), base_dir, vol_defaults);
    check(!mask || mask->values.shape == field.values.shape, "Tracking mask shape mismatch");
    const auto pitch = axis.pitch;
    for (double s : ct.grid.spacing)
        check(std::abs(pitch / s - 1) < 1e-6, "TRACK_3D needs one isotropic CT voxel per atlas pixel");
    check(std::isfinite(minimum) && minimum >= 0, "Invalid tracking threshold");
    const Fibres fibres(ct, fibres_path, minimum);
    const Index n = rows * cols;
    auto [rays, covered, h, v] = read_guide(m, manifest, rows, cols, pitch, ct, fibres);
    std::vector<Branches> forward(guard ? n : 0), backward(guard ? n : 0);
    auto left = sweep(rays, rows, cols, pitch, ct, fibres.floor, fibres.median, false, guard ? &forward : nullptr);
    auto right = sweep(rays, rows, cols, pitch, ct, fibres.floor, fibres.median, true, guard ? &backward : nullptr);
    Array offset{{rows, cols}, std::vector<double>(n, NAN)}, raster = offset;
    Array code{{rows, cols}, std::vector<double>(n, 0)}, anchors = code;
    Array flags = code, risk = raster;
    Index alternatives = 0, ambiguous = 0, bracket = 0, partial_obs = 0;
    Array xyz{{rows, cols, 3}, std::vector<double>(3 * n, NAN)};
    for (Index i = 0; i < n; ++i) {
        const auto& ray = rays[i];
        if (!ray.valid) {
            if (guard && ray.covered) {
                flags.data[i] = no_path | rejected;
                risk.data[i] = 1;
            }
            continue;
        }
        anchors.data[i] = ray.anchors;
        if (guard) {
            unsigned bits = 0;
            const double x = ct(ray.p);
            const auto& l = forward[i];
            const auto& r = backward[i];
            if (!std::isfinite(l[0].cost + r[0].cost)) bits |= no_path;
            else if (std::abs(l[0].offset - r[0].offset) > 2) bits |= diverged;
            if (!(x >= fibres.strong)) bits |= weak;
            // Unified observation semantics (P1-05): match surface_audit 8-corner stencil.
            // Any partial or absent support sets unobserved so epsilon weight cannot lift vetoes.
            const auto sc = mask->support_class(ray.p);
            if (sc != SupportClass::complete) {
                bits |= unobserved;
                if (sc == SupportClass::partial) ++partial_obs;
            }
            if (std::isfinite(x) && x < fibres.floor && ct(ray.point(1)) < fibres.floor &&
                ct(ray.point(-1)) < fibres.floor && bracketed(ct, ray, fibres.floor)) {
                bits |= between_bands;
                ++bracket;
            }
            const auto best = reconcile(l, r, ct, ray, fibres.floor);
            if (std::isfinite(best.cost)) {
                if (best.ambiguous || (x >= fibres.floor && !ct.material(ray.p, ray.point(best.left.offset), fibres.floor))) {
                    bits |= competing;
                    ++ambiguous;
                }
                if (best.left.offset != l[0].offset || best.right.offset != r[0].offset) {
                    bits |= alternative;
                    ++alternatives;
                }
                left.data[i] = best.left.offset;
                right.data[i] = best.right.offset;
            }
            flags.data[i] = bits;
            const bool blocked = (bits & competing) || ((bits & between_bands) && (bits & unobserved));
            risk.data[i] = blocked || (bits & no_path) ? 1.
                           : (bits & (diverged | alternative | between_bands)) ? .75
                           : ray.anchors ? 0.
                           : (bits & (weak | unobserved)) ? .5
                                                          : .25;
            if (blocked) {
                code.data[i] = 9;
                continue;
            }
        }
        const double a = left.data[i], b = right.data[i], d = (a + b) / 2;
        const Vec p = ray.point(d);
        if (!std::isfinite(d)) code.data[i] = 2;
        else if (std::abs(a - b) > 2) code.data[i] = 3;
        else if (!ct.material(ray.point(a), ray.point(b), fibres.floor)) code.data[i] = 4;
        else if (!same_turn(field, ray, p, axis, step, phase)) code.data[i] = 5;
        else {
            code.data[i] = 1;
            offset.data[i] = d;
        }
    }
    forward.clear();
    forward.shrink_to_fit();
    backward.clear();
    backward.shrink_to_fit();
    regularize(offset, left, right, rays, ct, fibres.floor);
    for (Index i = 0; i < n; ++i) {
        if (code.data[i] != 1) continue;
        const auto p = rays[i].point(offset.data[i]);
        if ((guard && ct(rays[i].p) >= fibres.floor && !ct.material(rays[i].p, p, fibres.floor)) ||
            !ct.material(p, rays[i].point(left.data[i]), fibres.floor) ||
            !ct.material(p, rays[i].point(right.data[i]), fibres.floor)) {
            offset.data[i] = NAN;
            code.data[i] = 4;
        } else if (!same_turn(field, rays[i], p, axis, step, phase)) {
            offset.data[i] = NAN;
            code.data[i] = 5;
        }
    }
    for (Index i = 0; i < n; ++i) {
        if (!std::isfinite(offset.data[i])) continue;
        const auto p = rays[i].point(offset.data[i]);
        auto edge = [&](Index j) {
            if (!std::isfinite(offset.data[j])) return;
            const auto q = rays[j].point(offset.data[j]);
            const auto delta = difference(p, q);
            const auto span = length(delta) / pitch;
            if (span < 1 / 1.10 || span > 1.10 || dot(delta, difference(rays[i].p, rays[j].p)) <= 0 ||
                !ct.material(p, q, fibres.floor))
                code.data[i] = code.data[j] = 6;
        };
        if (i % cols) edge(i - 1);
        if (i >= cols) edge(i - cols);
        auto face = [&](Index j, Index k) {
            if (!std::isfinite(offset.data[j]) || !std::isfinite(offset.data[k])) return;
            const auto a = rays[j].point(offset.data[j]), b = rays[k].point(offset.data[k]);
            if (!safe_face(difference(a, p), difference(b, p), difference(rays[j].p, rays[i].p),
                           difference(rays[k].p, rays[i].p), pitch) ||
                !ct.material(a, b, fibres.floor))
                code.data[i] = code.data[j] = code.data[k] = 6;
        };
        if (i % cols && i >= cols) face(i - 1, i - cols);
        if (i % cols && i + cols < n) face(i - 1, i + cols);
        if (i % cols + 1 < cols && i >= cols) face(i + 1, i - cols);
        if (i % cols + 1 < cols && i + cols < n) face(i + 1, i + cols);
    }
    Index contact_vetoes = 0, gradual_drift_vetoes = 0;
    if (guard) {
        contact_vetoes = veto_unbridged_contacts(code, flags, risk, offset, rays, ct, field, fibres, step, pitch);
        gradual_drift_vetoes =
            veto_gradual_drift(code, flags, risk, offset, rays, ct, field, fibres, axis, step, phase, pitch);
    }
    prune(code, rays);
    Index recovered = 0;
    Array prior;
    paired::Stats pair_stats;
    if (recovery) {
        prior = recover(code, offset, risk, flags, left, right, rays, ct, fibres, field, axis, step, phase,
                        1 + recovery_limit);
        if (pairs)
            pair_stats = paired::extend(code, offset, risk, prior, flags, left, right, rays, ct, fibres,
                                        field, axis, step, phase, 1 + recovery_limit);
        save_array("track_recovered.npy", prior, "|u1");
        for (double previous : prior.data) recovered += previous != 0;
    }
    // Enforce triangle-based H/V support + reachability to fixed point (P1-04 / P1-A)
    // so 1-pixel filaments and isolated pixels cannot survive pruning or break hybrid.
    Index filament_removed = 0;
    for (;;) {
        const Index removed_now = retain_supported_faces(code, rays);
        filament_removed += removed_now;
        if (removed_now == 0) break;
        prune(code, rays);
    }

    std::array<Index, 10> counts{};
    for (Index i = 0; i < n; ++i) {
        ++counts.at(static_cast<Index>(code.data[i]));
        if (code.data[i] != 1) {
            if (guard && rays[i].valid) {
                flags.data[i] = double(static_cast<unsigned>(flags.data[i]) | rejected);
                risk.data[i] = 1;
            }
            offset.data[i] = NAN;
            continue;
        }
        const auto p = rays[i].point(offset.data[i]);
        raster.data[i] = ct(p);
        std::copy(p.begin(), p.end(), xyz.data.begin() + 3 * i);
    }
    save_array("track_xyz_um.npy", xyz);
    save_array("track_ct.npy", raster, "<f4");
    save_array("track_offset.npy", offset, "<f4");
    save_array("track_left.npy", left, "<f4");
    save_array("track_right.npy", right, "<f4");
    save_array("track_code.npy", code, "|u1");
    save_array("track_anchors.npy", anchors, "|u1");
    Index moved = 0;
    DistortionStats dist_stats;
    if (guard) {
        save_array("track_flags.npy", flags, "|u1");
        save_array("track_risk.npy", risk, "<f4");
        turn_maps::heat("track_risk.png", risk, .5, 1.);
        moved = flatten(xyz, raster, risk, rays, ct, fibres.floor, field, axis, step, phase,
                        recovery ? &prior : nullptr, 1 + recovery_limit, &dist_stats);
    }
    Json post_cut;
    if (guard && std::filesystem::exists("track_flat_xyz_um.npy")) {
        const auto flat_xyz = load_array("track_flat_xyz_um.npy");
        Array post_turn{{rows, cols}, std::vector<double>(n, NAN)};
        for (Index i = 0; i < n; ++i) {
            if (code.data[i] != 1) continue;
            const Vec p{flat_xyz.data[3 * i], flat_xyz.data[3 * i + 1], flat_xyz.data[3 * i + 2]};
            const double w = field(p) / step;
            if (std::isfinite(w)) post_turn.data[i] = std::round(w - phase - axis.h * axis.angle_turns(p));
        }
        save_array("track_turn_index.npy", post_turn, "<f8");
        post_cut = turn_maps::describe_post_track_cut(manifest, "track_flat_xyz_um.npy", "track_code.npy",
                                                      "track_turn_index.npy");
    }
    Index ambiguous_accepted = 0;
    if (guard) {
        for (Index i = 0; i < n; ++i)
            if (code.data[i] == 1 && risk.data[i] >= 0.5) ++ambiguous_accepted;
    }
    Json::Object rep{
        {"paired", Json(pairs)},
        {"pair_links", number(pair_stats.links)},
        {"pair_supported", number(pair_stats.supported)},
        {"pair_assigned", number(pair_stats.assigned)},
        {"pair_added", number(pair_stats.added)},
        {"recovery_limit", number(recovery_limit)},
        {"recovery", Json(recovery)},
        {"recovered", number(recovered)},
        {"ct_minimum", number(minimum)},
        {"guard", Json(guard)},
        {"withheld", number(counts[9])},
        {"contact_vetoes", number(contact_vetoes)},
        {"gradual_drift_vetoes", number(gradual_drift_vetoes)},
        {"filament_removed", number(filament_removed)},
        {"partial_support_pixels", number(partial_obs)},
        {"ambiguous_pixels", number(ambiguous_accepted)},
        {"ambiguous_fraction", counts[1] ? number(double(ambiguous_accepted) / double(counts[1])) : number(0.0)},
        {"alternatives", number(alternatives)},
        {"competing", number(ambiguous)},
        {"between_bands", number(bracket)},
        {"flat_moved", number(moved)},
        {"triangles", number(dist_stats.triangles)},
        {"triangulated_pixels", number(dist_stats.triangulated_pixels)},
        {"triangulated_components", number(dist_stats.triangulated_components)},
        {"longest_continuous_cols", number(dist_stats.longest_continuous_cols)},
        {"distortion_p50", std::isfinite(dist_stats.p50) ? number(dist_stats.p50) : Json{}},
        {"distortion_p95", std::isfinite(dist_stats.p95) ? number(dist_stats.p95) : Json{}},
        {"distortion_p99", std::isfinite(dist_stats.p99) ? number(dist_stats.p99) : Json{}},
        {"distortion_max", std::isfinite(dist_stats.max_val) ? number(dist_stats.max_val) : Json{}},
        {"schema", Json(std::string("sprezzatura-ct-hv-tracking-v1"))},
        {"physical_acceptance", Json(false)},
        {"manifest_sha256", Json(artifact_hash(manifest))},
        {"pitch_um", number(pitch)},
        {"radius_px", number(radius)},
        {"max_link_px", number(max_link)},
        {"ct_floor", number(fibres.floor)},
        {"ct_anchor", number(fibres.strong)},
        {"h_samples", number(fibres.h)},
        {"v_samples", number(fibres.v)},
        {"h_anchors", number(h)},
        {"v_anchors", number(v)},
        {"covered", number(covered)},
        {"tracked", number(counts[1])},
        {"unusable_normal", number(covered - (n - counts[0]))},
        {"missing_path", number(counts[2])},
        {"disagree", number(counts[3])},
        {"low_ct", number(counts[4])},
        {"turn_conflict", number(counts[5])},
        {"broken_edge", number(counts[6])},
        {"missing_family", number(counts[7])},
        {"lost_path", number(counts[8])},
        {"edge_stretch_limit", number(1.10)}};
    if (!post_cut.is_null()) rep["post_track_cut"] = std::move(post_cut);
    Json::Object remote_sources;
    if (!ct.remote_receipt.is_null()) remote_sources.emplace("ct", ct.remote_receipt);
    if (!field.remote_receipt.is_null()) remote_sources.emplace("field", field.remote_receipt);
    if (mask && !mask->remote_receipt.is_null()) remote_sources.emplace("mask", mask->remote_receipt);
    if (!remote_sources.empty()) rep["remote_sources"] = Json(std::move(remote_sources));
    std::cout << Json(std::move(rep)).dump() << '\n';
}
} // namespace track_3d
