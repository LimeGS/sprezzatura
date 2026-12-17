#include "wf/spiral.hpp"
#include "surface_pool.hpp"
#include "spiral_fft.hpp"
#include "spiral_math.hpp"
#include "spiral_packed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

// The original CLI mesh ABI is shared with the C++ workflow. Both adapters
// enumerate hits in the order face, row, column. The seam stays open.
extern "C" int wf_geometry_abi() noexcept;
extern "C" int wf_geometry_hits(const double*, const double*, const double*, std::int64_t,
    const std::int64_t*, std::int64_t, std::int64_t, double, std::int64_t*, std::int64_t,
    std::int64_t*, double*, std::int64_t*) noexcept;
extern "C" int wf_geometry_medians(std::int64_t, double*, std::int64_t, const std::int64_t*,
    double*) noexcept;

namespace wf::flow {
namespace {
using Index = std::int64_t;
using Size = std::size_t;
using Values = std::vector<double>;
constexpr double tau = 2 * std::numbers::pi;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = 1e-4;

void check(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(std::string("spiral grid: ") + message);
}

bool finite(const Vec& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

Vec centre(const SpiralOptions& o, double z) {
    const auto& axis = o.umbilicus;
    if (z <= axis.front()[2]) return axis.front();
    if (z >= axis.back()[2]) return axis.back();
    auto high = std::upper_bound(axis.begin(), axis.end(), z, [](double v, const Vec& p) {
        return v < p[2];
    });
    const auto& a = *(high - 1);
    const auto& b = *high;
    const double t = (z - a[2]) / (b[2] - a[2]);
    return {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), z};
}

struct Components {
    std::vector<Size> parent, weight;

    explicit Components(Size n) : parent(n), weight(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    Size root(Size i) {
        while (i != parent[i]) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }

    void link(Size i, Size j) {
        i = root(i);
        j = root(j);
        if (i == j) return;
        if (weight[i] < weight[j]) std::swap(i, j);
        parent[j] = i;
        weight[i] += weight[j];
    }
};

Vec normal(const Vec& a, const Vec& b, const Vec& c) {
    const Vec u{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const Vec v{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}

struct Hit {
    std::uint32_t cell;
    std::uint32_t face_tag; // (global_face << 1) | (flip ? 1u : 0u)
    Vec p;
    double radius;
};

struct Projection {
    const SpiralOptions& o;
    Values vertices, u, w, area;
    std::vector<Vec> normals;
    std::vector<Index> faces;

    Projection(const Mesh& mesh, const SpiralOptions& options) : o(options) {
        const auto& points = mesh.vertices;
        const Size n_pts = points.size();
        const Size n_faces = mesh.faces.size();
        check(!points.empty() && !mesh.faces.empty(), "empty mesh");
        check(n_pts <= 32'000'000 && n_faces <= 64'000'000,
              "mesh exceeds native surface budget");
        u.resize(n_pts);
        w.resize(n_pts);
        vertices.resize(3 * n_pts);
        const double seam = std::remainder(o.seam_radians, tau);

        detail::parallel_chunks(n_pts, 8192, [&](Size, Size, Size beg, Size end) {
            for (Size i = beg; i < end; ++i) {
                const auto& v = points[i];
                check(finite(v), "nonfinite vertex");
                const auto a = centre(o, v[2]);
                const double dx = v[0] - a[0], dy = v[1] - a[1];
                check(std::isfinite(dx) && std::isfinite(dy) && (dx != 0 || dy != 0),
                      "undefined azimuth at axis");
                auto angle = std::fmod(spiral_math::azimuth(dy, dx) - seam, tau);
                if (angle < 0) angle += tau;
                u[i] = angle / tau * static_cast<double>(o.columns) - 0.5;
                w[i] = (v[2] - o.z_start) / o.z_step;
                check(std::abs(w[i]) <= 0x1p52, "Z outside index range");
                vertices[3 * i + 0] = v[0];
                vertices[3 * i + 1] = v[1];
                vertices[3 * i + 2] = v[2];
            }
        });

        Values areas(n_faces);
        std::vector<Vec> raw_normals(n_faces);
        detail::parallel_chunks(n_faces, 8192, [&](Size, Size, Size beg, Size end) {
            for (Size i = beg; i < end; ++i) {
                const auto& t = mesh.faces[i];
                for (auto vi : t) check(vi < n_pts, "bad triangle index");
                const auto n = normal(points[t[0]], points[t[1]], points[t[2]]);
                const double a = std::hypot(n[0], n[1], n[2]) / 2;
                check(std::isfinite(a), "invalid triangle area");
                raw_normals[i] = n;
                areas[i] = a;
            }
        });

        Components groups(n_pts);
        for (Size i = 0; i < n_faces; ++i) {
            if (areas[i] > 0) {
                const auto& t = mesh.faces[i];
                groups.link(t[0], t[1]);
                groups.link(t[1], t[2]);
            }
        }
        Values totals(n_pts, 0);
        for (Size i = 0; i < n_faces; ++i) totals[groups.root(mesh.faces[i][0])] += areas[i];
        // Bound the candidate rectangles before the ABI starts enumeration.
        // The original kernel sees all rows before restriction to the ROI.
        double work = 0;
        normals.reserve(n_faces);
        area.reserve(n_faces);
        faces.reserve(3 * n_faces);
        for (Size i = 0; i < n_faces; ++i) {
            const auto& t = mesh.faces[i];
            const auto rank = totals[groups.root(t[0])] / 1e6;
            check(std::isfinite(rank), "component area overflow");
            if (areas[i] == 0 || rank < o.min_area_mm2) continue;
            const auto [lo, hi] = std::minmax({u[t[0]], u[t[1]], u[t[2]]});
            const auto [bottom, top] = std::minmax({w[t[0]], w[t[1]], w[t[2]]});
            if (hi - lo > static_cast<double>(o.columns) / 2.0 ||
                top < -eps || bottom > static_cast<double>(o.rows - 1) + eps) {
                continue;
            }
            work += (hi - lo + 2) * (top - bottom + 2);
            check(work <= 1e9, "projection work exceeds budget");
            Vec n = raw_normals[i];
            const double inv2a = 2 * areas[i];
            for (auto& comp : n) comp /= inv2a;
            normals.push_back(n);
            area.push_back(rank);
            faces.push_back(static_cast<Index>(t[0]));
            faces.push_back(static_cast<Index>(t[1]));
            faces.push_back(static_cast<Index>(t[2]));
        }
        check(!faces.empty(), "no usable triangles after filtering");
    }

    template <class Visit>
    void each_hit(Visit visit) const {
        constexpr Index batch = 65536;
        Index cursor[2] = {}, written = 0;
        std::vector<Index> index(3 * static_cast<Size>(batch));
        Values xyz(3 * static_cast<Size>(batch));
        const auto n = static_cast<Index>(area.size());
        const auto nv = static_cast<Index>(u.size());
        const auto cols = static_cast<Index>(o.columns);
        while (cursor[0] < n) {
            check(wf_geometry_hits(vertices.data(), u.data(), w.data(), nv, faces.data(),
                                   n, cols, eps, cursor, batch, index.data(),
                                   xyz.data(), &written) == 0, "invalid projected triangle");
            for (Index i = 0; i < 3 * written; i += 3) {
                const Size ui = static_cast<Size>(i);
                const Index face = index[ui], col = index[ui + 1], row = index[ui + 2];
                if (row < 0 || static_cast<Size>(row) >= o.rows) continue;
                const Vec p{xyz[ui], xyz[ui + 1], xyz[ui + 2]};
                check(finite(p), "nonfinite surface hit");
                const auto c = centre(o, p[2]);
                const double dx = p[0] - c[0], dy = p[1] - c[1];
                const double radius = std::hypot(dx, dy);
                check(std::isfinite(radius), "nonfinite radius");
                if (radius <= 0 || radius < o.min_radius || radius > o.max_radius) continue;
                const Size uf = static_cast<Size>(face);
                auto direction = normals[uf];
                const double radial = direction[0] * dx + direction[1] * dy;
                if (radial == 0) continue;
                if (radial < 0) for (auto& x : direction) x = -x;
                visit(static_cast<Size>(row) * o.columns + static_cast<Size>(col), p, radius, area[uf], direction);
            }
        }
    }

    std::vector<std::vector<Hit>> collect_hits() const {
        const Size n_filtered = area.size();
        const Size nt = detail::surface_threads(n_filtered, 1024);
        std::vector<std::vector<Hit>> chunks(nt);
        const auto nv = static_cast<Index>(u.size());
        const auto cols = static_cast<Index>(o.columns);
        detail::parallel_chunks(n_filtered, 1024, [&](Size tid, Size, Size f_beg, Size f_end) {
            constexpr Index batch = 65536;
            Index cursor[2] = {}, written = 0;
            std::vector<Index> index(3 * static_cast<Size>(batch));
            Values xyz(3 * static_cast<Size>(batch));
            std::vector<Hit>& out = chunks[tid];
            const Index slice_nf = static_cast<Index>(f_end - f_beg);
            const Index* slice_faces = faces.data() + 3 * f_beg;
            while (cursor[0] < slice_nf) {
                check(wf_geometry_hits(vertices.data(), u.data(), w.data(), nv, slice_faces,
                                       slice_nf, cols, eps, cursor, batch, index.data(),
                                       xyz.data(), &written) == 0, "invalid projected triangle");
                for (Index i = 0; i < 3 * written; i += 3) {
                    const Size ui = static_cast<Size>(i);
                    const Size global_face = f_beg + static_cast<Size>(index[ui]);
                    const Index col = index[ui + 1], row = index[ui + 2];
                    if (row < 0 || static_cast<Size>(row) >= o.rows) continue;
                    const Vec p{xyz[ui], xyz[ui + 1], xyz[ui + 2]};
                    check(finite(p), "nonfinite surface hit");
                    const auto c = centre(o, p[2]);
                    const double dx = p[0] - c[0], dy = p[1] - c[1];
                    const double radius = std::hypot(dx, dy);
                    check(std::isfinite(radius), "nonfinite radius");
                    if (radius <= 0 || radius < o.min_radius || radius > o.max_radius) continue;
                    const auto& d = normals[global_face];
                    const double radial = d[0] * dx + d[1] * dy;
                    if (radial == 0) continue;
                    check(out.size() < 32'000'000, "too many triangle hits for one sheet");
                    const auto cell = static_cast<std::uint32_t>(
                        static_cast<Size>(row) * o.columns + static_cast<Size>(col));
                    const auto tag = (static_cast<std::uint32_t>(global_face) << 1) |
                                     (radial < 0 ? 1u : 0u);
                    out.push_back({cell, tag, p, radius});
                }
            }
        });
        return chunks;
    }
};

double median(Values& values) {
    double mid = 0;
    const Index first = 0;
    check(wf_geometry_medians(static_cast<Index>(values.size()), values.data(), 1, &first, &mid) == 0,
          "invalid radius distribution");
    return mid;
}

// Nearest-edge Gaussian filtering without wrap-around. Values and their
// supports use identical taps.
struct Weighted {
    double value = 0, support = 0;
    Weighted& add(double weight, Weighted x) {
        value += weight * x.value;
        support += weight * x.support;
        return *this;
    }
};

// NumPy sums a contiguous kernel in aligned halves until
// eight-lane leaves fit. Reordering these taps can change the winning hit.
template<class Tap>
double pairwise_sum(Size first, Size count, const Tap& tap) {
    if (count > 128) {
        const Size left = count / 16 * 8;
        return pairwise_sum(first, left, tap) + pairwise_sum(first + left, count - left, tap);
    }
    std::array<double, 8> lanes{};
    Size i = 0;
    for (; i + 8 <= count; i += 8)
        for (Size k = 0; k < 8; ++k) lanes[k] += tap(first + i + k);
    double total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                 + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < count; ++i) total += tap(first + i);
    return total;
}

struct Gaussian {
    Values kernel, tail;

    Gaussian(Size radius, Size length, double sigma) {
        const bool direct = radius <= 32;
        const Size m = direct ? radius : std::min(radius, length - 1);
        const double factor = -0.5 / (sigma * sigma);
        const auto weight = [=](Size j) {
            // ndimage squares integer indices. The FFT path multiplies
            // the two floating point indices from left to right.
            const double dj = static_cast<double>(j);
            return spiral_math::gaussian(direct ? factor * static_cast<double>(j * j) : (factor * dj) * dj);
        };
        kernel.resize(m + 1);
        for (Size j = 0; j <= m; ++j) kernel[j] = weight(j);
        const auto tap = [&](Size i) {
            const Size j = i < radius ? radius - i : i - radius;
            return j <= m ? kernel[j] : weight(j);
        };
        const double total = pairwise_sum(0, 2 * radius + 1, tap);
        for (auto& k : kernel) k /= total;
        if (direct) return;

        // Normalize before summing each tail, starting at the outside.
        // Keep only the taps and edge weights needed for this axis.
        tail.resize(length);
        double sum = 0;
        for (Size j = radius; j; --j) {
            sum += j <= m ? kernel[j] : weight(j) / total;
            if (j <= length) tail[j - 1] = sum;
        }
    }
};

// NumPy uses fused complex products on x86-64-v3 and later. Only the
// spectrum product uses this convention. The FFT itself is not fused.
spiral_fft::C product(spiral_fft::C a, spiral_fft::C b) {
#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool fused = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (fused) return {std::fma(a.real(), b.real(), -a.imag() * b.imag()),
                       std::fma(a.real(), b.imag(), a.imag() * b.real())};
#endif
    return a * b;
}

void convolve(std::vector<Weighted>& samples, Size length, Size stride, const Gaussian& taps) {
    using namespace spiral_fft;
    const auto n = padded_length(length + taps.kernel.size() - 1);
    // SciPy uses a single-line plan for the kernel and a batch plan
    // for samples. A two-dimensional batch of one is still a batch.
    const bool pack_batch = n > 10000 && n % 2 == 0;
    const bool pack_kernel = pack_batch || (n > 1000 && n % 8 == 0);
    std::optional<RealPlan> real;
    std::optional<PackedPlan> packed;
    if (!pack_batch) real.emplace(n);
    if (pack_kernel) packed.emplace(n);
    Spectrum kernel(n);
    {
        Spectrum work(n);
        kernel[0] = taps.kernel.front();
        for (Size j = 1; j < taps.kernel.size(); ++j) kernel[j] = kernel[n - j] = taps.kernel[j];
        if (pack_kernel) packed->transform(kernel, work, true);
        else real->transform(kernel, work, true);
    }

    const auto scale = 1.0 / static_cast<double>(n);
    auto process_line = [&](Size start, Size k, Spectrum& data, Spectrum& work) {
        for (auto member : {&Weighted::value, &Weighted::support}) {
            auto at = [&](Size i) -> double& { return samples[start + k + i * stride].*member; };
            const auto first = at(0), last = at(length - 1);
            for (Size i = 0; i < length; ++i) data[i] = at(i);
            std::fill(data.begin() + static_cast<std::ptrdiff_t>(length), data.end(), C{});
            if (pack_batch) packed->transform(data, work, true);
            else real->transform(data, work, true);
            for (Size i = 0; i <= n / 2; ++i) data[i] = product(data[i], kernel[i]);
            if (!pack_batch)
                for (Size i = n / 2 + 1; i < n; ++i) data[i] = std::conj(data[n - i]);
            if (pack_batch) packed->transform(data, work, false);
            else real->transform(data, work, false);
            for (Size i = 0; i < length; ++i)
                at(i) = data[i].real() * scale + first * taps.tail[i] + last * taps.tail[length - 1 - i];
        }
    };

    if (stride == 1) {
        const Size num_lines = samples.size() / length;
        const Size grain = std::max<Size>(1, 4096 / std::max<Size>(1, n));
        detail::parallel_chunks(num_lines, grain, [&](Size, Size, Size beg, Size end) {
            Spectrum data(n), work(n);
            for (Size line_idx = beg; line_idx < end; ++line_idx) {
                process_line(line_idx * length, 0, data, work);
            }
        });
        return;
    }

    Spectrum data(n), work(n);
    for (Size start = 0; start < samples.size(); start += length * stride) {
        for (Size k = 0; k < stride; ++k) process_line(start, k, data, work);
    }
}

void transpose_weighted(const std::vector<Weighted>& src, Size rows, Size cols, std::vector<Weighted>& dst) {
    dst.resize(src.size());
    constexpr Size kTile = 32;
    const Size tile_rows = (rows + kTile - 1) / kTile;
    detail::parallel_chunks(tile_rows, 2, [&](Size, Size, Size tr_beg, Size tr_end) {
        for (Size tr = tr_beg; tr < tr_end; ++tr) {
            const Size r0 = tr * kTile;
            const Size r1 = std::min(rows, r0 + kTile);
            for (Size c0 = 0; c0 < cols; c0 += kTile) {
                const Size c1 = std::min(cols, c0 + kTile);
                for (Size r = r0; r < r1; ++r) {
                    const Weighted* srow = src.data() + r * cols;
                    for (Size c = c0; c < c1; ++c) dst[c * rows + r] = srow[c];
                }
            }
        }
    });
}

void smooth(std::vector<Weighted>& samples, Size length, Size stride, double sigma) {
    check(sigma <= 1'250'000, "smoothing exceeds kernel budget");
    const auto radius = static_cast<Size>(std::max<long>(0L, std::lround(sigma * 4)));
    if (!radius || (radius > 32 && length == 1)) return;
    const auto m = radius <= 32 ? radius : std::min(radius, length - 1);
    check(m <= 4'000'000'000ULL / samples.size(), "smoothing exceeds work budget");
    if (!detail::surface_address_constrained() && stride > 1 && length > 1 && samples.size() == length * stride) {
        std::vector<Weighted> transposed;
        transpose_weighted(samples, length, stride, transposed);
        smooth(transposed, length, 1, sigma);
        transpose_weighted(transposed, stride, length, samples);
        return;
    }

    const Gaussian taps(radius, length, sigma);
    if (radius > 32) return convolve(samples, length, stride, taps);

    auto smooth_line = [&](Size start, Size k, std::vector<Weighted>& line) {
        for (Size i = 0; i < length; ++i) line[i] = samples[start + k + i * stride];
        for (Size i = 0; i < length; ++i) {
            Weighted output;
            output.add(taps.kernel[0], line[i]);
            // Add symmetric pairs from the outermost taps inward,
            // preserving the reference order even at a padded edge.
            for (Size j = radius; j; --j) {
                const auto& a = line[j > i ? 0 : i - j];
                const auto& b = line[std::min(length - 1, i + j)];
                output.add(taps.kernel[j], {a.value + b.value, a.support + b.support});
            }
            samples[start + k + i * stride] = output;
        }
    };

    if (stride == 1) {
        const Size num_lines = samples.size() / length;
        const Size grain = std::max<Size>(1, 4096 / std::max<Size>(1, length * std::max<Size>(1, radius)));
        detail::parallel_chunks(num_lines, grain, [&](Size, Size, Size beg, Size end) {
            std::vector<Weighted> line(length);
            for (Size line_idx = beg; line_idx < end; ++line_idx) {
                smooth_line(line_idx * length, 0, line);
            }
        });
        return;
    }

    std::vector<Weighted> line(length);
    for (Size start = 0; start < samples.size(); start += length * stride) {
        for (Size k = 0; k < stride; ++k) smooth_line(start, k, line);
    }
}

Values profile(const SpiralOptions& o, const std::vector<Weighted>& ref, double fallback) {
    Values result(o.columns, fallback);
    Values col_med(o.columns, fallback);
    std::vector<std::uint8_t> has_col(o.columns, 0);
    const Size n_rows = ref.size() / o.columns;
    const Size grain_cols = std::max<Size>(1, 2048 / std::max<Size>(1, n_rows));
    detail::parallel_chunks(o.columns, grain_cols, [&](Size, Size, Size c_beg, Size c_end) {
        Values column;
        column.reserve(n_rows);
        for (Size c = c_beg; c < c_end; ++c) {
            column.clear();
            for (Size i = c; i < ref.size(); i += o.columns)
                if (ref[i].support) column.push_back(ref[i].value);
            if (!column.empty()) {
                col_med[c] = median(column);
                has_col[c] = 1;
            }
        }
    });

    Size previous = o.columns;
    for (Size c = 0; c < o.columns; ++c) {
        if (!has_col[c]) continue;
        const double value = col_med[c];
        if (previous == o.columns) std::fill_n(result.begin(), c, value);
        else for (Size j = previous + 1; j < c; ++j)
            result[j] = std::lerp(result[previous], value, static_cast<double>(j - previous) / static_cast<double>(c - previous));
        result[c] = value;
        previous = c;
    }
    if (previous < o.columns)
        std::fill(result.begin() + static_cast<std::ptrdiff_t>(previous + 1), result.end(), result[previous]);
    return result;
}

template <class EachHitFn>
Values resolve_reference_impl(const SpiralOptions& o, Size cells, EachHitFn&& each_hit_fn) {
    Values low(cells), high(cells);
    detail::parallel_chunks(cells, 65536, [&](Size, Size, Size beg, Size end) {
        std::fill(low.begin() + static_cast<std::ptrdiff_t>(beg),
                  low.begin() + static_cast<std::ptrdiff_t>(end), inf);
        std::fill(high.begin() + static_cast<std::ptrdiff_t>(beg),
                  high.begin() + static_cast<std::ptrdiff_t>(end), 0.0);
    });
    Values radii;
    Size first = cells, end = 0;
    bool different = false;
    each_hit_fn([&](Size i, double r) {
        check(radii.size() < 32'000'000, "too many triangle hits for one sheet");
        radii.push_back(r);
        first = std::min(first, i);
        end = std::max(end, i + 1);
        low[i] = std::min(low[i], r);
        high[i] = std::max(high[i], r);
        if (low[i] != high[i]) different = true;
    });
    check(!radii.empty(), "no valid spiral intersections");
    if (!different) return low;
    const double mid = median(radii);
    Values{}.swap(radii);
    // Match spiral_raster.rasterise: nearest-edge padding starts at the
    // first and last hit rows. Extra empty output rows must not change
    // which sheet wins a fold. Keep interior gaps and all angular columns.
    first -= first % o.columns;
    end = ((end - 1) / o.columns + 1) * o.columns;
    std::vector<Weighted> field(end - first);
    detail::parallel_chunks(end - first, 32768, [&](Size, Size, Size beg, Size end_k) {
        for (Size k = beg; k < end_k; ++k) {
            const Size i = first + k;
            if (high[i] > 0 && high[i] - low[i] < 25.0) field[k] = {0.5 * (low[i] + high[i]), 1};
        }
    });
    Values{}.swap(high);
    auto fallback = profile(o, field, mid);
    smooth(field, field.size() / o.columns, o.columns, o.smoothing_um / o.z_step);
    smooth(field, o.columns, 1, o.smoothing_um / std::max(tau * mid / static_cast<double>(o.columns), 1e-12));
    detail::parallel_chunks(field.size(), 32768, [&](Size, Size, Size beg, Size end_k) {
        for (Size i = beg; i < end_k; ++i)
            low[first + i] = field[i].support > 1e-3 ? field[i].value / field[i].support
                                                     : fallback[i % o.columns];
    });
    return low;
}
} // namespace

void validate_spiral(const SpiralOptions& o) {
    check(o.rows >= 2 && o.rows <= 65536 && o.columns >= 3 && o.columns <= 65536 &&
          o.rows <= 16'777'216 / o.columns, "invalid raster dimensions");
    check(std::isfinite(o.z_start) && std::isfinite(o.z_step) && o.z_step > 0 &&
          std::isfinite(o.seam_radians) && std::isfinite(o.smoothing_um) && o.smoothing_um >= 0 &&
          std::isfinite(o.min_area_mm2) && o.min_area_mm2 >= 0 && o.min_radius >= 0 &&
          o.max_radius > o.min_radius, "invalid projection options");
    check(o.umbilicus.size() >= 2, "need at least two umbilicus points");
    for (Size i = 0; i < o.umbilicus.size(); ++i) {
        const auto& point = o.umbilicus[i];
        check(finite(point), "nonfinite umbilicus");
        if (i) check(point[2] > o.umbilicus[i - 1][2], "umbilicus Z must increase");
    }
    const double last = o.z_start + static_cast<double>(o.rows - 1) * o.z_step;
    check(std::isfinite(last) && last > o.z_start &&
          o.umbilicus.front()[2] <= o.z_start && o.umbilicus.back()[2] >= last,
          "umbilicus must cover requested grid Z");
}

Grid spiral_grid(const Mesh& mesh, const SpiralOptions& options) {
    validate_spiral(options);
    check(wf_geometry_abi() == 1, "incompatible geometry ABI");
    const Projection projection(mesh, options);
    const auto& o = options;
    const auto cells = o.rows * o.columns;
    const bool cached = !detail::surface_address_constrained();
    std::vector<std::vector<Hit>> chunk_hits;
    if (cached) chunk_hits = projection.collect_hits();

    Values distance = resolve_reference_impl(o, cells, [&](auto&& emit) {
        if (cached) {
            for (const auto& ch : chunk_hits)
                for (const auto& h : ch) emit(h.cell, h.radius);
        } else {
            projection.each_hit([&](Size i, const Vec&, double r, double, const Vec&) { emit(i, r); });
        }
    });

    Values rank(cells, -1);
    Values best(cells);
    Grid grid;
    grid.xyz.shape = grid.normals.shape = {o.rows, o.columns, 3};
    grid.mask.shape = {o.rows, o.columns};
    grid.mask.dtype = "|b1";
    grid.mask.data.assign(cells, 0);
    grid.xyz.data.resize(cells * 3);
    grid.normals.data.resize(cells * 3);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    detail::parallel_chunks(cells, 65536, [&](Size, Size, Size beg, Size end) {
        std::fill(best.begin() + static_cast<std::ptrdiff_t>(beg),
                  best.begin() + static_cast<std::ptrdiff_t>(end), inf);
        std::fill(grid.xyz.data.begin() + static_cast<std::ptrdiff_t>(3 * beg),
                  grid.xyz.data.begin() + static_cast<std::ptrdiff_t>(3 * end), nan);
        std::fill(grid.normals.data.begin() + static_cast<std::ptrdiff_t>(3 * beg),
                  grid.normals.data.begin() + static_cast<std::ptrdiff_t>(3 * end), nan);
    });

    // A second bounded scan keeps the winning face normal, in addition to
    // the selected XYZ. Equal errors prefer area, then earlier source order.
    auto select_hit = [&](Size i, const Vec& p, double r, double area_val, const Vec& n) {
        const auto error = std::abs(r - distance[i]);
        if (error > best[i] || (error == best[i] && area_val <= rank[i])) return;
        best[i] = error;
        rank[i] = area_val;
        grid.mask.data[i] = 1;
        std::copy(p.begin(), p.end(), grid.xyz.data.begin() + static_cast<std::ptrdiff_t>(3 * i));
        std::copy(n.begin(), n.end(), grid.normals.data.begin() + static_cast<std::ptrdiff_t>(3 * i));
    };
    if (cached) {
        for (const auto& ch : chunk_hits) {
            for (const auto& h : ch) {
                const Size face = h.face_tag >> 1;
                Vec n = projection.normals[face];
                if (h.face_tag & 1u) for (auto& x : n) x = -x;
                select_hit(h.cell, h.p, h.radius, projection.area[face], n);
            }
        }
    } else {
        projection.each_hit(select_hit);
    }
    return grid;
}
} // namespace wf::flow
