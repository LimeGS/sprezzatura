// SPDX-License-Identifier: Apache-2.0
#include "wf/qual.hpp"
#include "wf/grid.hpp"

#include <cmath>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

// The kernel's dense Source descriptor has internal linkage. Keep its single
// definition here, independent of the optional standalone wf_qual plugin.
#include "../../../components/cli/src/winding_field/native/qual_spline.cpp"

namespace wf::flow {
namespace {

using Dims = std::array<int,3>;
constexpr int max_path = 2 * half_limit + 1;
constexpr std::size_t max_pairs = 1u << 20;

int volume(const Dims& shape) {
    return shape[0] * shape[1] * shape[2];
}

void check(int status, const char* stage) {
    if (status == exhausted) throw std::bad_alloc();
    if (status != ok)
        throw std::runtime_error("Qual " + std::string(stage) + " failed with status " +
                                 std::to_string(status));
}

// Use the same symmetric divide-and-conquer routine as the reference. Basis
// choices for repeated eigenvalues can change the quantized direction.
class Axes {
    using Solve = void (*)(const char*, const char*, const int*, double*, const int*,
                           double*, double*, const int*, int*, const int*, int*,
                           std::size_t, std::size_t);
    void* library = nullptr;
    Solve solve = nullptr;

public:
    Axes() {
#ifdef __APPLE__
        library = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                         RTLD_LOCAL | RTLD_NOW);
#else
        library = dlopen("liblapack.so.3", RTLD_LOCAL | RTLD_NOW);
#endif
        if (library) solve = reinterpret_cast<Solve>(dlsym(library, "dsyevd_"));
        if (!solve) {
            if (library) dlclose(library);
            throw std::runtime_error("Qual axes require LP64 LAPACK dsyevd_ (liblapack.so.3 or Accelerate)");
        }
    }
    ~Axes() { dlclose(library); }
    Axes(const Axes&) = delete;
    Axes& operator=(const Axes&) = delete;

    void direction(const float* tensor, U8& nx, U8& ny) const {
        // A is symmetric. The first three outputs form the smallest
        // eigenvector in Fortran column-major storage, ordered Z,Y,X.
        double a[9], eigenvalues[3], work[64];
        int iwork[32], info = 0;
        constexpr int n = 3, lwork = 64, liwork = 32;
        std::copy_n(tensor, 9, a);
        solve("V", "L", &n, a, &n, eigenvalues, work, &lwork, iwork, &liwork, &info, 1, 1);
        if (info) throw std::runtime_error("Qual tensor eigendecomposition failed");
        const float sign = float(a[0]) < 0 ? -1.f : 1.f;
        const auto encode = [sign](double x) {
            return static_cast<U8>(std::clamp(std::nearbyint(float(x)*sign*127.f+128.f), 1.f, 255.f));
        };
        nx = encode(a[2]);
        ny = encode(a[1]);
    }
};

struct Fields {
    Dims native{}, shape{};
    int factor, cells;
    std::vector<float> full;
    std::vector<U8> pooled, nx, ny;

    Fields(const Array& input, int downsample) : factor(downsample) {
        if (input.shape.size() != 4 || input.shape[0] != 2 || (factor != 2 && factor != 4))
            throw std::invalid_argument("Qual requires [2,Z,Y,X] probabilities and factor 2 or 4");
        Dims cropped;
        for (int i = 0; i < 3; ++i) {
            const auto n = input.shape[1+i];
            if (n > 256 || n < std::size_t(2*factor))
                throw std::invalid_argument("Qual requires 2 pooled cells to 256 native samples per axis");
            native[i] = int(n);
            shape[i] = native[i]/factor;
            cropped[i] = shape[i]*factor;
        }
        if (input.data.size() != 2*std::size_t(volume(native)))
            throw std::invalid_argument("Qual probability data size mismatch");
        full.reserve(input.data.size());
        for (double x : input.data) {
            if (!(x >= 0 && x <= 1)) throw std::invalid_argument("Qual probabilities must be in [0,1]");
            full.push_back(float(x));
        }
        cells = volume(shape);
        pooled.resize(2*cells);
        if (cropped == native) {
            check(wf_qual_pool(native.data(), full.data(), factor, pooled.data()), "pooling");
        } else {
            // Only complete pooling cells contribute. Keep the upper fringe
            // in the original array for validation on the acquisition grid.
            std::vector<float> block;
            block.reserve(2*volume(cropped));
            for (int channel = 0; channel < 2; ++channel)
                for (int z = 0; z < cropped[0]; ++z)
                    for (int y = 0; y < cropped[1]; ++y) {
                        const auto row = full.begin() + channel*volume(native)
                                       + (z*native[1]+y)*native[2];
                        block.insert(block.end(), row, row+cropped[2]);
                    }
            check(wf_qual_pool(cropped.data(), block.data(), factor, pooled.data()), "pooling");
        }
        for (float& x : full) x *= 255.f;
        nx.assign(cells, 128);
        ny.assign(cells, 128);
        for (int family = 0; family < 2; ++family) {
            std::vector<int> ids;
            for (int i = 0; i < cells; ++i) {
                const int v = pooled[i], h = pooled[i+cells];
                if (v+h >= 40 && (h > v) == family) ids.push_back(i);
            }
            if (ids.empty()) continue;
            const Axes axes;
            std::vector<float> tensors(9*ids.size());
            check(wf_qual_tensors(shape.data(), pooled.data()+family*cells, ids.data(),
                                  int(ids.size()), tensors.data()), "structure tensor");
            for (std::size_t k = 0; k < ids.size(); ++k)
                axes.direction(tensors.data()+9*k, nx[ids[k]], ny[ids[k]]);
        }
    }

    // Sample each raw or fitted segment at intervals <= .25 tracing voxels
    // including both endpoints, on the pooled and original lattices.
    bool valid(const float* p, int family) const {
        const F a = point(p), delta = point(p+3)-a;
        const int n = std::max(1, int(std::ceil(delta.length()/.25f)));
        std::vector<double> points(3*(n+1));
        for (int i = 0; i <= n; ++i) {
            const F q = a + delta * float(double(i)/n);
            points[3*i] = q.x;
            points[3*i+1] = q.y;
            points[3*i+2] = q.z;
        }
        std::vector<float> v(n+1), h(n+1);
        for (int level = 0; level <= 1; ++level) {
            const Dims& dims = level ? native : shape;
            if (level)
                for (auto& x : points) x = float(x)*factor + (factor-1)*.5f;
            for (int f = 0; f < 2; ++f) {
                const void* data = level ? static_cast<const void*>(full.data()+f*volume(native))
                                         : static_cast<const void*>(pooled.data()+f*cells);
                const ::Source source{data, nullptr, 0};
                check(wf_qual_sample(dims.data(), &source, level ? 4 : 1, points.data(), n+1,
                                     f ? h.data() : v.data()), "family validation");
            }
            for (int i = 0; i <= n; ++i)
                if ((family ? h[i] : v[i]) + 1e-4f < (family ? v[i] : h[i])) return false;
        }
        return true;
    }
};

struct Pairs {
    PhysicalGrid grid;
    Vec upper;
    double weight, step;
    QualResult result;

    Pairs(const Geometry& geo, double w, const Array& input)
        : grid{{}, geo.origin, geo.spacing}, weight(w),
          step(*std::min_element(geo.spacing.begin(), geo.spacing.end())) {
        if (!std::isfinite(w) || w < 0)
            throw std::invalid_argument("Qual weight must be finite and nonnegative");
        if (input.shape.size() != 4)
            throw std::invalid_argument("Qual requires [2,Z,Y,X] probabilities");
        for (int i = 0; i < 3; ++i) {
            grid.shape[i] = input.shape[1+i];
            const double lo = grid.origin[i], h = grid.spacing[i];
            upper[i] = lo + (double(input.shape[3-i])-1)*h;
            if (!(h > 0) || !std::isfinite(lo) || !std::isfinite(upper[i]) ||
                lo+h == lo || upper[i]-h == upper[i])
                throw std::invalid_argument("invalid or unresolved Qual physical grid");
        }
    }

    Vec physical(const float* p, int factor) const {
        Vec q;
        for (int i = 0; i < 3; ++i) {
            const double native = double(p[i])*factor + (factor-1)*.5;
            q[i] = grid.origin[i] + grid.spacing[i]*native;
        }
        return q;
    }

    void append(const Stencil& s, double sign) {
        for (const auto& term : s) {
            result.nodes.data.push_back(double(term.index));
            result.coefficients.data.push_back(sign*term.coefficient);
        }
    }

    void segment(Vec a, Vec b) {
        // Clip before sampling. The endpoints returned by the tracer are
        // usually interior but keep the actual physical grid authoritative.
        Vec delta;
        double enter = 0, leave = 1;
        for (int i = 0; i < 3; ++i) {
            delta[i] = b[i]-a[i];
            if (!delta[i]) {
                if (a[i] < grid.origin[i] || a[i] > upper[i]) return;
            } else {
                const double x = (grid.origin[i]-a[i])/delta[i];
                const double y = (upper[i]-a[i])/delta[i];
                enter = std::max(enter, std::min(x,y));
                leave = std::min(leave, std::max(x,y));
            }
        }
        if (enter >= leave) return;
        for (int i = 0; i < 3; ++i) {
            b[i] = std::clamp(a[i]+leave*delta[i], grid.origin[i], upper[i]);
            a[i] = std::clamp(a[i]+enter*delta[i], grid.origin[i], upper[i]);
            delta[i] = b[i]-a[i];
        }
        if (a == b) return;
        const double count = std::ceil(std::hypot(delta[0],delta[1],delta[2])/step);
        if (!std::isfinite(count) || count < 1 || count > max_pairs-result.weights.data.size())
            throw std::length_error("Qual exceeds local constraint row limit");
        for (double& x : delta) x /= count;
        auto left = grid.constraint_stencil(a);
        for (int j = 1; j <= int(count); ++j) {
            Vec p = b;
            if (j < count)
                for (int i = 0; i < 3; ++i) p[i] = a[i]+j*delta[i];
            auto right = grid.constraint_stencil(p);
            if (!left || !right) throw std::runtime_error("Qual endpoint outside grid");
            bool distinct = false;
            for (int k = 0; k < 8; ++k) {
                const auto u = (*left)[k], v = (*right)[k];
                if ((u.coefficient || v.coefficient) &&
                    (u.index != v.index || u.coefficient != v.coefficient)) distinct = true;
            }
            if (!distinct) throw std::runtime_error("Qual constraint below physical grid resolution");
            append(*left, 1.);
            append(*right, -1.);
            result.weights.data.push_back(weight);
            left = right;
        }
    }

    QualResult finish() {
        const auto rows = result.weights.data.size();
        result.nodes.shape = result.coefficients.shape = {rows,16};
        result.nodes.dtype = "<i8";
        result.weights.shape = {rows};
        return std::move(result);
    }
};

class Tracer {
    const Fields& fields;
    Pairs& pairs;
    int family;
    std::vector<float> fitted;

    void piece(const float* p, int n, const ::Source* presence) {
        int samples = 0;
        check(wf_qual_fit(fields.shape.data(), presence, p, n, fitted.data(), 4*max_path,
                          &samples), "spline fit");
        bool valid = samples >= 2;
        for (int i = 1; valid && i < samples; ++i)
            valid = fields.valid(fitted.data()+3*(i-1), family);
        // A fitted spline can cross into the opposite family. Preserve its
        // validated raw support instead of connecting across the gap.
        if (valid) {
            p = fitted.data();
            n = samples;
        }
        ++pairs.result.curves;
        Vec a = pairs.physical(p, fields.factor);
        for (int i = 1; i < n; ++i) {
            const Vec b = pairs.physical(p+3*i, fields.factor);
            pairs.segment(a,b);
            a = b;
        }
    }

    void curve(const float* p, int n, const ::Source* presence) {
        int first = 0;
        for (int i = 1; i <= n; ++i) {
            if (i < n && fields.valid(p+3*(i-1), family)) continue;
            if (i-first >= 2) piece(p+3*first, i-first, presence);
            first = i;
        }
    }

public:
    Tracer(const Fields& f, Pairs& out, int channel) : fields(f), pairs(out), family(channel) {}

    void run() {
        const auto n = fields.cells;
        const auto& shape = fields.shape;
        const auto& pooled = fields.pooled;
        std::vector<U8> presence(n), seeds(n), coverage(3*n);
        std::vector<U16> cent(n);
        for (int i = 0; i < n; ++i) {
            const int own = pooled[family*n+i], other = pooled[(1-family)*n+i];
            if (own >= other) presence[i] = U8(std::min(255, own+other));
        }
        const ::Source src[] = {
            {cent.data(), nullptr, 0}, {presence.data(), nullptr, 0},
            {fields.nx.data(), nullptr, 0}, {fields.ny.data(), nullptr, 0},
            {coverage.data(), nullptr, 0}, {coverage.data()+n, nullptr, 0},
            {coverage.data()+2*n, nullptr, 0}
        };
        check(wf_qual_ridges(shape.data(), src, cent.data(), seeds.data()), "ridges");
        std::vector<int> order;
        for (int i = 0; i < n; ++i)
            if (seeds[i]) order.push_back(i);
        if (order.empty()) return;
        // One global region for a local array. Flat indices break ties in ZYX.
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (seeds[a] != seeds[b]) return seeds[a] > seeds[b];
            if (cent[a] != cent[b]) return cent[a] > cent[b];
            return a < b;
        });
        pairs.result.seeds += order.size();
        const Dims zero{};
        std::vector<float> points(6*max_path), tangents(6*max_path);
        std::vector<I64> offsets(max_path);
        fitted.resize(12*max_path);
        for (int i : order) {
            const Dims seed{i/shape[2]/shape[1], i/shape[2]%shape[1], i%shape[2]};
            int count = 0;
            check(wf_qual_trace(shape.data(), src, seed.data(), seeds[i], points.data(),
                                tangents.data(), offsets.data(), &count), "trace");
            for (int j = 0; j < count; ++j) {
                const float* p = points.data()+3*offsets[j];
                const float* t = tangents.data()+3*offsets[j];
                const int size = int(offsets[j+1]-offsets[j]);
                // Raw traces determine later coverage, independent of fitting.
                check(wf_qual_mark(shape.data(), src, zero.data(), shape.data(), coverage.data(),
                                   p, t, size), "coverage");
                curve(p, size, src+1);
            }
        }
    }
};

} // namespace

QualResult qual_constraints(const Array& probability, const Geometry& geometry, double weight,
                            int downsample) {
    Pairs out(geometry, weight, probability);
    const Fields fields(probability, downsample);
    Tracer(fields, out, 0).run();
    Tracer(fields, out, 1).run();
    return out.finish();
}

} // namespace wf::flow
