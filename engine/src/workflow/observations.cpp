#include "../solvers/field_team.hpp"
#include "wf/arrays.hpp"
#include "arrays_detail.hpp"
#include "wf/observations.hpp"
#include "wf/prediction.hpp"
#include "prepare_detail.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace wf::flow {
namespace {

using FVec = std::array<float, 3>;
using Floats = std::vector<float>;
using Doubles = std::vector<double>;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

void validate(const Geometry& geo, double step) {
    for (std::size_t d = 0; d < 3; ++d) {
        require(std::isfinite(geo.origin[d]), "observation origin must be finite");
        require(std::isfinite(geo.spacing[d]) && geo.spacing[d] > 0,
                "positive finite observation spacing required");
    }
    require(std::isfinite(step) && step > 0, "positive finite sheet_step required");
}

std::size_t size(Shape shape) {
    std::size_t n = 1;
    for (auto dim : shape) {
        require(dim >= 2 && dim <= Doubles().max_size() / 3 / n,
                "observation lattice requires three nontrivial, representable extents");
        n *= dim;
    }
    return n;
}

void finite(const Array& a) {
    require(std::all_of(a.data.begin(), a.data.end(), [](double v) { return std::isfinite(v); }),
            "observation input contains a nonfinite value");
}

Shape scalar_shape(const Array& a) {
    require(a.shape.size() == 3, "observation scalar volume must be ZYX");
    Shape shape{a.shape[0], a.shape[1], a.shape[2]};
    require(a.data.size() == size(shape), "observation data length disagrees with shape");
    finite(a);
    return shape;
}

Shape thin_shape(const Array& a) {
    require(a.shape.size() == 3, "observation scalar volume must be ZYX");
    Shape shape{a.shape[0], a.shape[1], a.shape[2]};
    std::size_t n = 1;
    for (auto dim : shape) {
        require(dim >= 1 && dim <= Doubles().max_size() / 3 / n, "invalid winding tile extent");
        n *= dim;
    }
    require(a.data.size() == n, "observation data length disagrees with shape");
    finite(a);
    return shape;
}

float as_float(double value) {
    require(std::abs(value) <= std::numeric_limits<float>::max(),
            "observation outside FP32 range");
    return static_cast<float>(value);
}

Observations allocate(Shape shape) {
    auto n = size(shape);
    return {Array{{shape[0], shape[1], shape[2], 3}, Doubles(3 * n), "<f4"},
            Array{{shape[0], shape[1], shape[2]}, Doubles(n, 1.e-3f), "<f4"},
            Array{{shape[0], shape[1], shape[2]}, Doubles(n), "|b1"}};
}

std::size_t offset(Shape s, std::size_t z, std::size_t y, std::size_t x) {
    return (z * s[1] + y) * s[2] + x;
}

std::size_t stride(Shape s, std::size_t xyz) {
    return xyz == 0 ? 1 : xyz == 1 ? s[2] : s[1] * s[2];
}

template<class T>
double dot(const T& a, const T& b) {
    return double(a[0]) * b[0] + double(a[1]) * b[1] + double(a[2]) * b[2];
}

Vec cross(Vec a, Vec b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}

double length(Vec v) {
    return std::hypot(v[0], v[1], v[2]);
}

// Trace-normalized symmetric eigensystem. The dominant director is zero if
// there is no distinguished principal direction.
struct Director {
    Vec axis;
    double anisotropy;
    double concentration;
};

Director principal(std::array<double, 6> packed) {
    const double trace = packed[0] + packed[3] + packed[5];
    if (trace <= 0) return {};
    for (double& v : packed) v /= trace;
    const auto [a, b, c, d, e, f] = packed;
    const double q = (a + d + f) / 3;
    const double aa = a - q, dd = d - q, ff = f - q;
    const double p = std::sqrt((aa*aa + dd*dd + ff*ff + 2*(b*b + c*c + e*e)) / 6);
    if (p == 0) return {};
    const double det = aa*dd*ff + 2*b*c*e - aa*e*e - dd*c*c - ff*b*b;
    const double angle = std::acos(std::clamp(det / (2*p*p*p), -1., 1.)) / 3;
    const double high = q + 2*p*std::cos(angle);
    const double low = q + 2*p*std::cos(angle + 2*std::numbers::pi / 3);
    const double mid = 3*q - high - low;
    const Vec u{a-high, b, c}, v{b, d-high, e}, w{c, e, f-high};
    auto axis = cross(u, v);
    for (auto candidate : {cross(u, w), cross(v, w)})
        if (dot(candidate, candidate) > dot(axis, axis)) axis = candidate;
    const double norm = std::sqrt(dot(axis, axis));
    if (norm == 0) return {};
    for (double& value : axis) value /= norm;
    return {axis, (high - mid)*trace / std::max(high*trace, 1.e-12), high};
}

// Correlation in Z, Y, X order. The derivative kernel has the +x sign.
// Phase smoothing replicates the nearest edge. The CT filters operate on
// explicitly padded crops with 40 nodes of halo, beyond their joint radius.
template<class T>
void gaussian_axis(std::vector<T>& values, Shape s, std::size_t axis, int sigma,
                   bool derivative, std::vector<T>& scratch, wf::detail::FieldTeam& team) {
    require(sigma >= 0, "negative Gaussian sigma");
    const int radius = 4 * sigma;
    const auto count = 2 * static_cast<std::size_t>(radius) + 1;
    Doubles kernel(count);
    double total = 0;
    for (std::size_t idx = 0; idx < count; ++idx) {
        const int i = static_cast<int>(idx) - radius;
        const double x = double(i) / sigma;
        total += kernel[idx] = std::exp(-0.5 * x * x);
    }
    for (std::size_t idx = 0; idx < count; ++idx) {
        const int i = static_cast<int>(idx) - radius;
        kernel[idx] = kernel[idx] / total *
                      (derivative ? double(i) / (sigma * sigma) : 1.);
    }
    scratch.assign(values.size(), T{});
    const auto width = static_cast<std::ptrdiff_t>(s[axis]);
    const std::size_t inner = stride(s, 2 - axis);
    const std::size_t line = inner * s[axis];
    team.run(values.size()/line, [&](std::size_t first, std::size_t last) {
      for (std::size_t outer = first*line; outer < last*line; outer += line) {
        auto* dest = scratch.data() + outer;
        const auto* src = values.data() + outer;
        for (std::size_t idx = 0; idx < count; ++idx) {
            const int k = static_cast<int>(idx) - radius;
            const auto coefficient = static_cast<T>(kernel[idx]);
            const auto begin = std::min(line, std::size_t(std::max(0, -k)) * inner);
            const auto end = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, width - std::max(0, k))) * inner;
            const auto delta = k * static_cast<std::ptrdiff_t>(inner);
            for (std::size_t b = 0; b < begin; b += inner)
                for (std::size_t j = 0; j < inner; ++j) dest[b+j] += coefficient * src[j];
            for (std::size_t j = begin; j < end; ++j)
                dest[j] += coefficient * src[static_cast<std::ptrdiff_t>(j) + delta];
            for (std::size_t b = end; b < line; b += inner)
                for (std::size_t j = 0; j < inner; ++j)
                    dest[b+j] += coefficient * src[line-inner+j];
        }
      }
    });
    values.swap(scratch);
}

template<class T>
void gaussian(std::vector<T>& values, Shape shape, int sigma, wf::detail::FieldTeam& team, int derivative = -1) {
    std::vector<T> scratch;
    for (std::size_t axis = 0; axis < 3; ++axis)
        gaussian_axis(values, shape, axis, sigma, derivative == static_cast<int>(axis), scratch, team);
}

// Round each binary16 operation without a compiler-specific half type.
// The significand includes the leading bit. Subnormals use a fixed spacing
// of 2^-24. The tie at 65520 rounds to infinity in round-to-nearest-even.
float round_binary16(float value) {
    require(std::abs(value) < 65520.f, "CT histogram overflow");
    int exponent = 0;
    std::frexp(value, &exponent);
    const int step = std::max(exponent-11, -24);
    return std::ldexp(std::nearbyint(std::ldexp(value, -step)), step);
}

// Keep edges and centres in source precision. Promoting a float32 edge
// can move samples across it. The reference multiplies centres by float32
// counts, so weighted sums use at least float32 even for binary16 input.
template<class T, class Round = std::identity>
double floating_otsu(const Doubles& samples, Round round_input = {}) {
    constexpr std::size_t n = 256;
    const T lo = static_cast<T>(samples.front()), hi = static_cast<T>(samples.back());
    const T span = round_input(hi-lo);
    const T width = round_input(span / n);
    require(width > 0 && std::isfinite(width), "unrepresentable CT histogram");
    std::array<T,n+1> edges;
    std::array<T,n> bins, right_sum;
    std::array<float,n> counts{};
    for (std::size_t i = 0; i < n; ++i)
        edges[i] = round_input(lo + round_input(static_cast<T>(i) * width));
    edges[n] = hi;
    for (std::size_t i = 0; i < n; ++i) {
        require(edges[i] < edges[i+1], "repeated CT histogram edge");
        bins[i] = round_input(round_input(edges[i]+edges[i+1])/2);
        require(std::isfinite(bins[i]), "CT histogram overflow");
    }
    // NumPy estimates the index from the range and then corrects by one
    // bin at an edge. With subnormal spacing this can differ from a direct
    // search of the rounded edges. The last interval includes its upper edge.
    for (double v : samples) {
        const T fraction = round_input(round_input(static_cast<T>(v)-lo) / span);
        std::size_t bin = std::min(n-1, static_cast<std::size_t>(fraction*n));
        if (bin && v < edges[bin]) --bin;
        if (bin+1 < n && v >= edges[bin+1]) ++bin;
        ++counts[bin];
    }
    // Accumulate the upper class from right to left, as in threshold_otsu.
    right_sum.back() = counts.back()*bins.back();
    for (std::size_t i = n-1; i > 0; --i)
        right_sum[i-1] = right_sum[i] + counts[i-1]*bins[i-1];
    T left_sum = 0, best = -1, threshold = lo;
    float left = 0;
    for (std::size_t i = 0; i+1 < n; ++i) {
        left_sum += counts[i]*bins[i];
        left += counts[i];
        const float right = static_cast<float>(samples.size()) - left;
        if (!left || !right) continue;
        const T delta = left_sum/left - right_sum[i+1]/right;
        const T score = (left*right)*(delta*delta);
        require(std::isfinite(score), "CT histogram overflow");
        if (score > best) {
            best = score;
            threshold = bins[i];
        }
    }
    return threshold;
}

// Skipping empty integer gaps preserves the first maximum.
double otsu(Doubles samples, const std::string& dtype) {
    std::sort(samples.begin(), samples.end());
    const auto lo = samples.front(), hi = samples.back();
    if (lo == hi) return lo;
    if (dtype.ends_with("f2")) return floating_otsu<float>(samples, round_binary16);
    if (dtype.ends_with("f4")) return floating_otsu<float>(samples);
    if (dtype.find_first_of("uib") == std::string::npos) return floating_otsu<double>(samples);
    Doubles bins, counts;
    for (double v : samples) {
        if (bins.empty() || bins.back() != v) {
            bins.push_back(v);
            counts.push_back(0);
        }
        ++counts.back();
    }
    double sum = 0;
    for (std::size_t i = 0; i < bins.size(); ++i) sum += counts[i] * bins[i];
    double left_sum = 0, left = 0, best = -1, threshold = lo;
    for (std::size_t i = 0; i + 1 < bins.size(); ++i) {
        left_sum += bins[i] * counts[i];
        left += counts[i];
        const double right = static_cast<double>(samples.size()) - left;
        if (!left || !right) continue;
        const double delta = left_sum / left - (sum - left_sum) / right;
        const double score = left * right * delta * delta;
        require(std::isfinite(score), "CT histogram overflow");
        if (score > best) {
            best = score;
            threshold = bins[i];
        }
    }
    return threshold;
}

double threshold_from_patches(const Array& ct, Shape s) {
    std::array<std::vector<std::size_t>, 3> coordinates;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto count = std::min<std::size_t>(s[axis], 16);
        const auto end = s[axis] - count;
        std::size_t previous = s[axis];
        for (const auto start : {std::size_t(0), end / 2, end}) {
            if (start == previous) continue;
            previous = start;
            for (std::size_t j = 0; j < count; ++j) coordinates[axis].push_back(start + j);
        }
    }
    Doubles samples;
    for (auto z : coordinates[0])
        for (auto y : coordinates[1])
            for (auto x : coordinates[2]) samples.push_back(ct.data[offset(s, z, y, x)]);
    return otsu(std::move(samples), ct.dtype);
}

float sample(const Floats& material, Shape s, Shape pos, const FVec& n, float sign) {
    Shape lo{}, hi{};
    FVec frac{};
    for (std::size_t j = 0; j < 3; ++j) {
        const double at = std::clamp(double(pos[j]) + sign*n[j], 0., double(s[j] - 1));
        lo[j] = static_cast<std::size_t>(at);
        hi[j] = std::min(lo[j] + 1, s[j] - 1);
        frac[j] = static_cast<float>(at - static_cast<double>(lo[j]));
    }
    float value = 0;
    for (unsigned k = 0; k < 8; ++k) {
        const auto p = offset(s, k&4 ? hi[0] : lo[0], k&2 ? hi[1] : lo[1], k&1 ? hi[2] : lo[2]);
        const float w = (k&4 ? frac[0] : 1-frac[0]) * (k&2 ? frac[1] : 1-frac[1])
                      * (k&1 ? frac[2] : 1-frac[2]);
        value += material[p] * w;
    }
    return value;
}

std::vector<FVec> directors(const Floats& material, Shape s, Floats& coherent, wf::detail::FieldTeam& team) {
    std::array<Floats, 6> tensors;
    {
        std::array<Floats, 3> gradients{material, material, material};
        for (std::size_t a = 0; a < 3; ++a) gaussian(gradients[a], s, 1, team, static_cast<int>(a));
        std::size_t k = 0;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = a; b < 3; ++b) {
                auto& product = tensors[k++];
                product.resize(material.size());
                for (std::size_t i = 0; i < product.size(); ++i)
                    product[i] = gradients[a][i] * gradients[b][i];
                gaussian(product, s, 2, team);
            }
    }
    coherent = material;
    gaussian(coherent, s, 2, team);
    std::vector<FVec> normals(material.size());
    team.run(material.size(), [&](std::size_t first, std::size_t last) {
      for (std::size_t i = first; i < last; ++i) {
        if (coherent[i] <= 0.02f) { coherent[i]=0; continue; }
        const auto p = principal({tensors[0][i], tensors[1][i], tensors[2][i],
                                  tensors[3][i], tensors[4][i], tensors[5][i]});
        coherent[i] = coherent[i] > 0.02f && p.anisotropy > 0.3;
        if (coherent[i])
            for (std::size_t d = 0; d < 3; ++d) normals[i][d] = static_cast<float>(p.axis[d]);
      }
    });
    return normals;
}

void classical_tile(const Array& ct, Shape shape, const Geometry& geo, double threshold,
                    Shape start, Shape extent, Observations& out, bool compact=false) {
    // Internal seams need the full support. On the exterior of the CT,
    // the repeated material, gradient and tensor are constant along the
    // outward axis past 4+8 samples. Keep the final filter radius (24) plus one sample for crossings.
    Shape s = extent, pad{};
    for (std::size_t d=0; d<3; ++d) {
        pad[d]=std::min<std::size_t>(40,start[d]+25);
        s[d]+=pad[d]+std::min<std::size_t>(40,shape[d]-start[d]-extent[d]+25);
    }
    wf::detail::FieldTeam team(size(s));
    Floats material(size(s));
    auto source = [&](std::size_t coord, std::size_t axis) {
        const auto halo=pad[axis];
        return std::clamp(start[axis] + coord, halo, shape[axis] - 1 + halo) - halo;
    };
    for (std::size_t z = 0; z < s[0]; ++z)
        for (std::size_t y = 0; y < s[1]; ++y)
            for (std::size_t x = 0; x < s[2]; ++x) {
                const auto idx = offset(shape, source(z, 0), source(y, 1), source(x, 2));
                material[offset(s, z, y, x)] = ct.data[idx] > threshold;
            }
    Floats coherent;
    const auto normal = directors(material, s, coherent, team);
    Floats density(material.size());
    team.run(s[0], [&](std::size_t first, std::size_t last) {
      for (std::size_t z = first; z < last; ++z)
        for (std::size_t y = 0; y < s[1]; ++y)
            for (std::size_t x = 0; x < s[2]; ++x) {
                const auto i = offset(s, z, y, x);
                if (!coherent[i]) continue;
                for (float sign : {-1.f, 1.f}) {
                    const auto v = sample(material, s, {z, y, x}, normal[i], sign);
                    density[i] += 0.25f * std::abs(material[i] - v);
                }
            }
    });
    gaussian(density, s, 6, team);
    gaussian(coherent, s, 6, team);
    for (std::size_t z = 0; z < extent[0]; ++z)
        for (std::size_t y = 0; y < extent[1]; ++y)
            for (std::size_t x = 0; x < extent[2]; ++x) {
                const auto idx = offset(s, z+pad[0], y+pad[1], x+pad[2]);
                if (coherent[idx] <= 0.2f) continue;
                Vec world{};
                for (std::size_t axis = 0; axis < 3; ++axis)
                    world[axis] = normal[idx][2 - axis] / geo.spacing[axis];
                const double norm = length(world);
                const double rate = density[idx] * norm;
                require(std::isfinite(norm) && std::isfinite(rate), "invalid CT sampling scale");
                if (!(norm > 1.e-6 && rate > 1.e-7)) continue;
                const auto dst = compact ? offset(extent,z,y,x) :
                                 offset(shape, start[0]+z, start[1]+y, start[2]+x);
                out.mask.data[dst] = 1;
                // Reuse weights and target as staging for density and signed normals.
                out.weights.data[dst] = as_float(rate);
                for (std::size_t d = 0; d < 3; ++d)
                    out.target.data[dst*3+d] = as_float(world[d] / norm);
            }
}

void orient_classical(Observations& result, Shape s, const Geometry& geo, double step) {
    prep::Summary summary;
    auto raw=[&](std::size_t i) {
        return prep::Record{result.target.data[3*i],result.target.data[3*i+1],
                            result.target.data[3*i+2],result.weights.data[i]};
    };
    for (std::size_t i=0; i<result.mask.data.size(); ++i)
        if (result.mask.data[i]) summary.accumulate(raw(i),s,i,false);
    summary.finish(false);
    bool observed = false;
    for (std::size_t i=0; i<result.mask.data.size(); ++i) {
        if (!result.mask.data[i]) continue;
        auto value=raw(i);
        result.mask.data[i]=summary.project(value,s,i,geo,step,0);
        result.weights.data[i]=value[3];
        std::copy_n(value.begin(),3,result.target.data.begin()+static_cast<std::ptrdiff_t>(3*i));
        observed |= result.mask.data[i]!=0;
    }
    require(observed, "no oriented sheets in observation grid");
}

Observations material_grid(const Array& ct, Shape shape, const Geometry& geo, double threshold) {
    auto out = allocate(shape);
    // Only intermediates are bounded here. The input and returned arrays are resident.
    constexpr std::size_t edge = 64;
    for (std::size_t z = 0; z < shape[0]; z += edge)
        for (std::size_t y = 0; y < shape[1]; y += edge)
            for (std::size_t x = 0; x < shape[2]; x += edge) {
                const Shape extent{std::min(edge, shape[0]-z), std::min(edge, shape[1]-y),
                                   std::min(edge, shape[2]-x)};
                classical_tile(ct, shape, geo, threshold, {z,y,x}, extent, out);
            }
    return out;
}

// A node can only retain support if every source in its 40-voxel halo
// is valid. Clipping the window has the same minimum as nearest padding.
std::vector<std::uint8_t> eroded(Shape shape, const Array& validity) {
    constexpr std::size_t radius = 40;
    std::vector<std::uint8_t> current(validity.data.begin(), validity.data.end()), next(current.size());
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto count = shape[axis], step = stride(shape, 2-axis);
        for (std::size_t base = 0; base < current.size(); base += count*step)
            for (std::size_t k = base; k < base+step; ++k) {
                std::size_t missing = 0;
                for (std::size_t j = 0; j < std::min(radius, count); ++j)
                    missing += !current[k+j*step];
                for (std::size_t j = 0; j < count; ++j) {
                    if (j+radius < count) missing += !current[k+(j+radius)*step];
                    if (j > radius) missing -= !current[k+(j-radius-1)*step];
                    next[k+j*step] = !missing;
                }
            }
        current.swap(next);
    }
    return current;
}

void erode_support(Observations& out, Shape shape, const Array& validity) {
    const auto current=eroded(shape,validity);
    for (std::size_t i = 0; i < current.size(); ++i)
        if (!current[i]) {
            out.mask.data[i] = 0;
            out.weights.data[i] = 1.e-3f;
            std::fill_n(out.target.data.begin()+static_cast<std::ptrdiff_t>(3*i), 3, 0.);
        }
}

// Aligned winding tiles. Keep the unfiltered derivative for field targets.
// Only the local orientation decision uses the Gaussian-smoothed derivative.
float feather_at(Shape at, Shape shape, Shape lo={}) {
    double w = 1;
    for (std::size_t d = 0; d < 3; ++d) {
        const auto local = at[d] - lo[d];
        const double span = std::clamp(static_cast<double>(shape[d]) / 4., 1., 16.);
        const double edge = 0.5 + static_cast<double>(std::min(local, shape[d] - 1 - local));
        w *= std::clamp(edge / span, 1.e-3, 1.);
    }
    return static_cast<float>(w);
}

struct Tile {
    Shape lo, shape;
    const Array& phase;
    std::vector<FVec> normals;
    std::vector<Vec> gradients;
    Floats probability;
    const Array* stored_feather = nullptr;

    std::size_t index(Shape at) const {
        return offset(shape, at[0]-lo[0], at[1]-lo[1], at[2]-lo[2]);
    }

    float feather(Shape at) const {
        return stored_feather ? static_cast<float>(stored_feather->data[index(at)])
                              : feather_at(at,shape,lo);
    }
};

Tile align(const WindingTile& tile, Shape output, const Geometry& geo, Doubles* scores=nullptr) {
    const auto& phase = tile.phase;
    const auto& normal = tile.normal;
    const auto& probability = tile.probability;
    // A cropped reduced tile may be one node thick; the others need neighbours.
    const auto shape = tile.gradient ? thin_shape(phase) : scalar_shape(phase);
    const auto count = phase.data.size();
    for (std::size_t d = 0; d < 3; ++d)
        require(shape[d] <= output[d] && tile.offset_zyx[d] <= output[d] - shape[d],
                "winding tile is outside the output lattice");
    require(probability.shape == phase.shape && probability.data.size() == count,
            "winding probability shape mismatch");
    auto vector_shape = phase.shape;
    vector_shape.push_back(3);
    require(normal.shape == vector_shape && normal.data.size() == count * 3,
            "winding normals must be ZYX by XYZ");
    finite(normal);

    Tile out{tile.offset_zyx, shape, phase, std::vector<FVec>(count),
             std::vector<Vec>(count), Floats(count)};
    for (std::size_t i = 0; i < count; ++i) {
        const double p = probability.data[i];
        require(p >= -1.e-6 && p <= 1 + 1.e-6, "winding probability outside [0,1]");
        out.probability[i] = static_cast<float>(std::clamp(p, 0., 1.));
    }
    if (tile.feather) {
        require(tile.feather->data.size() == count, "winding feather shape mismatch");
        for (const double w : tile.feather->data)
            require(std::isfinite(w) && w >= 0, "invalid winding feather");
        out.stored_feather = tile.feather;
    }
    if (tile.gradient) {
        // Reduced tiles carry oriented normals and the unsmoothed gradient.
        require(tile.gradient->data.size() == count * 3, "winding gradient shape mismatch");
        for (std::size_t i = 0; i < count; ++i) {
            const Vec raw{normal.data[3*i], normal.data[3*i+1], normal.data[3*i+2]};
            const double length_n = length(raw);
            require(std::isfinite(length_n), "winding normal overflow");
            for (std::size_t d = 0; d < 3; ++d) {
                out.gradients[i][d] = tile.gradient->data[3*i+d];
                require(std::isfinite(out.gradients[i][d]), "winding gradient overflow");
                if (length_n > 1.e-8) out.normals[i][d] = static_cast<float>(raw[d] / length_n);
            }
        }
        return out;
    }
    Doubles smooth(count), score(count);
    for (std::size_t d = 0; d < 3; ++d) {
        const auto delta = stride(shape, d);
        const auto width = shape[2-d];
        for (std::size_t i = 0; i < count; ++i) {
            const auto j = i / delta % width;
            const auto prev = j ? i - delta : i;
            const auto next = j+1 < width ? i + delta : i;
            const double spacing = (i == prev || i == next ? 1. : 2.) * geo.spacing[d];
            smooth[i] = (phase.data[next] - phase.data[prev]) / spacing;
            require(std::isfinite(smooth[i]) && std::isfinite(spacing),
                    "winding gradient overflow");
            out.gradients[i][d] = smooth[i];
        }
        wf::detail::FieldTeam team(smooth.size());
        gaussian(smooth, shape, 1, team);
        for (std::size_t i = 0; i < count; ++i)
            score[i] += normal.data[3*i+d] * smooth[i];
    }
    double fallback = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const Vec raw{normal.data[3*i], normal.data[3*i+1], normal.data[3*i+2]};
        const double length_n = length(raw);
        require(std::isfinite(length_n), "winding normal overflow");
        if (length_n <= 1.e-8) {
            score[i] = 0;
            continue;
        }
        for (std::size_t d = 0; d < 3; ++d)
            out.normals[i][d] = static_cast<float>(raw[d] / length_n);
        score[i] /= length_n;
        require(std::isfinite(score[i]), "winding orientation overflow");
        fallback += std::max<double>(out.probability[i], 1.e-3) * score[i];
    }
    if (scores) {
        *scores=std::move(score);
        return out;
    }
    require(std::isfinite(fallback), "winding sign overflow");
    for (std::size_t i = 0; i < count; ++i) {
        const double direction = std::abs(score[i]) > 1.e-6 ? score[i] : fallback;
        if (direction < 0)
            for (float& value : out.normals[i]) value = -value;
    }
    return out;
}

template<class Visit>
void visit(Shape lo, Shape end, Visit take) {
    for (std::size_t z = lo[0]; z < end[0]; ++z)
        for (std::size_t y = lo[1]; y < end[1]; ++y)
            for (std::size_t x = lo[2]; x < end[2]; ++x) take(Shape{z,y,x});
}

// Agreement in direction and in centred phase. A constant phase offset in
// either input does not influence the score. A one-node overlap has no volume.
double coupling(const Tile& a, const Tile& b, bool robust) {
    Shape lo{}, end{};
    for (std::size_t d = 0; d < 3; ++d) {
        lo[d] = std::max(a.lo[d], b.lo[d]);
        end[d] = std::min(a.lo[d] + a.shape[d], b.lo[d] + b.shape[d]);
        if (end[d] <= lo[d] + 1) return 0;
    }
    auto overlap = [&](const auto& accumulate) {
        visit(lo, end, [&](Shape at) {
            const auto i = a.index(at), j = b.index(at);
            double w = double(a.feather(at)) * b.feather(at)
                     * a.probability[i] * b.probability[j];
            if (robust) w *= prep::robust_weight(a.probability[i], b.probability[j]);
            if (w > 0) accumulate(i, j, w);
        });
    };
    prep::Moments moments;
    overlap([&](std::size_t i,std::size_t j,double w) {
        const auto& u=a.normals[i];
        const auto& v=b.normals[j];
        moments.add({u[0],u[1],u[2],0,0,0,0,a.phase.data[i]},
                    {v[0],v[1],v[2],0,0,0,0,b.phase.data[j]},w);
    });
    if (!moments.centre()) return 0;
    overlap([&](std::size_t i,std::size_t j,double w) {
        moments.covariance(a.phase.data[i],b.phase.data[j],w);
    });
    return moments.score();
}

// Robust synchronisation also ties confident tiles to the outward direction
// of the scroll in XY, which orients components without shared overlaps.
std::vector<int> synchronize(const std::vector<Tile>& tiles, bool robust) {
    const auto n = tiles.size();
    std::vector<prep::Edge> edges;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i+1; j < n; ++j)
            if (const double w = coupling(tiles[i], tiles[j], robust); w != 0)
                edges.push_back({i,j,w});
    if (!robust) return prep::sync_tiles(n,std::move(edges));
    std::vector<prep::Radial> radial(n);
    for (std::size_t t = 0; t < n; ++t) {
        const auto& tile = tiles[t];
        Shape end{};
        for (std::size_t d = 0; d < 3; ++d) end[d] = tile.lo[d] + tile.shape[d];
        visit(tile.lo, end, [&](Shape at) {
            const auto i = tile.index(at);
            const double p = tile.probability[i];
            if (p < 0.2) return;
            const auto& u = tile.normals[i];
            radial[t].add(double(at[2]), double(at[1]), u[0], u[1], double(tile.feather(at)) * p * p);
        });
    }
    const auto outward = prep::outward_coherence(radial);
    return prep::sync_tiles(n,std::move(edges),outward);
}

} // namespace

namespace prep {
void Moments::add(const Record& a,const Record& b,double w) {
    const double magnitude=std::sqrt(dot(a,a)*dot(b,b));
    if (magnitude>0) alignment+=w*dot(a,b)/magnitude;
    avg_a+=w*a[7];
    avg_b+=w*b[7];
    mass+=w;
}

bool Moments::centre() {
    if (mass<=1.e-6) return false;
    avg_a/=mass;
    avg_b/=mass;
    return true;
}

void Moments::covariance(double a,double b,double w) {
    const double da=a-avg_a,db=b-avg_b;
    va+=w*da*da;
    vb+=w*db*db;
    cov+=w*da*db;
}

double Moments::score() const {
    require(std::isfinite(va) && std::isfinite(vb) && std::isfinite(cov),
            "winding phase covariance overflow");
    double result=alignment;
    if (va>1.e-4*mass && vb>1.e-4*mass)
        result=(result+mass*(cov/std::sqrt(va))/std::sqrt(vb))*0.5;
    require(std::isfinite(result),"winding tile agreement overflow");
    return result;
}

double feather(Shape at,Shape shape,Shape lo) { return feather_at(at,shape,lo); }

void cache_tile(const WindingTile& input,const Geometry& geo,const WriteRecord& write) {
    const auto shape=input.gradient ? thin_shape(input.phase) : scalar_shape(input.phase);
    const auto tile=align(input,shape,geo);
    for (std::size_t i=0;i<input.phase.data.size();++i) {
        const auto& n=tile.normals[i];
        const auto& g=tile.gradients[i];
        write({n[0],n[1],n[2],tile.probability[i],g[0],g[1],g[2],tile.phase.data[i]});
    }
}

double robust_weight(double pa,double pb) {
    if (!(pa>=0.2 && pb>=0.2)) return 0;
    return pa*pb;
}

void Radial::add(double px,double py,double vx,double vy,double w) {
    if (!(w>0)) return;
    weight+=w;
    x+=w*px;
    y+=w*py;
    nx+=w*vx;
    ny+=w*vy;
    magnitude+=w*std::hypot(vx,vy);
}

std::vector<double> outward_coherence(std::span<const Radial> tiles) {
    double mass=0,cx=0,cy=0;
    for (const auto& t:tiles) {
        mass+=t.weight;
        cx+=t.x;
        cy+=t.y;
    }
    std::vector<double> result(tiles.size());
    if (!(mass>0)) return result;
    cx/=mass;
    cy/=mass;
    for (std::size_t i=0;i<tiles.size();++i) {
        const auto& t=tiles[i];
        if (!(t.weight>0) || !(t.magnitude>0)) continue;
        const double rx=t.x/t.weight-cx,ry=t.y/t.weight-cy,r=std::hypot(rx,ry);
        // A tile on the centroid axis has no outward direction.
        if (!(r>1.e-6*(1+std::hypot(cx,cy)))) continue;
        result[i]=std::clamp((t.nx*rx+t.ny*ry)/(r*t.magnitude),-1.,1.);
        require(std::isfinite(result[i]),"winding outward coherence overflow");
    }
    return result;
}

// Maximal spanning forest and spectral rounding use the original manifest
// order, regardless of the order in which tile archives were decoded.
std::vector<int> sync_tiles(std::size_t n,std::vector<Edge> edges,std::span<const double> outward) {
    if (!outward.empty()) {
        require(outward.size()==n,"winding outward coherence count mismatch");
        std::vector<double> magnitudes;
        magnitudes.reserve(edges.size());
        for (const auto& e:edges) magnitudes.push_back(std::abs(e.weight));
        double scale=1;
        if (!magnitudes.empty()) {
            const auto middle=magnitudes.begin()+std::ptrdiff_t(magnitudes.size()/2);
            std::nth_element(magnitudes.begin(),middle,magnitudes.end());
            if (*middle>0) scale=*middle;
        }
        for (std::size_t i=0;i<n;++i)
            if (std::abs(outward[i])>=0.6) edges.push_back({i,n,0.05*scale*outward[i]});
        auto signs=sync_tiles(n+1,std::move(edges));
        signs.pop_back();
        return signs;
    }
    std::stable_sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
        return std::abs(a.weight) > std::abs(b.weight);
    });
    std::vector<std::size_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](std::size_t node) {
        while (parent[node] != node) {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        return node;
    };
    std::vector<std::vector<std::pair<std::size_t,int>>> tree(n);
    for (const auto& [i,j,w] : edges) {
        const auto x = find(i), y = find(j);
        if (x == y) continue;
        parent[y] = x;
        const int relative = w > 0 ? 1 : -1;
        tree[i].emplace_back(j, relative);
        tree[j].emplace_back(i, relative);
    }
    std::vector<int> signs(n);
    std::vector<std::vector<Edge>> groups(n);
    for (const auto& edge : edges) groups[find(edge.i)].push_back(edge);
    Doubles inv(n), v(n), work(n);
    std::vector<int> alternative(n);
    for (std::size_t root = 0; root < n; ++root) {
        if (signs[root]) continue;
        signs[root] = 1;
        std::vector<std::size_t> nodes{root};
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            const auto i = nodes[k];
            for (const auto& [j, rel] : tree[i]) {
                if (signs[j]) continue;
                signs[j] = rel * signs[i];
                nodes.push_back(j);
            }
        }
        const auto& group = groups[find(root)];
        bool consistent = true;
        for (auto [i,j,w] : group) {
            inv[i] += std::abs(w);
            inv[j] += std::abs(w);
            if (signs[i]*signs[j]*w < 0) consistent = false;
        }
        if (consistent) continue;
        std::sort(nodes.begin(), nodes.end());
        for (auto i : nodes) {
            inv[i] = 1 / std::sqrt(std::max(inv[i], 1.e-12));
            v[i] = signs[i] / std::sqrt(double(nodes.size()));
        }
        for (int iteration = 0; iteration < 64; ++iteration) {
            for (auto i : nodes) work[i] = v[i];
            for (auto [i,j,w] : group) {
                const double a = w*inv[i]*inv[j];
                work[i] += a * v[j];
                work[j] += a * v[i];
            }
            double norm = 0;
            for (auto i : nodes) norm += work[i]*work[i];
            norm = std::sqrt(norm);
            if (norm < 1.e-15) break;
            for (auto i : nodes) v[i] = work[i] / norm;
        }
        for (auto i : nodes) alternative[i] = v[i] >= 0 ? 1 : -1;
        double delta = 0;
        for (auto [i,j,w] : group)
            delta += w * (alternative[i]*alternative[j] - signs[i]*signs[j]);
        if (delta > 0)
            for (auto i : nodes) signs[i] = alternative[i];
        while (true) {
            for (auto i : nodes) work[i] = 0;
            for (auto [i,j,w] : group) {
                work[i] += w * signs[j];
                work[j] += w * signs[i];
            }
            auto best = root;
            for (auto i : nodes)
                if (work[i]*signs[i] < work[best]*signs[best]) best = i;
            if (-2 * signs[best]*work[best] <= 1.e-12) break;
            signs[best] *= -1;
        }
        if (signs[root] < 0)
            for (auto i : nodes) signs[i] *= -1;
    }
    return signs;
}

} // namespace prep

namespace {
Observations assemble(const std::vector<Tile>& tiles, const std::vector<int>& signs,
                      Shape shape, double step, bool confidence_weights,
                      double unobserved_weight = 1.e-3f,
                      Array* out_probability = nullptr) {
    const auto count = size(shape);
    auto out = allocate(shape);
    Doubles summed(count), raw_mags(count);
    std::fill(out.weights.data.begin(), out.weights.data.end(), 0.);
    if (out_probability) {
        out_probability->shape = {shape[0], shape[1], shape[2]};
        out_probability->dtype = "<f4";
        out_probability->data.assign(count, 0.0);
    }
    for (std::size_t t = 0; t < tiles.size(); ++t) {
        const auto& tile = tiles[t];
        Shape end{};
        for (std::size_t d = 0; d < 3; ++d) end[d] = tile.lo[d] + tile.shape[d];
        visit(tile.lo, end, [&](Shape at) {
            const auto i = tile.index(at), dst = offset(shape, at[0], at[1], at[2]);
            const auto& g = tile.gradients[i];
            const auto& n = tile.normals[i];
            const double p = tile.probability[i], w = tile.feather(at);
            const double projected = std::max(0., g[0]*n[0] + g[1]*n[1] + g[2]*n[2]);
            for (std::size_t d = 0; d < 3; ++d)
                out.target.data[3*dst+d] += signs[t]*w*((1-p)*g[d] + p*projected*n[d]);
            out.weights.data[dst] += w*p;
            raw_mags[dst] += w * length(g);
            summed[dst] += w;
        });
    }
    bool any = false;
    for (std::size_t i = 0; i < count; ++i) {
        require(summed[i] > 1.e-12, "winding tiles do not cover the requested lattice");
        const float probability = as_float(out.weights.data[i] / summed[i]);
        if (out_probability) out_probability->data[i] = static_cast<double>(probability);
        const double raw_mag = as_float(raw_mags[i] / summed[i]);
        Vec g{};
        for (std::size_t d = 0; d < 3; ++d) g[d] = as_float(out.target.data[3*i+d] / summed[i]);
        const double mag = length(g);
        const bool valid = probability >= 0.2f && mag > 1.e-7;
        out.mask.data[i] = valid;
        double node_weight = valid ? 1. : unobserved_weight;
        if (valid && confidence_weights) {
            const double qp = std::pow(std::clamp((double(probability) - 0.2) / 0.8, 0., 1.), 1.5);
            const double qcoh = raw_mag > 1.e-12 ? std::clamp(mag / raw_mag, 0., 1.) : 0.;
            node_weight = 0.05 + 0.95 * qp * qcoh;
        }
        out.weights.data[i] = as_float(node_weight);
        for (std::size_t d = 0; d < 3; ++d) {
            // The scientific CLI rounds normals and density separately before
            // multiplying them in its tile-sync orientation path.
            const float value = valid ? as_float(g[d] / mag) * as_float(mag) : 0;
            out.target.data[3*i+d] = as_float(step * value);
        }
        any |= valid;
    }
    require(any, "no supported winding-surface observations");
    return out;
}

} // namespace

namespace prep {
double threshold(std::vector<double> samples, const std::string& dtype) {
    require(!samples.empty() && std::all_of(samples.begin(),samples.end(),
                [](double x){return std::isfinite(x);}),"invalid threshold sample");
    return otsu(std::move(samples),dtype);
}

Records material(const Array& source,const Array& validity,Shape start,Shape extent,
                 const Geometry& geo,double cut,bool presence) {
    const auto shape=scalar_shape(source);
    if (presence) {
        for (auto x:source.data) require(x>=0 && x<=1,"invalid presence sample");
    }
    std::vector<std::uint8_t> keep;
    if (!validity.shape.empty()) {
        require(validity.dtype.ends_with("b1") && scalar_shape(validity)==shape,
                "expected matching boolean validity");
        for (auto x:validity.data) require(x==0 || x==1,"invalid validity sample");
        keep=eroded(shape,validity);
    }
    const auto count=extent[0]*extent[1]*extent[2];
    Observations out;
    out.mask.data.resize(count);
    out.target.data.resize(3*count);
    out.weights.data.resize(count);
    classical_tile(source,shape,geo,cut,start,extent,out,true);
    Records values(count);
    for (std::size_t i=0;i<count;++i) {
        if (!out.mask.data[i]) continue;
        if (!keep.empty() && !keep[offset(shape,start[0]+i/(extent[1]*extent[2]),
                start[1]+i/extent[2]%extent[1],start[2]+i%extent[2])]) continue;
        values[i]={out.target.data[3*i],out.target.data[3*i+1],
                   out.target.data[3*i+2],out.weights.data[i]};
    }
    return values;
}

Records winding_core(const Array& probability,const Array& normal,const Array& phase,
                     Shape start,Shape extent,const Geometry& geo) {
    const auto shape=scalar_shape(phase);
    Doubles scores;
    const auto tile=align({probability,normal,phase,{}},shape,geo,&scores);
    Records raw;
    raw.reserve(extent[0]*extent[1]*extent[2]);
    Shape end;
    for (std::size_t d=0;d<3;++d) end[d]=start[d]+extent[d];
    visit(start,end,[&](Shape at) {
        const auto i=tile.index(at);
        const auto& n=tile.normals[i];
        const auto& g=tile.gradients[i];
        raw.push_back({n[0],n[1],n[2],tile.probability[i],g[0],g[1],g[2],scores[i]});
    });
    return raw;
}

// Reduce in global C order for identical floating-point decisions at
// orientation thresholds, including winding's low-confidence fallback.
void Summary::accumulate(const Record& r,Shape s,std::size_t i,bool winding) {
    if (winding) {
        fallback+=std::max(r[3],1.e-3)*r[7];
    } else if (r[3]>0) {
        ++count;
        std::size_t k=0;
        for (std::size_t a=0;a<3;++a) {
            centre[a]+=static_cast<double>((i/stride(s,a))%s[2-a]);
            for (std::size_t b=a;b<3;++b) matrix[k++]+=r[a]*r[b];
        }
    }
}

void Summary::finish(bool winding) {
    if (winding) {
        require(std::isfinite(fallback),"winding sign overflow");
        return;
    }
    require(count!=0,"no supported sheets in observation grid");
    for (double& c:centre) c/=static_cast<double>(count);
    auto director=principal(matrix);
    axis=director.axis;
    concentration=director.concentration;
    auto peak=std::max_element(axis.begin(),axis.end(),[](double x,double y){
        return std::abs(x)<std::abs(y);
    });
    if (*peak<0) for (double& component:axis) component=-component;
}

bool Summary::project(Record& r,Shape s,std::size_t i,const Geometry& geo,double step,int sign,
                      bool confidence_weights,double unobserved_weight) const {
    bool valid=false;
    if (sign) {
        Vec g{};
        double probability=0, raw_mag=0;
        if (sign==mosaic) {
            require(r[4]>1.e-12,"uncovered winding node");
            probability=as_float(r[3]/r[4]);
            raw_mag=as_float(r[5]/r[4]);
            for (std::size_t d=0;d<3;++d) g[d]=as_float(r[d]/r[4]);
        } else {
            const double direction=std::abs(r[7])>1.e-6 ? r[7] : fallback;
            if (direction<0) for(std::size_t d=0;d<3;++d) r[d]=-r[d];
            const Shape at{i/(s[1]*s[2]),i/s[2]%s[1],i%s[2]};
            const double p=r[3], w=feather_at(at,s);
            const double projected=std::max(0.,r[4]*r[0]+r[5]*r[1]+r[6]*r[2]);
            for (std::size_t d=0;d<3;++d)
                g[d]=as_float(sign*w*((1-p)*r[4+d]+p*projected*r[d])/w);
            probability=as_float(w*p/w);
            raw_mag=as_float(w*length({r[4],r[5],r[6]})/w);
        }
        const double mag=length(g);
        valid=probability>=0.2f && mag>1.e-7;
        for (std::size_t d=0;d<3;++d) {
            const float value=valid ? as_float(g[d]/mag)*as_float(mag) : 0;
            r[d]=as_float(step*value);
        }
        double node_weight = valid ? 1. : unobserved_weight;
        if (valid && confidence_weights) {
            const double qp = std::pow(std::clamp((probability - 0.2) / 0.8, 0., 1.), 1.5);
            const double qcoh = raw_mag > 1.e-12 ? std::clamp(mag / raw_mag, 0., 1.) : 0.;
            node_weight = 0.05 + 0.95 * qp * qcoh;
        }
        r[3]=as_float(node_weight);
        return valid;
    } else {
        Vec direction=axis;
        if (concentration<=0.65) {
            direction[0]=(double(i%s[2])-centre[0])*geo.spacing[0];
            direction[1]=(double((i/s[2])%s[1])-centre[1])*geo.spacing[1];
            direction[2]=0;
            const double mag=std::max(length(direction),1.e-12);
            for (double& component:direction) component/=mag;
        }
        double score=0;
        for (std::size_t d=0;d<3;++d) score+=r[d]*direction[d];
        valid=r[3]>0 && std::abs(score)>0.15;
        const double scale=valid ? std::copysign(step*r[3],score) : 0;
        for (std::size_t d=0;d<3;++d) r[d]=as_float(scale*r[d]);
    }
    r[3]=valid ? 1 : as_float(unobserved_weight);
    return valid;
}

} // namespace prep

double classical_threshold(const Array& ct) {
    return threshold_from_patches(ct, scalar_shape(ct));
}

Observations classical(const Array& ct, const Geometry& geo, double step, double threshold) {
    validate(geo, step);
    const auto shape = scalar_shape(ct);
    require(std::isfinite(threshold), "finite CT threshold required");
    const auto [min, max] = std::minmax_element(ct.data.begin(), ct.data.end());
    require(*min <= threshold && *max > threshold, "no supported sheets in CT");
    auto out = material_grid(ct, shape, geo, threshold);
    orient_classical(out, shape, geo, step);
    return out;
}

Observations classical(const Array& ct, const Geometry& geo, double step) {
    return classical(ct, geo, step, classical_threshold(ct));
}

Observations from_presence(const Array& probability, const Geometry& geo,
                           double step, const Array& validity) {
    validate(geo, step);
    const auto shape = scalar_shape(probability);
    const auto [min, max] = std::minmax_element(probability.data.begin(), probability.data.end());
    require(*min >= 0 && *max <= 1, "invalid surface presence");
    require(*min < 0.5 && *max >= 0.5, "no material boundary in surface presence");
    const bool masked = !validity.shape.empty() || !validity.data.empty();
    if (masked) {
        require(validity.dtype.ends_with("b1") && scalar_shape(validity) == shape,
                "expected matching boolean validity");
        for (double v : validity.data) require(v == 0 || v == 1, "invalid presence mask");
        require(std::any_of(validity.data.begin(), validity.data.end(), [](double v) { return v == 1; }),
                "no valid presence samples");
    }
    // Historical density_normals thresholds rint(p*255) > 127. At the
    // halfway tie rint(127.5) is 128. Reuse the strict comparison kernel.
    // Masked sources cannot affect a retained node after the halo erosion.
    auto out = material_grid(probability, shape, geo, std::nextafter(0.5, 0.0));
    if (masked) erode_support(out, shape, validity);
    orient_classical(out, shape, geo, step);
    return out;
}

Observations orient_maps(Observations raw, const Geometry& geo, double step) {
    validate(geo, step);
    const auto shape = scalar_shape(raw.mask);
    require(scalar_shape(raw.weights) == shape, "density shape mismatch");
    auto dims = raw.mask.shape;
    dims.push_back(3);
    require(raw.target.shape == dims && raw.target.data.size() == 3 * raw.mask.data.size(),
            "normal shape mismatch");
    finite(raw.target);
    for (std::size_t i = 0; i < raw.mask.data.size(); ++i) {
        require(raw.mask.data[i] == 0 || raw.mask.data[i] == 1, "expected binary support");
        if (raw.mask.data[i]) {
            require(raw.weights.data[i] > 0, "positive supported density required");
        } else {
            std::fill_n(raw.target.data.begin() + static_cast<std::ptrdiff_t>(3*i), 3, 0.);
            raw.weights.data[i] = 1.e-3f;
        }
    }
    orient_classical(raw, shape, geo, step);
    return raw;
}

Observations lasagna(const Array& grad_mag, const Array& nx, const Array& ny, const Array& cos,
                     const Array& validity, const Geometry& geo, double step, double encode_scale,
                     double grad_mag_factor) {
    validate(geo, step);
    const auto shape = scalar_shape(grad_mag);
    auto maps = decode_lasagna(grad_mag, nx, ny, cos, validity, geo, encode_scale, grad_mag_factor);
    Observations out{std::move(maps.normals), std::move(maps.density), std::move(maps.support)};
    for (std::size_t i = 0; i < out.mask.data.size(); ++i)
        if (!out.mask.data[i]) out.weights.data[i] = 1.e-3f;
    orient_classical(out, shape, geo, step);
    return out;
}

Observations winding(const Array& probability, const Array& normal, const Array& phase,
                     const Geometry& geo, double step, int sign, bool confidence_weights,
                     double unobserved_weight, Array* out_probability) {
    validate(geo, step);
    require(unobserved_weight > 0 && unobserved_weight <= 1, "unobserved weight must be in (0,1]");
    require(sign == 1 || sign == -1, "winding sign must be +1 or -1");
    const auto shape = scalar_shape(phase);
    std::vector<Tile> tiles;
    tiles.push_back(align({probability, normal, phase, {}}, shape, geo));
    return assemble(tiles, {sign}, shape, step, confidence_weights, unobserved_weight, out_probability);
}

Observations winding_tiles(std::span<const WindingTile> input, Shape shape, const Geometry& geo,
                           double step, std::vector<int>* signs, bool confidence_weights,
                           bool robust_sync, double unobserved_weight,
                           Array* out_probability) {
    validate(geo, step);
    require(unobserved_weight > 0 && unobserved_weight <= 1, "unobserved weight must be in (0,1]");
    size(shape);
    require(!input.empty(), "winding tiles required");
    std::vector<Tile> tiles;
    tiles.reserve(input.size());
    bool global = true;
    std::vector<int> given;
    for (const auto& tile : input) {
        tiles.push_back(align(tile, shape, geo));
        require(tile.sign == 0 || tile.sign == 1 || tile.sign == -1, "winding sign must be +1 or -1");
        global = global && tile.sign != 0;
        given.push_back(tile.sign);
    }
    auto synced = global ? std::move(given) : synchronize(tiles, robust_sync);
    auto out = assemble(tiles, synced, shape, step, confidence_weights, unobserved_weight, out_probability);
    if (signs) *signs = std::move(synced);
    return out;
}

void inpaint_target(Observations& obs, std::size_t passes) {
    if (!passes) return;
    require(passes <= 64, "inpaint_target passes must be in [0, 64]");
    const auto shape = scalar_shape(obs.mask);
    const std::size_t nz = shape[0], ny = shape[1], nx = shape[2];
    const std::size_t plane = ny * nx, nodes = nz * plane;
    require(obs.target.shape == std::vector<std::size_t>{nz, ny, nx, 3} &&
            obs.target.data.size() == nodes * 3, "inpaint_target shape mismatch");
    std::vector<unsigned char> valid(nodes, 0), valid_next(nodes, 0);
    for (std::size_t i = 0; i < nodes; ++i) {
        const double m = obs.mask.data[i];
        require(m == 0. || m == 1., "inpaint_target mask must be binary");
        valid[i] = (m != 0.) ? 1 : 0;
    }
    std::vector<double> cur = obs.target.data, next(nodes * 3, 0.);
    for (std::size_t pass = 0; pass < passes; ++pass) {
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                const std::size_t rb = z * plane + y * nx;
                for (std::size_t x = 0; x < nx; ++x) {
                    const std::size_t i = rb + x;
                    if (obs.mask.data[i] != 0.) {
                        next[3*i] = cur[3*i];
                        next[3*i+1] = cur[3*i+1];
                        next[3*i+2] = cur[3*i+2];
                        valid_next[i] = 1;
                        continue;
                    }
                    double s0 = 0., s1 = 0., s2 = 0.;
                    int cnt = 0;
                    auto acc = [&](std::size_t j) {
                        if (valid[j]) {
                            s0 += cur[3*j]; s1 += cur[3*j+1]; s2 += cur[3*j+2];
                            ++cnt;
                        }
                    };
                    if (x > 0) acc(i - 1);
                    if (x + 1 < nx) acc(i + 1);
                    if (y > 0) acc(i - nx);
                    if (y + 1 < ny) acc(i + nx);
                    if (z > 0) acc(i - plane);
                    if (z + 1 < nz) acc(i + plane);
                    if (cnt > 0) {
                        const double inv = 1. / double(cnt);
                        next[3*i] = s0 * inv;
                        next[3*i+1] = s1 * inv;
                        next[3*i+2] = s2 * inv;
                        valid_next[i] = 1;
                    } else {
                        next[3*i] = 0.; next[3*i+1] = 0.; next[3*i+2] = 0.;
                        valid_next[i] = 0;
                    }
                }
            }
        }
        cur.swap(next);
        valid.swap(valid_next);
    }
    obs.target.data = std::move(cur);
}

void validate_ct_pitch_options(const CtPitchOptions& o) {
    auto fin = [](double v) { return std::isfinite(v); };
    require(fin(o.min_pitch_um) && fin(o.max_pitch_um) && fin(o.window_um) &&
            fin(o.probe_spacing_um) && fin(o.min_prominence) && fin(o.min_coherence) &&
            fin(o.min_obs_fraction) && fin(o.min_scale) && fin(o.max_scale) &&
            fin(o.prior_weight), "ct_pitch options must be finite");
    require(o.min_pitch_um > 0.0, "ct_pitch min_pitch_um must be positive");
    require(o.max_pitch_um > o.min_pitch_um, "ct_pitch max_pitch_um must exceed min_pitch_um");
    require(o.window_um >= 2.0 * o.max_pitch_um, "ct_pitch window_um must be at least 2 * max_pitch_um");
    require(o.probe_spacing_um > 0.0, "ct_pitch probe_spacing_um must be positive");
    require(o.min_prominence > 0.0 && o.min_prominence <= 1.0, "ct_pitch min_prominence must be in (0, 1]");
    require(o.min_coherence > 0.0 && o.min_coherence <= 1.0, "ct_pitch min_coherence must be in (0, 1]");
    require(o.min_obs_fraction > 0.0 && o.min_obs_fraction <= 1.0, "ct_pitch min_obs_fraction must be in (0, 1]");
    require(o.min_scale > 0.0 && o.min_scale <= 1.0 && o.max_scale >= 1.0 && o.max_scale >= o.min_scale,
            "ct_pitch requires 0 < min_scale <= 1 <= max_scale");
    require(o.smooth_passes <= 64, "ct_pitch smooth_passes must be in [0, 64]");
    require(o.prior_weight >= 0.0, "ct_pitch prior_weight must be nonnegative");
}

double prep::CtPitchField::sample(std::size_t z, std::size_t y, std::size_t x) const {
    const std::size_t idx[3]{z, y, x};
    std::size_t i0[3]{}, i1[3]{};
    double t[3]{};
    for (std::size_t a = 0; a < 3; ++a) {
        if (p_shape[a] <= 1) {
            i0[a] = i1[a] = 0;
            t[a] = 0.0;
        } else {
            const std::size_t k = std::min(idx[a] / stride[a], p_shape[a] - 2);
            const std::size_t c0 = coords[a][k];
            const std::size_t c1 = coords[a][k + 1];
            i0[a] = k;
            i1[a] = k + 1;
            t[a] = c1 > c0 ? static_cast<double>(idx[a] - c0) / static_cast<double>(c1 - c0) : 0.0;
        }
    }
    const std::size_t py = p_shape[1], px = p_shape[2];
    double value = 0.0;
    for (std::size_t dz = 0; dz < 2; ++dz) {
        const std::size_t iz = dz ? i1[0] : i0[0];
        const double wz = dz ? t[0] : (1.0 - t[0]);
        for (std::size_t dy = 0; dy < 2; ++dy) {
            const std::size_t iy = dy ? i1[1] : i0[1];
            const double wy = wz * (dy ? t[1] : (1.0 - t[1]));
            for (std::size_t dx = 0; dx < 2; ++dx) {
                const std::size_t ix = dx ? i1[2] : i0[2];
                const double wx = wy * (dx ? t[2] : (1.0 - t[2]));
                value += wx * scale[(iz * py + iy) * px + ix];
            }
        }
    }
    return value;
}

namespace {

struct PitchHit {
    double pitch_um = 0.0;
    double prominence = 0.0;
};

double quantile_sorted(const Doubles& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double pos = static_cast<double>(sorted.size() - 1) * q;
    const std::size_t i = static_cast<std::size_t>(pos);
    const std::size_t j = std::min(i + 1, sorted.size() - 1);
    return std::lerp(sorted[i], sorted[j], pos - static_cast<double>(i));
}

double median_copy(Doubles values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    return quantile_sorted(values, 0.5);
}

std::optional<PitchHit> estimate_ct_pitch_1d(const Doubles& y, double ds,
                                             double min_pitch_um, double max_pitch_um,
                                             double min_prominence) {
    const std::size_t n = y.size();
    if (n < 8) return std::nullopt;
    double sum = 0.0;
    for (double v : y) sum += v;
    const double mean_y = sum / static_cast<double>(n);
    double var_y = 0.0;
    for (double v : y) {
        const double d = v - mean_y;
        var_y += d * d;
    }
    if (std::sqrt(var_y / static_cast<double>(n)) <= 1.e-6) return std::nullopt;

    const double width_ratio = max_pitch_um / ds;
    const std::size_t width = (width_ratio >= static_cast<double>(n))
        ? n
        : std::clamp<std::size_t>(static_cast<std::size_t>(std::llround(width_ratio)), 3, n);
    const std::size_t half_w = width / 2;
    auto clamped = [&](std::size_t i) -> double {
        const std::size_t clamped_i = std::clamp<std::size_t>(i, half_w, n - 1 + half_w) - half_w;
        return y[clamped_i];
    };
    Doubles x(n, 0.0);
    double run = 0.0;
    for (std::size_t i = 0; i < width; ++i) run += clamped(i);
    double mean_x = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = y[i] - run / static_cast<double>(width);
        mean_x += x[i];
        run += clamped(i + width) - clamped(i);
    }
    mean_x /= static_cast<double>(n);
    for (double& v : x) v -= mean_x;

    const std::size_t lo = std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(min_pitch_um / ds)));
    const std::size_t hi = std::min<std::size_t>(
        n / 2, static_cast<std::size_t>(std::floor(max_pitch_um / ds)) + 1);
    if (hi <= lo + 1) return std::nullopt;

    Doubles corr(hi + 1, 0.0);
    corr[0] = 1.0;
    for (std::size_t lag = 1; lag <= hi; ++lag) {
        double num = 0.0, ea = 0.0, eb = 0.0;
        const std::size_t count = n - lag;
        for (std::size_t i = 0; i < count; ++i) {
            const double a = x[i];
            const double b = x[i + lag];
            num += a * b;
            ea += a * a;
            eb += b * b;
        }
        corr[lag] = (ea > 1.e-18 && eb > 1.e-18) ? num / std::sqrt(ea * eb) : 0.0;
    }

    struct Peak {
        std::size_t lag = 0;
        double value = 0.0;
        double prominence = 0.0;
    };
    std::vector<Peak> peaks;
    double trough = corr[1];
    double best_corr = -1.0;
    for (std::size_t k = 2; k < hi; ++k) {
        const double prom = corr[k] - trough;
        if (k >= lo && corr[k] > corr[k - 1] && corr[k] >= corr[k + 1] &&
            corr[k] > 0.0 && prom >= min_prominence) {
            peaks.push_back({k, corr[k], prom});
            best_corr = std::max(best_corr, corr[k]);
        }
        trough = std::min(trough, corr[k]);
    }
    if (peaks.empty()) return std::nullopt;
    for (const Peak& p : peaks) {
        if (p.value >= 0.75 * best_corr) {
            const double a = corr[p.lag - 1];
            const double b = corr[p.lag];
            const double c = corr[p.lag + 1];
            const double denom = a - 2.0 * b + c;
            const double delta = (std::abs(denom) > 1.e-12)
                ? std::clamp(0.5 * (a - c) / denom, -0.5, 0.5)
                : 0.0;
            return PitchHit{ds * (static_cast<double>(p.lag) + delta), p.prominence};
        }
    }
    return std::nullopt;
}

template<class T>
void init_coarse_lattice(Shape shape, const Geometry& geo, const CtPitchOptions& opt, T& field) {
    for (std::size_t a = 0; a < 3; ++a) {
        const double sp = geo.spacing[2 - a];
        const double ratio = opt.probe_spacing_um / sp;
        const std::size_t st = (ratio >= static_cast<double>(shape[a]))
            ? shape[a]
            : std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(ratio)));
        field.stride[a] = st;
        auto& coords = field.coords[a];
        coords.clear();
        if (shape[a] <= 1) {
            coords.push_back(0);
        } else {
            for (std::size_t c = 0; c < shape[a] - 1; c += st) coords.push_back(c);
            coords.push_back(shape[a] - 1);
        }
        field.p_shape[a] = coords.size();
    }
}

struct FieldTileView {
    const double* target = nullptr;
    const double* mask = nullptr;
    Shape lo{};
    Shape hi{};
};

struct CtTileView {
    const double* data = nullptr;
    Shape lo{};
    Shape hi{};
};

template<class FetchField, class FetchCt>
prep::CtPitchField compute_coarse_scale_field(Shape shape, const Geometry& geo, double sheet_step,
                                              Shape ct_shape, const Geometry& ct_geo,
                                              const CtPitchOptions& opt,
                                              FetchField&& fetch_field, FetchCt&& fetch_ct,
                                              const std::function<bool()>& stop) {
    validate(geo, sheet_step);
    validate(ct_geo, sheet_step);
    validate_ct_pitch_options(opt);
    for (std::size_t a = 0; a < 3; ++a) {
        require(shape[a] >= 2, "ct_pitch requires field grid extents >= 2");
        require(ct_shape[a] >= 2, "ct_pitch requires CT grid extents >= 2");
    }

    prep::CtPitchField field;
    init_coarse_lattice(shape, geo, opt, field);
    const std::size_t pz_n = field.p_shape[0], py_n = field.p_shape[1], px_n = field.p_shape[2];
    const std::size_t p_nodes = pz_n * py_n * px_n;
    field.scale.assign(p_nodes, 1.0);
    field.report.probes_total = p_nodes;

    std::vector<unsigned char> valid(p_nodes, 0);
    Doubles u0(p_nodes, 0.0), w0(p_nodes, 0.0);
    Doubles raw_scales, raw_pitches;

    const double ds = std::min({ct_geo.spacing[0], ct_geo.spacing[1], ct_geo.spacing[2]});
    auto safe_steps = [](double ratio, std::size_t lo_v, std::size_t hi_v) -> std::size_t {
        if (!(ratio > static_cast<double>(lo_v))) return lo_v;
        if (ratio >= static_cast<double>(hi_v)) return hi_v;
        return std::clamp<std::size_t>(static_cast<std::size_t>(std::llround(ratio)), lo_v, hi_v);
    };
    const std::size_t half_steps = safe_steps(0.5 * opt.window_um / ds, 4, std::size_t{1} << 20);
    const std::size_t sample_count = 2 * half_steps + 1;
    const double half_reach_um = static_cast<double>(half_steps) * ds;
    Doubles ct_profile(sample_count, 0.0);

    // Keep each temporary CT crop comfortably below arrays::max_values (~64M doubles).
    const double max_crop_um = std::min(2048.0, 240.0 * ds);
    const double block_um = std::max(opt.probe_spacing_um, max_crop_um);
    std::size_t pb[3]{};
    for (std::size_t a = 0; a < 3; ++a)
        pb[a] = safe_steps(block_um / opt.probe_spacing_um, 1, 64);

    auto clamp_lo = [](double val, std::size_t dim) -> std::size_t {
        if (val <= 0.0) return 0;
        const double max_v = static_cast<double>(dim - 1);
        return val >= max_v ? dim - 1 : static_cast<std::size_t>(std::floor(val));
    };
    auto clamp_hi = [](double val, std::size_t dim) -> std::size_t {
        if (val <= 0.0) return 1;
        const double max_v = static_cast<double>(dim);
        const double c = std::ceil(val) + 1.0;
        return c >= max_v ? dim : static_cast<std::size_t>(c);
    };

    struct PendingProbe {
        std::size_t pidx = 0;
        Vec p0{};
        Vec n_probe{};
    };
    std::vector<PendingProbe> pending;

    for (std::size_t bz = 0; bz < pz_n; bz += pb[0]) {
        const std::size_t bz_hi = std::min(pz_n, bz + pb[0]);
        for (std::size_t by = 0; by < py_n; by += pb[1]) {
            const std::size_t by_hi = std::min(py_n, by + pb[1]);
            for (std::size_t bx = 0; bx < px_n; bx += pb[2]) {
                if (stop && stop()) {
                    field.stopped = true;
                    return field;
                }
                const std::size_t bx_hi = std::min(px_n, bx + pb[2]);

                Shape f_lo{}, f_hi{}, c_lo{}, c_hi{};
                const std::size_t p_lo_arr[3]{bz, by, bx};
                const std::size_t p_hi_arr[3]{bz_hi, by_hi, bx_hi};
                for (std::size_t a = 0; a < 3; ++a) {
                    const std::size_t xyz_a = 2 - a;
                    const double phys_lo = geo.origin[xyz_a] +
                        static_cast<double>(field.coords[a][p_lo_arr[a]]) * geo.spacing[xyz_a] - half_reach_um;
                    const double phys_hi = geo.origin[xyz_a] +
                        static_cast<double>(field.coords[a][p_hi_arr[a] - 1]) * geo.spacing[xyz_a] + half_reach_um;
                    const double f_u0 = (phys_lo - geo.origin[xyz_a]) / geo.spacing[xyz_a] - 2.0;
                    const double f_u1 = (phys_hi - geo.origin[xyz_a]) / geo.spacing[xyz_a] + 2.0;
                    f_lo[a] = clamp_lo(f_u0, shape[a]);
                    f_hi[a] = std::max(f_lo[a] + 1, clamp_hi(f_u1, shape[a]));

                    const double c_u0 = (phys_lo - ct_geo.origin[xyz_a]) / ct_geo.spacing[xyz_a] - 2.0;
                    const double c_u1 = (phys_hi - ct_geo.origin[xyz_a]) / ct_geo.spacing[xyz_a] + 2.0;
                    c_lo[a] = clamp_lo(c_u0, ct_shape[a]);
                    c_hi[a] = std::max(c_lo[a] + 1, clamp_hi(c_u1, ct_shape[a]));
                }

                const FieldTileView ft = fetch_field(f_lo, f_hi);
                const std::size_t f_sy = ft.hi[1] - ft.lo[1];
                const std::size_t f_sx = ft.hi[2] - ft.lo[2];
                pending.clear();

                for (std::size_t pz = bz; pz < bz_hi; ++pz) {
                    const std::size_t fz = field.coords[0][pz];
                    const std::size_t fz0 = fz > 0 ? fz - 1 : 0;
                    const std::size_t fz1 = std::min(shape[0] - 1, fz + 1);
                    for (std::size_t py = by; py < by_hi; ++py) {
                        const std::size_t fy = field.coords[1][py];
                        const std::size_t fy0 = fy > 0 ? fy - 1 : 0;
                        const std::size_t fy1 = std::min(shape[1] - 1, fy + 1);
                        for (std::size_t px = bx; px < bx_hi; ++px) {
                            const std::size_t fx = field.coords[2][px];
                            const std::size_t fx0 = fx > 0 ? fx - 1 : 0;
                            const std::size_t fx1 = std::min(shape[2] - 1, fx + 1);
                            double tx = 0.0, ty = 0.0, tz = 0.0;
                            for (std::size_t zz = fz0; zz <= fz1; ++zz) {
                                for (std::size_t yy = fy0; yy <= fy1; ++yy) {
                                    for (std::size_t xx = fx0; xx <= fx1; ++xx) {
                                        const std::size_t li = ((zz - ft.lo[0]) * f_sy + (yy - ft.lo[1])) * f_sx +
                                                               (xx - ft.lo[2]);
                                        if (ft.mask[li] != 0.0) {
                                            tx += ft.target[3 * li];
                                            ty += ft.target[3 * li + 1];
                                            tz += ft.target[3 * li + 2];
                                        }
                                    }
                                }
                            }
                            const double tnorm = std::sqrt(tx * tx + ty * ty + tz * tz);
                            if (tnorm <= 1.e-12) continue;
                            const std::size_t pidx = (pz * py_n + py) * px_n + px;
                            const Vec p0{
                                geo.origin[0] + static_cast<double>(fx) * geo.spacing[0],
                                geo.origin[1] + static_cast<double>(fy) * geo.spacing[1],
                                geo.origin[2] + static_cast<double>(fz) * geo.spacing[2]
                            };
                            pending.push_back({pidx, p0, {tx / tnorm, ty / tnorm, tz / tnorm}});
                        }
                    }
                }
                if (pending.empty()) continue;

                const CtTileView ct = fetch_ct(c_lo, c_hi);
                const std::size_t c_sy = ct.hi[1] - ct.lo[1];
                const std::size_t c_sx = ct.hi[2] - ct.lo[2];

                for (const PendingProbe& pr : pending) {
                    bool inside = true;
                    double sum_coh = 0.0, sum_wsm_rate = 0.0;
                    std::size_t obs_cnt = 0;

                    for (std::size_t k = 0; k < sample_count; ++k) {
                        const double step_um = (static_cast<double>(k) - static_cast<double>(half_steps)) * ds;
                        const double px_um = pr.p0[0] + step_um * pr.n_probe[0];
                        const double py_um = pr.p0[1] + step_um * pr.n_probe[1];
                        const double pz_um = pr.p0[2] + step_um * pr.n_probe[2];

                        const double cx_f = (px_um - ct_geo.origin[0]) / ct_geo.spacing[0];
                        const double cy_f = (py_um - ct_geo.origin[1]) / ct_geo.spacing[1];
                        const double cz_f = (pz_um - ct_geo.origin[2]) / ct_geo.spacing[2];
                        const double fx_f = (px_um - geo.origin[0]) / geo.spacing[0];
                        const double fy_f = (py_um - geo.origin[1]) / geo.spacing[1];
                        const double fz_f = (pz_um - geo.origin[2]) / geo.spacing[2];

                        if (!(cx_f >= 0.0 && cx_f <= static_cast<double>(ct_shape[2] - 1) &&
                              cy_f >= 0.0 && cy_f <= static_cast<double>(ct_shape[1] - 1) &&
                              cz_f >= 0.0 && cz_f <= static_cast<double>(ct_shape[0] - 1) &&
                              fx_f >= 0.0 && fx_f <= static_cast<double>(shape[2] - 1) &&
                              fy_f >= 0.0 && fy_f <= static_cast<double>(shape[1] - 1) &&
                              fz_f >= 0.0 && fz_f <= static_cast<double>(shape[0] - 1))) {
                            inside = false;
                            break;
                        }

                        const std::size_t cx0 = std::min(ct_shape[2] - 2, static_cast<std::size_t>(std::floor(cx_f)));
                        const std::size_t cy0 = std::min(ct_shape[1] - 2, static_cast<std::size_t>(std::floor(cy_f)));
                        const std::size_t cz0 = std::min(ct_shape[0] - 2, static_cast<std::size_t>(std::floor(cz_f)));
                        const double tx = cx_f - static_cast<double>(cx0);
                        const double ty = cy_f - static_cast<double>(cy0);
                        const double tz = cz_f - static_cast<double>(cz0);
                        double cval = 0.0;
                        for (std::size_t dz = 0; dz < 2; ++dz) {
                            const std::size_t lz = cz0 + dz - ct.lo[0];
                            const double wz = dz ? tz : (1.0 - tz);
                            for (std::size_t dy = 0; dy < 2; ++dy) {
                                const std::size_t ly = cy0 + dy - ct.lo[1];
                                const double wy = wz * (dy ? ty : (1.0 - ty));
                                for (std::size_t dx = 0; dx < 2; ++dx) {
                                    const std::size_t lx = cx0 + dx - ct.lo[2];
                                    const double wx = wy * (dx ? tx : (1.0 - tx));
                                    cval += wx * ct.data[(lz * c_sy + ly) * c_sx + lx];
                                }
                            }
                        }
                        if (!std::isfinite(cval)) {
                            inside = false;
                            break;
                        }
                        ct_profile[k] = cval;

                        const std::size_t fnx = std::min(shape[2] - 1, static_cast<std::size_t>(std::llround(fx_f)));
                        const std::size_t fny = std::min(shape[1] - 1, static_cast<std::size_t>(std::llround(fy_f)));
                        const std::size_t fnz = std::min(shape[0] - 1, static_cast<std::size_t>(std::llround(fz_f)));
                        const std::size_t fli = ((fnz - ft.lo[0]) * f_sy + (fny - ft.lo[1])) * f_sx + (fnx - ft.lo[2]);
                        if (ft.mask[fli] != 0.0) {
                            const double v0 = ft.target[3 * fli];
                            const double v1 = ft.target[3 * fli + 1];
                            const double v2 = ft.target[3 * fli + 2];
                            const double vm = std::sqrt(v0 * v0 + v1 * v1 + v2 * v2);
                            if (vm > 1.e-12) {
                                const double proj = v0 * pr.n_probe[0] + v1 * pr.n_probe[1] + v2 * pr.n_probe[2];
                                sum_coh += proj / vm;
                                sum_wsm_rate += proj / sheet_step;
                                ++obs_cnt;
                            }
                        }
                    }

                    if (!inside || obs_cnt == 0) continue;
                    const double obs_frac = static_cast<double>(obs_cnt) / static_cast<double>(sample_count);
                    const double mean_coh = sum_coh / static_cast<double>(obs_cnt);
                    const double wsm_rate = sum_wsm_rate / static_cast<double>(obs_cnt);
                    if (obs_frac < opt.min_obs_fraction || mean_coh < opt.min_coherence || wsm_rate <= 1.e-9)
                        continue;

                    const auto hit = estimate_ct_pitch_1d(
                        ct_profile, ds, opt.min_pitch_um, opt.max_pitch_um, opt.min_prominence);
                    if (!hit) continue;
                    const double raw_scale = (1.0 / hit->pitch_um) / wsm_rate;
                    if (!std::isfinite(raw_scale) || raw_scale < opt.min_scale || raw_scale > opt.max_scale)
                        continue;

                    valid[pr.pidx] = 1;
                    u0[pr.pidx] = std::log(raw_scale);
                    w0[pr.pidx] = hit->prominence;
                    raw_scales.push_back(raw_scale);
                    raw_pitches.push_back(hit->pitch_um);
                }
            }
        }
    }

    field.report.probes_valid = raw_scales.size();
    if (raw_scales.empty()) return field;

    Doubles u_filt = u0;
    Doubles nb_vals;
    nb_vals.reserve(27);
    for (std::size_t pz = 0; pz < pz_n; ++pz) {
        const std::size_t z0 = pz > 0 ? pz - 1 : 0;
        const std::size_t z1 = std::min(pz_n - 1, pz + 1);
        for (std::size_t py = 0; py < py_n; ++py) {
            const std::size_t y0 = py > 0 ? py - 1 : 0;
            const std::size_t y1 = std::min(py_n - 1, py + 1);
            for (std::size_t px = 0; px < px_n; ++px) {
                const std::size_t pidx = (pz * py_n + py) * px_n + px;
                if (!valid[pidx]) continue;
                const std::size_t x0 = px > 0 ? px - 1 : 0;
                const std::size_t x1 = std::min(px_n - 1, px + 1);
                nb_vals.clear();
                for (std::size_t zz = z0; zz <= z1; ++zz)
                    for (std::size_t yy = y0; yy <= y1; ++yy)
                        for (std::size_t xx = x0; xx <= x1; ++xx) {
                            const std::size_t j = (zz * py_n + yy) * px_n + xx;
                            if (valid[j]) nb_vals.push_back(u0[j]);
                        }
                if (nb_vals.size() >= 3) u_filt[pidx] = median_copy(nb_vals);
            }
        }
    }
    u0 = std::move(u_filt);

    Doubles u(p_nodes, 0.0), u_next(p_nodes, 0.0);
    std::vector<unsigned char> seen = valid, seen_next(p_nodes, 0);
    for (std::size_t i = 0; i < p_nodes; ++i) u[i] = valid[i] ? u0[i] : 0.0;
    const std::size_t plane = py_n * px_n;
    for (std::size_t pass = 0; pass < opt.smooth_passes; ++pass) {
        for (std::size_t pz = 0; pz < pz_n; ++pz) {
            for (std::size_t py = 0; py < py_n; ++py) {
                for (std::size_t px = 0; px < px_n; ++px) {
                    const std::size_t i = (pz * py_n + py) * px_n + px;
                    double num = 0.0, den = 0.0;
                    bool has_nb = false;
                    if (valid[i]) {
                        const double dw = 2.0 * w0[i];
                        num += dw * u0[i];
                        den += dw;
                    } else {
                        den += opt.prior_weight;
                    }
                    auto acc = [&](std::size_t j) {
                        if (seen[j]) {
                            num += u[j];
                            den += 1.0;
                            has_nb = true;
                        }
                    };
                    if (px > 0) acc(i - 1);
                    if (px + 1 < px_n) acc(i + 1);
                    if (py > 0) acc(i - px_n);
                    if (py + 1 < py_n) acc(i + px_n);
                    if (pz > 0) acc(i - plane);
                    if (pz + 1 < pz_n) acc(i + plane);
                    if ((valid[i] || has_nb) && den > 0.0) {
                        u_next[i] = num / den;
                        seen_next[i] = 1;
                    } else {
                        u_next[i] = 0.0;
                        seen_next[i] = 0;
                    }
                }
            }
        }
        u.swap(u_next);
        seen.swap(seen_next);
    }

    for (std::size_t i = 0; i < p_nodes; ++i)
        field.scale[i] = std::clamp(std::exp(u[i]), opt.min_scale, opt.max_scale);

    std::sort(raw_scales.begin(), raw_scales.end());
    std::sort(raw_pitches.begin(), raw_pitches.end());
    field.report.median_scale = quantile_sorted(raw_scales, 0.5);
    field.report.p10_scale = quantile_sorted(raw_scales, 0.1);
    field.report.p90_scale = quantile_sorted(raw_scales, 0.9);
    field.report.median_pitch_um = quantile_sorted(raw_pitches, 0.5);
    return field;
}

void apply_ct_pitch_field_resident(Observations& obs, Shape shape, const prep::CtPitchField& field) {
    if (field.report.probes_valid == 0) return;
    const std::size_t nz = shape[0], ny = shape[1], nx = shape[2];
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            const std::size_t rb = (z * ny + y) * nx;
            for (std::size_t x = 0; x < nx; ++x) {
                const std::size_t i = rb + x;
                if (obs.mask.data[i] != 0.0) {
                    const double s = field.sample(z, y, x);
                    obs.target.data[3 * i] *= s;
                    obs.target.data[3 * i + 1] *= s;
                    obs.target.data[3 * i + 2] *= s;
                }
            }
        }
    }
}

Shape validate_obs_for_ct_pitch(const Observations& obs) {
    const Shape shape = scalar_shape(obs.mask);
    const std::size_t nodes = shape[0] * shape[1] * shape[2];
    require(obs.target.shape == std::vector<std::size_t>{shape[0], shape[1], shape[2], 3} &&
            obs.target.data.size() == nodes * 3, "ct_pitch target shape mismatch");
    finite(obs.target);
    for (double m : obs.mask.data) require(m == 0.0 || m == 1.0, "ct_pitch mask must be binary");
    return shape;
}

} // namespace

CtPitchReport correct_target_pitch_from_ct(Observations& obs, const Geometry& geometry,
                                           double sheet_step, const Array& ct,
                                           const Geometry& ct_geometry,
                                           const CtPitchOptions& options) {
    const Shape shape = validate_obs_for_ct_pitch(obs);
    const Shape ct_shape = scalar_shape(ct);
    auto fetch_field = [&](Shape lo, Shape hi) -> FieldTileView {
        (void)lo;
        (void)hi;
        return {obs.target.data.data(), obs.mask.data.data(), {0, 0, 0}, shape};
    };
    auto fetch_ct = [&](Shape lo, Shape hi) -> CtTileView {
        (void)lo;
        (void)hi;
        return {ct.data.data(), {0, 0, 0}, ct_shape};
    };
    const auto field = compute_coarse_scale_field(
        shape, geometry, sheet_step, ct_shape, ct_geometry, options, fetch_field, fetch_ct, {});
    apply_ct_pitch_field_resident(obs, shape, field);
    return field.report;
}

CtPitchReport correct_target_pitch_from_ct(Observations& obs, const Geometry& geometry,
                                           double sheet_step, const Path& ct_path,
                                           const Geometry& ct_geometry,
                                           const CtPitchOptions& options) {
    const Shape shape = validate_obs_for_ct_pitch(obs);
    ArrayReader ct_reader(ct_path);
    const auto& dims = ct_reader.shape();
    require(dims.size() == 3, "ct_pitch CT must be a 3D array");
    const Shape ct_shape{dims[0], dims[1], dims[2]};
    Array ct_buf;
    auto fetch_field = [&](Shape lo, Shape hi) -> FieldTileView {
        (void)lo;
        (void)hi;
        return {obs.target.data.data(), obs.mask.data.data(), {0, 0, 0}, shape};
    };
    auto fetch_ct = [&](Shape lo, Shape hi) -> CtTileView {
        ct_buf = ct_reader.crop(lo, hi);
        return {ct_buf.data.data(), lo, hi};
    };
    const auto field = compute_coarse_scale_field(
        shape, geometry, sheet_step, ct_shape, ct_geometry, options, fetch_field, fetch_ct, {});
    apply_ct_pitch_field_resident(obs, shape, field);
    return field.report;
}

CtPitchOptions prep::parse_ct_pitch_options(const Json& obj) {
    const auto& map = obj.object();
    static constexpr std::string_view allowed[]{
        "ct", "ct_grid", "min_pitch_um", "max_pitch_um", "window_um", "probe_spacing_um",
        "min_prominence", "min_coherence", "min_obs_fraction", "min_scale", "max_scale",
        "smooth_passes", "prior_weight"
    };
    for (const auto& [k, v] : map) {
        (void)v;
        require(std::find(std::begin(allowed), std::end(allowed), k) != std::end(allowed),
                "unknown ct_pitch option");
    }
    CtPitchOptions opt;
    auto set_d = [&](const char* k, double& dst) {
        if (obj.has(k)) dst = obj.at(k).number();
    };
    set_d("min_pitch_um", opt.min_pitch_um);
    set_d("max_pitch_um", opt.max_pitch_um);
    set_d("window_um", opt.window_um);
    set_d("probe_spacing_um", opt.probe_spacing_um);
    set_d("min_prominence", opt.min_prominence);
    set_d("min_coherence", opt.min_coherence);
    set_d("min_obs_fraction", opt.min_obs_fraction);
    set_d("min_scale", opt.min_scale);
    set_d("max_scale", opt.max_scale);
    set_d("prior_weight", opt.prior_weight);
    if (obj.has("smooth_passes")) opt.smooth_passes = obj.at("smooth_passes").size_value();
    validate_ct_pitch_options(opt);
    return opt;
}

prep::CtPitchField prep::build_ct_pitch_field_disk(const Path& target_path, const Path& observed_path,
                                                   Shape shape, const Geometry& geo, double sheet_step,
                                                   const Path& ct_path, const Geometry& ct_geo,
                                                   const CtPitchOptions& opt,
                                                   const std::function<bool()>& stop) {
    ArrayReader target_r(target_path);
    ArrayReader mask_r(observed_path);
    ArrayReader ct_r(ct_path);
    const auto& cd = ct_r.shape();
    require(cd.size() == 3, "ct_pitch CT must be a 3D array");
    const Shape ct_shape{cd[0], cd[1], cd[2]};
    Array t_buf, m_buf, c_buf;
    auto fetch_field = [&](Shape lo, Shape hi) -> FieldTileView {
        const std::size_t t_lo[4]{lo[0], lo[1], lo[2], 0};
        const std::size_t t_hi[4]{hi[0], hi[1], hi[2], 3};
        t_buf = target_r.crop(std::span<const std::size_t>(t_lo, 4), std::span<const std::size_t>(t_hi, 4));
        m_buf = mask_r.crop(lo, hi);
        return {t_buf.data.data(), m_buf.data.data(), lo, hi};
    };
    auto fetch_ct = [&](Shape lo, Shape hi) -> CtTileView {
        c_buf = ct_r.crop(lo, hi);
        return {c_buf.data.data(), lo, hi};
    };
    return compute_coarse_scale_field(
        shape, geo, sheet_step, ct_shape, ct_geo, opt, fetch_field, fetch_ct, stop);
}

void validate_prob_peaks_options(const ProbPeaksOptions& o) {
    auto fin = [](double v) { return std::isfinite(v); };
    require(fin(o.window_um) && fin(o.sample_step_um) && fin(o.probe_spacing_um) &&
            fin(o.min_height) && fin(o.min_prominence) && fin(o.min_peak_distance_um) &&
            fin(o.min_coherence) && fin(o.min_obs_fraction) && fin(o.min_scale) &&
            fin(o.max_scale) && fin(o.prior_weight), "prob_peaks options must be finite");
    require(o.window_um > 0.0, "prob_peaks window_um must be positive");
    require(o.sample_step_um >= 0.0, "prob_peaks sample_step_um must be nonnegative");
    require(o.probe_spacing_um > 0.0, "prob_peaks probe_spacing_um must be positive");
    require(o.min_height > 0.0 && o.min_height <= 1.0, "prob_peaks min_height must be in (0, 1]");
    require(o.min_prominence > 0.0 && o.min_prominence <= 1.0, "prob_peaks min_prominence must be in (0, 1]");
    require(o.min_peak_distance_um >= 0.0, "prob_peaks min_peak_distance_um must be nonnegative");
    require(o.min_coherence > 0.0 && o.min_coherence <= 1.0, "prob_peaks min_coherence must be in (0, 1]");
    require(o.min_obs_fraction > 0.0 && o.min_obs_fraction <= 1.0, "prob_peaks min_obs_fraction must be in (0, 1]");
    require(o.min_scale > 0.0 && o.min_scale <= 1.0 && o.max_scale >= 1.0 && o.max_scale >= o.min_scale,
            "prob_peaks requires 0 < min_scale <= 1 <= max_scale");
    require(o.smooth_passes <= 64, "prob_peaks smooth_passes must be in [0, 64]");
    require(o.prior_weight >= 0.0, "prob_peaks prior_weight must be nonnegative");
}

double prep::ProbPeaksField::sample(std::size_t z, std::size_t y, std::size_t x) const {
    const std::size_t idx[3]{z, y, x};
    std::size_t i0[3]{}, i1[3]{};
    double t[3]{};
    for (std::size_t a = 0; a < 3; ++a) {
        if (p_shape[a] <= 1) {
            i0[a] = i1[a] = 0;
            t[a] = 0.0;
        } else {
            const std::size_t k = std::min(idx[a] / stride[a], p_shape[a] - 2);
            const std::size_t c0 = coords[a][k];
            const std::size_t c1 = coords[a][k + 1];
            i0[a] = k;
            i1[a] = k + 1;
            t[a] = c1 > c0 ? static_cast<double>(idx[a] - c0) / static_cast<double>(c1 - c0) : 0.0;
        }
    }
    const std::size_t py = p_shape[1], px = p_shape[2];
    double value = 0.0;
    for (std::size_t dz = 0; dz < 2; ++dz) {
        const std::size_t iz = dz ? i1[0] : i0[0];
        const double wz = dz ? t[0] : (1.0 - t[0]);
        for (std::size_t dy = 0; dy < 2; ++dy) {
            const std::size_t iy = dy ? i1[1] : i0[1];
            const double wy = wz * (dy ? t[1] : (1.0 - t[1]));
            for (std::size_t dx = 0; dx < 2; ++dx) {
                const std::size_t ix = dx ? i1[2] : i0[2];
                const double wx = wy * (dx ? t[2] : (1.0 - t[2]));
                value += wx * scale[(iz * py + iy) * px + ix];
            }
        }
    }
    return value;
}

namespace {

template<class FetchTile>
prep::ProbPeaksField compute_prob_peaks_field(Shape shape, const Geometry& geo, double sheet_step,
                                              const ProbPeaksOptions& opt, FetchTile&& fetch_tile,
                                              const std::function<bool()>& stop) {
    validate(geo, sheet_step);
    validate_prob_peaks_options(opt);
    for (std::size_t a = 0; a < 3; ++a)
        require(shape[a] >= 2, "prob_peaks requires field grid extents >= 2");

    prep::ProbPeaksField field;
    for (std::size_t a = 0; a < 3; ++a) {
        const double sp = geo.spacing[2 - a];
        const double ratio = opt.probe_spacing_um / sp;
        const std::size_t st = (ratio >= static_cast<double>(shape[a]))
            ? shape[a]
            : std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(ratio)));
        field.stride[a] = st;
        auto& coords = field.coords[a];
        coords.clear();
        if (shape[a] <= 1) coords.push_back(0);
        else {
            for (std::size_t c = 0; c < shape[a] - 1; c += st) coords.push_back(c);
            coords.push_back(shape[a] - 1);
        }
        field.p_shape[a] = coords.size();
    }

    const std::size_t pz_n = field.p_shape[0], py_n = field.p_shape[1], px_n = field.p_shape[2];
    const std::size_t p_nodes = pz_n * py_n * px_n;
    field.scale.assign(p_nodes, 1.0);
    field.report.probes_total = p_nodes;

    std::vector<unsigned char> valid(p_nodes, 0);
    Doubles u0(p_nodes, 0.0);
    Doubles raw_scales;

    const double min_sp = std::min({geo.spacing[0], geo.spacing[1], geo.spacing[2]});
    const double ds = opt.sample_step_um > 0.0 ? opt.sample_step_um : 0.5 * min_sp;
    auto safe_steps = [](double ratio, std::size_t lo_v, std::size_t hi_v) -> std::size_t {
        if (!(ratio > static_cast<double>(lo_v))) return lo_v;
        if (ratio >= static_cast<double>(hi_v)) return hi_v;
        return std::clamp<std::size_t>(static_cast<std::size_t>(std::llround(ratio)), lo_v, hi_v);
    };
    const std::size_t half_steps = safe_steps(0.5 * opt.window_um / ds, 4, std::size_t{1} << 20);
    const std::size_t sample_count = 2 * half_steps + 1;
    const double half_reach_um = static_cast<double>(half_steps) * ds;
    const std::size_t min_dist = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(opt.min_peak_distance_um / ds)));
    constexpr double kMaxSheetGapUm = 600.0;

    const double max_crop_um = std::min(2048.0, 240.0 * min_sp);
    const double block_um = std::max(opt.probe_spacing_um, max_crop_um);
    std::size_t pb[3]{};
    for (std::size_t a = 0; a < 3; ++a) pb[a] = safe_steps(block_um / opt.probe_spacing_um, 1, 64);

    auto clamp_lo = [](double val, std::size_t dim) -> std::size_t {
        if (val <= 0.0) return 0;
        const double max_v = static_cast<double>(dim - 1);
        return val >= max_v ? dim - 1 : static_cast<std::size_t>(std::floor(val));
    };
    auto clamp_hi = [](double val, std::size_t dim) -> std::size_t {
        if (val <= 0.0) return 1;
        const double max_v = static_cast<double>(dim);
        const double c = std::ceil(val) + 1.0;
        return c >= max_v ? dim : static_cast<std::size_t>(c);
    };

    struct TileView {
        const double* target = nullptr;
        const double* mask = nullptr;
        const double* prob = nullptr;
        Shape lo{};
        Shape hi{};
    };

    Doubles prof(sample_count, 0.0);
    std::vector<unsigned char> in_bounds(sample_count, 0);
    std::vector<unsigned char> ray_obs(sample_count, 0);
    Doubles ray_coh(sample_count, 0.0);
    Doubles ray_wrate(sample_count, 0.0);
    std::vector<std::pair<std::size_t, double>> kept;
    std::vector<std::size_t> final_pks;
    Doubles pk_pos;
    kept.reserve(32);
    final_pks.reserve(32);
    pk_pos.reserve(32);

    for (std::size_t bz = 0; bz < pz_n; bz += pb[0]) {
        const std::size_t bz_hi = std::min(pz_n, bz + pb[0]);
        for (std::size_t by = 0; by < py_n; by += pb[1]) {
            const std::size_t by_hi = std::min(py_n, by + pb[1]);
            for (std::size_t bx = 0; bx < px_n; bx += pb[2]) {
                if (stop && stop()) {
                    field.stopped = true;
                    return field;
                }
                const std::size_t bx_hi = std::min(px_n, bx + pb[2]);
                Shape f_lo{}, f_hi{};
                const std::size_t p_lo_arr[3]{bz, by, bx};
                const std::size_t p_hi_arr[3]{bz_hi, by_hi, bx_hi};
                for (std::size_t a = 0; a < 3; ++a) {
                    const std::size_t xyz_a = 2 - a;
                    const double phys_lo = geo.origin[xyz_a] +
                        static_cast<double>(field.coords[a][p_lo_arr[a]]) * geo.spacing[xyz_a] - half_reach_um;
                    const double phys_hi = geo.origin[xyz_a] +
                        static_cast<double>(field.coords[a][p_hi_arr[a] - 1]) * geo.spacing[xyz_a] + half_reach_um;
                    const double f_u0 = (phys_lo - geo.origin[xyz_a]) / geo.spacing[xyz_a] - 2.0;
                    const double f_u1 = (phys_hi - geo.origin[xyz_a]) / geo.spacing[xyz_a] + 2.0;
                    f_lo[a] = clamp_lo(f_u0, shape[a]);
                    f_hi[a] = std::max(f_lo[a] + 1, clamp_hi(f_u1, shape[a]));
                }
                const auto tv_raw = fetch_tile(f_lo, f_hi);
                const TileView tv{tv_raw.target, tv_raw.mask, tv_raw.prob, tv_raw.lo, tv_raw.hi};
                const std::size_t sy = tv.hi[1] - tv.lo[1];
                const std::size_t sx = tv.hi[2] - tv.lo[2];

                for (std::size_t pz = bz; pz < bz_hi; ++pz) {
                    const std::size_t fz = field.coords[0][pz];
                    const std::size_t z0 = fz > 0 ? fz - 1 : 0;
                    const std::size_t z1 = std::min(shape[0] - 1, fz + 1);
                    for (std::size_t py = by; py < by_hi; ++py) {
                        const std::size_t fy = field.coords[1][py];
                        const std::size_t y0 = fy > 0 ? fy - 1 : 0;
                        const std::size_t y1 = std::min(shape[1] - 1, fy + 1);
                        for (std::size_t px = bx; px < bx_hi; ++px) {
                            const std::size_t fx = field.coords[2][px];
                            const std::size_t x0 = fx > 0 ? fx - 1 : 0;
                            const std::size_t x1 = std::min(shape[2] - 1, fx + 1);
                            double tx = 0.0, ty = 0.0, tz = 0.0;
                            for (std::size_t zz = z0; zz <= z1; ++zz)
                                for (std::size_t yy = y0; yy <= y1; ++yy)
                                    for (std::size_t xx = x0; xx <= x1; ++xx) {
                                        const std::size_t li = ((zz - tv.lo[0]) * sy + (yy - tv.lo[1])) * sx +
                                                               (xx - tv.lo[2]);
                                        if (tv.mask[li] != 0.0) {
                                            tx += tv.target[3 * li];
                                            ty += tv.target[3 * li + 1];
                                            tz += tv.target[3 * li + 2];
                                        }
                                    }
                            const double tnorm = std::sqrt(tx * tx + ty * ty + tz * tz);
                            if (tnorm <= 1.e-12) continue;
                            const double nx_u = tx / tnorm, ny_u = ty / tnorm, nz_u = tz / tnorm;

                            for (std::size_t k = 0; k < sample_count; ++k) {
                                in_bounds[k] = 0;
                                ray_obs[k] = 0;
                                const double step_um = (static_cast<double>(k) - static_cast<double>(half_steps)) * ds;
                                const double fx_f = static_cast<double>(fx) + step_um * nx_u / geo.spacing[0];
                                const double fy_f = static_cast<double>(fy) + step_um * ny_u / geo.spacing[1];
                                const double fz_f = static_cast<double>(fz) + step_um * nz_u / geo.spacing[2];
                                if (!(fx_f >= 0.0 && fx_f <= static_cast<double>(shape[2] - 1) &&
                                      fy_f >= 0.0 && fy_f <= static_cast<double>(shape[1] - 1) &&
                                      fz_f >= 0.0 && fz_f <= static_cast<double>(shape[0] - 1))) {
                                    continue;
                                }
                                const std::size_t ix0 = std::min(shape[2] - 2, static_cast<std::size_t>(std::floor(fx_f)));
                                const std::size_t iy0 = std::min(shape[1] - 2, static_cast<std::size_t>(std::floor(fy_f)));
                                const std::size_t iz0 = std::min(shape[0] - 2, static_cast<std::size_t>(std::floor(fz_f)));
                                const double ax = fx_f - static_cast<double>(ix0);
                                const double ay = fy_f - static_cast<double>(iy0);
                                const double az = fz_f - static_cast<double>(iz0);
                                double pv = 0.0;
                                for (std::size_t dz = 0; dz < 2; ++dz) {
                                    const std::size_t lz = iz0 + dz - tv.lo[0];
                                    const double wz = dz ? az : (1.0 - az);
                                    for (std::size_t dy = 0; dy < 2; ++dy) {
                                        const std::size_t ly = iy0 + dy - tv.lo[1];
                                        const double wy = wz * (dy ? ay : (1.0 - ay));
                                        for (std::size_t dx = 0; dx < 2; ++dx) {
                                            const std::size_t lx = ix0 + dx - tv.lo[2];
                                            const double wx = wy * (dx ? ax : (1.0 - ax));
                                            pv += wx * tv.prob[(lz * sy + ly) * sx + lx];
                                        }
                                    }
                                }
                                if (!std::isfinite(pv)) {
                                    continue;
                                }
                                in_bounds[k] = 1;
                                prof[k] = pv;

                                const std::size_t rx = std::min(shape[2] - 1, static_cast<std::size_t>(std::llround(fx_f)));
                                const std::size_t ry = std::min(shape[1] - 1, static_cast<std::size_t>(std::llround(fy_f)));
                                const std::size_t rz = std::min(shape[0] - 1, static_cast<std::size_t>(std::llround(fz_f)));
                                const std::size_t li = ((rz - tv.lo[0]) * sy + (ry - tv.lo[1])) * sx + (rx - tv.lo[2]);
                                if (tv.mask[li] != 0.0) {
                                    const double v0 = tv.target[3 * li];
                                    const double v1 = tv.target[3 * li + 1];
                                    const double v2 = tv.target[3 * li + 2];
                                    const double vm = std::sqrt(v0 * v0 + v1 * v1 + v2 * v2);
                                    if (vm > 1.e-12) {
                                        const double proj = v0 * nx_u + v1 * ny_u + v2 * nz_u;
                                        ray_obs[k] = 1;
                                        ray_coh[k] = proj / vm;
                                        ray_wrate[k] = proj / sheet_step;
                                    }
                                }
                            }
                            if (!in_bounds[half_steps]) continue;
                            std::size_t k_beg = half_steps;
                            while (k_beg > 0 && in_bounds[k_beg - 1]) --k_beg;
                            std::size_t k_end = half_steps + 1;
                            while (k_end < sample_count && in_bounds[k_end]) ++k_end;
                            if (k_end < k_beg + 5) continue;

                            kept.clear();
                            for (std::size_t i = k_beg + 1; i + 1 < k_end; ++i) {
                                const double val = prof[i];
                                if (val >= prof[i - 1] && val > prof[i + 1] && val >= opt.min_height) {
                                    double lmin = val;
                                    for (std::size_t j = i; j-- > k_beg;) {
                                        if (prof[j] > val) break;
                                        if (prof[j] < lmin) lmin = prof[j];
                                    }
                                    double rmin = val;
                                    for (std::size_t j = i + 1; j < k_end; ++j) {
                                        if (prof[j] > val) break;
                                        if (prof[j] < rmin) rmin = prof[j];
                                    }
                                    if (val - std::max(lmin, rmin) >= opt.min_prominence)
                                        kept.emplace_back(i, val);
                                }
                            }
                            if (kept.size() < 2) continue;
                            std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) {
                                return a.second > b.second;
                            });
                            final_pks.clear();
                            for (const auto& kv : kept) {
                                bool ok = true;
                                for (std::size_t fp : final_pks) {
                                    const std::size_t dist = kv.first > fp ? kv.first - fp : fp - kv.first;
                                    if (dist < min_dist) { ok = false; break; }
                                }
                                if (ok) final_pks.push_back(kv.first);
                            }
                            if (final_pks.size() < 2) continue;
                            std::sort(final_pks.begin(), final_pks.end());
                            pk_pos.resize(final_pks.size());
                            for (std::size_t m = 0; m < final_pks.size(); ++m) {
                                const std::size_t pi = final_pks[m];
                                const double denom = prof[pi - 1] - 2.0 * prof[pi] + prof[pi + 1];
                                const double delta = (denom < -1.e-12)
                                                         ? std::clamp(0.5 * (prof[pi - 1] - prof[pi + 1]) / denom, -0.5, 0.5)
                                                         : 0.0;
                                pk_pos[m] = (static_cast<double>(pi) + delta) * ds;
                            }
                            double valid_sheets = 0.0;
                            double valid_wsm_turns = 0.0;
                            for (std::size_t m = 0; m + 1 < final_pks.size(); ++m) {
                                const double gap_um = pk_pos[m + 1] - pk_pos[m];
                                if (!(gap_um > 0.0 && gap_um <= kMaxSheetGapUm)) continue;
                                const std::size_t p0 = final_pks[m];
                                const std::size_t p1 = final_pks[m + 1];
                                std::size_t iv_obs = 0;
                                double iv_coh = 0.0;
                                double iv_wrate = 0.0;
                                for (std::size_t k = p0; k <= p1; ++k) {
                                    if (ray_obs[k]) {
                                        ++iv_obs;
                                        iv_coh += ray_coh[k];
                                        iv_wrate += ray_wrate[k];
                                    }
                                }
                                if (iv_obs == 0) continue;
                                const double iv_len = static_cast<double>(p1 - p0 + 1);
                                const double iv_obs_d = static_cast<double>(iv_obs);
                                const double iv_frac = iv_obs_d / iv_len;
                                const double iv_mcoh = iv_coh / iv_obs_d;
                                const double iv_mrate = iv_wrate / iv_obs_d;
                                if (iv_frac < opt.min_obs_fraction || iv_mcoh < opt.min_coherence || iv_mrate <= 1.e-9)
                                    continue;
                                valid_sheets += 1.0;
                                valid_wsm_turns += gap_um * iv_mrate;
                            }
                            if (!(valid_sheets >= 1.0 && valid_wsm_turns > 1.e-9)) continue;
                            const double raw_scale = valid_sheets / valid_wsm_turns;
                            if (!std::isfinite(raw_scale) || raw_scale < opt.min_scale || raw_scale > opt.max_scale)
                                continue;
                            const std::size_t pidx = (pz * py_n + py) * px_n + px;
                            valid[pidx] = 1;
                            u0[pidx] = std::log(raw_scale);
                            raw_scales.push_back(raw_scale);
                        }
                    }
                }
            }
        }
    }

    field.report.probes_valid = raw_scales.size();
    if (raw_scales.empty()) return field;

    Doubles u_filt = u0;
    Doubles nb_vals;
    nb_vals.reserve(27);
    for (std::size_t pz = 0; pz < pz_n; ++pz) {
        const std::size_t z0 = pz > 0 ? pz - 1 : 0;
        const std::size_t z1 = std::min(pz_n - 1, pz + 1);
        for (std::size_t py = 0; py < py_n; ++py) {
            const std::size_t y0 = py > 0 ? py - 1 : 0;
            const std::size_t y1 = std::min(py_n - 1, py + 1);
            for (std::size_t px = 0; px < px_n; ++px) {
                const std::size_t pidx = (pz * py_n + py) * px_n + px;
                if (!valid[pidx]) continue;
                const std::size_t x0 = px > 0 ? px - 1 : 0;
                const std::size_t x1 = std::min(px_n - 1, px + 1);
                nb_vals.clear();
                for (std::size_t zz = z0; zz <= z1; ++zz)
                    for (std::size_t yy = y0; yy <= y1; ++yy)
                        for (std::size_t xx = x0; xx <= x1; ++xx) {
                            const std::size_t j = (zz * py_n + yy) * px_n + xx;
                            if (valid[j]) nb_vals.push_back(u0[j]);
                        }
                if (nb_vals.size() >= 3) u_filt[pidx] = median_copy(nb_vals);
            }
        }
    }
    u0 = std::move(u_filt);

    Doubles u(p_nodes, 0.0), u_next(p_nodes, 0.0);
    std::vector<unsigned char> seen = valid, seen_next(p_nodes, 0);
    for (std::size_t i = 0; i < p_nodes; ++i) u[i] = valid[i] ? u0[i] : 0.0;
    const std::size_t plane = py_n * px_n;
    for (std::size_t pass = 0; pass < opt.smooth_passes; ++pass) {
        for (std::size_t pz = 0; pz < pz_n; ++pz) {
            for (std::size_t py = 0; py < py_n; ++py) {
                for (std::size_t px = 0; px < px_n; ++px) {
                    const std::size_t i = (pz * py_n + py) * px_n + px;
                    double num = 0.0, den = 0.0;
                    bool has_nb = false;
                    if (valid[i]) { num += 2.0 * u0[i]; den += 2.0; }
                    else { den += opt.prior_weight; }
                    auto acc = [&](std::size_t j) {
                        if (seen[j]) { num += u[j]; den += 1.0; has_nb = true; }
                    };
                    if (px > 0) acc(i - 1);
                    if (px + 1 < px_n) acc(i + 1);
                    if (py > 0) acc(i - px_n);
                    if (py + 1 < py_n) acc(i + px_n);
                    if (pz > 0) acc(i - plane);
                    if (pz + 1 < pz_n) acc(i + plane);
                    if ((valid[i] || has_nb) && den > 0.0) {
                        u_next[i] = num / den;
                        seen_next[i] = 1;
                    } else {
                        u_next[i] = 0.0;
                        seen_next[i] = 0;
                    }
                }
            }
        }
        u.swap(u_next);
        seen.swap(seen_next);
    }

    for (std::size_t i = 0; i < p_nodes; ++i)
        field.scale[i] = std::clamp(std::exp(u[i]), opt.min_scale, opt.max_scale);

    std::sort(raw_scales.begin(), raw_scales.end());
    field.report.median_scale = quantile_sorted(raw_scales, 0.5);
    field.report.p10_scale = quantile_sorted(raw_scales, 0.1);
    field.report.p90_scale = quantile_sorted(raw_scales, 0.9);
    return field;
}

} // namespace

ProbPeaksReport correct_target_pitch_from_prob(Observations& obs, const Array& probability,
                                               const Geometry& geometry, double sheet_step,
                                               const ProbPeaksOptions& options) {
    const Shape shape = scalar_shape(obs.mask);
    const std::size_t nodes = shape[0] * shape[1] * shape[2];
    require(obs.target.shape == std::vector<std::size_t>{shape[0], shape[1], shape[2], 3} &&
            obs.target.data.size() == nodes * 3, "prob_peaks target shape mismatch");
    require(scalar_shape(probability) == shape, "prob_peaks probability shape mismatch");
    finite(obs.target);
    finite(probability);
    for (double m : obs.mask.data) require(m == 0.0 || m == 1.0, "prob_peaks mask must be binary");

    struct View { const double* target; const double* mask; const double* prob; Shape lo; Shape hi; };
    auto fetch = [&](Shape, Shape) -> View {
        return {obs.target.data.data(), obs.mask.data.data(), probability.data.data(), {0, 0, 0}, shape};
    };
    const auto field = compute_prob_peaks_field(shape, geometry, sheet_step, options, fetch, {});
    if (field.report.probes_valid > 0) {
        const std::size_t nz = shape[0], ny = shape[1], nx = shape[2];
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y) {
                const std::size_t rb = (z * ny + y) * nx;
                for (std::size_t x = 0; x < nx; ++x) {
                    const std::size_t i = rb + x;
                    if (obs.mask.data[i] != 0.0) {
                        const double s = field.sample(z, y, x);
                        obs.target.data[3 * i] *= s;
                        obs.target.data[3 * i + 1] *= s;
                        obs.target.data[3 * i + 2] *= s;
                    }
                }
            }
    }
    return field.report;
}

ProbPeaksOptions prep::parse_prob_peaks_options(const Json& value) {
    ProbPeaksOptions opt;
    if (value.is_bool()) {
        require(value.boolean(), "prob_peaks boolean must be true or supply an options object");
        validate_prob_peaks_options(opt);
        return opt;
    }
    static constexpr std::string_view allowed[]{
        "window_um", "sample_step_um", "probe_spacing_um", "min_height", "min_prominence",
        "min_peak_distance_um", "min_coherence", "min_obs_fraction", "min_scale", "max_scale",
        "smooth_passes", "prior_weight"
    };
    for (const auto& [k, v] : value.object()) {
        (void)v;
        require(std::find(std::begin(allowed), std::end(allowed), k) != std::end(allowed),
                "unknown prob_peaks option");
    }
    auto set_d = [&](const char* k, double& dst) {
        if (value.has(k)) dst = value.at(k).number();
    };
    set_d("window_um", opt.window_um);
    set_d("sample_step_um", opt.sample_step_um);
    set_d("probe_spacing_um", opt.probe_spacing_um);
    set_d("min_height", opt.min_height);
    set_d("min_prominence", opt.min_prominence);
    set_d("min_peak_distance_um", opt.min_peak_distance_um);
    set_d("min_coherence", opt.min_coherence);
    set_d("min_obs_fraction", opt.min_obs_fraction);
    set_d("min_scale", opt.min_scale);
    set_d("max_scale", opt.max_scale);
    set_d("prior_weight", opt.prior_weight);
    if (value.has("smooth_passes")) opt.smooth_passes = value.at("smooth_passes").size_value();
    validate_prob_peaks_options(opt);
    return opt;
}

prep::ProbPeaksField prep::build_prob_peaks_field_disk(const Path& target_path, const Path& observed_path,
                                                       const Path& records_path, bool mosaic,
                                                       Shape shape, const Geometry& geo, double sheet_step,
                                                       const ProbPeaksOptions& opt,
                                                       const std::function<bool()>& stop) {
    ArrayReader target_r(target_path);
    ArrayReader mask_r(observed_path);
    const arrays::File rec_file(records_path);
    const std::size_t rec_width = 8 * sizeof(double);
    Array t_buf, m_buf;
    Doubles p_buf;
    struct View { const double* target; const double* mask; const double* prob; Shape lo; Shape hi; };
    auto fetch = [&](Shape lo, Shape hi) -> View {
        const std::size_t t_lo[4]{lo[0], lo[1], lo[2], 0};
        const std::size_t t_hi[4]{hi[0], hi[1], hi[2], 3};
        t_buf = target_r.crop(std::span<const std::size_t>(t_lo, 4), std::span<const std::size_t>(t_hi, 4));
        m_buf = mask_r.crop(lo, hi);
        const std::size_t sz = hi[0] - lo[0], sy = hi[1] - lo[1], sx = hi[2] - lo[2];
        p_buf.assign(sz * sy * sx, 0.0);
        const arrays::Type f8("<f8");
        for (std::size_t z = 0; z < sz; ++z) {
            for (std::size_t y = 0; y < sy; ++y) {
                const std::size_t node = ((lo[0] + z) * shape[1] + (lo[1] + y)) * shape[2] + lo[2];
                const auto bytes = rec_file.read(node * rec_width, sx * rec_width);
                for (std::size_t x = 0; x < sx; ++x) {
                    const auto* raw = bytes.data() + x * rec_width;
                    const double p_num = f8.decode(raw + 3 * sizeof(double));
                    double p_val = p_num;
                    if (mosaic) {
                        const double w_den = f8.decode(raw + 4 * sizeof(double));
                        require(w_den > 1.e-12, "uncovered winding node in prob_peaks");
                        p_val = p_num / w_den;
                    }
                    p_buf[(z * sy + y) * sx + x] = static_cast<double>(as_float(p_val));
                }
            }
        }
        return {t_buf.data.data(), m_buf.data.data(), p_buf.data(), lo, hi};
    };
    return compute_prob_peaks_field(shape, geo, sheet_step, opt, fetch, stop);
}

} // namespace wf::flow
