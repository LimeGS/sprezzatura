#include "wf/grid.hpp"

#include "arithmetic.hpp"

#include <algorithm>
#include <limits>

namespace wf {
using namespace arithmetic;
namespace {
std::size_t volume(ShapeZYX shape) {
    std::size_t n = 1;
    for (auto d : shape) {
        require(d && n <= Vector().max_size() / d, "invalid or oversized grid");
        n *= d;
    }
    return n;
}

void validate(std::span<const double> field, std::size_t n) {
    require(field.size() == n, "incorrect grid buffer size");
    for (double value : field) checked(value);
}

// Visit descending low nodes within an axis. At every interior node the
// outgoing contribution then precedes the incoming one, as in _FieldOperator.
template<class F> void edges(ShapeZYX shape, std::size_t n, F visit) {
    std::size_t stride = n, end = 0;
    for (std::size_t a = 0; a < 3; ++a) {
        stride /= shape[a];
        const auto count = n - n / shape[a];
        if (count == 0) continue;
        end += count;
        auto edge = end;
        for (auto block = n; block; block -= stride * shape[a]) {
            const auto first = block - stride * shape[a];
            for (auto hi = block; hi > first + stride; --hi)
                visit(--edge, hi - stride - 1, hi - 1, a);
        }
    }
}

template<class F> Vector transpose(ShapeZYX shape, std::size_t n, F flux) {
    Vector out(n);
    edges(shape, n, [&](auto e, auto lo, auto hi, auto axis) {
        const auto value = flux(e, lo, hi, axis);
        out[lo] = checked(out[lo] - value);
        out[hi] = checked(out[hi] + value);
    });
    return out;
}

double mean(double a, double b) {
    return checked(multiply(0.5, a) + multiply(0.5, b));
}
}  // namespace

GridOperator::GridOperator(ShapeZYX shape, std::span<const double> weights,
                           std::span<const NodePair> pairs, double lambda)
    : shape_(shape), nodes_(volume(shape)), lambda_(checked(lambda)) {
    validate(weights, nodes_);
    for (auto w : weights) require(w > 0, "nonpositive grid weight");
    require(lambda >= 0, "negative pair weight");
    for (auto pair : pairs) {
        require(pair[0] < nodes_ && pair[1] < nodes_, "pair outside grid");
        if (lambda && pair[0] != pair[1]) pairs_.push_back(pair);
    }
    std::size_t count = 0;
    for (auto d : shape) count += nodes_ - nodes_ / d;
    weights_.resize(count);
    edges(shape, nodes_, [&](auto e, auto lo, auto hi, auto) {
        weights_[e] = mean(weights[lo], weights[hi]);
    });
}

Vector GridOperator::gradient(std::span<const double> field) const {
    validate(field, nodes_);
    Vector result(weights_.size());
    edges(shape_, nodes_, [&](auto e, auto lo, auto hi, auto) {
        result[e] = checked(field[hi] - field[lo]);
    });
    return result;
}

Vector GridOperator::adjoint(std::span<const double> flux) const {
    validate(flux, weights_.size());
    return transpose(shape_, nodes_, [&](auto e, auto, auto, auto) { return flux[e]; });
}

Vector GridOperator::matvec(std::span<const double> field) const {
    validate(field, nodes_);
    auto result = transpose(shape_, nodes_, [&](auto e, auto lo, auto hi, auto) {
        return multiply(checked(field[hi] - field[lo]), weights_[e]);
    });
    Vector delta;
    delta.reserve(pairs_.size());
    for (auto [p, q] : pairs_) {
        const double value = multiply(lambda_, checked(field[p] - field[q]));
        delta.push_back(value);
        result[p] = checked(result[p] + value);
    }
    for (std::size_t i = 0; i < pairs_.size(); ++i) {
        auto q = pairs_[i][1];
        result[q] = checked(result[q] - delta[i]);
    }
    return result;
}

Vector GridOperator::diagonal() const {
    Vector result(nodes_);
    edges(shape_, nodes_, [&](auto e, auto lo, auto hi, auto) {
        result[lo] = checked(result[lo] + weights_[e]);
        result[hi] = checked(result[hi] + weights_[e]);
    });
    for (unsigned j : {0u, 1u})
        for (auto pair : pairs_)
            result[pair[j]] = checked(result[pair[j]] + lambda_);
    return result;
}

Vector GridOperator::rhs(std::span<const XYZ> target, XYZ spacing) const {
    require(target.size() == nodes_, "incorrect target size");
    for (double h : spacing) require(checked(h) > 0, "nonpositive spacing");
    for (auto point : target) for (auto value : point) checked(value);
    return transpose(shape_, nodes_, [&](auto e, auto lo, auto hi, auto axis) {
        const auto a = 2 - axis;
        const auto g = mean(target[lo][a], target[hi][a]);
        return multiply(weights_[e], multiply(g, spacing[a]));
    });
}

std::optional<Stencil> PhysicalGrid::point_stencil(XYZ point, std::span<const bool> support) const {
    auto n = volume(shape);
    require(support.empty() || support.size() == n, "incorrect support size");
    // Beyond 2^53, rounding the upper bound and cell base independently
    // can turn an endpoint fraction into 2 and create a negative coefficient.
    constexpr auto max_index = std::uint64_t{1} << 53;
    for (unsigned i = 0; i < 3; ++i)
        require(shape[i] >= 2 && shape[i] - 1 <= max_index && std::isfinite(origin[i]) &&
                std::isfinite(spacing[i]) && spacing[i] > 0, "invalid physical grid");
    std::array<std::size_t, 3> base;
    XYZ fraction;
    for (unsigned a = 0; a < 3; ++a) {
        const auto d = shape[2 - a];
        const double last = static_cast<double>(d - 1);
        if (!std::isfinite(point[a]) || point[a] < origin[a] ||
            point[a] > origin[a] + last * spacing[a]) return std::nullopt;
        auto g = (point[a] - origin[a]) / spacing[a];
        if (!std::isfinite(g)) return std::nullopt;
        const auto nearest = std::nearbyint(g);
        const auto world = origin[a] + nearest * spacing[a];
        if (point[a] == world) g = nearest;
        else if (g == nearest) {
            // Division can round a neighboring physical coordinate onto a node.
            const auto inf = std::numeric_limits<double>::infinity();
            g = std::nextafter(nearest, point[a] < world ? -inf : inf);
        }
        g = std::clamp(g, 0.0, last);
        base[a] = std::min(static_cast<std::size_t>(g), d - 2);
        fraction[a] = g - static_cast<double>(base[a]);
    }
    Stencil result;
    for (unsigned c = 0; c < 8; ++c) {
        std::size_t index = 0, stride = 1;
        double weight = 1;
        for (unsigned a = 0; a < 3; ++a) {
            const unsigned hi = (c >> (2 - a)) & 1u;
            index += (base[a] + hi) * stride;
            stride *= shape[2 - a];
            weight *= hi ? fraction[a] : 1 - fraction[a];
        }
        if (weight && !support.empty() && !support[index]) return std::nullopt;
        result[c] = {index, weight};
    }
    return result;
}

std::optional<Stencil> PhysicalGrid::constraint_stencil(XYZ point, std::span<const bool> support) const {
    auto result = point_stencil(point, support);
    if (!result) return result;
    constexpr std::int64_t scale = std::int64_t{1} << 53;
    std::int64_t remainder = scale;
    std::array<std::int64_t, 8> units;
    unsigned largest = 0;
    for (unsigned i = 0; i < 8; ++i) {
        const double w = (*result)[i].coefficient;
        if (w > (*result)[largest].coefficient) largest = i;
        units[i] = static_cast<std::int64_t>(std::nearbyint(w * scale));
        if (w && units[i] == 0) units[i] = 1;
        remainder -= units[i];
    }
    units[largest] += remainder;
    for (unsigned i = 0; i < 8; ++i) {
        double w = static_cast<double>(units[i]) / scale;
        require(std::abs(w - (*result)[i].coefficient) <= 8.0 / scale, "stencil normalization");
        (*result)[i].coefficient = w;
    }
    return result;
}

std::optional<double> PhysicalGrid::interpolate(std::span<const double> field, XYZ point,
                                                 std::span<const bool> support) const {
    require(field.size() == volume(shape), "incorrect field size");
    const auto terms = point_stencil(point, support);
    if (!terms) return std::nullopt;
    double result = 0;
    for (auto [i, weight] : *terms) {
        if (weight == 0) continue;
        if (!std::isfinite(field[i])) return std::nullopt;
        result += field[i] * weight;
    }
    return std::isfinite(result) ? std::optional{result} : std::nullopt;
}
}  // namespace wf
