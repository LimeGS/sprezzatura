#include "wf/error.h"
#include "wf/solve.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/consensus.hpp"
#include "transactions.hpp"
#include "session_grid.hpp"

#include "wf/field.hpp"
#include "wf/prepared.hpp"
#include "wf/relations.h"
#include "wf/restrict.h"
#include "wf/schwarz.h"
#include "../solvers/accuracy.hpp"
#include "../solvers/arithmetic.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include "cuda_field.hpp"
#include "../solvers/field_cells.hpp"
#include <fcntl.h>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unistd.h>

namespace wf::flow {
namespace {
using arithmetic::checked;
using arithmetic::multiply;
using arithmetic::require;
using Index = std::size_t;
using Label = std::int64_t;

bool absent(const Array& a) {
    return a.shape.empty() && a.data.empty();
}

Index size_of(const std::vector<Index>& shape) {
    Index count = 1;
    for (const auto d : shape) {
        if (!d) return 0;
        require(count <= Vector{}.max_size() / d, "oversized array");
        count *= d;
    }
    return count;
}

void expect(const Array& a, const std::vector<Index>& shape, const char* what) {
    require(a.shape == shape && a.data.size() == size_of(shape), what);
}

void real_array(const Array& a, const std::vector<Index>& shape, const char* what) {
    expect(a, shape, what);
    for (double x : a.data) checked(x);
}

Vector broadcast(const Array& a, const std::vector<Index>& shape, double fallback, const char* what) {
    if (absent(a)) return Vector(size_of(shape), fallback);
    if (a.shape.empty() || (shape.size() == 1 && a.shape.size() == 1 && a.shape[0] == 1)) {
        require(a.data.size() == 1, what);
        return Vector(size_of(shape), checked(a.data[0]));
    }
    real_array(a, shape, what);
    return a.data;
}

Index node(double x, Index count) {
    require(x >= 0 && x < static_cast<double>(count) && x == std::trunc(x),
            "invalid flat ZYX node index");
    return static_cast<Index>(x);
}

// An expansion of nonoverlapping binary64 summands preserves cancelled
// low bits. Duplicate coefficients must coalesce exactly, unlike a group
// mass, which rounds once to nearest with ties to even.
class Sum {
    Vector parts_;
public:
    void add(double x) {
        Index n = 0;
        for (double y : parts_) {
            if (std::abs(x) < std::abs(y)) std::swap(x, y);
            const double sum = checked(x + y);
            const double remainder = checked(y - (sum - x));
            if (remainder) parts_[n++] = remainder;
            x = sum;
        }
        parts_.resize(n);
        if (x) parts_.push_back(x);
    }

    double value(bool exact) const {
        Index n = parts_.size();
        if (!n) return 0;
        double hi = parts_[--n];
        while (n) {
            double y = parts_[--n];
            if (std::abs(hi) < std::abs(y)) std::swap(hi, y);
            const auto total = checked(hi + y);
            const auto lo = checked(y - (total - hi));
            hi = total;
            if (!lo) continue;
            require(!exact, "inexact sum of duplicate constraint coefficients");
            if (n && std::signbit(lo) == std::signbit(parts_[n - 1])) {
                const auto next = hi + (lo + lo);
                if (next - hi == lo + lo) hi = next;
            }
            break;
        }
        return checked(hi);
    }
};

struct Stencils {
    const Array &nodes, &coefficients, &weights, &targets, &groups, &indptr;
};

bool has_lower(const Constraints& c) {
    return !absent(c.lower_nodes) || !absent(c.lower_coefficients) ||
           !absent(c.lower_weights) || !absent(c.lower_targets) || !absent(c.lower_indptr);
}

struct Input {
    wf_field_input_v1 request{};
    Vector fixed, penalty, weights, targets, data;
    std::vector<Index> pairs, indptr{0}, indices;
    std::vector<Label> groups;
    // Positive members only, in input order within each group.
    std::map<Label, std::vector<Index>> members;
    // Present only on request. It describes rows of two cell stencils.
    std::optional<cells::Builder> cell_rows;

    Input(const Observations& observations, const Geometry& geometry,
          const Constraints& c, bool fp32 = false, bool auto_gauge = true, bool describe_cells = false) {
        const auto& shape = observations.weights.shape;
        const Index n = size_of(shape);
        require(shape.size() == 3 && n > 0, "expected nonempty ZYX observation grid");
        if (describe_cells) cell_rows.emplace(cells::Shape{shape[0], shape[1], shape[2]});
        for (Index i = 0; i < 3; ++i) {
            checked(geometry.origin[i]);
            require(checked(geometry.spacing[i]) > 0, "spacing must be positive");
            request.shape_zyx[i] = shape[i];
            request.spacing_xyz[i] = geometry.spacing[i];
        }
        auto target_shape = shape;
        target_shape.push_back(3);
        real_array(observations.target, target_shape, "expected XYZ gradient per node");
        expect(observations.weights, shape, "invalid weight buffer");
        expect(observations.mask, shape, "invalid observation mask");
        for (const auto w : observations.weights.data)
            require(checked(w) > 0, "all grid weights must be positive");
        for (const auto m : observations.mask.data)
            require(m == 0 || m == 1, "expected binary observation mask");
        request.nodes = n;
        request.target_xyz = observations.target.data.data();
        request.weights = observations.weights.data.data();

        if (!absent(c.initial)) {
            real_array(c.initial, shape, "initial/grid shape mismatch");
            request.initial = c.initial.data.data();
        }
        require(checked(c.pair_weight) >= 0, "negative pair weight");
        if (!absent(c.pairs) && !(c.pairs.shape == std::vector<Index>{0} && c.pairs.data.empty())) {
            require(c.pairs.shape.size() == 2 && c.pairs.shape[1] == 2,
                    "pairs must contain two node indices per row");
            expect(c.pairs, c.pairs.shape, "invalid pair buffer");
            pairs.reserve(c.pairs.data.size());
            for (const double x : c.pairs.data) pairs.push_back(node(x, n));
            request.pair_count = pairs.size() / 2;
            request.pairs = pairs.data();
        }
        request.pair_weight = c.pair_weight;
        bool pinned = false;
        if (absent(c.fixed)) {
            fixed.resize(n, std::numeric_limits<double>::quiet_NaN());
        } else {
            expect(c.fixed, shape, "fixed/grid shape mismatch");
            fixed = c.fixed.data;
            for (const auto x : fixed) {
                if (std::isnan(x)) continue;
                checked(x);
                pinned = true;
            }
        }
        if (!absent(c.reference) || !absent(c.reference_weight)) {
            require(!absent(c.reference) && !absent(c.reference_weight),
                    "reference and reference_weight must be supplied together");
            real_array(c.reference, shape, "reference/grid shape mismatch");
            penalty = broadcast(c.reference_weight, shape, 0, "invalid reference weight shape");
            for (const double w : penalty) {
                require(w >= 0, "negative reference weight");
                if (w > 0) pinned = true;
            }
            request.reference = c.reference.data.data();
            request.reference_weight = penalty.data();
        }
        stencils({c.nodes, c.coefficients, c.weights, c.targets, c.groups, c.indptr});
        if (auto_gauge && !pinned && !anchors(fp32)) fixed[0] = 0;
        request.fixed = fixed.data();
    }

    Input(Index n, const Stencils& rows) {
        request.nodes = n;
        stencils(rows);
    }

    Input(Index n, const Constraints& c)
        : Input(n, Stencils{c.lower_nodes, c.lower_coefficients, c.lower_weights, c.lower_targets, {}, c.lower_indptr}) {}

    Input(const Input&) = delete;
    Input& operator=(const Input&) = delete;

    bool anchors(bool fp32 = false) const {
        if (!request.rows) return false;
        std::vector<Label> ptr(indptr.begin(), indptr.end());
        const auto gauge = fp32 ? wf_constraint_gauge_fp32_v1 : wf_constraint_gauge_v1;
        int anchored = 0;
        char error[256]{};
        if (gauge(request.rows, 0, data.size(), ptr.data(), data.data(), weights.data(),
                  groups.data(), &anchored, error))
            throw std::invalid_argument(wf::error_text(error));
        return anchored != 0;
    }

    void stencils(const Stencils& c) {
        if (absent(c.nodes)) {
            require(absent(c.coefficients) && absent(c.weights) && absent(c.targets) &&
                    absent(c.groups) && absent(c.indptr), "missing stencil node array");
            return;
        }
        const bool csr = !absent(c.indptr);
        if (csr) {
            require(c.nodes.shape.size() == 1 && c.indptr.shape.size() == 1 && c.indptr.shape[0],
                    "expected flat CSR arrays");
            expect(c.indptr, c.indptr.shape, "invalid CSR offset buffer");
            double previous = 0;
            for (double x : c.indptr.data) {
                require(x >= previous && x <= c.nodes.data.size() && x == std::trunc(x),
                        "invalid CSR row offsets");
                previous = x;
            }
            require(!c.indptr.data.front() && previous == c.nodes.data.size(), "invalid CSR endpoints");
        } else {
            require(c.nodes.shape.size() == 2 && c.nodes.shape[1] > 0, "expected [rows, slots] stencils");
        }
        const auto rows = csr ? c.indptr.data.size() - 1 : c.nodes.shape[0];
        const auto width = csr ? 0 : c.nodes.shape[1];
        expect(c.nodes, c.nodes.shape, "invalid stencil index buffer");
        real_array(c.coefficients, c.nodes.shape, "coefficient/stencil shape mismatch");
        weights = broadcast(c.weights, {rows}, 1, "invalid stencil weight shape");
        targets = broadcast(c.targets, {rows}, 0, "invalid stencil target shape");
        if (!absent(c.groups)) expect(c.groups, {rows}, "invalid stencil group shape");
        std::vector<Term> slots;
        for (Index i = 0; i < rows; ++i) {
            require(weights[i] >= 0, "negative stencil weight");
            const double g = absent(c.groups) ? -1 : c.groups.data[i];
            require(g >= -1 && g < 0x1p63 && std::trunc(g) == g, "invalid stencil group");
            groups.push_back(static_cast<Label>(g));
            if (g >= 0 && weights[i]) members[groups.back()].push_back(i);
            slots.clear();
            const auto first = csr ? static_cast<Index>(c.indptr.data[i]) : i * width;
            const auto end = csr ? static_cast<Index>(c.indptr.data[i+1]) : (i + 1) * width;
            if (cell_rows) {
                std::array<std::size_t, 16> ids{};
                const bool pair = !csr && width == 16 && g == -1;
                if (pair)
                    for (Index j = 0; j < 16; ++j) ids[j] = node(c.nodes.data[first + j], request.nodes);
                cell_rows->row(ids.data(), c.coefficients.data.data() + (pair ? first : 0), pair);
            }
            for (Index j = first; j < end; ++j) {
                const auto k = node(c.nodes.data[j], request.nodes);
                if (csr && j != first)
                    require(c.nodes.data[j-1] < c.nodes.data[j], "CSR columns must be sorted and distinct");
                if (const auto a = c.coefficients.data[j]) slots.push_back({k, a});
            }
            if (!csr) std::stable_sort(slots.begin(), slots.end(),
                                       [](Term a, Term b) { return a.index < b.index; });
            for (Index j = 0; j < slots.size();) {
                const auto index = slots[j].index;
                double coefficient = slots[j++].coefficient;
                if (j < slots.size() && slots[j].index == index) {
                    Sum sum;
                    sum.add(coefficient);
                    do sum.add(slots[j++].coefficient);
                    while (j < slots.size() && slots[j].index == index);
                    coefficient = sum.value(true);
                }
                if (coefficient) {
                    indices.push_back(index);
                    data.push_back(coefficient);
                }
            }
            indptr.push_back(data.size());
        }
        request.rows = rows;
        request.nnz = data.size();
        request.indptr = indptr.data();
        request.indices = indices.data();
        request.data = data.data();
        request.row_weights = weights.data();
        request.targets = targets.data();
        request.groups = groups.data();
    }
};

using device::device_ordinal;
using device::CloseLibrary;
using device::cuda_solver;

struct Profile {
    bool fp32, schwarz, relations;
    int device, policy;

    Profile(const SolveOptions& o, const Constraints& c)
        : fp32(o.dtype == "float32"), schwarz(o.method == "schwarz"),
          relations(o.method == "relations"), device(device_ordinal(o.device)),
          policy(o.preconditioner == "auto" ? WF_FIELD_AUTO :
                 o.preconditioner == "geometric" ? WF_FIELD_GEOMETRIC :
                 o.preconditioner == "amg" ? WF_FIELD_AMG :
                 o.preconditioner == "spectral" ? WF_FIELD_SPECTRAL : WF_FIELD_JACOBI) {
        require(schwarz || relations || o.method == "pcg", "unknown solve method");
        require(fp32 || o.dtype == "float64", "expected float32 or float64");
        require(policy != WF_FIELD_JACOBI || o.preconditioner == "jacobi", "unknown preconditioner");
        require((!fp32 && (device<0 || policy==WF_FIELD_GEOMETRIC)) || policy==WF_FIELD_JACOBI,
                "CUDA supports Jacobi or FP64 geometric");
        require(checked(o.rtol) > 0, "rtol must be positive");
        require(checked(o.field_atol) >= 0, "field_atol must be nonnegative");
        require(checked(o.robust_delta) >= 0, "robust_delta must be nonnegative");
        if (schwarz || relations || o.field_atol)
            require(!fp32 && device < 0, "Schwarz, relations and field_atol require CPU float64");
        if (schwarz) {
            require(policy != WF_FIELD_SPECTRAL, "Schwarz local solves do not support spectral");
            require(absent(c.nodes) && absent(c.reference), "Schwarz requires a grid with discrete pairs");
            require(o.chunk && o.coarse_factor != 1 && checked(o.local_rtol) > 0 &&
                    (o.coarse_kind == "trilinear" || o.coarse_kind == "aggregation"),
                    "invalid Schwarz options");
        }
        if (relations) require(o.outer_iterations && o.outer_iterations <= 1000000,
                               "relations require a bounded positive outer budget");
        else require(!has_lower(c) && !o.robust_delta, "lower bounds and Huber loss require relations");
    }
};

// Profile each Huber group by balancing its clipped scores on a
// median-centered interval. The clipped observations need only retain
// distances up to two deltas from the median.
using Wide = std::vector<long double>;

long double profile_group(const Input& in, const std::vector<Index>& members, Wide& errors,
                          long double delta) {
    long double mass = 0, total = 0;
    for (const auto i : members) {
        mass += in.weights[i];
        total += in.weights[i] * errors[i];
    }
    require(std::isfinite(total) && std::isfinite(mass), "invalid verification group reduction");
    if (!delta) {
        const auto center = total / mass;
        for (const auto i : members) errors[i] -= center;
        return center;
    }
    auto order = members;
    std::sort(order.begin(), order.end(), [&](Index i, Index j) { return errors[i] < errors[j]; });
    long double median = errors[order.back()], cumulative = 0;
    for (auto i : order) {
        cumulative += in.weights[i];
        if (cumulative >= mass * 0.5L) {
            median = errors[i];
            break;
        }
    }
    for (auto i : members) errors[i] = std::clamp(errors[i] - median, -2 * delta, 2 * delta);
    long double lo = -delta, hi = delta, offset = 0;
    for (int step = 0; step < std::numeric_limits<long double>::digits + 2; ++step) {
        offset = std::midpoint(lo, hi);
        if (offset == lo || offset == hi) break;
        long double score = 0;
        for (const auto i : members)
            score += in.weights[i] * std::clamp(errors[i] - offset, -delta, delta);
        if (!score) break;
        (score > 0 ? lo : hi) = offset;
    }
    for (auto i : members) errors[i] -= offset;
    return median + offset;
}

template<class Value>
Wide grid_residual(const wf_field_input_v1& p, Value value) {
    std::vector<long double> residual(p.nodes);
    for (Index axis = 0, stride = 1; axis < 3; ++axis) {
        const Index size = p.shape_zyx[2 - axis];
        for (Index i = 0; i < p.nodes; ++i) {
            if (i / stride % size == size - 1) continue;
            const auto j = i + stride;
            const auto weight = 0.5L * p.weights[i] + 0.5L * p.weights[j];
            const auto gradient = 0.5L * p.target_xyz[3 * i + axis] + 0.5L * p.target_xyz[3 * j + axis];
            const auto score = weight * (gradient * p.spacing_xyz[axis] - (value(j) - value(i)));
            residual[i] -= score;
            residual[j] += score;
        }
        stride *= size;
    }
    return residual;
}

double finish_norm(long double norm) {
    require(norm <= std::numeric_limits<double>::max(), "verification norm overflow");
    const auto converted = checked(static_cast<double>(norm));
    require(norm == 0 || converted > 0, "verification norm underflow");
    return converted;
}

Verification assessment(double error, double residual, double rhs, double rtol) {
    const auto scale = rhs ? rhs : 1;
    Verification result{residual, scale, error, !error && residual <= multiply(rtol, scale)};
    result.rhs_norm=rhs;
    return result;
}

// Recompute b-Ax from the unexpanded equations, including full group
// offsets. A second pass sets every free node to zero for the RHS norm.
// Neither pass uses the solver's products, preconditioner or recurrence.
double independent_norm(const Input& in, const Input& lower, const Array* field, long double delta,
                        Wide* centers = nullptr) {
    const auto& p = in.request;
    const auto value = [&](Index index) -> long double {
        if (field) return field->data[index];
        return std::isnan(in.fixed[index]) ? 0.0 : in.fixed[index];
    };
    auto residual = grid_residual(p, value);
    for (Index i = 0; i < p.pair_count; ++i) {
        const auto a = in.pairs[i * 2], b = in.pairs[i * 2 + 1];
        const auto score = p.pair_weight * (value(b) - value(a));
        residual[a] += score;
        residual[b] -= score;
    }
    const auto error = [&](const Input& rows, Index i) {
        long double r = rows.targets[i];
        for (Index t = rows.indptr[i]; t < rows.indptr[i + 1]; ++t)
            r -= rows.data[t] * value(rows.indices[t]);
        require(std::isfinite(r), "nonfinite constraint residual");
        return r;
    };
    const auto apply = [&](const Input& rows, Index i, long double r) {
        const auto score = rows.weights[i] * r;
        for (Index t = rows.indptr[i]; t < rows.indptr[i + 1]; ++t)
            residual[rows.indices[t]] += score * rows.data[t];
    };
    Wide errors(p.rows);
    for (Index i = 0; i < p.rows; ++i)
        if (in.weights[i]) errors[i] = error(in, i);
    for (const auto& [group, members] : in.members) {
        const auto center = profile_group(in, members, errors, delta);
        if (centers)
            for (const auto i : members) (*centers)[i] = center;
    }
    for (Index i = 0; i < p.rows; ++i)
        apply(in, i, delta ? std::clamp(errors[i], -delta, delta) : errors[i]);
    for (Index i = 0; i < lower.request.rows; ++i)
        if (lower.weights[i]) apply(lower, i, std::max(error(lower, i), 0.0L));
    long double norm = 0;
    for (Index i = 0; i < p.nodes; ++i) {
        if (!std::isnan(in.fixed[i])) continue;
        if (p.reference) residual[i] += p.reference_weight[i] * (p.reference[i] - value(i));
        require(std::isfinite(residual[i]), "nonfinite free equation");
        norm = std::hypot(norm, residual[i]);
    }
    return finish_norm(norm);
}

// Enclose the additional nonlinear forces at the saved field, then use
// the native certificate on the persistent quadratic part. A Huber group
// center can be approximate. As it moves to a root all scores move in
// the same direction, so their imbalance bounds each individual change.
constexpr double infinity = std::numeric_limits<double>::infinity();
struct Interval {
    double lo{}, hi{};

    static Interval enclosure(double left, double right) {
        const double a = std::nextafter(left, -infinity), b = std::nextafter(right, infinity);
        if (!std::isfinite(a) || !std::isfinite(b))
            throw std::overflow_error("unbounded extra force");
        return {a, b};
    }

    Interval operator+(Interval x) const { return enclosure(lo + x.lo, hi + x.hi); }
    Interval operator*(double a) const {
        return a < 0 ? enclosure(hi * a, lo * a) : enclosure(lo * a, hi * a);
    }
};

void enclose_scores(const Input& rows, const Array& field, double delta, const Wide& centers,
                    Vector& lo, Vector& hi) {
    std::vector<Interval> scores(rows.request.rows);
    std::map<Label, Interval> balance;
    for (Index i = 0; i < scores.size(); ++i) {
        if (!rows.weights[i]) continue;
        Interval r{rows.targets[i], rows.targets[i]};
        for (Index t = rows.indptr[i]; t < rows.indptr[i+1]; ++t) {
            const auto x = field.data[rows.indices[t]];
            r = r + Interval{x, x} * -rows.data[t];
        }
        if (delta) {
            if (std::abs(centers[i]) > std::numeric_limits<double>::max())
                throw std::overflow_error("unbounded Huber center");
            const auto shift = -static_cast<double>(centers[i]);
            r = r + Interval{shift, shift};
            r = {std::clamp(r.lo, -delta, delta), std::clamp(r.hi, -delta, delta)};
        } else {
            r = {std::max(r.lo, 0.0), std::max(r.hi, 0.0)};
        }
        scores[i] = r * rows.weights[i];
        if (rows.groups[i] >= 0) {
            auto& sum = balance[rows.groups[i]];
            sum = sum + scores[i];
        }
    }
    for (Index i = 0; i < scores.size(); ++i) {
        if (!rows.weights[i]) continue;
        auto score = scores[i];
        if (rows.groups[i] >= 0) {
            const auto sum = balance.at(rows.groups[i]);
            score = score + Interval{std::min(0.0, -sum.hi), std::max(0.0, -sum.lo)};
        }
        for (Index t = rows.indptr[i]; t < rows.indptr[i+1]; ++t) {
            const auto k = rows.indices[t];
            const auto v = Interval{lo[k], hi[k]} + score * rows.data[t];
            lo[k] = v.lo;
            hi[k] = v.hi;
        }
    }
}

double field_bound(const Input& in, const Input& lower, const Array& field, double delta,
                   const Wide& centers) {
    auto core = in.request;
    if (delta) core.rows = core.nnz = 0;
    static_cast<void>(FieldSystem{core});  // The certificate requires a validated quadratic core.
    const auto factor = detail::field_factor(core);
    const auto* x = field.data.data();
    if (!delta && !lower.request.rows)
        return detail::error_upper(factor, detail::residual_upper(core, x));
    Vector lo(core.nodes), hi(core.nodes);
    try {
        if (delta) enclose_scores(in, field, delta, centers, lo, hi);
        enclose_scores(lower, field, 0, {}, lo, hi);
    } catch (const std::overflow_error&) {
        return infinity;
    }
    const auto upper = detail::residual_upper(core, x, nullptr, lo.data(), hi.data());
    return detail::error_upper(factor, upper);
}

double anchor_error(const Input& input, const Array& field) {
    double worst = 0;
    for (Index i = 0; i < input.fixed.size(); ++i) {
        const auto x = checked(field.data[i]);
        if (!std::isnan(input.fixed[i]))
            worst = std::max(worst, std::abs(checked(x - input.fixed[i])));
    }
    return worst;
}

[[noreturn]] void io_error(const char* detail) {
    throw std::system_error(errno, std::generic_category(), detail);
}

// Write to an exclusively created sibling and publish with link(2), which
// cannot replace an existing run. Remove the staging name on every exit.
class Stage {
    std::string name_;
    std::FILE* stream_ = nullptr;
public:
    explicit Stage(const Path& output)
        : name_((output.parent_path() / ".wf-rows-XXXXXX").string()) {
        require(output.has_filename() && output.native().find('\0') == std::string::npos,
                "invalid prepared output name");
        int fd = mkstemp(name_.data());
        if (fd == -1) io_error("cannot create prepared input");
        stream_ = fdopen(fd, "wb");
        if (!stream_) {
            const auto failure = errno;
            close(fd);
            unlink(name_.c_str());
            errno = failure;
            io_error("cannot open prepared stream");
        }
    }
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;
    ~Stage() {
        if (stream_) std::fclose(stream_);
        unlink(name_.c_str());
    }

    void put(std::string_view data) {
        if (std::fwrite(data.data(), 1, data.size(), stream_) != data.size())
            io_error("cannot write prepared rows");
    }
    void publish(const Path& output) {
        if (std::fflush(stream_) || fsync(fileno(stream_))) io_error("cannot sync prepared rows");
        const int code = std::fclose(stream_);
        stream_ = nullptr;
        if (code) io_error("cannot close prepared rows");
        if (link(name_.c_str(), output.c_str())) io_error("cannot publish new prepared rows");
        const auto dir = output.has_parent_path() ? output.parent_path() : Path(".");
        const int fd = open(dir.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
        if (fd < 0) io_error("cannot open prepared parent");
        const int synced = fsync(fd);
        const int failure = errno;
        close(fd);
        if (synced) {
            errno = failure;
            io_error("prepared input linked, cannot sync parent");
        }
    }
};

template<class Number> void append(std::string& line, Number value) {
    char token[64];
    std::to_chars_result result{};
    if constexpr (std::is_floating_point_v<Number>) {
        result = std::to_chars(token, token + sizeof(token), checked(value), std::chars_format::general, 17);
    } else {
        result = std::to_chars(token, token + sizeof(token), value);
    }
    require(result.ec == std::errc{}, "cannot encode WFROWS1 number");
    if (!line.empty()) line.push_back(' ');
    line.append(token, result.ptr);
}

double mean(double a, double b) {
    const auto sum = a + b;
    const auto result = checked(std::isfinite(sum) ? sum * 0.5 : a * 0.5 + b * 0.5);
    require(result || a == -b, "unrepresentable prepared mean");
    return result;
}

// Keep source-left order followed by right-only columns, including when
// the two source stencils touch many of the same nodes.
void contrast(const Input& in, Index i, Index j, std::vector<Term>& terms) {
    terms.clear();
    const auto add = [&](Index node_index, double coefficient) {
        if (!coefficient) return;
        require(terms.size() < 65536, "prepared stencil too wide");
        terms.push_back({node_index, checked(coefficient)});
    };
    Index b = in.indptr[j];
    for (Index a = in.indptr[i]; a < in.indptr[i+1]; ++a) {
        while (b < in.indptr[j+1] && in.indices[b] < in.indices[a]) ++b;
        const bool common = b < in.indptr[j+1] && in.indices[b] == in.indices[a];
        add(in.indices[a], in.data[a] - (common ? in.data[b] : 0.0));
    }
    Index a = in.indptr[i];
    for (b = in.indptr[j]; b < in.indptr[j+1]; ++b) {
        while (a < in.indptr[i+1] && in.indices[a] < in.indices[b]) ++a;
        if (a == in.indptr[i+1] || in.indices[a] != in.indices[b]) add(in.indices[b], -in.data[b]);
    }
}

// Count before expanding quadratic groups. One pass computes the number of
// nonempty rows and term budget. A second pass streams them to staged output.
template<class Emit> void extra_rows(const Input& in, Emit emit) {
    const auto& p = in.request;
    for (Index i = 0; i < p.pair_count && p.pair_weight; ++i) {
        const auto a = in.pairs[2 * i], b = in.pairs[2 * i + 1];
        if (a == b) continue;
        const Term pair[]{{a, 1}, {b, -1}};
        emit(p.pair_weight, 0.0, pair);
    }
    for (Index i = 0; p.reference && i < p.nodes; ++i) {
        if (!p.reference_weight[i]) continue;
        const Term point[]{{i, 1}};
        emit(p.reference_weight[i], p.reference[i], point);
    }
    std::vector<Term> terms;
    for (Index i = 0; i < p.rows; ++i) {
        if (in.groups[i] >= 0 || !in.weights[i]) continue;
        terms.clear();
        require(in.indptr[i+1] - in.indptr[i] <= 65536, "prepared stencil too wide");
        for (Index j = in.indptr[i]; j < in.indptr[i+1]; ++j)
            terms.push_back({in.indices[j], in.data[j]});
        emit(in.weights[i], in.targets[i], terms);
    }
    // Emit groups in first positive encounter order. Numeric label order
    // can differ and would invalidate existing prepared input digests.
    for (Index first = 0; first < p.rows; ++first) {
        if (in.groups[first] < 0 || !in.weights[first]) continue;
        const auto& members = in.members.at(in.groups[first]);
        if (members.size() < 2 || members.front() != first) continue;
        Sum mass;
        for (const auto i : members) mass.add(in.weights[i]);
        const auto total = mass.value(false);
        for (Index l = 0; l < members.size(); ++l) {
            for (Index r = l + 1; r < members.size(); ++r) {
                const auto i = members[l], j = members[r];
                const auto [low, high] = std::minmax(in.weights[i], in.weights[j]);
                const auto weight = multiply(low, arithmetic::divide(high, total));
                const auto target = checked(in.targets[i] - in.targets[j]);
                contrast(in, i, j, terms);
                emit(weight, target, terms);
            }
        }
    }
}
}  // namespace

std::string evaluate_consensus(const Path& config, const Path& output) {
    const auto j = read_json(config);
    require(j.at("schema").str() == "consensus-v1" &&
            j.object().size() == (j.has("center_weights") ? 4U : 3U), "invalid consensus recipe");
    Recipe r;
    const auto input = [&](const char* key) {
        const auto path = config.parent_path() / j.at(key).str();
        require(std::filesystem::is_regular_file(path), "expected a consensus input file");
        r.inputs.emplace(path, file_hash(path));
        return path;
    };
    const auto field = load_array(input("field"));
    require(field.shape.size() == 3 && !field.data.empty() && !field.dtype.ends_with("b1"),
            "expected a numeric ZYX field");
    std::copy(field.shape.begin(), field.shape.end(), r.shape.begin());
    r.constraints.path = input("constraints");
    const auto c = constraints_for(r, {});
    const Input in(field.data.size(), Stencils{c.nodes, c.coefficients, c.weights, c.targets, c.groups, c.indptr});
    std::vector<Row> rows;
    for (Index i = 0; i < in.request.rows; ++i) {
        auto& row = rows.emplace_back(Row{in.weights[i], in.targets[i], {}});
        for (Index k = in.indptr[i]; k < in.indptr[i + 1]; ++k)
            row.terms.push_back({in.indices[k], in.data[k]});
    }
    const ConsensusOperator op(field.data.size(), rows, in.groups);
    Array residual{{rows.size()}, {}};
    if (j.has("center_weights")) {
        const auto center = load_array(input("center_weights"));
        require(center.shape == residual.shape && !center.dtype.ends_with("b1"), "expected one center weight per row");
        residual.data = op.residual(field.data, center.data);
    } else residual.data = op.residual(field.data);
    confirm_sources(r);
    transaction::Staging stage(std::filesystem::absolute(output).parent_path());
    const auto product = stage.path() / "residual.npy";
    save_array(product, residual);
    std::ostringstream result;
    result.imbue(std::locale::classic());
    result << R"({"schema":"consensus-result-v1","energy":)" << std::setprecision(17) << op.energy(field.data)
           << R"(,"rows":)" << rows.size() << R"(,"residual_sha256":)" << quote_json(file_hash(product)) << '}';
    transaction::save_json(stage.path() / "EVALUATION.json", result.str());
    stage.publish(output);
    return result.str();
}

SolveOptions SolveOptions::profile(const std::string& name, const std::string& method) {
    wf_field_input_v1 input{};
    wf_schwarz_options_v1 local{};
    int policy{};
    if (name.find('\0') != std::string::npos || method.find('\0') != std::string::npos ||
        wf_solver_profile_v1(name.c_str(), method.c_str(), &input, &policy, &local))
        throw std::invalid_argument("invalid resident solver profile or method");
    SolveOptions options;
    options.method = method;
    options.rtol = input.rtol;
    options.maxiter = input.maxiter;
    options.preconditioner = policy == WF_FIELD_AMG ? "amg" : "jacobi";
    if (method == "schwarz") {
        options.local_rtol = local.local_rtol;
        options.coarse_factor = local.coarse_factor;
    }
    return options;
}

static std::optional<Solution> solve_impl(const Observations& observations, const Geometry& geometry,
               const SolveOptions& options, const Constraints& constraints,
               const std::function<int(Index,double)>& progress) {
    const Profile profile(options, constraints);
    // A resident FP64 CUDA solve uses cell rows unless WF_CUDA_CELL_ROWS=0 selects CSR rows.
    // FP32 uses them only on request.
    const bool resident = profile.device >= 0 && !profile.schwarz && !profile.relations;
    const char* choice = resident ? std::getenv("WF_CUDA_CELL_ROWS") : nullptr;
    require(!choice || !std::strcmp(choice, "0") || !std::strcmp(choice, "1"),
            "WF_CUDA_CELL_ROWS expects 0 or 1");
    const bool requested = choice && *choice == '1';
    const bool geometric = resident && profile.policy==WF_FIELD_GEOMETRIC;
    require(!requested || !geometric,"geometric CUDA requires CSR rows");
    const bool describe = requested || (resident && !choice && !profile.fp32 && !geometric);
    Input in(observations, geometry, constraints, profile.fp32, !profile.relations, describe);
    in.request.device = profile.device;
    in.request.rtol = options.rtol;
    in.request.maxiter = options.maxiter;
    Solution result;
    const auto n = in.request.nodes;
    result.field = {observations.weights.shape, Vector(n, std::numeric_limits<double>::quiet_NaN())};
    auto* x = result.field.data.data();
    char error[256]{};
    if (profile.schwarz) {
        const wf_schwarz_options_v1 settings{
            options.chunk, options.halo, options.coarse_factor, options.direct_coarse_limit,
            options.local_maxiter, options.local_rtol, options.field_atol,
            options.coarse_kind == "trilinear" ? WF_SCHWARZ_TRILINEAR : WF_SCHWARZ_AGGREGATION,
            profile.policy, options.restricted, options.reuse_local};
        wf_schwarz_report_v1 report{};
        struct Monitor {
            const std::function<int(Index,double)>& notify;
            std::exception_ptr exception{};
            bool stopped=false;
        } monitor{progress};
        const wf_schwarz_callback_v1 callback=[](void* context, Index iteration, double residual) noexcept -> int {
            auto& state=*static_cast<Monitor*>(context);
            try {
                state.stopped=state.notify(iteration,residual)!=0;
                return state.stopped;
            } catch (...) {
                state.exception=std::current_exception();
                return 1;
            }
        };
        if (wf_schwarz_solve_v1(&in.request, &settings, x, n, &report, progress ? callback : nullptr, &monitor, error)) {
            if (monitor.exception) std::rethrow_exception(monitor.exception);
            if (monitor.stopped) return std::nullopt;
            throw std::runtime_error(wf::error_text(error));
        }
        result.iterations = report.iterations;
        result.residual = report.residual_norm;
        result.scale = report.residual_scale;
        result.converged = report.reason == WF_SCHWARZ_CONVERGED;
        result.local_rtol = report.local_rtol;
        constexpr const char* reasons[]{"converged", "iteration_limit", "breakdown", "field_accuracy"};
        require(report.reason >= 0 && report.reason <= WF_SCHWARZ_FIELD_ACCURACY, "invalid Schwarz reason");
        result.reason = reasons[report.reason];
        if (options.field_atol) result.field_error_bound = report.field_error_bound;
    } else if (profile.relations) {
        // The nonlinear solver owns its gauges. A bound that switches off
        // can remove the sole absolute witness in a frozen subproblem.
        Input lower(n, constraints);
        wf_relation_report_v1 report{};
        Vector factors(in.request.rows);
        std::vector<wf_relation_iteration_v1> history(options.outer_iterations);
        result.inner_history.resize(options.outer_iterations);
        if (wf_relations_solve_history_v1(&in.request, lower.request.rows ? &lower.request : nullptr,
                                  options.robust_delta, options.field_atol, options.outer_iterations,
                                  profile.policy, x, n, factors.data(), factors.size(),
                                  history.data(), result.inner_history.data(), history.size(), &report, error))
            throw std::runtime_error(wf::error_text(error));
        require(report.iterations && report.iterations <= history.size() &&
                result.inner_history[report.iterations-1] == report.inner.iterations, "invalid relation history");
        result.inner_history.resize(report.iterations);
        result.iterations = report.iterations;
        result.residual = report.norm;
        result.inner_iterations = report.inner.iterations;
        if (!report.converged)
            result.reason = !report.inner.converged ? "iteration_limit" :
                options.field_atol && report.norm <= options.rtol * report.scale ?
                "field_accuracy" : "outer_iteration_limit";
        result.scale = report.scale;
        result.converged = report.converged;
        if (options.field_atol) result.field_error_bound = report.bound;
    } else {
        wf_field_report_v1 report{};
        wf_field_preconditioner_v1 metadata{};
        wf_field_accuracy_v1 accuracy{};
        if (profile.device >= 0 || profile.fp32) {
            std::unique_ptr<void, CloseLibrary> library;
            const auto run = profile.device >= 0 ? cuda_solver(profile.fp32, profile.device, library) :
                                                   wf_field_solve_fp32_v1;
            const auto described = in.cell_rows ? in.cell_rows->description() : wf_field_cells_v1{};
            // Without a request, a library that lacks the entry points solves the CSR rows.
            const auto cells = described.rows ? device::cuda_cells_solver(profile.fp32, library, requested) : nullptr;
            if (geometric) {
                const auto solve_geometric=device::cuda_preconditioned(library);
                if (solve_geometric(&in.request,profile.policy,x,n,&report,&metadata,error))
                    throw std::runtime_error(wf::error_text(error));
            } else if (cells) {
                if (cells(&in.request, &described, x, n, &report, error))
                    throw std::runtime_error(wf::error_text(error));
            } else if (run(&in.request, x, n, &report, error)) {
                throw std::runtime_error(wf::error_text(error));
            }
        } else if (options.field_atol) {
            if (wf_field_solve_certified_v1(&in.request, profile.policy, options.field_atol, x, n,
                                            &report, &metadata, &accuracy, error))
                throw std::runtime_error(wf::error_text(error));
            result.field_error_bound = accuracy.error_upper;
        } else if (wf_field_solve_preconditioned_v1(&in.request, profile.policy, x, n,
                                                    &report, &metadata, error)) {
            throw std::runtime_error(wf::error_text(error));
        }
        const auto threshold = options.field_atol ? accuracy.threshold :
                               multiply(options.rtol, report.residual_scale);
        require(report.converged == (report.residual_norm <= threshold) &&
                (report.converged || report.iterations == options.maxiter),
                "invalid PCG receipt");
        result.iterations = report.iterations;
        result.residual = report.residual_norm;
        result.scale = report.residual_scale;
        result.converged = report.converged && (!options.field_atol || accuracy.accepted);
        if (!result.converged) result.reason = report.converged ? "field_accuracy" : "iteration_limit";
    }
    if (result.converged) result.reason = "converged";
    require(result.iterations <= (profile.relations ? options.outer_iterations : options.maxiter) &&
            checked(result.residual) >= 0 && checked(result.scale) > 0 &&
            (!options.field_atol || (result.field_error_bound >= 0 &&
             (!result.converged || result.field_error_bound <= options.field_atol))),
            "invalid field solver receipt");
    require(!anchor_error(in, result.field), "solver did not preserve hard anchors");
    return result;
}

Solution solve(const Observations& o, const Geometry& g, const SolveOptions& options, const Constraints& c) {
    return solve_impl(o,g,options,c,{}).value();
}

std::optional<Solution> solve_schwarz(const Observations& o, const Geometry& g, SolveOptions options,
                                      const Constraints& c, const std::function<int(Index,double)>& progress) {
    options.method = "schwarz";
    return solve_impl(o,g,options,c,progress);
}

Solution solve_schwarz(const Observations& o, const Geometry& g, SolveOptions options, const Constraints& c) {
    options.method = "schwarz";
    return solve(o, g, options, c);
}

Solution solve_relations(const Observations& o, const Geometry& g, SolveOptions options, const Constraints& c) {
    options.method = "relations";
    return solve(o, g, options, c);
}

Solution solve_certified(const Observations& o, const Geometry& g, const SolveOptions& options,
                         const Constraints& c) {
    require(options.field_atol > 0, "certification requires positive field_atol");
    return solve(o, g, options, c);
}

Verification verify_field(const Observations& observations, const Geometry& geometry,
                          const Array& field, double rtol, const Constraints& constraints) {
    return verify_field(observations, geometry, field, SolveOptions{.rtol = rtol}, constraints);
}

Verification verify_field(const Observations& observations, const Geometry& geometry,
                          const Array& field, const SolveOptions& options, const Constraints& constraints) {
    const Profile profile(options, constraints);
    expect(field, observations.weights.shape, "saved field/grid mismatch");
    Input lower(field.data.size(), constraints);
    Input in(observations, geometry, constraints, profile.fp32, !lower.anchors());
    in.request.device = -1;
    in.request.rtol = options.rtol;
    const auto error = anchor_error(in, field);
    Wide centers(options.field_atol && options.robust_delta ? in.request.rows : 0);
    const auto residual = independent_norm(in, lower, &field, options.robust_delta,
                                           centers.empty() ? nullptr : &centers);
    const auto rhs = independent_norm(in, lower, nullptr, options.robust_delta);
    auto result = assessment(error, residual, rhs, options.rtol);
    if (options.field_atol) {
        result.field_error_bound = error ? infinity :
            field_bound(in, lower, field, options.robust_delta, centers);
        result.converged &= result.field_error_bound <= options.field_atol;
    }
    return result;
}

Verification session_grid::verify(const Path& prepared, const Path& solved, Shape shape,
                                  const Geometry& geometry, const SolveOptions& options,
                                  const PagedVector* pending, const Path& fixed_path,
                                  const Path& prior_path, const Path& weight_path) {
    const Profile profile(options, {});
    require(!profile.fp32 && profile.device < 0 && options.method == "pcg" &&
            !options.field_atol && !options.robust_delta, "unsupported paged session verification");
    const std::vector<Index> dims(shape.begin(), shape.end());
    const auto count = size_of(dims);
    const auto [nz, ny, nx] = shape;
    const auto target = prepared / "target.npy";
    ArrayReader weights(prepared / "weights.npy"), mask(prepared / "observed.npy");
    require(count && weights.shape() == dims && mask.shape() == dims &&
            array_shape(target) == std::vector<Index>{nz, ny, nx, 3}, "prepared grid shape mismatch");
    std::optional<ArrayReader> field, support;
    if (pending) require(pending->size() == count, "checkpoint/grid shape mismatch");
    else {
        field.emplace(solved / "field.npy");
        support.emplace(solved / "observed.npy");
        require(field->shape() == dims && support->shape() == dims, "saved field/grid mismatch");
    }

    // Strips span multiple rows only when all X fit, and multiple planes only
    // when all YX fit. A one-node halo includes both incident edges per axis.
    constexpr Index strip = 8192;
    const Shape step{std::max<Index>(1, strip / (ny * nx)), std::max<Index>(1, strip / nx), strip};
    // A single fixed value or positive weight disables the gauge globally.
    // Input still validates every strip, including after the first anchor.
    auto any = [&](const ArrayReader& reader, auto predicate) {
        for (Index z = 0; z < nz; z += step[0])
            for (Index y = 0; y < ny; y += step[1])
                for (Index x = 0; x < nx; x += step[2]) {
                    const auto tile = reader.crop({z, y, x}, {std::min(nz, z + step[0]),
                        std::min(ny, y + step[1]), std::min(nx, x + step[2])});
                    if (std::any_of(tile.data.begin(), tile.data.end(), predicate)) return true;
                }
        return false;
    };
    std::optional<ArrayReader> pins, prior, penalty;
    Array scalar;
    bool gauge = true;
    if (!fixed_path.empty()) {
        pins.emplace(fixed_path);
        require(pins->shape() == dims, "fixed/grid shape mismatch");
        gauge = !any(*pins, [](double v) { return !std::isnan(v); });
    }
    require(prior_path.empty() == weight_path.empty(), "incomplete reference");
    if (!prior_path.empty()) {
        prior.emplace(prior_path);
        require(prior->shape() == dims, "reference/grid shape mismatch");
        if (array_shape(weight_path).empty()) {
            scalar = load_array(weight_path);
            gauge = gauge && scalar.data.at(0) == 0;
        } else {
            penalty.emplace(weight_path);
            require(penalty->shape() == dims, "invalid reference weight shape");
            gauge = gauge && !any(*penalty, [](double v) { return v > 0; });
        }
    }
    long double norm = 0, rhs = 0;
    double error = 0;
    auto scan = [&](Shape start) {
        Shape end, lo, hi;
        for (Index d = 0; d < 3; ++d) {
            end[d] = std::min(shape[d], start[d] + step[d]);
            lo[d] = start[d] ? start[d] - 1 : 0;
            hi[d] = std::min(shape[d], end[d] + 1);
        }
        Observations obs{load_crop(target, std::array{lo[0],lo[1],lo[2],Index{0}},
                                           std::array{hi[0],hi[1],hi[2],Index{3}}),
                         weights.crop(lo, hi), mask.crop(lo, hi)};
        Constraints constraints;
        if (pins) constraints.fixed = pins->crop(lo, hi);
        if (prior) {
            constraints.reference = prior->crop(lo, hi);
            constraints.reference_weight = penalty ? penalty->crop(lo, hi) : scalar;
        }
        Input in(obs, geometry, constraints, false, gauge && start == Shape{});
        Array values;
        if (pending) {
            values.shape = obs.weights.shape;
            values.data.reserve(in.request.nodes);
            for (Index z = lo[0]; z < hi[0]; ++z)
                for (Index y = lo[1]; y < hi[1]; ++y)
                    for (Index x = lo[2]; x < hi[2]; ++x)
                        values.data.push_back((*pending)[(z * ny + y) * nx + x]);
        } else {
            values = field->crop(lo, hi);
            require(support->crop(lo, hi).data == obs.mask.data, "support changed");
        }
        error = std::max(error, anchor_error(in, values));
        auto residual = grid_residual(in.request, [&](Index i) -> long double { return values.data[i]; });
        auto source = grid_residual(in.request, [&](Index i) -> long double {
            return std::isnan(in.fixed[i]) ? 0.0 : in.fixed[i];
        });
        // Exclude the halo from both reductions. Keep the resident verifier's
        // ZYX traversal and long-double summation order on the interior.
        for (Index z = start[0]; z < end[0]; ++z)
            for (Index y = start[1]; y < end[1]; ++y)
                for (Index x = start[2]; x < end[2]; ++x) {
                    const auto i = ((z-lo[0]) * values.shape[1] + (y-lo[1])) * values.shape[2] + (x-lo[2]);
                    if (!std::isnan(in.fixed[i])) continue;
                    if (prior) {
                        const long double target_value = in.request.reference[i];
                        const long double weight = in.request.reference_weight[i];
                        residual[i] += weight * (target_value - values.data[i]);
                        source[i] += weight * target_value;
                    }
                    require(std::isfinite(residual[i]) && std::isfinite(source[i]), "nonfinite free equation");
                    norm = std::hypot(norm, residual[i]);
                    rhs = std::hypot(rhs, source[i]);
                }
    };
    for (Index z = 0; z < nz; z += step[0])
        for (Index y = 0; y < ny; y += step[1])
            for (Index x = 0; x < nx; x += step[2])
                scan({z, y, x});
    return assessment(error, finish_norm(norm), finish_norm(rhs), options.rtol);
}

void session_grid::prepare_grid_rows(const Path& output, Shape shape, const Geometry& geometry,
                                     const ObservedGrid& grid) {
    for (Index axis = 0; axis < 3; ++axis) {
        checked(geometry.origin[axis]);
        require(checked(geometry.spacing[axis]) > 0, "spacing must be positive");
    }
    const auto nodes = grid.weights.size();
    Index rows = 0;
    for (const auto axis : shape) rows += nodes - nodes / axis;
    require(rows <= spill_rows && rows * 2 <= spill_terms, "prepared edge row budget exceeded");
    Stage stage(output);
    std::string line = "WFROWS1";
    Index bytes = 0;
    auto flush = [&] {
        line.push_back('\n');
        require(line.size() <= spill_byte_limit - bytes, "prepared byte limit exceeded");
        stage.put(line);
        bytes += line.size();
        line.clear();
    };
    for (auto axis : shape) append(line, axis);
    require(grid.penalties <= spill_rows - rows && grid.penalties <= spill_terms - 2 * rows,
            "prepared row or term limit exceeded");
    const bool gauge = !grid.anchors && !grid.penalties;
    append(line, gauge ? 1 : grid.anchors);
    append(line, rows + grid.penalties);
    flush();
    if (gauge) {
        append(line, 0);
        append(line, 0.0);
        flush();
    } else if (grid.anchors) {
        for (Index i = 0; i < nodes; ++i) {
            const double value = grid.fixed[i];
            if (std::isnan(value)) continue;
            append(line, i);
            append(line, value);
            flush();
        }
    }
    for (Index i = 0; i < nodes; ++i) {
        Index stride = 1;
        for (Index a = 0; a < 3; ++a) {
            const auto size = shape[2-a];
            const auto j = i + stride;
            const bool boundary = i / stride % size == size - 1;
            stride *= size;
            if (boundary) continue;
            append(line, mean(grid.weights[i], grid.weights[j]));
            append(line, multiply(mean(grid.target[a][i], grid.target[a][j]), geometry.spacing[a]));
            append(line, 2);
            append(line, i);
            append(line, -1);
            append(line, j);
            append(line, 1);
            flush();
        }
    }
    // WFROWS1 orders point penalties after every edge, including at fixed nodes.
    for (Index i = 0; grid.penalties && i < nodes; ++i) {
        const double weight = grid.penalty[grid.penalty.size() == 1 ? 0 : i];
        if (!weight) continue;
        append(line, weight);
        append(line, grid.reference[i]);
        append(line, 1);
        append(line, i);
        append(line, 1);
        flush();
    }
    stage.publish(output);
}

void prepare_rows(const Path& output, const Observations& observations, const Geometry& geometry,
                  const Constraints& constraints, bool spill) {
    require(!has_lower(constraints), "WFROWS1 has no lower-bound penalties");
    require(absent(constraints.initial), "WFROWS1 has no initial iterate, use a separate WFSEED1 input");
    require(size_of(observations.weights.shape) <= (spill ? spill_nodes : 65536),
            "prepared node limit exceeded");
    Input in(observations, geometry, constraints);
    const auto& p = in.request;
    const auto row_limit = spill ? spill_rows : 131072;
    const auto term_limit = spill ? spill_terms : 262144;
    const auto byte_limit = spill ? spill_byte_limit : problem_byte_limit;
    Index rows = 0, terms = 0;
    for (const auto axis : p.shape_zyx) rows += p.nodes - p.nodes / axis;
    require(rows <= row_limit, "prepared edge row budget exceeded");
    terms = rows * 2;
    Index capacity = row_limit - rows;
    for (const auto& [group, members] : in.members) {
        const auto n = members.size();
        require(n <= capacity * 2 + 1 && n * (n - 1) / 2 <= capacity,
                "expanded group row budget exceeded");
        capacity -= n * (n - 1) / 2;
    }
    extra_rows(in, [&](double weight, double target, std::span<const Term> row) {
        require(checked(weight) > 0, "invalid prepared weight");
        checked(target);
        if (row.empty()) {
            require(target == 0, "cannot encode a nonzero constant constraint");
            return;
        }
        require(rows < row_limit && row.size() <= term_limit - terms, "prepared row or term limit exceeded");
        ++rows;
        terms += row.size();
    });
    const auto anchors = std::count_if(in.fixed.begin(), in.fixed.end(), [](double x) {
        return std::isfinite(x);
    });

    Stage stage(output);
    Index bytes = 0;
    std::string line;
    const auto flush = [&] {
        line.push_back('\n');
        require(line.size() <= byte_limit - bytes, "prepared byte limit exceeded");
        stage.put(line);
        bytes += line.size();
        line.clear();
    };
    line = "WFROWS1";
    for (const auto axis : p.shape_zyx) append(line, axis);
    append(line, anchors);
    append(line, rows);
    flush();
    for (Index i = 0; i < p.nodes; ++i) {
        if (std::isnan(in.fixed[i])) continue;
        append(line, i);
        append(line, in.fixed[i]);
        flush();
    }
    for (Index i = 0; i < p.nodes; ++i) {
        Index stride = 1;
        for (Index a = 0; a < 3; ++a) {
            const auto size = p.shape_zyx[2-a];
            const auto j = i + stride;
            const bool boundary = i / stride % size == size - 1;
            stride *= size;
            if (boundary) continue;
            const auto gradient = mean(p.target_xyz[3*i+a], p.target_xyz[3*j+a]);
            append(line, mean(p.weights[i], p.weights[j]));
            append(line, multiply(gradient, p.spacing_xyz[a]));
            append(line, 2);
            append(line, i);
            append(line, -1);
            append(line, j);
            append(line, 1);
            flush();
        }
    }
    extra_rows(in, [&](double weight, double target, std::span<const Term> row) {
        if (row.empty()) return;
        append(line, weight);
        append(line, target);
        append(line, row.size());
        for (auto [index, coefficient] : row) {
            append(line, index);
            append(line, coefficient);
        }
        flush();
    });
    stage.publish(output);
}
}  // namespace wf::flow
