#include "wf/energy.h"

#include "arithmetic.hpp"
#include "accuracy.hpp"
#include "wf/checkpoint.h"
#include "wf/field.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cstdio>
#include <limits>
#include <unordered_map>

namespace {
using wf::Vector;
using wf::arithmetic::require;
using Field = wf_field_input_v1;
using Box = wf_energy_box_v1;
using Rows = wf_energy_rows_v1;
using Index = std::size_t;
using Key = std::int64_t;
constexpr double inf = std::numeric_limits<double>::infinity();

template<class F> int call(char* error, F work) noexcept {
    if (error) *error = 0;
    try {
        work();
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "native field energy failure");
    }
    return 1;
}

void require_ieee() {
    static_assert(std::numeric_limits<double>::is_iec559);
    volatile double least = std::numeric_limits<double>::denorm_min();
    require(std::fegetround() == FE_TONEAREST && std::bit_cast<std::uint64_t>(least + least) == 2,
            "field checks require round-to-nearest and gradual underflow");
}

Index volume(const Index* shape) {
    Index n = 1;
    for (int k = 0; k < 3; ++k) {
        require(shape[k] && n <= static_cast<Index>(std::numeric_limits<Key>::max()) / shape[k],
                "invalid grid dimensions");
        n *= shape[k];
    }
    return n;
}

void check_crop(const Field& p, const Box& box, bool guard) {
    require(volume(p.shape_zyx) == p.nodes && p.nodes <= std::vector<wf::XYZ>().max_size() &&
            p.initial && p.fixed && !p.pair_count && !p.reference && !p.reference_weight,
            "invalid energy crop");
    volume(box.grid);
    for (int k = 0; k < 3; ++k) {
        const Index n = p.shape_zyx[k];
        require(box.origin[k] < box.grid[k] && n <= box.grid[k] - box.origin[k] &&
                box.begin[k] < box.end[k] && box.end[k] <= n, "invalid owned box");
        if (guard)
            require((box.begin[k] || !box.origin[k]) &&
                    (box.end[k] < n || box.origin[k] + n == box.grid[k]), "missing energy halo");
    }
    for (Index i = 0; i < p.nodes; ++i)
        require(std::isfinite(p.initial[i]) && !std::isinf(p.fixed[i]), "invalid crop values");
    if (!guard) return;
    require_ieee();
    require(p.target_xyz && p.weights, "missing energy observations");
    for (auto h : p.spacing_xyz)
        require(std::isfinite(h) && h > 0, "invalid energy spacing");
    for (Index i = 0; i < p.nodes; ++i) {
        require(std::isfinite(p.weights[i]) && p.weights[i] > 0, "invalid energy weights");
        for (int k = 0; k < 3; ++k)
            require(std::isfinite(p.target_xyz[3 * i + k]), "invalid energy target");
    }
}

// Every operation is rounded outwards, including each term of sparse
// products and reductions. No assumption about a BLAS summation order.
double outward(double value, double direction) {
    const double result = std::nextafter(value, direction);
    if (!std::isfinite(value) || !std::isfinite(result))
        throw std::overflow_error("unbounded energy interval");
    return result;
}

struct Interval {
    double lo{}, hi{};
};

Interval point(double value) { return {value, value}; }

Interval operator+(Interval a, Interval b) {
    return {outward(a.lo + b.lo, -inf), outward(a.hi + b.hi, inf)};
}

Interval operator-(Interval a, Interval b) {
    return {outward(a.lo - b.hi, -inf), outward(a.hi - b.lo, inf)};
}

Interval operator*(Interval a, double scale) {
    if (scale < 0) std::swap(a.lo, a.hi);
    return {outward(a.lo * scale, -inf), outward(a.hi * scale, inf)};
}

Interval operator*(Interval a, Interval b) {
    const auto left = a * b.lo, right = a * b.hi;
    return {std::min(left.lo, right.lo), std::max(left.hi, right.hi)};
}

template<class Visit> void owned(const Field& p, const Box& box, Visit visit) {
    Index j = 0;
    for (auto z = box.begin[0]; z < box.end[0]; ++z)
        for (auto y = box.begin[1]; y < box.end[1]; ++y) {
            const auto plane = (z * p.shape_zyx[1] + y) * p.shape_zyx[2];
            for (auto x = box.begin[2]; x < box.end[2]; ++x)
                visit(plane + x, j++);
        }
}

// Form each node's original residual directly, before any cancellation
// between a rounded right-hand side and a rounded matrix-vector product.
template<class Lift>
auto flux_at(const Field& p, const double* values, Index node, Lift lift) {
    decltype(lift(0.0)) result{};
    Index stride = 1;
    for (int k = 0; k < 3; ++k) {
        const auto dim = p.shape_zyx[2 - k], coord = (node / stride) % dim;
        const auto flux = [&](Index a, Index b) {
            const auto mean = lift(p.target_xyz[3 * a + k]) * 0.5 + lift(p.target_xyz[3 * b + k]) * 0.5;
            const auto mass = lift(p.weights[a]) * 0.5 + lift(p.weights[b]) * 0.5;
            return (mean * p.spacing_xyz[k] - (lift(values[b]) - lift(values[a]))) * mass;
        };
        if (coord) result = result + flux(node - stride, node);
        if (coord + 1 < dim) result = result - flux(node, node + stride);
        stride *= dim;
    }
    return result;
}

Interval grid_flux(const Field& p, const double* values, Index node) {
    return flux_at(p, values, node, point);
}

Index validate_slots(const Rows& s) {
    require(s.width && s.rows <= std::vector<Index>().max_size() / s.width &&
            (!s.rows || (s.nodes && s.coefficients && s.targets && s.weights && s.groups)) &&
            (!s.exterior_count || (s.exterior && s.exterior_values)), "invalid stencil buffers");
    for (Index r = 0; r < s.rows; ++r)
        require(s.groups[r] >= -1 && std::isfinite(s.targets[r]) &&
                std::isfinite(s.weights[r]) && s.weights[r] >= 0, "invalid energy row");
    for (Index j = 0; j < s.rows * s.width; ++j)
        require(s.nodes[j] >= 0 && std::isfinite(s.coefficients[j]), "invalid stencil slot");
    return s.rows * s.width;
}

// Dense fixed-width slots and conditional CSR rows share the same interval
// operator. Exterior values participate in the group offset, but displacement
// is zero outside the crop so the adjoint need only reach local nodes.
struct Terms {
    Index rows{}, width{};
    const Index *offsets{}, *indices{};
    const double *data{}, *weights{}, *targets{};
    const Key* groups{};
    const double* exterior{};
    std::vector<Index> mapped;

    Terms() = default;
    explicit Terms(const Field& p)
        : rows(p.rows), offsets(p.indptr), indices(p.indices), data(p.data),
          weights(p.row_weights), targets(p.targets), groups(p.groups) {
        require(rows <= std::vector<Interval>().max_size() && (!p.nnz || (data && indices)) &&
                (!rows || (offsets && weights && targets && groups && !offsets[0] &&
                           offsets[rows] == p.nnz)), "invalid conditional CSR");
        for (Index i = 0; i < rows; ++i)
            require(offsets[i] <= offsets[i + 1] && offsets[i + 1] <= p.nnz &&
                    groups[i] >= -1 && std::isfinite(targets[i]) && std::isfinite(weights[i]) &&
                    weights[i] >= 0, "invalid conditional energy row");
        for (Index i = 0; i < p.nnz; ++i)
            require(indices[i] < p.nodes && std::isfinite(data[i]), "invalid conditional energy slot");
    }

    explicit Terms(const Rows& s)
        : rows(s.rows), width(s.width), data(s.coefficients), weights(s.weights),
          targets(s.targets), groups(s.groups), exterior(s.exterior_values), mapped(validate_slots(s)) {}

    template<class F> void each(Index row, F visit) const {
        const Index begin = width ? row * width : offsets[row];
        const Index end = width ? begin + width : offsets[row + 1];
        for (auto j = begin; j < end; ++j)
            if (data[j]) visit(width ? mapped[j] : indices[j], data[j]);
    }

    std::vector<Interval> reaction(const double* values, Index count) const {
        if (!rows) return {};
        struct Group { Interval mass, moment; };
        std::unordered_map<Key, Group> groups_by_id;
        std::vector<Interval> residual(rows);
        for (Index i = 0; i < rows; ++i) {
            if (!weights[i]) continue;
            auto r = point(targets[i]);
            each(i, [&](Index node, double a) {
                r = r - point(node < count ? values[node] : exterior[node - count]) * a;
            });
            residual[i] = r;
            if (groups[i] >= 0) {
                auto& group = groups_by_id[groups[i]];
                group.mass = group.mass + point(weights[i]);
                group.moment = group.moment + r * weights[i];
            }
        }
        for (auto& [id, group] : groups_by_id) {
            if (group.mass.lo <= 0) throw std::overflow_error("unresolved group mass");
            const Interval inv{outward(1 / group.mass.hi, -inf), outward(1 / group.mass.lo, inf)};
            group.moment = group.moment * inv;
        }
        std::vector<Interval> result(count);
        for (Index i = 0; i < rows; ++i) {
            if (!weights[i]) continue;
            auto r = residual[i];
            if (groups[i] >= 0) r = r - groups_by_id.at(groups[i]).moment;
            const auto flux = r * weights[i];
            each(i, [&](Index node, double a) {
                if (node < count) result[node] = result[node] + flux * a;
            });
        }
        return result;
    }
};

Terms local_terms(const Field& p, const Box& box, const Rows& s) {
    Terms terms(s);
    const auto full = volume(box.grid);
    Index outside = 0;
    for (Index j = 0; j < terms.mapped.size(); ++j) {
        if (!s.coefficients[j]) continue;
        auto flat = static_cast<Index>(s.nodes[j]);
        require(flat < full, "stencil node outside grid");
        Index local = 0, stride = 1;
        bool inside = true;
        for (int k = 2; k >= 0; --k) {
            const auto coord = flat % box.grid[k];
            flat /= box.grid[k];
            if (coord < box.origin[k] || coord - box.origin[k] >= p.shape_zyx[k]) {
                inside = false;
                break;
            }
            local += (coord - box.origin[k]) * stride;
            stride *= p.shape_zyx[k];
        }
        if (!inside) {
            require(outside < s.exterior_count && s.exterior[outside] == s.nodes[j] &&
                    std::isfinite(s.exterior_values[outside]), "missing or reordered exterior energy slot");
            local = p.nodes + outside++;
        }
        terms.mapped[j] = local;
    }
    require(outside == s.exterior_count, "unexpected exterior energy slots");
    return terms;
}

double step(const Field& p, const Box& box, const Vector& start, const double* core) {
    auto moved = start;
    bool changed = false;
    owned(p, box, [&](Index i, Index j) {
        if (start[i] != core[j]) {
            moved[i] += core[j] - start[i];
            changed = true;
        }
    });
    if (!changed) return 1;
    const auto r = wf::field_residual(p, start);
    const auto after = wf::field_residual(p, moved);
    double slope = 0, curvature = 0;
    owned(p, box, [&](Index i, Index j) {
        const auto d = core[j] - start[i];
        slope += r[i] * d;
        curvature += (r[i] - after[i]) * d;
    });
    if (!(curvature > 0 && std::isfinite(slope))) return 0;
    return 2 * slope >= curvature ? 1 : std::max(0.0, slope / curvature);
}

double energy_upper(const Field& p, const Box& box, const Terms& terms,
                    const Vector& start, const double* core) {
    auto end = start;
    bool changed = false;
    owned(p, box, [&](Index i, Index j) {
        end[i] = core[j];  // Substitute the decoded endpoint, not a rounded increment.
        if (end[i] != start[i]) changed = true;
    });
    if (!changed) return 0;
    try {
        const auto first = terms.reaction(start.data(), p.nodes);
        const auto last = terms.reaction(end.data(), p.nodes);
        double upper = 0;
        // E(end)-E(start) = -(end-start) dot (r_start+r_end), unhalved.
        owned(p, box, [&](Index i, Index) {
            if (end[i] == start[i]) return;
            auto sum = grid_flux(p, start.data(), i) + grid_flux(p, end.data(), i);
            if (!first.empty()) sum = sum + first[i] + last[i];
            const auto gain = (point(end[i]) - point(start[i])) * sum;
            upper = outward(upper - gain.lo, inf);
        });
        return upper;
    } catch (const std::overflow_error&) {
        return inf;
    }
}

wf_energy_update_v1 finish(const Field& p, const Box& box, const Rows* original,
                           bool guard, bool damp, double* core, std::uint8_t* exact,
                           double* delta, Index n) {
    check_crop(p, box, guard);
    Index expected = 1;
    for (int k = 0; k < 3; ++k) expected *= box.end[k] - box.begin[k];
    require(n == expected, "incorrect energy core size");
    wf_energy_update_v1 result{1, 0, inf, inf, 0, 0};
    owned(p, box, [&](Index i, Index j) {
        exact[j] = std::isfinite(p.fixed[i]);
        if (exact[j]) {
            result.has_exact = 1;
            core[j] = p.fixed[i];
        }
        require(std::isfinite(core[j]), "nonfinite step proposal");
    });
    if (guard) {
        Vector start(p.nodes);
        for (Index i = 0; i < p.nodes; ++i)
            start[i] = std::isfinite(p.fixed[i]) ? p.fixed[i] : p.initial[i];
        if (damp) {
            result.step = step(p, box, start, core);
            if (result.step != 1)
                owned(p, box, [&](Index i, Index j) {
                    core[j] = result.step == 0 ? start[i] : start[i] + result.step * (core[j] - start[i]);
                });
        }
        const auto terms = original ? local_terms(p, box, *original) : Terms(p);
        bool encoded = true;
        try {
            wf::preview_core(core, result.has_exact ? exact : nullptr, n, delta);
        } catch (const std::invalid_argument&) {
            encoded = false;
        }
        if (encoded) result.normal_upper = energy_upper(p, box, terms, start, delta);
        if (result.normal_upper <= 0) {
            result.decision = 1;
        } else {
            result.has_exact = 1;
            std::fill_n(exact, n, 1);
            if (!encoded || !std::equal(core, core + n, delta))
                result.lossless_upper = energy_upper(p, box, terms, start, core);
            if (result.lossless_upper <= 0) {
                result.decision = 2;
            } else {
                result.step = 0;
                result.decision = 3;
                owned(p, box, [&](Index i, Index j) { core[j] = start[i]; });
            }
        }
    }
    owned(p, box, [&](Index i, Index j) {
        delta[j] = (result.decision == 1 ? delta[j] : core[j]) - p.initial[i];
        require(std::isfinite(delta[j]), "nonfinite owned update");
        result.change = std::max(result.change, std::abs(delta[j]));
    });
    return result;
}

// Keep the larger component as scale and accumulate squared ratios. For a
// lower bound, round nonnegative values downward and clamp at zero. This
// also bounds the reduction across crops without relying on libm hypot
// being correctly rounded.
class NormBound {
    double peak_{}, sum_{}, direction_;

    double round(double value) const { return std::max(0.0, outward(value, direction_)); }

    double square_ratio(double value, double scale) const {
        const double ratio = round(value / scale);
        return round(ratio * ratio);
    }

public:
    explicit NormBound(bool upper) : direction_(upper ? inf : -inf) {}

    void add(double value) {
        if (!value) return;
        if (value > peak_) {
            sum_ = peak_ ? round(1 + round(sum_ * square_ratio(peak_, value))) : 1;
            peak_ = value;
        } else {
            sum_ = round(sum_ + square_ratio(value, peak_));
        }
    }

    double result() const { return peak_ ? round(peak_ * round(std::sqrt(sum_))) : 0; }
};

void verify_crop(const Field& p, const Field& reference, const Box& box,
                 const wf_energy_reactions_v1& reactions, wf_energy_check_v1& state) {
    check_crop(p, box, true);
    require(std::equal(p.shape_zyx, p.shape_zyx + 3, reference.shape_zyx) &&
            p.nodes == reference.nodes && p.rtol > 0 && std::isfinite(p.rtol),
            "invalid energy verification field");
    require(!reactions.count || (reactions.keys && reactions.current && reactions.reference &&
            reactions.count <= std::vector<Interval>().max_size()), "invalid stencil reactions");
    Vector anchored(p.nodes);
    for (Index i = 0; i < p.nodes; ++i)
        if (std::isfinite(p.fixed[i])) anchored[i] = p.fixed[i];

    // The nominal norms are useful diagnostics; neither enters the gate.
    const auto r = wf::field_residual(p, {p.initial, p.nodes});
    const auto r0 = wf::field_residual(reference, anchored);
    if (!reactions.count) {
        // Zero-weight rows may still have local slots in the restricted CSR.
        for (const Field* crop : {&p, &reference})
            for (Index i = 0; i < crop->rows; ++i)
                require(!crop->row_weights[i] || crop->indptr[i] == crop->indptr[i + 1],
                        "missing original reaction bounds");
    }
    owned(p, box, [&](Index i, Index) {
        if (std::isfinite(p.fixed[i])) {
            state.anchor_error = std::max(state.anchor_error, std::abs(p.initial[i] - p.fixed[i]));
            ++state.anchors;
        } else {
            state.norm = std::hypot(state.norm, r[i]);
            state.reference_norm = std::hypot(state.reference_norm, r0[i]);
        }
    });
    if (!std::isfinite(state.upper)) return;
    try {
        NormBound upper(true), lower(false);
        upper.add(state.upper);
        lower.add(state.lower);
        Index cursor = 0;
        owned(p, box, [&](Index i, Index) {
            if (std::isfinite(p.fixed[i])) return;
            auto current = grid_flux(p, p.initial, i);
            auto ref = grid_flux(p, anchored.data(), i);
            if (cursor < reactions.count) {
                const auto x = i % p.shape_zyx[2];
                const auto zy = i / p.shape_zyx[2];
                const auto z = zy / p.shape_zyx[1], y = zy % p.shape_zyx[1];
                const Key node = (((z + box.origin[0]) * box.grid[1] + y + box.origin[1]) *
                                  box.grid[2]) + x + box.origin[2];
                // Both inventories are monotone. Search only when a gap
                // between X runs skips one or more reaction nodes.
                if (reactions.keys[cursor] < node)
                    cursor = std::lower_bound(reactions.keys + cursor, reactions.keys + reactions.count,
                                              node) - reactions.keys;
                if (cursor < reactions.count && reactions.keys[cursor] == node) {
                    const auto add = [cursor](Interval a, const double* data) {
                        const Interval b{data[cursor * 2], data[cursor * 2 + 1]};
                        require(b.lo <= b.hi, "invalid original reaction enclosure");
                        return a + b;
                    };
                    current = add(current, reactions.current);
                    ref = add(ref, reactions.reference);
                    ++cursor;
                }
            }
            upper.add(std::max(std::abs(current.lo), std::abs(current.hi)));
            lower.add(std::max({0.0, ref.lo, -ref.hi}));
        });
        state.upper = upper.result();
        state.lower = lower.result();
        const double gate = std::max(0.0, std::nextafter(p.rtol * state.lower, -inf));
        state.converged = state.anchor_error == 0 && state.upper <= gate;
    } catch (const std::overflow_error&) {
        state.upper = inf;
        state.lower = 0;
        state.converged = 0;
    }
}
}  // namespace

extern "C" int wf_energy_finish_v1(const Field* field, const Box* box, const Rows* original,
                                   int guard, int damp, double* core, std::uint8_t* exact,
                                   double* delta, Index capacity, wf_energy_update_v1* result,
                                   char error[256]) {
    return call(error, [&] {
        require(field && box && core && exact && delta && result, "missing energy buffers");
        *result = finish(*field, *box, original, guard, damp, core, exact, delta, capacity);
    });
}

extern "C" int wf_energy_residual_v1(const Field* field, const std::uint8_t* mask,
                                     double* output, Index capacity, char error[256]) {
    return call(error, [&] {
        require(field && field->initial && mask && output && capacity >= field->nodes,
                "invalid residual buffers");
        const auto r = wf::field_residual(*field, {field->initial, field->nodes});
        for (Index i = 0; i < field->nodes; ++i) output[i] = mask[i] ? 0 : r[i];
    });
}

extern "C" int wf_energy_keys_v1(const Rows* rows, Key* keys, Index capacity, Index* count,
                                 char error[256]) {
    return call(error, [&] {
        require(rows && count && capacity >= validate_slots(*rows) && (keys || !capacity),
                "invalid energy keys");
        Index n = 0;
        for (Index j = 0; j < rows->rows * rows->width; ++j)
            if (rows->weights[j / rows->width] && rows->coefficients[j]) keys[n++] = rows->nodes[j];
        if (n) {
            std::sort(keys, keys + n);
            n = std::unique(keys, keys + n) - keys;
        }
        *count = n;
    });
}

extern "C" int wf_energy_reaction_v1(const Rows* rows, const Key* keys, Index count,
                                     const double* values, double* intervals, char error[256]) {
    return call(error, [&] {
        require(rows && count <= std::vector<Interval>().max_size() &&
                (!count || (keys && values && intervals)), "invalid reaction buffers");
        require_ieee();
        Terms terms(*rows);
        for (Index i = 0; i < count; ++i)
            require((!i || keys[i - 1] < keys[i]) && std::isfinite(values[i]), "invalid reaction keys");
        for (Index j = 0; j < terms.mapped.size(); ++j) {
            if (!rows->coefficients[j] || !rows->weights[j / rows->width]) continue;
            require(count, "missing energy nodes");
            const auto key = std::lower_bound(keys, keys + count, rows->nodes[j]);
            require(key != keys + count && *key == rows->nodes[j], "missing energy node");
            terms.mapped[j] = key - keys;
        }
        if (!count) return;
        require(terms.rows, "unexpected reaction keys");
        try {
            const auto reactions = terms.reaction(values, count);
            for (Index i = 0; i < count; ++i) {
                intervals[i * 2] = reactions[i].lo;
                intervals[i * 2 + 1] = reactions[i].hi;
            }
        } catch (const std::overflow_error&) {
            for (Index i = 0; i < count; ++i) {
                intervals[i * 2] = -inf;
                intervals[i * 2 + 1] = inf;
            }
        }
    });
}

extern "C" int wf_energy_check_crop_v1(const Field* field, const Field* reference, const Box* box,
                                       const wf_energy_reactions_v1* reactions,
                                       wf_energy_check_v1* state, char error[256]) {
    return call(error, [&] {
        require(field && reference && box && reactions && state, "missing verification buffers");
        verify_crop(*field, *reference, *box, *reactions, *state);
    });
}

namespace wf::detail {
namespace {
double up(double value) {
    return value == 0 ? 0 : outward(value, inf);
}

// For row r, |a_r x - centre| <= sqrt(E / w_r). Two members of
// one group cancel the centre. A path of resistance R contributes at
// most ||a_r||_1 sqrt(R E) to the difference from a constant field.
double row_resistance(const Field& p, double path) {
    struct Witness {
        double lower = -inf, upper = inf;
        double lower_cost = 0, upper_cost = 0;
    };
    const Terms terms(p);
    std::unordered_map<Key, Witness> groups;
    double radius = up(std::sqrt(path));
    double best = inf;
    for (Index i = 0; i < p.rows; ++i) {
        if (!p.row_weights[i]) continue;
        Interval response{};
        double magnitude = 0;
        terms.each(i, [&](Index, double a) {
            response = response + point(a);
            magnitude = up(magnitude + std::abs(a));
        });
        const double noise = up(1.0 / outward(std::sqrt(p.row_weights[i]), -inf));
        const double cost = up(noise + up(magnitude * radius));
        if (p.groups[i] < 0) {
            const double gap = std::max(response.lo, -response.hi);
            if (gap > 0) best = std::min(best, up(cost / gap));
        } else {
            auto& w = groups[p.groups[i]];
            if (response.lo > w.lower) {
                w.lower = response.lo;
                w.lower_cost = cost;
            }
            if (response.hi < w.upper) {
                w.upper = response.hi;
                w.upper_cost = cost;
            }
        }
    }
    for (const auto& [key, w] : groups) {
        const double gap = outward(w.lower - w.upper, -inf);
        if (gap > 0) best = std::min(best, up(up(w.lower_cost + w.upper_cost) / gap));
    }
    require(std::isfinite(best) && best > 0, "field_atol requires an absolute anchor witness");
    return outward(best * best, inf);
}
}  // namespace

double field_factor(const Field& p) {
    require_ieee();
    Index free = 0;
    double minimum = inf, peak = 0, floor = p.reference_weight ? inf : 0;
    for (Index i = 0; i < p.nodes; ++i) {
        minimum = std::min(minimum, p.weights[i]);
        free += std::isnan(p.fixed[i]);
        if (p.reference_weight) {
            peak = std::max(peak, p.reference_weight[i]);
            floor = std::min(floor, p.reference_weight[i]);
        }
    }
    if (!free) return 0;
    const Index diameter = (p.shape_zyx[0] - 1) + (p.shape_zyx[1] - 1) + (p.shape_zyx[2] - 1);
    // The largest shortest path has at most diameter edges, each of
    // weight >= min(w). A soft anchor adds its resistance to ground.
    double path = diameter ? outward(up(static_cast<double>(diameter)) / minimum, inf) : 0;
    if (free == p.nodes)
        path = peak > 0 ? up(path + up(1 / peak)) : row_resistance(p, path);
    double factor = up(path * up(std::sqrt(up(static_cast<double>(free)))));
    if (floor > 0) factor = std::min(factor, up(1 / floor));
    require(factor > 0 && std::isfinite(factor), "unrepresentable field error factor");
    return factor;
}

double residual_upper(const Field& p, const double* values, double* nominal,
                      const double* added_lo, const double* added_hi) {
    require_ieee();
    require(bool(added_lo) == bool(added_hi), "incomplete extra residual interval");
    if (nominal) {
        // Evaluate physical misfits before applying the adjoint. Subtracting
        // assembled vectors can erase a small gradient next to a large pin.
        const Terms terms(p);
        Vector flux(p.nodes), misfit(p.rows);
        struct Group { double weight{}, sum{}; };
        std::unordered_map<Key, Group> groups;
        for (Index i = 0; i < p.rows; ++i) {
            if (!p.row_weights[i]) continue;
            double projected = 0;
            terms.each(i, [&](Index j, double a) { projected += a * values[j]; });
            misfit[i] = p.targets[i] - projected;
            if (p.groups[i] >= 0) {
                auto& g = groups[p.groups[i]];
                g.weight += p.row_weights[i];
                g.sum += p.row_weights[i] * misfit[i];
            }
        }
        for (Index i = 0; i < p.rows; ++i) {
            if (!p.row_weights[i]) continue;
            if (p.groups[i] >= 0) {
                const auto& g = groups.at(p.groups[i]);
                misfit[i] -= g.sum / g.weight;
            }
            terms.each(i, [&](Index j, double a) { flux[j] += a * (p.row_weights[i] * misfit[i]); });
        }
        for (Index i = 0; i < p.pair_count; ++i) {
            const auto a = p.pairs[2*i], b = p.pairs[2*i+1];
            const auto f = (values[b] - values[a]) * p.pair_weight;
            flux[a] += f;
            flux[b] -= f;
        }
        *nominal = 0;
        for (Index i = 0; i < p.nodes; ++i) {
            if (std::isfinite(p.fixed[i])) continue;
            double value = flux[i] + flux_at(p, values, i, [](double x) { return x; });
            if (p.reference_weight) value += p.reference_weight[i] * (p.reference[i] - values[i]);
            if (added_lo) value += added_lo[i] * 0.5 + added_hi[i] * 0.5;
            *nominal = std::hypot(*nominal, value);
        }
    }
    try {
        auto penalty = Terms(p).reaction(values, p.nodes);
        if (p.pair_count && penalty.empty()) penalty.resize(p.nodes);
        for (Index i = 0; i < p.pair_count; ++i) {
            const auto a = p.pairs[2*i], b = p.pairs[2*i+1];
            if (a == b || !p.pair_weight) continue;
            const auto force = (point(values[b]) - point(values[a])) * p.pair_weight;
            penalty[a] = penalty[a] + force;
            penalty[b] = penalty[b] - force;
        }
        NormBound norm(true);
        for (Index i = 0; i < p.nodes; ++i) {
            if (std::isfinite(p.fixed[i])) {
                if (p.fixed[i] != values[i]) return inf;
                continue;
            }
            auto r = grid_flux(p, values, i);
            if (!penalty.empty()) r = r + penalty[i];
            if (added_lo) {
                require(added_lo[i] <= added_hi[i], "invalid additional residual interval");
                r = r + Interval{added_lo[i], added_hi[i]};
            }
            if (p.reference_weight && p.reference_weight[i])
                r = r + (point(p.reference[i]) - point(values[i])) * p.reference_weight[i];
            norm.add(std::max(std::abs(r.lo), std::abs(r.hi)));
        }
        return norm.result();
    } catch (const std::overflow_error&) {
        return inf;
    }
}

double error_upper(double factor, double residual) {
    if (!std::isfinite(factor) || !std::isfinite(residual)) return inf;
    return factor && residual ? std::nextafter(factor * residual, inf) : 0;
}
}  // namespace wf::detail
