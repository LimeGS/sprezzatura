#pragma once

// Cell stencil rows for the CUDA field solver. The host code packs and
// checks the description. The kernel bodies below also compile on the host,
// so a CPU test runs the arithmetic of the device kernels.

#include "wf/field_cells.h"

#include "arithmetic.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define WF_CELLS_FN __host__ __device__ inline
#else
#define WF_CELLS_FN inline
#endif

namespace wf::cells {
constexpr std::uint32_t none = WF_FIELD_CELL_NONE;

// The same sticky rules as the CSR kernels. A subnormal or nonfinite value
// and a product rounded to zero become NaN.
WF_CELLS_FN double smallest(double) { return DBL_MIN; }
WF_CELLS_FN float smallest(float) { return FLT_MIN; }

template<class T> WF_CELLS_FN T valid(T x) {
    const T magnitude = x < 0 ? -x : x;
    return x - x == 0 && (x == 0 || magnitude >= smallest(x)) ? x : static_cast<T>(NAN);
}

template<class T> WF_CELLS_FN T product(T x, T y) {
    const T z = valid(x * y);
    return z == 0 && x != 0 && y != 0 ? static_cast<T>(NAN) : z;
}

// Device layout. Points are ordered by cell. Rows keep their input order.
template<class Real> struct View {
    std::size_t stride_z, stride_y;  // flat ZYX node strides. The X stride is one.
    const std::uint32_t *cell_ptr;   // nodes + 1 offsets into the points
    const std::uint32_t *base, *as_first, *as_second;  // points
    const Real* weights;             // 8 * points
    const std::uint32_t *first, *second;  // rows
    const Real* row_weights;         // rows
    Real* values;                    // rows
};

template<class Real> WF_CELLS_FN std::size_t offset(const View<Real>& a, unsigned corner) {
    return ((corner >> 2) & 1u) * a.stride_z + ((corner >> 1) & 1u) * a.stride_y + (corner & 1u);
}

template<class Real> WF_CELLS_FN Real interpolate(const View<Real>& a, std::uint32_t point, const Real* x) {
    Real total = 0;
    for (unsigned c = 0; c < 8; ++c) {
        const Real w = a.weights[8 * static_cast<std::size_t>(point) + c];
        if (w != 0) total = valid(total + product(w, x[a.base[point] + offset(a, c)]));
    }
    return total;
}

// One weighted row product. The transpose reads it from values.
template<class Real> WF_CELLS_FN Real row_value(const View<Real>& a, std::size_t row, const Real* x) {
    Real total = interpolate(a, a.first[row], x);
    if (a.second[row] != none) total = valid(total - interpolate(a, a.second[row], x));
    return product(a.row_weights[row], total);
}

// Transpose contribution to one node. The node is corner c of the cell at
// node - offset(c). The flags tell whether a lower cell exists on each axis.
// The order is fixed: corners ascend, then points ascend within a cell.
template<class Real>
WF_CELLS_FN Real gather(const View<Real>& a, std::size_t node, bool low_z, bool low_y, bool low_x) {
    Real total = 0;
    for (unsigned c = 0; c < 8; ++c) {
        if (((c & 4u) && !low_z) || ((c & 2u) && !low_y) || ((c & 1u) && !low_x)) continue;
        const auto cell = node - offset(a, c);
        for (auto p = a.cell_ptr[cell]; p < a.cell_ptr[cell + 1]; ++p) {
            const Real w = a.weights[8 * static_cast<std::size_t>(p) + c];
            if (w == 0) continue;
            if (a.as_first[p] != none) total = valid(total + product(w, a.values[a.as_first[p]]));
            if (a.as_second[p] != none) total = valid(total - product(w, a.values[a.as_second[p]]));
        }
    }
    return total;
}

#ifndef WF_CELLS_KERNELS_ONLY
using arithmetic::require;
using Shape = std::array<std::size_t, 3>;

inline std::array<std::size_t, 8> offsets(const Shape& shape) {
    std::array<std::size_t, 8> result;
    for (unsigned c = 0; c < 8; ++c)
        result[c] = ((c >> 2) & 1u) * shape[1] * shape[2] + ((c >> 1) & 1u) * shape[2] + (c & 1u);
    return result;
}

inline bool lower_corner(const Shape& shape, std::size_t base) {
    const auto x = base % shape[2], y = base / shape[2] % shape[1], z = base / (shape[1] * shape[2]);
    return x + 1 < shape[2] && y + 1 < shape[1] && z + 1 < shape[0];
}

// Collect rows of two eight-slot stencils. A row that is not a difference
// of two cell stencils stays in CSR form. Consecutive rows share a point
// when the second stencil of one row is the first stencil of the next row.
class Builder {
    Shape shape_;
    std::array<std::size_t, 8> offsets_;
    bool enabled_, chained_ = false;
    std::size_t compact_ = 0;
    std::array<double, 8> last_{};

    bool cell(const std::size_t* nodes, const double* coefficients, double sign,
              std::size_t& base, std::array<double, 8>& weights) const {
        base = *std::min_element(nodes, nodes + 8);
        if (!lower_corner(shape_, base)) return false;
        std::array<bool, 8> seen{};
        for (unsigned slot = 0; slot < 8; ++slot) {
            const auto c = static_cast<unsigned>(
                std::find(offsets_.begin(), offsets_.end(), nodes[slot] - base) - offsets_.begin());
            if (c == 8 || seen[c] || !std::isfinite(coefficients[slot])) return false;
            seen[c] = true;
            weights[c] = sign * coefficients[slot];
        }
        return true;
    }

    std::uint32_t point(std::size_t node, const std::array<double, 8>& w) {
        base.push_back(static_cast<std::uint32_t>(node));
        weights.insert(weights.end(), w.begin(), w.end());
        return static_cast<std::uint32_t>(base.size() - 1);
    }

    void keep() {
        first.push_back(none);
        second.push_back(none);
        chained_ = false;
    }

public:
    std::vector<std::uint32_t> base, first, second;
    std::vector<double> weights;

    explicit Builder(const Shape& shape)
        : shape_(shape), offsets_(offsets(shape)),
          enabled_(shape[0] >= 2 && shape[1] >= 2 && shape[2] >= 2 &&
                   shape[0] <= none / shape[1] && shape[0] * shape[1] <= none / shape[2] &&
                   shape[0] * shape[1] * shape[2] < none) {}

    // Slots 0-7 hold the first stencil. Slots 8-15 hold the negated second
    // stencil or only zeros. Pass eligible = false for any other row.
    void row(const std::size_t* nodes, const double* coefficients, bool eligible) {
        std::size_t a = 0, b = 0;
        std::array<double, 8> wa{}, wb{};
        // Two fresh points per row give the bound on the 32-bit indices.
        if (!enabled_ || !eligible || base.size() > none - 3 ||
            !cell(nodes, coefficients, 1, a, wa) || !cell(nodes + 8, coefficients + 8, -1, b, wb) ||
            std::all_of(wa.begin(), wa.end(), [](double w) { return w == 0; }))
            return keep();
        const bool reuse = chained_ && base.back() == a &&
                           !std::memcmp(last_.data(), wa.data(), sizeof(wa));
        first.push_back(reuse ? static_cast<std::uint32_t>(base.size() - 1) : point(a, wa));
        if (std::all_of(wb.begin(), wb.end(), [](double w) { return w == 0; })) {
            second.push_back(none);
            chained_ = false;
        } else {
            second.push_back(point(b, wb));
            last_ = wb;
            chained_ = true;
        }
        ++compact_;
    }

    // An empty description selects the CSR entry points. So does a row
    // count beyond the 32-bit indices.
    wf_field_cells_v1 description() const {
        if (!compact_ || first.size() >= none) return {};
        return {base.size(), base.data(), weights.data(), first.size(), first.data(), second.data()};
    }
};

template<class Real> Real narrow(double x) {
    if constexpr (std::is_same_v<Real, float>)
        require(x == 0 || (std::abs(x) >= FLT_MIN && std::abs(x) <= FLT_MAX),
                "cell operand outside normal float32 range");
    return static_cast<Real>(x);
}

// Check the description against the CSR rows and build the device layout.
// remainder is the input without the described rows.
template<class Real> struct Packed {
    std::vector<std::uint32_t> cell_ptr, base, as_first, as_second, first, second;
    std::vector<Real> weights, row_weights;
    std::vector<std::size_t> indptr, indices;
    std::vector<double> data, kept_weights;
    std::vector<std::int64_t> groups;
    wf_field_input_v1 remainder;

    Packed(const wf_field_input_v1& a, const wf_field_cells_v1& c) : remainder(a) {
        const Shape shape{a.shape_zyx[0], a.shape_zyx[1], a.shape_zyx[2]};
        require(c.points && c.rows == a.rows && c.base && c.weights && c.first && c.second,
                "invalid cell row description");
        require(a.nodes < none && c.points < none && c.rows < none, "cell rows exceed 32-bit indices");
        const auto step = offsets(shape);
        std::vector<std::uint32_t> use_first(c.points, none), use_second(c.points, none);
        struct Slot { std::size_t node; double value; };
        std::array<Slot, 16> slots;
        indptr.push_back(0);
        std::uint32_t compact = 0;
        for (std::size_t i = 0; i < a.rows; ++i) {
            const auto begin = a.indptr[i], end = a.indptr[i + 1];
            const auto p = c.first[i], q = c.second[i];
            if (p == none) {
                require(q == none, "cell row without a first point");
                indices.insert(indices.end(), a.indices + begin, a.indices + end);
                data.insert(data.end(), a.data + begin, a.data + end);
                indptr.push_back(data.size());
                kept_weights.push_back(a.row_weights[i]);
                groups.push_back(a.groups[i]);
                continue;
            }
            require(p < c.points && (q == none || q < c.points) && p != q && a.groups[i] == -1,
                    "invalid cell row");
            require(use_first[p] == none && (q == none || use_second[q] == none), "shared cell point");
            use_first[p] = compact;
            if (q != none) use_second[q] = compact;
            unsigned count = 0;
            for (const auto point : {p, q}) {
                if (point == none) continue;
                require(c.base[point] < a.nodes && lower_corner(shape, c.base[point]), "cell outside grid");
                for (unsigned k = 0; k < 8; ++k) {
                    const double w = c.weights[8 * static_cast<std::size_t>(point) + k];
                    require(std::isfinite(w), "nonfinite cell weight");
                    if (w) slots[count++] = {c.base[point] + step[k], point == p ? w : -w};
                }
            }
            std::sort(slots.begin(), slots.begin() + count,
                      [](const Slot& l, const Slot& r) { return l.node < r.node; });
            auto j = begin;
            for (unsigned k = 0; k < count;) {
                const auto node = slots[k].node;
                double value = slots[k++].value;
                if (k < count && slots[k].node == node) {
                    // The CSR entry is the exact difference of the two corners.
                    const double other = slots[k++].value, sum = value + other, part = sum - value;
                    require(part == other && sum - part == value, "inexact cell row difference");
                    value = sum;
                }
                if (!value) continue;
                require(j < end && a.indices[j] == node && a.data[j] == value, "cell row differs from CSR row");
                ++j;
            }
            require(j == end, "cell row differs from CSR row");
            first.push_back(p);
            second.push_back(q);
            row_weights.push_back(narrow<Real>(a.row_weights[i]));
            ++compact;
        }
        require(compact, "cell description without rows");
        // Stable counting sort of the points by cell.
        cell_ptr.assign(a.nodes + 1, 0);
        for (std::size_t p = 0; p < c.points; ++p) {
            require(use_first[p] != none || use_second[p] != none, "unused cell point");
            ++cell_ptr[c.base[p] + 1];
        }
        for (std::size_t i = 0; i < a.nodes; ++i) cell_ptr[i + 1] += cell_ptr[i];
        std::vector<std::uint32_t> position(c.points);
        {
            auto cursor = cell_ptr;
            for (std::size_t p = 0; p < c.points; ++p) position[p] = cursor[c.base[p]]++;
        }
        base.resize(c.points);
        as_first.resize(c.points);
        as_second.resize(c.points);
        weights.resize(8 * c.points);
        for (std::size_t p = 0; p < c.points; ++p) {
            const std::size_t at = position[p];
            base[at] = c.base[p];
            as_first[at] = use_first[p];
            as_second[at] = use_second[p];
            for (unsigned k = 0; k < 8; ++k) weights[8 * at + k] = narrow<Real>(c.weights[8 * p + k]);
        }
        for (auto& p : first) p = position[p];
        for (auto& q : second) if (q != none) q = position[q];
        remainder.rows = kept_weights.size();
        remainder.nnz = data.size();
        remainder.indptr = indptr.data();
        remainder.indices = indices.data();
        remainder.data = data.data();
        remainder.row_weights = kept_weights.data();
        remainder.groups = groups.data();
        remainder.targets = nullptr;  // the reduced right-hand side already holds the targets
    }
    Packed(const Packed&) = delete;
    Packed& operator=(const Packed&) = delete;

    std::size_t rows() const { return first.size(); }
    std::size_t points() const { return base.size(); }
};
#endif
}  // namespace wf::cells
