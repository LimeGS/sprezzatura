#include "error_text.hpp"
#include "wf/restrict.h"

#include "arithmetic.hpp"
#include "gauge.hpp"
#include "restrict_page.hpp"
#include "stencil_fold.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using wf::arithmetic::require;
using Index = std::int64_t;
using Point = std::array<Index, 3>;

template<class F> int guarded(char* error, F operation) noexcept {
    if (!error) return 1;
    return wf::detail::abi_call(error, "unknown stencil error", operation);
}

struct Domain {
    Point shape{};
    Index count = 1;

    explicit Domain(const Index* dims) {
        require(dims, "missing grid shape");
        for (size_t d = 0; d < 3; ++d) {
            require(dims[d] > 0 && dims[d] <= std::numeric_limits<Index>::max() / count,
                    "invalid grid shape");
            shape[d] = dims[d];
            count *= shape[d];
        }
    }

    Point point(Index flat) const {
        require(flat >= 0 && flat < count, "node indices must be integers inside field");
        const auto line = flat / shape[2];
        return {line / shape[1], line % shape[1], flat % shape[2]};
    }
};
}  // namespace

extern "C" int wf_node_plan_v1(const Index* shape, Index chunk, const Index* flat,
                               size_t count, Index* keys, Index* starts, Index* order,
                               Index* local, size_t* chunks, char* error) {
    return guarded(error, [&] {
        const Domain grid(shape);
        require(chunk > 0 && chunks && starts && count <= std::vector<Point>().max_size()
                    && (!count || (flat && keys && order && local)), "invalid gather buffers");
        *chunks = 0;
        starts[0] = 0;
        if (!count) return;
        std::vector<Point> labels(count);
        for (size_t i = 0; i < count; ++i) {
            const auto p = grid.point(flat[i]);
            for (size_t d = 0; d < 3; ++d) labels[i][d] = p[d] / chunk;
        }
        std::iota(order, order + count, Index{0});
        std::stable_sort(order, order + count, [&](Index a, Index b) {
            return labels[static_cast<size_t>(a)] < labels[static_cast<size_t>(b)];
        });
        for (size_t i = 0; i < count; ++i) {
            const Point& key = labels[static_cast<size_t>(order[i])];
            if (!i || key != labels[static_cast<size_t>(order[i - 1])]) {
                starts[*chunks] = static_cast<Index>(i);
                std::copy(key.begin(), key.end(), keys + 3 * *chunks);
                ++*chunks;
            }
            const auto p = grid.point(flat[order[i]]);
            Index offset = 0;
            for (size_t d = 0; d < 3; ++d) {
                const auto extent = std::min(chunk, grid.shape[d] - key[d] * chunk);
                offset = offset * extent + p[d] % chunk;
            }
            local[i] = offset;
        }
        starts[*chunks] = static_cast<Index>(count);
    });
}

namespace {
size_t slots(size_t rows, size_t width) {
    require(width && rows <= std::vector<Index>().max_size() / width, "invalid stencil dimensions");
    return rows * width;
}

struct Crop {
    Domain domain;
    Point lo, hi, extent;

    Crop(const Index* shape, const Index* lower, const Index* upper) : domain(shape) {
        require(lower && upper, "missing restriction bounds");
        for (size_t d = 0; d < 3; ++d) {
            lo[d] = lower[d];
            hi[d] = upper[d];
            require(lo[d] >= 0 && hi[d] > lo[d] && hi[d] <= domain.shape[d],
                    "restriction bounds outside grid");
            extent[d] = hi[d] - lo[d];
        }
    }

    Index local(Index node) const {
        const auto p = domain.point(node);
        Index index = 0;
        for (size_t d = 0; d < 3; ++d) {
            if (p[d] < lo[d] || p[d] >= hi[d]) return -1;
            index = index * extent[d] + p[d] - lo[d];
        }
        return index;
    }

    std::vector<Index> touched(const wf_stencils_v1& s, const wf::StencilLabels* labels) const {
        std::vector<Index> selected;
        // Only search a posted line per (z,y) when cheaper than a slot scan.
        // A sparse archive may describe a domain much larger than RAM.
        if (s.postings && static_cast<size_t>(extent[0] * extent[1]) < s.postings) {
            const auto end = s.posted_nodes + s.postings;
            for (Index z = lo[0]; z < hi[0]; ++z) {
                for (Index y = lo[1]; y < hi[1]; ++y) {
                    const Index line = (z * domain.shape[1] + y) * domain.shape[2];
                    auto it = std::lower_bound(s.posted_nodes, end, line + lo[2]);
                    for (; it != end && *it < line + hi[2]; ++it) {
                        const auto row = s.posted_rows[it - s.posted_nodes];
                        require(row >= 0 && static_cast<size_t>(row) < s.rows, "invalid stencil posting");
                        selected.push_back(row);
                    }
                }
            }
            std::sort(selected.begin(), selected.end());
            selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
        } else {
            for (size_t r = 0; r < s.rows; ++r) {
                if (labels && s.groups[r] >= 0) {
                    if (labels->contains(s.groups[r])) selected.push_back(static_cast<Index>(r));
                    continue;
                }
                for (size_t j = r * s.width; j < (r + 1) * s.width; ++j) {
                    if (s.original[j] != 0 && local(s.nodes[j]) >= 0) {
                        selected.push_back(static_cast<Index>(r));
                        break;
                    }
                }
            }
        }
        if (labels) return selected;
        std::set<Index> groups;
        for (auto r : selected)
            if (s.groups[r] >= 0) groups.insert(s.groups[r]);
        // Exterior-only group members affect the mean even with no local column.
        if (!groups.empty()) {
            std::vector<Index> complete;
            for (size_t r = 0; r < s.rows; ++r)
                if (groups.contains(s.groups[r])) complete.push_back(static_cast<Index>(r));
            std::vector<Index> united;
            std::set_union(selected.begin(), selected.end(), complete.begin(), complete.end(),
                           std::back_inserter(united));
            selected.swap(united);
        }
        return selected;
    }
};
}  // namespace

extern "C" int wf_stencil_fold_v1(Index count, size_t rows, size_t width, const Index* nodes,
                                   const double* original, double* output, char* error) {
    return guarded(error, [&] {
        wf::require_constraint_arithmetic();
        const auto size = slots(rows, width);
        require(count > 0 && (!size || (nodes && original && output)), "invalid stencil buffers");
        for (size_t i = 0; i < size; ++i) {
            require(nodes[i] >= 0 && nodes[i] < count, "invalid stencil node inventory");
            output[i] = 0;
        }
        for (size_t start = 0; start < size; start += width)
            wf::flow::stencil_detail::fold(nodes, {original, size}, start, width,
                [&](size_t, size_t first, double sum) { output[first] = sum; });
    });
}

struct wf_stencil_plan_v1 {
    std::vector<Index> rows, indptr{0}, columns, groups;
    std::vector<Index> outside_rows, outside_slots, nodes;
    std::vector<double> data, weights, targets, coefficients;

    wf_stencil_plan_v1(const wf_stencils_v1& s, const Crop& crop, const wf::StencilLabels* shared)
        : rows(crop.touched(s, shared)) {
        std::map<Index, Index> labels;
        std::vector<std::pair<Index, double>> local;
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto r = rows[i];
            require(s.groups[r] >= -1 && std::isfinite(s.weights[r]) && s.weights[r] >= 0
                        && std::isfinite(s.targets[r]), "invalid constraint row");
            if (!shared && s.groups[r] >= 0) labels.emplace(s.groups[r], 0);
            groups.push_back(s.groups[r]);
            weights.push_back(s.weights[r]);
            targets.push_back(s.targets[r]);
            local.clear();
            for (size_t j = 0; j < s.width; ++j) {
                require(r >= 0, "negative stencil row index");
                const size_t slot = static_cast<size_t>(r) * s.width + j;
                const double value = s.coefficients[slot];
                if (value == 0) continue;
                require(std::isfinite(value), "nonfinite stencil coefficient");
                const auto column = crop.local(s.nodes[slot]);
                if (column >= 0) {
                    local.emplace_back(column, value);
                } else {
                    outside_rows.push_back(static_cast<Index>(i));
                    outside_slots.push_back(static_cast<Index>(i * s.width + j));
                    nodes.push_back(s.nodes[slot]);
                    coefficients.push_back(value);
                }
            }
            std::sort(local.begin(), local.end());
            Index last = -1;
            for (auto [column, value] : local) {
                require(last != column, "expected coalesced constraint slots");
                last = column;
                columns.push_back(column);
                data.push_back(value);
            }
            indptr.push_back(static_cast<Index>(columns.size()));
        }
        Index next = 0;
        for (auto& [label, normalized] : labels) normalized = next++;
        for (auto& label : groups)
            if (label >= 0) label = (shared ? *shared : labels).at(label);
    }

    wf_stencil_view_v1 view() const {
        return {rows.size(), columns.size(), nodes.size(), rows.data(), indptr.data(), columns.data(),
                data.data(), weights.data(), targets.data(), groups.data(), outside_rows.data(),
                outside_slots.data(), nodes.data(), coefficients.data()};
    }
};

extern "C" int wf_stencil_plan_create_v1(const wf_stencils_v1* source, const Index* low,
                                         const Index* high, wf_stencil_plan_v1** plan,
                                         wf_stencil_view_v1* view, char* error) {
    return wf::restrict_page(source, low, high, nullptr, plan, view, error);
}

int wf::restrict_page(const wf_stencils_v1* source, const Index* low,
                      const Index* high, const StencilLabels* labels,
                      wf_stencil_plan_v1** plan, wf_stencil_view_v1* view, char* error) {
    return guarded(error, [&] {
        require(plan && source && view, "invalid restriction arguments");
        *plan = nullptr;
        wf::require_constraint_arithmetic();
        const auto& s = *source;
        require(s.postings <= slots(s.rows, s.width) && (!labels || !s.postings) &&
                    (!s.postings || (s.posted_nodes && s.posted_rows)) &&
                    (!s.rows || (s.nodes && s.original && s.coefficients && s.weights && s.targets && s.groups)),
                "invalid stencil archive");
        auto result = std::make_unique<wf_stencil_plan_v1>(s, Crop(s.shape, low, high), labels);
        *view = result->view();
        *plan = result.release();
    });
}

extern "C" void wf_stencil_plan_free_v1(wf_stencil_plan_v1* plan) {
    delete plan;
}

namespace {
// Preserve the eight-lane, pairwise order of Core's contiguous FP64 reduction.
// Zero slots matter even after repeated nodes have been coalesced.
double slot_sum(std::span<const double> row) {
    const auto n = row.size();
    if (n < 8) return std::accumulate(row.begin(), row.end(), 0.0);
    if (n > 128) {
        const auto middle = (n / 2) & ~size_t{7};
        return slot_sum(row.first(middle)) + slot_sum(row.subspan(middle));
    }
    std::array<double, 8> lane{};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (size_t k = 0; k < 8; ++k) lane[k] += row[i + k];
    const auto left = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    const auto right = (lane[4] + lane[5]) + (lane[6] + lane[7]);
    return std::accumulate(row.begin() + static_cast<std::ptrdiff_t>(i), row.end(), left + right);
}
}  // namespace

extern "C" int wf_stencil_targets_v1(size_t rows, size_t width, const double* targets,
                                     size_t count, const Index* positions, const double* coefficients,
                                     const double* values, double* output, char* error) {
    return guarded(error, [&] {
        wf::require_constraint_arithmetic();
        require(count <= slots(rows, width) && (!rows || (targets && output)) &&
                    (!count || (positions && coefficients && values)), "invalid target buffers");
        std::vector<double> terms(count ? width : 0);
        size_t cursor = 0;
        for (size_t r = 0; r < rows; ++r) {
            std::fill(terms.begin(), terms.end(), 0.0);
            while (cursor < count && positions[cursor] < static_cast<Index>((r + 1) * width)) {
                require(positions[cursor] >= 0 &&
                            (!cursor || positions[cursor] > positions[cursor - 1]),
                        "invalid exterior slot order");
                const auto j = static_cast<size_t>(positions[cursor]) % width;
                terms[j] = coefficients[cursor] * values[cursor];
                ++cursor;
            }
            output[r] = targets[r] - slot_sum(terms);
            require(std::isfinite(output[r]), "nonfinite conditional target");
        }
        require(cursor == count, "exterior slot outside stencil");
    });
}

namespace {
template<class Precision>
int constraint_gauge(size_t rows, size_t width, size_t count, const Index* indptr,
                     const double* data, const double* weights, const Index* groups,
                     int* anchored, char* error) {
    return guarded(error, [&] {
        require(anchored && (!rows || (weights && groups)) && (!count || data)
                    && count <= std::vector<double>().max_size() && rows <= std::vector<Index>().max_size(),
                "invalid constraint gauge buffers");
        if (width) {
            require(count == slots(rows, width), "invalid stencil dimensions");
        } else {
            require(indptr && indptr[0] == 0 && indptr[rows] == static_cast<Index>(count),
                    "invalid gauge CSR");
        }
        for (size_t i = 0; i < rows; ++i) {
            require(width || indptr[i] <= indptr[i + 1], "invalid gauge CSR offset");
            require(groups[i] >= -1 && std::isfinite(weights[i]) && weights[i] >= 0,
                    "invalid gauge weight or group");
            if constexpr (std::is_same_v<Precision, float>)
                require(wf::gauge_fp32_range(weights[i]), "gauge weight outside normal FP32 range");
        }
        for (size_t i = 0; i < count; ++i) {
            require(std::isfinite(data[i]), "invalid gauge coefficient");
            if constexpr (std::is_same_v<Precision, float>)
                require(wf::gauge_fp32_range(data[i]), "gauge coefficient outside normal FP32 range");
        }
        const auto row = [&](size_t i) {
            const size_t start = width ? i * width : static_cast<size_t>(indptr[i]);
            const size_t length = width ? width : static_cast<size_t>(indptr[i + 1]) - start;
            return std::span(data, count).subspan(start, length);
        };
        if (wf::absolute_witness<Precision>(rows, weights, groups, row, width != 0)) {
            *anchored = 1;
            return;
        }
        std::map<Index, size_t> first;
        for (size_t i = 0; i < rows; ++i) {
            if (weights[i] == 0) continue;
            std::span<const double> reference;
            if (groups[i] >= 0) {
                const auto [it, inserted] = first.emplace(groups[i], i);
                if (inserted) continue;
                reference = row(it->second);
            }
            require(wf::exact_same(row(i), reference),
                    "the absolute constraint gauge is not representable reliably in the selected dtype");
        }
        *anchored = 0;
    });
}

}  // namespace

extern "C" int wf_constraint_gauge_v1(size_t rows, size_t width, size_t count,
                                      const Index* indptr, const double* data, const double* weights,
                                      const Index* groups, int* anchored, char* error) {
    return constraint_gauge<double>(rows, width, count, indptr, data, weights, groups, anchored, error);
}

extern "C" int wf_constraint_gauge_fp32_v1(size_t rows, size_t width, size_t count,
                                           const Index* indptr, const double* data, const double* weights,
                                           const Index* groups, int* anchored, char* error) {
    return constraint_gauge<float>(rows, width, count, indptr, data, weights, groups, anchored, error);
}

extern "C" int wf_stencil_stack_v1(const wf_row_layout_v1* left, const wf_row_layout_v1* right,
                                   Index* indptr, Index* groups, Index* exterior_rows, char* error) {
    return guarded(error, [&] {
        require(left && right && indptr, "missing CSR layouts");
        const auto fits = [](size_t a, size_t b) {
            const auto limit = std::vector<Index>().max_size();
            return a < limit && b < limit - a;
        };
        require(fits(left->rows, right->rows) && fits(left->nnz, right->nnz)
                    && fits(left->exterior, right->exterior), "combined restrictions too large");
        Index base = 0, offset = 0, group_offset = 0;
        indptr[0] = 0;
        for (const auto* part : {left, right}) {
            require(part->indptr && part->indptr[0] == 0 &&
                        part->indptr[part->rows] == static_cast<Index>(part->nnz)
                        && (!part->rows || (part->groups && groups))
                        && (!part->exterior || (part->exterior_rows && exterior_rows)),
                    "invalid local constraint layout");
            Index labels = 0;
            for (size_t i = 0; i < part->rows; ++i) {
                const auto label = part->groups[i], end = part->indptr[i + 1];
                require(label >= -1 && label < static_cast<Index>(part->rows) &&
                            end >= part->indptr[i] && end <= static_cast<Index>(part->nnz),
                        "invalid local group or CSR offset");
                labels = std::max(labels, label + 1);
                groups[static_cast<size_t>(base) + i] = label == -1 ? -1 : label + group_offset;
                indptr[static_cast<size_t>(base) + i + 1] = end + offset;
            }
            for (size_t i = 0; i < part->exterior; ++i) {
                const auto row = part->exterior_rows[i];
                require(row >= 0 && row < static_cast<Index>(part->rows),
                        "invalid exterior row");
                *exterior_rows++ = row + base;
            }
            base += static_cast<Index>(part->rows);
            offset += static_cast<Index>(part->nnz);
            group_offset += labels;
        }
    });
}
