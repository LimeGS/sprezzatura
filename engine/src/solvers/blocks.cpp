#include "wf/blocks.h"

#include "arithmetic.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>

namespace {
using wf::arithmetic::require;
using Point = std::array<size_t, 3>;
constexpr auto limit = static_cast<size_t>(INT64_MAX);
constexpr double free_node = std::numeric_limits<double>::quiet_NaN();

template<class F>
int invoke(char* error, F operation) noexcept {
    try {
        operation();
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown block engine exception");
    }
    return 1;
}

size_t product(size_t total, size_t n) {
    require(n && n <= limit / total, "invalid block geometry");
    return total * n;
}

struct Geometry {
    const wf_block_geometry_v1& g;
    Point grid{};
    size_t nodes = 1;

    explicit Geometry(const wf_block_geometry_v1& input) : g(input) {
        require(g.chunk > 0 && g.chunk <= limit, "invalid block size");
        size_t chunks = 1;
        for (int d = 0; d < 3; ++d) {
            nodes = product(nodes, g.shape[d]);
            grid[d] = 1 + (g.shape[d] - 1) / g.chunk;
            chunks = product(chunks, grid[d]);
        }
        require(g.stamp < 0 || (g.visit && chunks == g.visit_count), "invalid block visit table");
    }

    Point coordinates(size_t flat) const {
        require(flat < nodes, "exterior node out of bounds");
        const auto plane = flat / g.shape[2];
        return {plane / g.shape[1], plane % g.shape[1], flat % g.shape[2]};
    }

    bool pending(const Point& node) const {
        if (g.stamp < 0) return false;
        const auto plane = (node[0] / g.chunk) * grid[1] + node[1] / g.chunk;
        return g.visit[plane * grid[2] + node[2] / g.chunk] >= g.stamp;
    }

    double anchor(const Point& node, const double* declared, size_t i) const {
        const double value = declared ? declared[i] : free_node;
        require(!std::isinf(value), "infinite anchor");
        if (g.zero_gauge && node == Point{}) return 0.0;
        return value;
    }
};

double updated(double old_value, double delta) {
    const double value = old_value + delta;
    require(std::isfinite(value), "nonfinite coarse correction");
    return value;
}
}  // namespace

extern "C" uint32_t wf_engine_abi_v1() { return 1; }

extern "C" int wf_prepare_crop_v1(const wf_block_geometry_v1* g, const size_t lo[3],
                                   const size_t hi[3], size_t count, const double* declared,
                                   const double* interpolated, double* field, double* fixed,
                                   char error[256]) {
    return invoke(error, [&] {
        require(g && lo && hi && field && fixed && field != fixed, "invalid crop buffers");
        const Geometry geometry(*g);
        require((g->stamp >= 0) == (interpolated != nullptr), "missing or unexpected interpolation");
        size_t nodes = 1;
        for (int d = 0; d < 3; ++d) {
            require(lo[d] < hi[d] && hi[d] <= g->shape[d], "invalid crop bounds");
            nodes = product(nodes, hi[d] - lo[d]);
        }
        require(nodes == count && nodes <= SIZE_MAX / sizeof(double), "crop length mismatch");
        size_t i = 0;
        for (size_t z = lo[0]; z < hi[0]; ++z)
            for (size_t y = lo[1]; y < hi[1]; ++y)
                for (size_t x = lo[2]; x < hi[2]; ++x, ++i) {
                    const Point p{z, y, x};
                    const double anchor = geometry.anchor(p, declared, i);
                    require(std::isfinite(field[i]), "nonfinite stored field");
                    if (std::isfinite(anchor)) {
                        fixed[i] = anchor;
                        continue;
                    }
                    if (geometry.pending(p)) field[i] = updated(field[i], interpolated[i]);
                    bool internal = false;
                    for (int d = 0; d < 3; ++d)
                        internal |= (p[d] == lo[d] && lo[d] > 0) ||
                                    (p[d] + 1 == hi[d] && hi[d] < g->shape[d]);
                    fixed[i] = internal ? field[i] : free_node;
                }
    });
}

extern "C" int wf_exterior_v1(const wf_block_geometry_v1* g, size_t n, const int64_t* flat,
                              const double* declared, double* field, size_t* pending_count,
                              int64_t* destinations, int64_t* zyx, char error[256]) {
    return invoke(error, [&] {
        require(g && pending_count && n <= SIZE_MAX / (3 * sizeof(int64_t)), "invalid exterior length");
        require(!n || (flat && field && (g->stamp < 0 || (destinations && zyx))), "invalid exterior buffers");
        const Geometry geometry(*g);
        size_t k = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto point = geometry.coordinates(flat[i]);
            const double anchor = geometry.anchor(point, declared, i);
            if (std::isfinite(anchor)) {
                field[i] = anchor;
            } else {
                require(std::isfinite(field[i]), "nonfinite exterior value");
                if (geometry.pending(point)) {
                    destinations[k] = static_cast<int64_t>(i);
                    std::copy(point.begin(), point.end(), zyx + 3 * k);
                    ++k;
                }
            }
        }
        *pending_count = k;
    });
}

extern "C" int wf_apply_exterior_v1(size_t count, double* field, size_t n,
                                    const int64_t* destinations, const double* delta, char error[256]) {
    return invoke(error, [&] {
        require(n <= count && count <= SIZE_MAX / sizeof(double) && (!n || (field && destinations && delta)),
                "invalid exterior correction buffers");
        for (size_t i = 0; i < n; ++i) {
            const int64_t index = destinations[i];
            require(index >= 0 && static_cast<size_t>(index) < count && (!i || destinations[i-1] < index),
                    "invalid exterior correction index");
            field[index] = updated(field[index], delta[i]);
        }
    });
}

extern "C" int wf_gather_fixed_v1(size_t n, const int64_t* indices, const double* values, size_t count,
                                  const int64_t* local, const int64_t* order, size_t capacity,
                                  double* result, char error[256]) {
    return invoke(error, [&] {
        require(n <= SIZE_MAX / sizeof(double) && capacity <= SIZE_MAX / sizeof(double) &&
                count <= capacity && (!count || (local && order && result)) && (!n || values),
                "invalid fixed gather buffers");
        for (size_t i = 0; i < count; ++i) {
            require(order[i] >= 0 && static_cast<size_t>(order[i]) < capacity && local[i] >= 0,
                    "invalid fixed gather index");
            auto j = static_cast<size_t>(local[i]);
            if (indices) {
                j = std::lower_bound(indices, indices + n, local[i]) - indices;
                if (j == n || indices[j] != local[i]) {
                    result[order[i]] = free_node;
                    continue;
                }
            }
            require(j < n, "invalid fixed chunk index");
            result[order[i]] = values[j];
        }
    });
}

extern "C" int wf_record_block_v1(wf_block_progress_v1* progress, size_t sweep, size_t block,
                                  size_t blocks, size_t first_exact, int converged, int allow_exhausted,
                                  double change, double step, char error[256]) {
    return invoke(error, [&] {
        require(progress && sweep && block < blocks && first_exact, "invalid block progress");
        require(converged || allow_exhausted, "conditional block did not converge");
        require(std::isfinite(change) && change >= 0 && step >= 0 && step <= 1, "invalid local update");
        auto state = *progress;
        if (state.next_block == blocks && state.sweep < SIZE_MAX && state.sweep + 1 == sweep) {
            state.next_block = 0;
            state.largest_change = 0;
            ++state.sweep;
        }
        require(state.sweep == sweep && state.next_block == block, "block does not match checkpoint cursor");
        if (!block) {
            state.minimum_step = 1;
            state.damped = 0;
        }
        require(state.damped <= block && state.minimum_step >= 0 && state.minimum_step <= 1 &&
                std::isfinite(state.largest_change) && state.largest_change >= 0, "invalid sweep statistics");
        require(converged || state.nonconverged < SIZE_MAX, "nonconvergence counter overflow");
        state.largest_change = std::max(state.largest_change, change);
        state.minimum_step = std::min(state.minimum_step, step);
        state.damped += step < 1;
        state.nonconverged += !converged;
        if (++state.next_block == blocks && sweep >= first_exact) state.anchors_checked = 1;
        *progress = state;
    });
}
