#include "wf/grid.h"
#include "wf/grid.hpp"

#include "arithmetic.hpp"

#include <algorithm>
#include <cstdio>

struct wf_grid_v1 {
    wf::GridOperator op;
};

namespace {
using wf::arithmetic::require;

template<class T> std::array<T, 3> triple(const T* a) {
    require(a, "missing triple");
    return {a[0], a[1], a[2]};
}

template<class F> int guarded(char* error, F operation) {
    if (error) error[0] = '\0';
    try {
        return operation();
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown native grid failure");
    }
    return 1;
}

wf::PhysicalGrid geometry(const wf_physical_grid_v1* source) {
    require(source && (source->support != nullptr) == (source->support_size != 0),
            "invalid physical grid support");
    return {triple(source->shape_zyx), triple(source->origin_xyz), triple(source->spacing_xyz)};
}
}  // namespace

extern "C" int wf_grid_create_v1(const size_t shape[3], const double* weights, size_t nodes,
                                 const size_t* pairs, size_t indices, double pair_weight,
                                 wf_grid_v1** out, char error[256]) {
    if (out) *out = nullptr;
    return guarded(error, [&] {
        require(out && weights && nodes && nodes <= wf::Vector().max_size(), "invalid grid buffers");
        require(indices % 2 == 0 && (!indices || pairs), "invalid pair buffer");
        std::vector<wf::NodePair> links(indices / 2);
        for (size_t i = 0; i < links.size(); ++i)
            links[i] = {pairs[2 * i], pairs[2 * i + 1]};
        *out = new wf_grid_v1{wf::GridOperator(triple(shape), {weights, nodes}, links, pair_weight)};
        return 0;
    });
}

extern "C" void wf_grid_destroy_v1(wf_grid_v1* grid) {
    delete grid;
}

extern "C" int wf_grid_apply_v1(const wf_grid_v1* grid, int operation, const double* input,
                                size_t count, const double* spacing, double* output,
                                size_t capacity, char error[256]) {
    return guarded(error, [&] {
        require(grid && (!count || input) && count <= wf::Vector().max_size(), "invalid grid input");
        const auto& op = grid->op;
        const auto edges = op.edge_weights().size();
        const auto size = operation == WF_GRID_GRADIENT || operation == WF_GRID_EDGE_WEIGHTS
                              ? edges : op.nodes();
        require(capacity >= size && (!size || output), "insufficient grid output capacity");
        const std::span<const double> values(input, count);
        wf::Vector result;
        switch (operation) {
        case WF_GRID_EDGE_WEIGHTS:
            require(!count, "unexpected edge-weight input");
            if (edges) std::copy_n(op.edge_weights().data(), edges, output);
            return 0;
        case WF_GRID_GRADIENT: result = op.gradient(values); break;
        case WF_GRID_ADJOINT: result = op.adjoint(values); break;
        case WF_GRID_MATVEC: result = op.matvec(values); break;
        case WF_GRID_DIAGONAL:
            require(!count, "unexpected diagonal input");
            result = op.diagonal();
            break;
        case WF_GRID_RHS: {
            require(count == 3 * op.nodes(), "incorrect target size");
            std::vector<wf::XYZ> targets(op.nodes());
            for (size_t i = 0; i < op.nodes(); ++i) targets[i] = triple(input + 3 * i);
            result = op.rhs(targets, triple(spacing));
            break;
        }
        default: throw std::invalid_argument("unknown grid operation");
        }
        require(result.size() == size, "inconsistent grid output");
        if (size) std::copy_n(result.data(), size, output);
        return 0;
    });
}

extern "C" int wf_grid_stencil_v1(const wf_physical_grid_v1* source, const double point[3],
                                  int constraint, wf_stencil_v1* out, char error[256]) {
    return guarded(error, [&] {
        const auto grid = geometry(source);
        require(out && (constraint == 0 || constraint == 1), "invalid stencil arguments");
        const std::span<const bool> support(source->support, source->support_size);
        const auto result = constraint ? grid.constraint_stencil(triple(point), support)
                                       : grid.point_stencil(triple(point), support);
        if (!result) return 2;
        for (size_t i = 0; i < result->size(); ++i) {
            out->indices[i] = (*result)[i].index;
            out->coefficients[i] = (*result)[i].coefficient;
        }
        return 0;
    });
}

extern "C" int wf_grid_sample_v1(const wf_physical_grid_v1* source, const double* field,
                                 size_t nodes, const double* xyz, size_t coordinates,
                                 double* values, uint8_t* valid, size_t points, char error[256]) {
    return guarded(error, [&] {
        const auto grid = geometry(source);
        require(field && nodes && nodes <= wf::Vector().max_size(), "invalid field buffer");
        require(points && points <= wf::Vector().max_size() / 3 && coordinates == 3 * points &&
                xyz && values && valid, "invalid sample buffers");
        const std::span<const bool> support(source->support, source->support_size);
        for (size_t i = 0; i < points; ++i) {
            const auto result = grid.interpolate({field, nodes}, triple(xyz + i * 3), support);
            values[i] = result.value_or(0.0);
            valid[i] = result.has_value();
        }
        return 0;
    });
}
