#include "error_text.hpp"
#include "wf/consensus.h"
#include "wf/consensus.hpp"

#include "arithmetic.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>

struct wf_consensus {
    wf::ConsensusOperator value;
};

namespace {
using wf::arithmetic::require;

template<class T, class F> T guarded(char* error, T failure, F operation) noexcept {
    if (!error) return failure;
    return wf::detail::abi_guard(error, failure, "unknown consensus failure", operation);
}
}  // namespace

extern "C" wf_consensus* wf_consensus_create_v1(
    size_t nodes, size_t rows, size_t nnz, const size_t* indptr, const size_t* indices,
    const double* data, const double* weights, const double* targets, const int64_t* groups,
    char* error) {
    return guarded<wf_consensus*>(error, nullptr, [&] {
        require(nodes <= wf::Vector().max_size() && rows <= std::vector<wf::Row>().max_size()
                    && nnz <= std::vector<wf::Term>().max_size(),
                "oversized consensus dimensions");
        require(indptr && (!nnz || (indices && data)) && (!rows || (weights && targets && groups)),
                "missing consensus buffers");
        require(indptr[0] == 0 && indptr[rows] == nnz, "invalid CSR endpoints");
        std::vector<wf::Row> inventory;
        inventory.reserve(rows);
        for (size_t i = 0; i < rows; ++i) {
            const auto begin = indptr[i], end = indptr[i + 1];
            require(begin <= end && end <= nnz, "invalid CSR row offsets");
            auto& row = inventory.emplace_back(wf::Row{weights[i], targets[i], {}});
            row.terms.reserve(end - begin);
            for (size_t j = begin; j < end; ++j) {
                require(indices[j] < nodes, "CSR node outside constraint domain");
                row.terms.push_back({indices[j], data[j]});
            }
        }
        return new wf_consensus{wf::ConsensusOperator(nodes, inventory, {groups, rows})};
    });
}

extern "C" wf_consensus* wf_consensus_restrict_v1(
    const wf_consensus* handle, size_t count, const size_t* local_nodes, size_t length,
    const double* previous, char* error) {
    return guarded<wf_consensus*>(error, nullptr, [&] {
        require(handle && (!count || local_nodes) && (!length || previous),
                "missing restriction handle or buffer");
        require(length == handle->value.nodes() && count <= length, "invalid restriction sizes");
        return new wf_consensus{handle->value.restrict({local_nodes, count}, {previous, length})};
    });
}

extern "C" int wf_consensus_eval_v1(const wf_consensus* handle, int op, const double* input,
                                    size_t length, double* output, size_t capacity, char* error) {
    return guarded(error, 1, [&] {
        require(handle && (!length || input) && (!capacity || output),
                "missing consensus handle or buffer");
        const auto& value = handle->value;
        const auto n = value.nodes(), m = value.rows();
        const size_t inputs[] = {n, m, m, n, 0, 0, n, n};
        const size_t outputs[] = {m, n, m, n, n, n, m, 1};
        require(op >= WF_CONSENSUS_APPLY && op <= WF_CONSENSUS_ENERGY, "unknown consensus operation");
        require(length == inputs[op] && capacity >= outputs[op], "incorrect consensus buffer sizes");
        const std::span<const double> x(input, length);
        wf::Vector result;
        switch (op) {
            case WF_CONSENSUS_APPLY: result = value.apply(x); break;
            case WF_CONSENSUS_ADJOINT: result = value.adjoint(x); break;
            case WF_CONSENSUS_CENTER_WEIGHT: result = value.center_weight(x); break;
            case WF_CONSENSUS_MATVEC: result = value.matvec(x); break;
            case WF_CONSENSUS_RHS: result = value.rhs(); break;
            case WF_CONSENSUS_DIAGONAL: result = value.diagonal(); break;
            case WF_CONSENSUS_RESIDUAL: result = value.residual(x); break;
            case WF_CONSENSUS_ENERGY: output[0] = value.energy(x); return 0;
            default: throw std::invalid_argument("unknown consensus operation");
        }
        if (!result.empty()) std::copy(result.begin(), result.end(), output);
        return 0;
    });
}

extern "C" int wf_consensus_residual_v1(const wf_consensus* handle, const double* field,
                                         size_t nodes, const double* center_weights, size_t rows,
                                         double* output, size_t capacity, char* error) {
    return guarded(error, 1, [&] {
        require(handle && (!nodes || field) && (!rows || center_weights) && (!capacity || output),
                "missing consensus handle or buffer");
        require(nodes == handle->value.nodes() && rows == handle->value.rows() && capacity >= rows,
                "incorrect consensus buffer sizes");
        const auto result = handle->value.residual({field, nodes}, {center_weights, rows});
        if (!result.empty()) std::copy(result.begin(), result.end(), output);
        return 0;
    });
}

extern "C" void wf_consensus_free_v1(wf_consensus* handle) {
    delete handle;
}
