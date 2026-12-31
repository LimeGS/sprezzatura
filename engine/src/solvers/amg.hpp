#pragma once

#include "wf/prepared.hpp"

#include <array>
#include <map>

namespace wf::detail {
// The scientific Galerkin operator can have positive off-diagonals.
// Accept the assembled SPD matrix directly, not a graph of pair differences.
using Matrix = std::vector<std::map<std::size_t, double>>;
// Contiguous CSR matrix with strictly ascending column indices per row.
struct CsrMatrix {
    std::vector<std::size_t> row_ptr{0};
    std::vector<std::size_t> col_idx;
    std::vector<double> values;
    std::size_t cols = 0;

    std::size_t rows() const { return row_ptr.empty() ? 0 : row_ptr.size() - 1; }
    std::size_t nnz() const { return values.size(); }
    bool empty() const { return rows() == 0; }
};
using Cycle = std::function<Vector(const Vector&)>;
using CycleInto = std::function<void(const Vector&, Vector&)>;
Cycle make_cycle(Matrix matrix);
CycleInto make_cycle_into(Matrix matrix);
// The optional sink copies each level once for a resident device cycle.
struct GeometricSink {
    virtual void level(const CsrMatrix&,const CsrMatrix&,const Vector&,double,std::size_t)=0;
    virtual void terminal(const std::vector<Vector>&,const Vector&)=0;
    virtual ~GeometricSink()=default;
};
Cycle geometric_cycle(Matrix matrix, std::array<std::size_t,3> shape,
                      std::vector<std::size_t> nodes, GeometricSink* sink=nullptr);
CycleInto geometric_cycle_into(Matrix matrix, std::array<std::size_t,3> shape,
                               std::vector<std::size_t> nodes, GeometricSink* sink=nullptr);
// Successive free-space prolongators. Replaces the matrix by the final
// Galerkin operator for the in-memory flexible Schwarz coarse correction.
std::vector<CsrMatrix> aggregate_space(Matrix& matrix, std::size_t target);
Cycle factor_space(const Matrix& matrix, std::size_t direct_limit, std::size_t& nnz);
}  // namespace wf::detail
