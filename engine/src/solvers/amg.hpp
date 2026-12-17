#pragma once

#include "wf/prepared.hpp"

#include <array>
#include <map>

namespace wf::detail {
// The scientific Galerkin operator can have positive off-diagonals.
// Accept the assembled SPD matrix directly, not a graph of pair differences.
using Matrix = std::vector<std::map<std::size_t, double>>;
using Cycle = std::function<Vector(const Vector&)>;
Cycle make_cycle(Matrix matrix);
// The optional sink copies each level once for a resident device cycle.
struct GeometricSink {
    virtual void level(const Matrix&,const Matrix&,const Vector&,double,std::size_t)=0;
    virtual void terminal(const std::vector<Vector>&,const Vector&)=0;
    virtual ~GeometricSink()=default;
};
Cycle geometric_cycle(Matrix matrix, std::array<std::size_t,3> shape,
                      std::vector<std::size_t> nodes, GeometricSink* sink=nullptr);
// Successive free-space prolongators. Replaces the matrix by the final
// Galerkin operator for the in-memory flexible Schwarz coarse correction.
std::vector<Matrix> aggregate_space(Matrix& matrix, std::size_t target);
Cycle factor_space(const Matrix& matrix, std::size_t direct_limit, std::size_t& nnz);
}  // namespace wf::detail
