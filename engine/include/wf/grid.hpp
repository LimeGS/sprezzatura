#pragma once

#include "wf/prepared.hpp"

#include <optional>

namespace wf {
using ShapeZYX = std::array<std::size_t, 3>;
using XYZ = std::array<double, 3>;
using NodePair = std::array<std::size_t, 2>;

// Unanchored FP64 field operator. Owns weights and pairs. Inputs are borrowed
// only for each call. Edges are ordered by axis Z,Y,X then increasing low node.
class GridOperator {
public:
    GridOperator(ShapeZYX shape, std::span<const double> weights,
                 std::span<const NodePair> pairs = {}, double lambda = 0);
    std::size_t nodes() const { return nodes_; }
    // This span borrows the operator's storage. Returned vectors own theirs.
    std::span<const double> edge_weights() const { return weights_; }
    Vector gradient(std::span<const double> field) const;
    Vector adjoint(std::span<const double> flux) const;
    Vector matvec(std::span<const double> field) const;
    Vector diagonal() const;
    // Gradients use field units per physical length. Spacing converts each
    // averaged axial component into the corresponding edge increment.
    Vector rhs(std::span<const XYZ> target_xyz, XYZ spacing_xyz) const;

private:
    ShapeZYX shape_;
    std::size_t nodes_;
    Vector weights_;
    std::vector<NodePair> pairs_;
    double lambda_;
};

// Corner order matches physical_grid.point_stencils, with the Z bit fastest.
// An out-of-domain or unsupported point gives nullopt. No spatial clamping.
using Stencil = std::array<Term, 8>;
struct PhysicalGrid {
    ShapeZYX shape;
    XYZ origin, spacing;
    std::optional<Stencil> point_stencil(XYZ point, std::span<const bool> support = {}) const;
    // Quantize positive corners on the binary64 2^-53 lattice. The eight
    // coefficients sum to exactly one for a supported point.
    std::optional<Stencil> constraint_stencil(XYZ point, std::span<const bool> support = {}) const;
    std::optional<double> interpolate(std::span<const double> field, XYZ point,
                                      std::span<const bool> support = {}) const;
};
}  // namespace wf
