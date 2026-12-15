#pragma once
/// @file
/// @brief FP64 grid operator and physical grid stencils.
///
/// Guide: docs/ref/grid-operators.md

#include "wf/prepared.hpp"

#include <optional>

namespace wf {
/// Grid shape, ZYX.
using ShapeZYX = std::array<std::size_t, 3>;
/// Point or vector, XYZ.
using XYZ = std::array<double, 3>;
/// Two flat node indices.
using NodePair = std::array<std::size_t, 2>;

/// Unanchored FP64 field operator. Owns weights and pairs. Inputs are borrowed
/// only for each call. Edges are ordered by axis Z,Y,X then increasing low node.
class GridOperator {
public:
    /// Copy the nodal weights and pairs. lambda weights the pair term.
    GridOperator(ShapeZYX shape, std::span<const double> weights,
                 std::span<const NodePair> pairs = {}, double lambda = 0);
    /// Number of nodes.
    std::size_t nodes() const { return nodes_; }
    /// This span borrows the operator's storage. Returned vectors own theirs.
    std::span<const double> edge_weights() const { return weights_; }
    /// Edge differences of a nodal field.
    Vector gradient(std::span<const double> field) const;
    /// Adjoint of gradient: nodal sums of edge fluxes.
    Vector adjoint(std::span<const double> flux) const;
    /// Apply the weighted Laplacian plus the pair term.
    Vector matvec(std::span<const double> field) const;
    /// Diagonal of the operator.
    Vector diagonal() const;
    /// Gradients use field units per physical length. Spacing converts each
    /// averaged axial component into the corresponding edge increment.
    Vector rhs(std::span<const XYZ> target_xyz, XYZ spacing_xyz) const;

private:
    ShapeZYX shape_;
    std::size_t nodes_;
    Vector weights_;
    std::vector<NodePair> pairs_;
    double lambda_;
};

/// Corner order matches physical_grid.point_stencils, with the Z bit fastest.
/// An out-of-domain or unsupported point gives nullopt. No spatial clamping.
using Stencil = std::array<Term, 8>;
/// A grid placed in physical XYZ coordinates.
struct PhysicalGrid {
    ShapeZYX shape;  ///< Grid shape, ZYX.
    XYZ origin;  ///< Physical position of node (0, 0, 0), XYZ.
    XYZ spacing;  ///< Physical node spacing, XYZ.
    /// Trilinear stencil of a point. Empty outside the domain or support.
    std::optional<Stencil> point_stencil(XYZ point, std::span<const bool> support = {}) const;
    /// Quantize positive corners on the binary64 2^-53 lattice. The eight
    /// coefficients sum to exactly one for a supported point.
    std::optional<Stencil> constraint_stencil(XYZ point, std::span<const bool> support = {}) const;
    /// Trilinear value of field at point. Empty outside the domain or support.
    std::optional<double> interpolate(std::span<const double> field, XYZ point,
                                      std::span<const bool> support = {}) const;
};
}  // namespace wf
