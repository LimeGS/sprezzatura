#pragma once
/// @file
/// @brief Weighted sparse consensus constraints on the CPU.
///
/// Guide: docs/ref/consensus.md

#include "wf/prepared.hpp"

#include <map>

namespace wf {
/// Sparse FP64 rows with one eliminated, weighted offset per nonnegative group.
/// A group of -1 (or an omitted group vector) leaves the observation absolute.
class ConsensusOperator {
public:
    /// Copy the rows. groups is empty or has one entry per row.
    ConsensusOperator(std::size_t nodes, std::span<const Row> rows,
                      std::span<const std::int64_t> groups = {});
    /// Number of field nodes.
    std::size_t nodes() const { return nodes_; }
    /// Number of rows.
    std::size_t rows() const { return rows_.size(); }

    /// Row values at a field.
    Vector apply(std::span<const double> field) const;
    /// Adjoint of apply.
    Vector adjoint(std::span<const double> values) const;
    /// Return w * (values - mean) per row. Absolute rows and groups with
    /// total weight zero use a zero mean.
    Vector center_weight(std::span<const double> values) const;
    /// Normal-equation operator applied to a field.
    Vector matvec(std::span<const double> field) const;
    /// Right-hand side of the normal equations.
    Vector rhs() const;
    /// Diagonal of the normal-equation operator.
    Vector diagonal() const;
    /// Centered row residuals at a field.
    Vector residual(std::span<const double> field) const;
    /// Override the centering weights for this residual only. Supply one
    /// finite nonnegative value per row. Zero mass gives a zero mean.
    Vector residual(std::span<const double> field, std::span<const double> center_weights) const;
    /// Weighted squared residual at a field.
    double energy(std::span<const double> field) const;

    /// Retain even the exterior-only observations in the group means.
    /// Local indices follow local_nodes order. Rebuild the restriction when
    /// the exterior field changes because the shifted targets depend on it.
    ConsensusOperator restrict(std::span<const std::size_t> local_nodes,
                               std::span<const double> previous) const;

private:
    struct Group {
        double mass = 0;
        std::vector<std::size_t> members;
    };
    std::size_t nodes_;
    std::vector<Row> rows_;
    std::map<std::int64_t, Group> groups_;
    Vector center(Vector values, bool weighted, std::span<const double> center_weights = {}) const;
    Vector differences(std::span<const double> field) const;
};
}  // namespace wf
