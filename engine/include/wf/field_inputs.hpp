#pragma once
/// @file
/// @brief Prepare field inputs: grids, sampled probabilities, stencils and quadratic rows.
///
/// Guide: docs/guides/field/native-field-inputs.md

#include "wf/grid.hpp"
#include "wf/json.hpp"
#include "wf/solve.hpp"

#include <bit>
#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

/// Builders of field inputs: grids, sampled probabilities, stencils and quadratic rows.
namespace wf::flow::field_inputs {

/// Check an operand before conversion to binary64, including the low bits of
/// large integers. Avoid converting a rounded float back to an integer.
template<class T> requires (std::integral<T> || std::floating_point<T>)
double declared_float64(T x) {
    if constexpr (std::integral<T> && sizeof(T)>4) {
        using U=std::make_unsigned_t<T>;
        U magnitude=static_cast<U>(x);
        if constexpr (std::signed_integral<T>) if (x<0) magnitude=0-magnitude;
        if (magnitude && std::bit_width(magnitude>>std::countr_zero(magnitude))>53)
            throw std::invalid_argument("objective integer loses precision");
    }
    if constexpr (std::floating_point<T>) {
        if (!std::isfinite(x) || std::abs(x)>std::numeric_limits<double>::max() ||
            static_cast<T>(static_cast<double>(x))!=x)
            throw std::invalid_argument("objective value loses precision");
    }
    return static_cast<double>(x);
}

/// ZYX shape of the grid with XYZ bounds [lo, hi) and positive spacing. A declared shape must agree within four ULPs.
Shape grid_shape(Vec lo_xyz,Vec exclusive_hi_xyz,Vec spacing_xyz,std::optional<Shape> declared={});
/// Coordinates of the last node, XYZ.
Vec high_xyz(const PhysicalGrid& grid);
/// Grid with at most the given pitch that keeps both endpoints of each axis.
PhysicalGrid endpoint_grid(const PhysicalGrid& grid,double pitch);
/// Read the optional centerline declaration of a dataset. Empty if none is declared.
std::vector<Vec> load_centerline_points(const Json& dataset,const Path& base={});

/// A surface tile borrows a scalar probability volume and optional nonnegative
/// feather weights. Without explicit weights, use winding tile feathering.
struct SurfaceTile {
    const Array& probability;  ///< Scalar probability volume.
    PhysicalGrid grid;  ///< Grid of the volume.
    const Array* feather=nullptr;  ///< Optional nonnegative feather weights.
};
/// Resample a probability volume onto output, multiplied by scale.
Array sample_surface_probability(const Array& source,const PhysicalGrid& grid,
                                 const PhysicalGrid& output,double scale=1);
/// Blend surface tiles onto output with their feather weights.
Array sample_surface_probability(std::span<const SurfaceTile> tiles,const PhysicalGrid& output);

/// Pass embedding channels separately. The source grids can differ.
struct VolumeChannel {
    const Array& values;  ///< Channel values.
    PhysicalGrid grid;  ///< Grid of the channel.
    std::string frame;  ///< Coordinate frame label of the channel.
};
/// Resident volume channels resampled onto one request grid.
struct VolumeTile {
    PhysicalGrid grid;  ///< Request grid.
    Array probability;  ///< Surface probability.
    Array normal_xyz;  ///< Unit normal, XYZ.
    Array phase;  ///< Winding phase.
    Array gradient_xyz;  ///< Phase gradient, XYZ.
    Array embedding;  ///< Optional embedding channels.
    Array feather;  ///< Feather weights.
};
/// Build a volume tile from resident scalar channels in a common frame.
VolumeTile tiles_from_volume_sources(const PhysicalGrid& request,const VolumeChannel& surface,
        const VolumeChannel& phase,std::span<const VolumeChannel> normals_xyz,
        std::span<const VolumeChannel> embedding={},double scale=1);

/// Fibre fit recorded in a field sidecar.
struct FibreFit {
    Json audit;  ///< Fit audit.
    std::vector<std::uint64_t> ids;  ///< Fibre IDs used by the fit.
};
/// Read the fibre fit of a field sidecar, if present.
std::optional<FibreFit> read_fibre_fit(const Path& sidecar);
/// Returns the fibre_fit member to place in a field sidecar next to the audit.
Json write_fibre_fit(const Path& audit,const std::string& afv_sha256,const std::string& split_sha256,
                     std::span<const std::uint64_t> ids,std::span<const Path> parents={});

/// Restrict loading to immutable files. The result owns its arrays.
struct PresenceCrop {
    Array values;  ///< Presence values of the crop.
    std::map<Path,std::string> receipts;  ///< SHA-256 of each file read.
};
/// Read the presence crop [lo, hi) after checking the manifest digest.
PresenceCrop read_presence(const Path& root,const Path& manifest,const std::string& sha256,
                           Shape lo,Shape hi);

/// Quadratic rows in canonical CSR form.
struct Quadratic {
    std::size_t columns;  ///< Number of field nodes.
    Constraints rows;  ///< CSR rows and their weights, targets and groups.
};
/// Direct physical observations without trace resampling. Optional weights
/// and targets accept one value or one per row. Defaults are 1 and 0.
/// Keep original corner slots for archive identity and crop membership.
Quadratic sample_matrix(const PhysicalGrid& grid,std::span<const Vec> points,
                        std::span<const bool> support={});
/// Reject empty difference rows for distinct physical endpoints.
void check_pair_resolution(std::span<const Vec> a,std::span<const Vec> b,std::span<const bool> empty);
/// Difference rows between matching points of a and b.
Constraints pair_stencils(const PhysicalGrid& grid,std::span<const Vec> a,std::span<const Vec> b,
                          std::span<const double> weights={},std::span<const double> targets={},
                          std::span<const bool> support={});
/// Consensus rows: one per point, grouped by segment and weighted by length.
Constraints consensus_stencils(const PhysicalGrid& grid,std::span<const Vec> points,
                               std::span<const std::int64_t> groups,std::span<const double> lengths,
                               std::span<const double> weights={},std::span<const bool> support={});
/// Fold repeated columns into the first nonzero slot. Keep the source intact.
Constraints canonical_rows(Shape shape,const Constraints& stencils);
/// Borrow fixed-width inputs for one call. Omit a block with a null pointer.
struct StencilBlock {
    Shape shape{};  ///< Grid shape of the block, ZYX.
    const Constraints* rows=nullptr;  ///< Block rows, or NULL to omit the block.
};
/// Preserve original slots, pad on the right and separate each block's labels.
std::optional<Constraints> concat_stencil_constraints(std::span<const StencilBlock> blocks);
/// Convert fixed slots to canonical CSR. Compact group labels in ascending
/// order independently per block before stacking. Group -1 is absolute.
Quadratic quadratic_rows(Shape shape,const Constraints& stencils);
/// Stack quadratic blocks. Empty when there are none.
std::optional<Quadratic> combine_constraints(std::span<const Quadratic> blocks);
/// Pass an rvalue to reuse the existing CSR storage. A single target broadcasts.
Quadratic with_targets(Quadratic source,std::span<const double> targets);
/// SHA-256 of the canonical quadratic data.
std::string quadratic_digest(const Quadratic& data);
/// Save quadratic rows to a new file.
void save_quadratic(const Path& path,const Quadratic& data);
/// Load quadratic rows.
Quadratic load_quadratic(const Path& path);
/// Save fixed-width stencils to a new file.
void save_stencils(const Path& path,Shape shape,const Constraints& rows);
/// Load fixed-width stencils for a grid of the given shape.
Constraints load_stencils(const Path& path,Shape shape);
} // namespace wf::flow::field_inputs
