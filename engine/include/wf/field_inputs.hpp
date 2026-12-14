#pragma once

#include "wf/grid.hpp"
#include "wf/json.hpp"
#include "wf/solve.hpp"

#include <bit>
#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace wf::flow::field_inputs {

// Check an operand before conversion to binary64, including the low bits of
// large integers. Avoid converting a rounded float back to an integer.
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

Shape grid_shape(Vec lo_xyz,Vec exclusive_hi_xyz,Vec spacing_xyz,std::optional<Shape> declared={});
Vec high_xyz(const PhysicalGrid& grid);
PhysicalGrid endpoint_grid(const PhysicalGrid& grid,double pitch);
std::vector<Vec> load_centerline_points(const Json& dataset,const Path& base={});

// A surface tile borrows a scalar probability volume and optional nonnegative
// feather weights. Without explicit weights, use winding tile feathering.
struct SurfaceTile {
    const Array& probability;
    PhysicalGrid grid;
    const Array* feather=nullptr;
};
Array sample_surface_probability(const Array& source,const PhysicalGrid& grid,
                                 const PhysicalGrid& output,double scale=1);
Array sample_surface_probability(std::span<const SurfaceTile> tiles,const PhysicalGrid& output);

// Pass embedding channels separately. The source grids can differ.
struct VolumeChannel {
    const Array& values;
    PhysicalGrid grid;
    std::string frame;
};
struct VolumeTile {
    PhysicalGrid grid;
    Array probability,normal_xyz,phase,gradient_xyz,embedding,feather;
};
VolumeTile tiles_from_volume_sources(const PhysicalGrid& request,const VolumeChannel& surface,
        const VolumeChannel& phase,std::span<const VolumeChannel> normals_xyz,
        std::span<const VolumeChannel> embedding={},double scale=1);

struct FibreFit {
    Json audit;
    std::vector<std::uint64_t> ids;
};
std::optional<FibreFit> read_fibre_fit(const Path& sidecar);
// Returns the fibre_fit member to place in a field sidecar next to the audit.
Json write_fibre_fit(const Path& audit,const std::string& afv_sha256,const std::string& split_sha256,
                     std::span<const std::uint64_t> ids,std::span<const Path> parents={});

// Restrict loading to immutable files. The result owns its arrays.
struct PresenceCrop {
    Array values;
    std::map<Path,std::string> receipts;
};
PresenceCrop read_presence(const Path& root,const Path& manifest,const std::string& sha256,
                           Shape lo,Shape hi);

struct Quadratic {
    std::size_t columns;
    Constraints rows;
};
// Direct physical observations without trace resampling. Optional weights
// and targets accept one value or one per row. Defaults are 1 and 0.
// Keep original corner slots for archive identity and crop membership.
Quadratic sample_matrix(const PhysicalGrid& grid,std::span<const Vec> points,
                        std::span<const bool> support={});
// Reject empty difference rows for distinct physical endpoints.
void check_pair_resolution(std::span<const Vec> a,std::span<const Vec> b,std::span<const bool> empty);
Constraints pair_stencils(const PhysicalGrid& grid,std::span<const Vec> a,std::span<const Vec> b,
                          std::span<const double> weights={},std::span<const double> targets={},
                          std::span<const bool> support={});
Constraints consensus_stencils(const PhysicalGrid& grid,std::span<const Vec> points,
                               std::span<const std::int64_t> groups,std::span<const double> lengths,
                               std::span<const double> weights={},std::span<const bool> support={});
// Fold repeated columns into the first nonzero slot. Keep the source intact.
Constraints canonical_rows(Shape shape,const Constraints& stencils);
// Borrow fixed-width inputs for one call. Omit a block with a null pointer.
struct StencilBlock {
    Shape shape{};
    const Constraints* rows=nullptr;
};
// Preserve original slots, pad on the right and separate each block's labels.
std::optional<Constraints> concat_stencil_constraints(std::span<const StencilBlock> blocks);
// Convert fixed slots to canonical CSR. Compact group labels in ascending
// order independently per block before stacking. Group -1 is absolute.
Quadratic quadratic_rows(Shape shape,const Constraints& stencils);
std::optional<Quadratic> combine_constraints(std::span<const Quadratic> blocks);
// Pass an rvalue to reuse the existing CSR storage. A single target broadcasts.
Quadratic with_targets(Quadratic source,std::span<const double> targets);
std::string quadratic_digest(const Quadratic& data);
void save_quadratic(const Path& path,const Quadratic& data);
Quadratic load_quadratic(const Path& path);
void save_stencils(const Path& path,Shape shape,const Constraints& rows);
Constraints load_stencils(const Path& path,Shape shape);
} // namespace wf::flow::field_inputs
