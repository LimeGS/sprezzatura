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
std::string quadratic_digest(const Quadratic& data);
void save_quadratic(const Path& path,const Quadratic& data);
Quadratic load_quadratic(const Path& path);
void save_stencils(const Path& path,Shape shape,const Constraints& rows);
Constraints load_stencils(const Path& path,Shape shape);
} // namespace wf::flow::field_inputs
