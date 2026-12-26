#pragma once
/// @file
/// @brief CPU isosurfaces, charts and XYZ grids.
///
/// Guide: docs/guides/surfaces/native-mesh.md

#include "wf/workflow.hpp"

#include <optional>

namespace wf::flow {
/// Linear interpolation on six conforming tetrahedra per supported ZYX cell.
/// The default constructed mask denotes full support. Normals point uphill.
Mesh extract_mesh(const Array& field, const Array& mask, const Geometry& geometry, double level);
/// Clear the support of all eight corners of each fully supported ZYX cell
/// whose field range exceeds max_cell_span. A sheet jump then cannot bridge
/// two sheets inside one cell. The default constructed mask denotes full support.
/// The result is a binary mask with the field shape. excised receives the
/// number of cleared nodes.
Array guard_jumps(const Array& field, const Array& mask, double max_cell_span,
                  std::size_t* excised = nullptr);
/// Clear the support of all eight corners of each fully supported ZYX cell
/// whose field range exceeds max_cell_span (when max_cell_span > 0) or whose
/// trilinear cell-centre field gradient has cosine below *min_target_cosine
/// against the mean eight-corner target [Z,Y,X,3] on cells with nonzero mean
/// target. A zero field gradient on a nonzero-target cell is also cleared.
/// The default constructed mask denotes full support. excised receives the
/// number of cleared nodes.
Array guard_surface_cells(const Array& field, const Array& mask, const Geometry& geometry,
                          double max_cell_span, const Array& target = {},
                          std::optional<double> min_target_cosine = std::nullopt,
                          std::size_t* excised = nullptr);
/// Per-face LSCM metric distortion max(|sigma_1 - 1|, |sigma_2 - 1|) on one
/// topological disk without enforcing UV overlap or distortion gates.
/// Collapsed or inverted UV triangles report +infinity.
std::vector<double> lscm_face_stretch(const Mesh& disk);

/// Indexed triangles only. Texture coordinates, if present, must be per vertex.
/// The writer publishes a new file without replacing an existing artifact.
Mesh read_obj(const Path& path);
/// Write an OBJ file without replacing an existing file.
void write_obj(const Path& path, const Mesh& mesh);

/// Two-pin least squares conformal maps. Closed components need a prior cut.
/// Replaces UVs only once all charts pass orientation, scale and overlap checks.
void flatten(Mesh& mesh);
/// GPU two-pin LSCM + GPU LBVH overlap check via libwf_surface_cuda.so.
void flatten_cuda(Mesh& mesh, const Path& surface_cuda_library,
                  const std::string& precision = "auto");

/// SLIM seeds require the same topology and contact checks but can still
/// have metric distortion. The final raster enforces the full UV gate.
void seed_lscm(Mesh& mesh);
/// GPU LSCM seed + GPU LBVH overlap check via libwf_surface_cuda.so.
void seed_lscm_cuda(Mesh& mesh, const Path& surface_cuda_library,
                    const std::string& precision = "auto");
/// With enforce_distortion=false, return false for a metric failure.
/// The default throws on metric failure. Invalid geometry or contacts always throw.
bool check_chart(const Mesh& mesh, bool enforce_distortion = true);
/// GPU-accelerated chart validation using LBVH overlap checking in libwf_surface_cuda.so.
bool check_chart_cuda(const Mesh& mesh, const Path& surface_cuda_library,
                      bool enforce_distortion = true);

/// Physical UV units, grid nodes at uv_min + (column,row) * pitch.
/// The fixed canvas uses the smallest isotropic pitch fitting the entire chart.
/// Unsupported nodes retain NaN XYZ and normal values.
Grid rasterize(const Mesh& mesh, std::size_t width, std::size_t height);
/// Rasterize at a fixed pitch in UV units.
Grid rasterize(const Mesh& mesh, double pitch);
/// The first covering triangle wins on a shared edge. A hole has row -1.
Grid rasterize_faces(const Mesh& mesh, double pitch, Array& face_rows);
} // namespace wf::flow
