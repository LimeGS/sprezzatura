#pragma once
/// @file
/// @brief Core value types of the workflow: arrays, geometry, meshes and solve options.
///
/// Guide: docs/tutorials/native-workflow.md
#include <array>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <vector>

/// Scientific workflow: recipes, observations, solves and surface products.
namespace wf::flow {
/// Filesystem path.
using Path = std::filesystem::path;
using Shape = std::array<std::size_t,3>; ///< ZYX
using Vec = std::array<double,3>; ///< XYZ
/// An array owns its shape and samples. The source dtype describes the
/// stored representation. The reader converts each sample to double.
struct Array {
    std::vector<std::size_t> shape;  ///< Array shape.
    std::vector<double> data; ///< C order
    std::string dtype = "<f8"; ///< source descriptor
};
/// The origin locates the first sample. Native recipes use micrometres.
struct Geometry {
    Vec origin{0,0,0};   ///< Physical position of the first sample, XYZ.
    Vec spacing{1,1,1};  ///< Physical sample spacing, XYZ.
};
/// Gradient observations on the solver grid.
struct Observations {
    Array target;   ///< Target gradient [Z,Y,X,3], XYZ.
    Array weights;  ///< Observation weights [Z,Y,X].
    Array mask;     ///< Binary observed mask [Z,Y,X].
};
/// Indexed triangle mesh with optional UV coordinates.
struct Mesh {
    std::vector<Vec> vertices;                     ///< Vertex positions, XYZ.
    std::vector<std::array<std::size_t,3>> faces;  ///< Vertex indices of each triangle.
    std::vector<std::array<double,2>> uv;          ///< UV of each vertex, or empty.
};
/// Surface grid: one 3D point per output pixel.
struct Grid {
    Array xyz;      ///< Physical position [H,W,3], XYZ.
    Array normals;  ///< Unit normal [H,W,3], XYZ.
    Array mask;     ///< Valid pixel mask [H,W].
};
/// These defaults apply to a resident solve. Recipe validation sets the
/// effective tolerance for a prepared session.
struct SolveOptions {
    /// Select resident "native-v1" or "python-v1" defaults for a solve method.
    static SolveOptions profile(const std::string& name, const std::string& method);
    std::string device = "cpu";              ///< `cpu` or a CUDA device.
    std::string preconditioner = "jacobi";   ///< `jacobi`, `amg`, `spectral`, `auto` or `geometric`.
    std::string dtype = "float64";           ///< Iteration precision.
    double rtol = 1e-8;                      ///< Relative residual tolerance.
    std::size_t maxiter = 4000;              ///< Iteration budget.
    std::string method = "pcg";              ///< `pcg`, `schwarz` or `relations`.
    double field_atol = 0;                   ///< Field-error certificate tolerance. Zero disables it.
    double robust_delta = 0;                 ///< Huber delta. Zero selects quadratic observations.
    double local_rtol = 1e-3;                ///< Schwarz local tolerance.
    std::size_t chunk = 32;                  ///< Schwarz tile edge in nodes.
    std::size_t halo = 4;                    ///< Schwarz tile overlap in nodes.
    std::size_t coarse_factor = 0;           ///< Coarsening ratio. Zero disables the coarse level.
    std::size_t local_maxiter = 4000;        ///< Schwarz local iteration budget.
    std::size_t outer_iterations = 20;       ///< Outer updates of a robust solve.
    std::size_t direct_coarse_limit = 200000;  ///< Largest coarse system factored directly.
    bool restricted = false;                 ///< Restricted Schwarz: write only owned nodes.
    bool reuse_local = true;                 ///< Keep local tile setups between iterations.
    std::string coarse_kind = "trilinear";   ///< `trilinear` or `aggregation`.
};
/// Result of a field solve.
struct Solution {
    Array field;                ///< Solved field.
    std::size_t iterations{};   ///< Iterations performed.
    double residual{};          ///< Final residual norm.
    double scale{};             ///< Right-hand side norm of the relative test.
    bool converged{};           ///< True if the requested tests passed.
    /// Field-error bound of the certificate. NaN without a certificate.
    double field_error_bound = std::numeric_limits<double>::quiet_NaN();
    std::size_t inner_iterations{};  ///< Iterations of the last frozen relation solve.
    double local_rtol{};             ///< Effective local tolerance for Schwarz.
    std::string reason{};            ///< Reason for stopping the resident solve.
    std::vector<std::size_t> inner_history{}; ///< Inner iterations per outer relation update, in order.
};
} // namespace wf::flow
