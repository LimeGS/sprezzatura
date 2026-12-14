#pragma once
#include <array>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace wf::flow {
using Path = std::filesystem::path;
using Shape = std::array<std::size_t,3>; // ZYX
using Vec = std::array<double,3>; // XYZ
// An array owns its shape and samples. The source dtype describes the
// stored representation. The reader converts each sample to double.
struct Array {
    std::vector<std::size_t> shape;
    std::vector<double> data; // C order
    std::string dtype = "<f8"; // source descriptor
};
// The origin locates the first sample. Native recipes use micrometres.
struct Geometry {
    Vec origin{0,0,0}, spacing{1,1,1}; // physical XYZ
};
struct Observations {
    Array target, weights, mask; // [Z,Y,X,3] XYZ, [Z,Y,X], [Z,Y,X]
};
struct Mesh {
    std::vector<Vec> vertices;
    std::vector<std::array<std::size_t,3>> faces;
    std::vector<std::array<double,2>> uv;
};
struct Grid {
    Array xyz, normals, mask; // physical [H,W,3] XYZ, [H,W,3] unit XYZ, [H,W]
};
// These defaults apply to a resident solve. Recipe validation sets the
// effective tolerance for a prepared session.
struct SolveOptions {
    std::string device = "cpu", preconditioner = "jacobi", dtype = "float64";
    double rtol = 1e-8;
    std::size_t maxiter = 4000;
    std::string method = "pcg";
    double field_atol = 0, robust_delta = 0, local_rtol = 1e-3;
    std::size_t chunk = 32, halo = 4, coarse_factor = 0, local_maxiter = 4000, outer_iterations = 20;
    std::size_t direct_coarse_limit = 200000;
    bool restricted = false, reuse_local = true;
    std::string coarse_kind = "trilinear";
};
struct Solution {
    Array field;
    std::size_t iterations{};
    double residual{}, scale{};
    bool converged{};
    double field_error_bound = std::numeric_limits<double>::quiet_NaN();
};
} // namespace wf::flow
