#pragma once
#include "wf/json.hpp"
#include "wf/solve.hpp"
#include "wf/spiral.hpp"
#include "wf/turn.hpp"
#include "wf/resample.hpp"

#include <functional>
#include <optional>

namespace wf::flow {

// Every numerical input is pinned before the first stage. A descriptor may
// address one NPY/Zarr array, or a named array in an NPZ archive.
struct Source {
    Path path;
    std::string digest, key;
    std::vector<std::size_t> lo, hi;
    Shape winding_shape{};
    explicit operator bool() const { return !path.empty(); }
    Array read() const;
};
struct Predictions {
    Source probability, normal, phase;
    Shape offset{};
    Source embedding, feather;
};
struct TileInput {
    Shape lo;
    Source field, mask;
};
struct ResourcePolicy {
    std::size_t workers = 1, block_size = 0, coarse_factor = 0;
    bool spill_rows = false;
    std::size_t reserve_bytes = 0;
};
struct SurfaceRecipe {
    std::optional<double> level;
    double pitch_um = 0;
    std::size_t width = 0, height = 0;
    std::vector<double> offsets_um{0.0};
    std::string flattening = "lscm";
    std::size_t iterations = 200;
    double rtol = 1e-6;
    Path cudss;
    std::optional<SpiralOptions> spiral;
    std::optional<TurnOptions> turn;
    double cut_tolerance=0;
    bool recover_head=false, recover_tail=false;
    std::size_t slab_cells=0;
};
struct Recipe {
    Shape shape{};
    Geometry geometry, ct_geometry;
    double sheet_step = 1;
    Source ct, target, weights, mask, field, mesh, tifxyz;
    Source fixed, constraints, lower, pairs, reference, reference_weight, initial;
    double pair_weight = 3;
    std::optional<double> threshold;
    std::vector<Predictions> predictions;
    int sign = 1;
    std::vector<TileInput> tiles;
    Source prior, phase_weights;
    Source afv, afv_geometry, qual;
    Source winding_manifest, presence, validity, grad_mag, nx, ny, cosine;
    double encode_scale = 0, grad_mag_factor = 0;
    std::string qual_layout = "2ZYX";
    std::string afv_source;
    double fibre_weight = 3;
    int downsample = 2;
    std::size_t max_pairs = 1U<<20;
    bool winding_cuts = false;
    double cut_phase_turns = 0.45, cut_min_cosine = 0.25;
    std::optional<Geometry> prior_geometry;
    std::string join = "overlap";
    std::size_t overlap = 0;
    bool align_signs = true;
    double coarse_sigma_mm = 0.5;
    SolveOptions solver;
    ResourcePolicy resources;
    SurfaceRecipe surface;
    bool persistent = false, legacy = false;
    std::map<Path,std::string> inputs;
    std::vector<Path> ordered_sources;
    Path cuda_library;
    std::string frame, calibration, requested, digest;
    Path base;
    std::optional<Shape> map_shape;
    Geometry map_geometry;
    std::optional<LasagnaSampling> lasagna_sampling;
    Source lasagna_presence, qual_support;
    bool save_map_support() const { return map_shape && qual && !qual_support; }
    const Shape& source_shape() const { return map_shape ? *map_shape : shape; }
    const Geometry& source_geometry() const { return map_shape ? map_geometry : geometry; }
    bool needs_solve() const { return !field && !mesh && !tifxyz && tiles.empty(); }
};

struct RunOptions {
    Path output;
    std::string binary_sha256;
    std::string until;
    std::optional<std::size_t> iterations;
    std::function<bool()> stop;
};

Recipe read_recipe(const Json&, const Path& base);
std::string file_hash(const Path&);
std::string artifact_hash(const Path&);
void confirm_sources(const Recipe&);
std::string plan(const Recipe&);
Observations observe(const Recipe&, Array* map_support=nullptr);
Constraints constraints_for(const Recipe&, const Array& support, const Array* map_support=nullptr);
std::string run(const Recipe&, const RunOptions&);
std::string resume(const RunOptions&);
std::string verify(const RunOptions&, std::size_t chunk = 0);
std::string status(const Path& output);
} // namespace wf::flow
