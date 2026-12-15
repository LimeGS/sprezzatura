#pragma once
#include "wf/json.hpp"
#include "wf/solve.hpp"
#include "wf/spiral.hpp"
#include "wf/turn.hpp"
#include "wf/resample.hpp"

#include <functional>
#include <optional>

namespace wf::flow {

// A descriptor stores a path and digest. Keep the input unchanged.
// For a crop, lo is inclusive and hi is exclusive in storage order.
// For an NPZ member, set key and omit both crop bounds.
struct Source {
    Path path;
    std::string digest, key;
    std::vector<std::size_t> lo, hi;
    // Winding members: the node shape read. With `lo` set, the member is the
    // crop [lo, lo+winding_shape) of a stored tile whose node shape is `hi`.
    Shape winding_shape{};
    explicit operator bool() const { return !path.empty(); }
    Array read() const;
};
struct Predictions {
    Source probability, normal, phase;
    Shape offset{};
    Source embedding, feather;
    // Reduced whole-scroll tiles: the stored phase gradient and the global sign.
    Source gradient;
    int sign = 0;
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
    std::string seed = "lscm";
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
    Source fibre_pairs; // `pairs.bin` of the fibre stream
    Vec fibre_pair_origin{0,0,0}, fibre_pair_spacing{0,0,0};
    double fibre_pair_floor = 0.2;
    std::vector<unsigned> fibre_pair_lags;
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
    std::vector<double> lags_um{};
    double long_weight = 1;
    bool save_map_support() const { return map_shape && qual && !qual_support; }
    const Shape& source_shape() const { return map_shape ? *map_shape : shape; }
    const Geometry& source_geometry() const { return map_shape ? map_geometry : geometry; }
    bool needs_solve() const { return !field && !mesh && !tifxyz && tiles.empty(); }
};

// Use a new path for run and the published path for resume or verify.
// Supply the executable SHA-256 as 64 lowercase hexadecimal digits.
// An empty until selects the full plan. For prepared CPU sessions,
// iterations is an absolute target. The default is the recipe budget.
// A true stop result requests a pause at a supported boundary.
struct RunOptions {
    Path output;
    std::string binary_sha256;
    std::string until;
    std::optional<std::size_t> iterations;
    std::function<bool()> stop;
    // scroll solve: keep the field of only this many latest sweeps.
    std::optional<std::size_t> keep_sweeps;
};

// Resolve relative paths from base. Keep the returned recipe unchanged.
// Validation and I/O failures propagate as exceptions.
Recipe read_recipe(const Json&, const Path& base);
std::string file_hash(const Path&);
std::string artifact_hash(const Path&);
void confirm_sources(const Recipe&);
std::string plan(const Recipe&);
// For a separate map grid, pass map_support to retain the source mask.
// Use that mask in constraints_for when Recipe::save_map_support() is true.
Observations observe(const Recipe&, Array* map_support=nullptr);
// With sources_confirmed the caller runs confirm_sources after its last use of the
// rows, so the AFV import relies on the recipe digest and that comparison.
Constraints constraints_for(const Recipe&, const Array& support, const Array* map_support=nullptr,
                            bool sources_confirmed=false);
// Return JSON with progress. A PAUSED result can include durable work.
// On failure, inspect the workspace before you retry.
std::string run(const Recipe&, const RunOptions&);
std::string resume(const RunOptions&);
// A positive chunk selects windowed residual checks on a solved grid.
// Zero selects the default checks. Neither verify nor status advances work.
std::string verify(const RunOptions&, std::size_t chunk = 0);
// Check the stored history only. Use verify to recheck numerical results.
std::string status(const Path& output);
} // namespace wf::flow
