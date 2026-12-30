#pragma once
/// @file
/// @brief Recipes and the run, resume, verify and status entry points of a workflow.
///
/// Guide: docs/tutorials/native-workflow.md
#include "wf/json.hpp"
#include "wf/observations.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/solve.hpp"
#include "wf/spiral.hpp"
#include "wf/turn.hpp"
#include "wf/resample.hpp"

#include <functional>
#include <map>
#include <optional>

namespace wf::flow {

/// A descriptor stores a path and digest. Keep the input unchanged.
/// For a crop, lo is inclusive and hi is exclusive in storage order.
/// For an NPZ member, set key and omit both crop bounds.
struct Source {
    Path path;  ///< Input file.
    std::string digest;  ///< Expected SHA-256 of the file.
    std::string key;  ///< NPZ member name, or empty.
    std::vector<std::size_t> lo;  ///< Inclusive crop start in storage order, or empty.
    std::vector<std::size_t> hi;  ///< Exclusive crop end in storage order, or empty.
    /// Winding members: the node shape read. With `lo` set, the member is the
    /// crop [lo, lo+winding_shape) of a stored tile whose node shape is `hi`.
    Shape winding_shape{};
    /// True when a path is set.
    explicit operator bool() const { return !path.empty(); }
    /// Read the described array after checking its digest.
    Array read() const;
};
/// Aligned prediction arrays of one tile.
struct Predictions {
    Source probability;  ///< Surface probability.
    Source normal;  ///< Unit normal, XYZ.
    Source phase;  ///< Winding phase.
    Shape offset{};  ///< Tile offset in the solver grid, ZYX.
    Source embedding;  ///< Optional AFV embedding for winding cuts.
    Source feather;  ///< Optional feather weights for winding cuts.
    Source gradient;  ///< Stored phase gradient of a reduced whole-scroll tile.
    int sign = 0;  ///< Global sign (+1 or -1) of a reduced whole-scroll tile, or 0.
    bool air = false;  ///< True for sparse-air manifest tiles without an NPZ archive.
};
/// One tile of a merge recipe.
struct TileInput {
    Shape lo;  ///< Tile origin in the merged grid, ZYX.
    Source field;  ///< Tile field.
    Source mask;  ///< Optional binary tile mask.
};
/// Execution resources of a run.
struct ResourcePolicy {
    std::size_t workers = 1;  ///< Worker threads.
    std::size_t block_size = 0;  ///< Block edge in nodes. Zero selects a resident solve.
    std::size_t coarse_factor = 0;  ///< Coarse factor of a block solve. Zero disables the coarse level.
    bool spill_rows = false;  ///< Store prepared constraint rows on disk.
    std::size_t reserve_bytes = 0;  ///< Bytes that must stay free on the output volume.
};
/// The `surface` section of a recipe: which sheet to extract and how to flatten and sample it.
struct SurfaceRecipe {
    std::optional<double> level;  ///< Field level of the sheet. Empty selects no surface.
    double pitch_um = 0;  ///< Output pixel pitch in micrometres.
    std::size_t width = 0;  ///< Output width in pixels. Zero derives it.
    std::size_t height = 0;  ///< Output height in pixels. Zero derives it.
    std::vector<double> offsets_um{0.0};  ///< CT sampling offsets along the normal, in micrometres.
    std::string flattening = "lscm";  ///< Flattening method.
    std::string seed = "lscm";  ///< Seed parameterization of the flattening.
    std::size_t iterations = 200;  ///< Flattening iteration budget.
    double rtol = 1e-6;  ///< Flattening relative tolerance.
    Path cudss;  ///< Optional cuDSS library for GPU SLIM / fibre-SLIM.
    Path surface_cuda;  ///< Optional libwf_surface_cuda.so plugin for GPU Surface Nets, sheet-lock, LSCM, SLIM, fibre-SLIM, LBVH & rasterization.
    std::string surface_precision = "auto";  ///< GPU sparse direct precision: "auto", "fp64", or "mixed".
    std::optional<SpiralOptions> spiral;  ///< Spiral extraction options.
    std::optional<TurnOptions> turn;  ///< Open turn extraction options.
    double cut_tolerance=0;  ///< Tolerance of the cut along the sheet seam.
    bool recover_head=false;  ///< Recover the head of a turn.
    bool recover_tail=false;  ///< Recover the tail of a turn.
    std::size_t slab_cells=0;  ///< Cells per Z slab for bounded extraction. Zero disables slabs.
    double jump_guard_turns=0;  ///< Excise cells whose field range exceeds this many sheets. Zero disables the guard.
    std::optional<double> min_target_cosine;  ///< Minimum cosine between grad field and target. Empty disables the guard.
    Source target;  ///< Optional target gradient [Z,Y,X,3] for standalone field surface guards.
    double max_sheet_fraction=0;  ///< Clear pixels whose offsets exceed this fraction of the local sheet spacing. Zero disables clearance.
    std::string extractor = "tetra";  ///< Isosurface extractor: `tetra` or `surface-nets`.
    bool unmasked_guide = false;  ///< Extract Surface Nets smoothly through unobserved gaps of the solved field.
    bool sheet_lock = false;  ///< Enable bounded CT/probability sheet locking on the extracted mesh and raster.
    SheetLockOptions sheet_lock_options{};  ///< Sheet-locking parameters when `sheet_lock` is true.
    FibreAlignOptions fibre_align_options{};  ///< Fibre-aligned SLIM parameters when `flattening` is `fibre-slim`.
    int tiff_compression_level = 6;  ///< Zlib deflate level in [1, 9] for TIFXYZ export.
};
/// A validated recipe. read_recipe fills it from JSON (schema sprezzatura-native-v1 or winding-field-run-v1). See docs/native-workflow.md.
struct Recipe {
    Shape shape{};  ///< Solver grid shape (`grid.shape_zyx`).
    Geometry geometry;  ///< Solver grid placement (`grid`).
    Geometry ct_geometry;  ///< CT grid placement (`ct_grid`).
    double sheet_step = 1;  ///< Raw winding field units per turn (`sheet_step`).
    Source ct;  ///< CT volume (`ct`).
    Source target;  ///< Observed target gradient.
    Source weights;  ///< Observation weights.
    Source mask;  ///< Binary mask of the imported field (`mask`).
    Source field;  ///< Imported field (`field`).
    Source mesh;  ///< Triangle mesh OBJ (`mesh`).
    Source tifxyz;  ///< TIFXYZ grid to resample (`tifxyz`).
    Source fixed;  ///< Fixed values (`fixed`).
    Source constraints;  ///< Explicit constraint stencils (`constraints`).
    Source lower;  ///< Lower-bound rows (`lower`).
    Source pairs;  ///< Node pairs (`pairs`).
    Source reference;  ///< Reference field (`reference`).
    Source reference_weight;  ///< Reference weights (`reference_weight`).
    Source initial;  ///< Starting field (`initial`).
    double pair_weight = 3;  ///< Weight of each pair (`pair_weight`).
    std::optional<double> threshold;  ///< CT threshold for classical observations. Empty selects Otsu.
    std::vector<Predictions> predictions;  ///< Aligned predictions, one entry per tile.
    int sign = 1;  ///< Prediction sign, 1 or -1.
    std::vector<TileInput> tiles;  ///< Tiles of a merge recipe (`merge.tiles`).
    Source prior;  ///< Coarse prior field of a merge.
    Source phase_weights;  ///< Phase weights of a merge.
    Source afv;  ///< AFV fibre archive (`fibres.afv`).
    Source afv_geometry;  ///< Geometry of the AFV archive (`fibres.geometry`).
    Source qual;  ///< Qual fibre map (`fibres.qual`).
    Source fibre_pairs;  ///< `pairs.bin` of the fibre stream.
    Vec fibre_pair_origin{0,0,0};   ///< XYZ origin of the fibre pair grid in micrometres (`origin_um`).
    Vec fibre_pair_spacing{0,0,0};  ///< XYZ spacing of the fibre pair grid in micrometres (`spacing_um`).
    double fibre_pair_floor = 0.2;  ///< Least weight of a kept fibre-stream pair, 0 to 1 (`min_weight`).
    std::vector<unsigned> fibre_pair_lags;  ///< Lag indices to use (`lags`); empty uses all.
    std::vector<double> fibre_pair_lag_scales;  ///< Optional weight multipliers per lag (`lag_scales`).
    bool fibre_pair_require_support = true;  ///< Require all trilinear stencil corners observed (`require_support`).
    Source winding_manifest;  ///< Historical winding_tiles.json (`winding_manifest`).
    bool winding_confidence_weights = false;  ///< Use continuous confidence weights for winding observations.
    bool winding_robust_sync = false;  ///< Use robust tile sign synchronisation (`winding_robust_sync`).
    double unobserved_weight = 1.e-3f;  ///< Winding weight of unsupported nodes in (0, 1] (`unobserved_weight`).
    std::size_t inpaint_target_passes = 0;  ///< Masked 6-neighbour harmonic target diffusion passes into unobserved gaps (0..64).
    Source ct_pitch_ct;  ///< Optional CT volume for blind local pitch correction (`ct_pitch.ct`).
    Geometry ct_pitch_geometry;  ///< Placement of `ct_pitch.ct` (`ct_pitch.ct_grid`, defaults to field `grid`).
    bool ct_pitch_has_grid = false;  ///< True when `ct_pitch.ct_grid` was explicitly supplied.
    CtPitchOptions ct_pitch_options;  ///< Tuning options for `ct_pitch`.
    bool use_prob_peaks = false;  ///< Enable blind 1D surface_prob peak-density pitch scaling (`prob_peaks`).
    ProbPeaksOptions prob_peaks_options;  ///< Tuning options for `prob_peaks`.
    Source presence;  ///< Presence probability map.
    Source validity;  ///< Validity mask of the prediction maps.
    Source grad_mag;  ///< Encoded gradient magnitude (`lasagna.grad_mag`).
    Source nx;  ///< Encoded normal X component (`lasagna.nx`).
    Source ny;  ///< Encoded normal Y component (`lasagna.ny`).
    Source cosine;  ///< Encoded cosine (`lasagna.cos`).
    double encode_scale = 0;  ///< Decoding scale of the encoded maps (`encode_scale`).
    double grad_mag_factor = 0;  ///< Gradient magnitude factor (`grad_mag_factor`).
    std::string qual_layout = "2ZYX";  ///< Qual array layout, `2ZYX` or `ZYX2` (`fibres.layout`).
    std::string afv_source;  ///< Source label of the AFV archive (`fibres.source`).
    double fibre_weight = 3;  ///< Weight of fibre constraints (`fibres.weight`).
    int downsample = 2;  ///< Qual downsample factor, 2 or 4 (`fibres.downsample`).
    std::size_t max_pairs = 1U<<20;  ///< Largest number of AFV pairs (`fibres.max_pairs`).
    bool winding_cuts = false;  ///< Cut AFV or fibre-stream pairs at suspected winding changes (`fibres.winding_cuts`).
    double cut_phase_turns = 0.45;  ///< Phase difference in turns that cuts a pair (`fibres.cut_phase_turns`).
    double cut_min_cosine = 0.25;  ///< Smallest embedding cosine that keeps a pair (`fibres.cut_min_cosine`).
    double soft_phase_turns = 0;  ///< Optional phase ramp start for soft fibre-pair winding cuts (`fibres.soft_phase_turns`).
    bool path_cuts = false;  ///< Integrate the winding phase along fibre-pair chords (`fibres.path_cuts`).
    std::optional<Geometry> prior_geometry;  ///< Geometry of the prior field.
    std::string join = "overlap";  ///< Merge join: `overlap`, `coarse` or `none` (`merge.join`).
    std::size_t overlap = 0;  ///< Tile overlap in nodes (`merge.overlap`).
    bool align_signs = true;  ///< Synchronize tile signs over overlaps (`merge.align_signs`).
    double coarse_sigma_mm = 0.5;  ///< Smoothing of the coarse join in millimetres (`merge.coarse_sigma_mm`).
    SolveOptions solver;  ///< Solver options (`solver`).
    std::string solver_profile = "native-v1";  ///< Base defaults before resident overrides.
    ResourcePolicy resources;  ///< Execution resources.
    SurfaceRecipe surface;  ///< Surface options (`surface`).
    bool persistent = false;  ///< True for a prepared session (`solver.mode` = `session`).
    bool legacy = false;  ///< True for the historical winding-field-run-v1 schema.
    std::map<Path,std::string> inputs;  ///< SHA-256 of each input file, by resolved path.
    std::vector<Path> ordered_sources;  ///< Input paths in the order that the recipe digest uses.
    Path cuda_library;  ///< Resolved CUDA library for GPU solves.
    std::string frame;  ///< Coordinate frame label (`frame`).
    std::string calibration;  ///< Calibration label (`calibration`).
    std::string requested;  ///< The recipe JSON as supplied.
    std::string digest;  ///< Recipe identity: SHA-256 of the JSON, base and input digests.
    Path base;  ///< Directory that resolves relative paths.
    std::optional<Shape> map_shape;  ///< Shape of a separate map grid (`map_grid`), ZYX.
    Geometry map_geometry;  ///< Placement of the separate map grid.
    std::optional<LasagnaSampling> lasagna_sampling;  ///< Lasagna sampling options (`lasagna.sampling`).
    Source lasagna_presence;  ///< Lasagna presence map (`lasagna.presence`).
    Source qual_support;  ///< Support mask of the Qual map (`fibres.support`).
    std::vector<double> lags_um{};  ///< Lags of long AFV pairs in micrometres (`fibres.lags_um`).
    double long_weight = 1;  ///< Weight of long AFV pairs (`fibres.long_weight`).
    /// True when the run must save the Qual support of a separate map grid.
    bool save_map_support() const { return map_shape && qual && !qual_support; }
    /// Shape of the grid that the sources use.
    const Shape& source_shape() const { return map_shape ? *map_shape : shape; }
    /// Placement of the grid that the sources use.
    const Geometry& source_geometry() const { return map_shape ? map_geometry : geometry; }
    /// True when the recipe needs a field solve.
    bool needs_solve() const { return !field && !mesh && !tifxyz && tiles.empty(); }
};

/// Use a new path for run and the published path for resume or verify.
/// Supply the executable SHA-256 as 64 lowercase hexadecimal digits.
/// An empty until selects the full plan. For prepared CPU sessions,
/// iterations is an absolute target. The default is the recipe budget.
/// A true stop result requests a pause at a supported boundary.
struct RunOptions {
    Path output;  ///< Run directory.
    std::string binary_sha256;  ///< SHA-256 of the executable.
    std::string until;  ///< Last stage to run. Empty runs the full plan.
    std::optional<std::size_t> iterations;  ///< Absolute iteration target of a prepared CPU session.
    std::function<bool()> stop;  ///< Polled at supported boundaries. True requests a pause.
    /// Only scroll solve and scroll run: retain this positive number of latest sweep fields.
    std::optional<std::size_t> keep_sweeps;
    /// Optional per-worker SPREZZATURA_NN_CHECKPOINT_SHA256 override.
    std::string checkpoint_sha256;
    /// Optional child-process environment overrides for model workers.
    std::map<std::string, std::string> worker_env;
};

/// Resolve relative paths from base. Keep the returned recipe unchanged.
/// Validation and I/O failures propagate as exceptions.
Recipe read_recipe(const Json&, const Path& base);
/// SHA-256 of a file, as lowercase hexadecimal.
std::string file_hash(const Path&);
/// SHA-256 of a file or directory artifact.
std::string artifact_hash(const Path&);
/// Check every recipe input against its recorded digest. Throws on a mismatch.
void confirm_sources(const Recipe&);
/// Describe the stages that run would execute, as JSON.
std::string plan(const Recipe&);
/// For a separate map grid, pass map_support to retain the source mask.
/// Use that mask in constraints_for when Recipe::save_map_support() is true.
Observations observe(const Recipe&, Array* map_support=nullptr);
/// Build the constraints of a recipe on the given support mask.
/// With sources_confirmed the caller runs confirm_sources after its last use of the
/// rows, so the AFV import relies on the recipe digest and that comparison.
Constraints constraints_for(const Recipe&, const Array& support, const Array* map_support=nullptr,
                            bool sources_confirmed=false);
/// Return JSON with progress. A PAUSED result can include durable work.
/// On failure, inspect the workspace before you retry.
std::string run(const Recipe&, const RunOptions&);
/// Continue a paused run in options.output.
std::string resume(const RunOptions&);
/// A positive chunk selects windowed residual checks on a solved grid.
/// Zero selects the default checks. Neither verify nor status advances work.
std::string verify(const RunOptions&, std::size_t chunk = 0);
/// Check the stored history only. Use verify to recheck numerical results.
std::string status(const Path& output);
} // namespace wf::flow
