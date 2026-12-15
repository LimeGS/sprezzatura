#include "wf/error.h"
#include "system_error.hpp"
#include "wf/stream_verify.hpp"
#include "wf/arrays.hpp"
#include "wf/global.h"
#include "wf/scroll.hpp"
#include "sweep_archive.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>

namespace wf::flow {
namespace {
using Dims = std::vector<std::size_t>;
using Values = std::vector<double>;
constexpr double free_value = std::numeric_limits<double>::quiet_NaN();

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

struct Window {
    Shape lo{}, hi{};
};

bool next(const wf_global_v1& state, Window& box) {
    Shape key{};
    char error[256]{};
    const int rc = wf_global_next_v1(&state, key.data(), box.lo.data(), box.hi.data(), error);
    if (rc == 2) return false;
    require(!rc, wf::error_text(error).c_str());
    return true;
}

// Arrays supplied by the caller can describe a crop of a larger NPY or
// Zarr array. NPZ requires decompressing an entire member, so reject it.
struct GridSource {
    ArrayReader reader;
    Shape origin{};
    std::optional<double> constant;

    GridSource(const Path& path, Shape shape) : reader(path) {
        require(reader.shape() == Dims(shape.begin(), shape.end()), "stream grid shape mismatch");
    }

    GridSource(const Source& s, Shape shape, bool scalar = false) : reader(s.path) {
        const auto& dims = reader.shape();
        if (scalar && dims.empty() && s.lo.empty() && s.hi.empty()) {
            constant = load_array(s.path).data.at(0);
            return;
        }
        require(dims.size() == 3, "expected a rank-three streamed grid");
        if (s.lo.empty() && s.hi.empty()) {
            require(std::equal(shape.begin(), shape.end(), dims.begin()), "input grid shape mismatch");
        } else {
            require(s.lo.size() == 3 && s.hi.size() == 3, "invalid streamed crop rank");
            for (std::size_t d = 0; d < 3; ++d) {
                require(s.hi[d] <= dims[d] && s.lo[d] < s.hi[d] && s.hi[d]-s.lo[d] == shape[d],
                        "invalid streamed crop");
                origin[d] = s.lo[d];
            }
        }
    }

    Values read(Window box) const {
        std::size_t n = 1;
        for (std::size_t d = 0; d < 3; ++d) {
            n *= box.hi[d] - box.lo[d];
            box.lo[d] += origin[d];
            box.hi[d] += origin[d];
        }
        if (constant) return Values(n, *constant);
        return reader.crop(box.lo, box.hi).data;
    }

    double sample(const Shape& p) const {
        return read({p, {p[0]+1, p[1]+1, p[2]+1}}).at(0);
    }
};

// A gauge belongs to the entire domain, never to individual windows. A
// positive reference penalty also anchors the system, even in the last box.
bool needs_gauge(wf_global_v1 scan, const std::optional<GridSource>& fixed,
                 const std::optional<GridSource>& penalty) {
    Window box;
    while ((fixed || penalty) && next(scan, box)) {
        if (fixed)
            for (double value : fixed->read(box))
                if (std::isfinite(value)) return false;
        if (penalty)
            for (double weight : penalty->read(box))
                if (weight > 0) return false;
        ++scan.completed;
    }
    return true;
}

struct ObservedFiles {
    Path target, weights, mask, solved;
    enum class Mode { solve, merge, refined } mode = Mode::solve;
};

std::string measure(const Recipe& r, const ObservedFiles& files, std::size_t chunk) {
    require(r.needs_solve(), "imported fields and tile merges have no solve to verify");
    require(!r.lower && !r.winding_cuts && !r.solver.robust_delta &&
            !r.solver.field_atol && (r.solver.method == "pcg" || r.solver.method == "schwarz"),
            "streamed verification requires a quadratic grid without winding cuts or certificates");
    if (r.qual) {
        // Mixed-grid fibres use source-space support and physical clipping.
        // The paged tracer checks observed corners on the solve grid.
        auto whole=[](const Source& s){return s.key.empty() && s.lo.empty() && s.hi.empty();};
        require(!r.map_shape && !r.constraints && !r.afv && whole(r.qual) && whole(r.qual_support) &&
                (r.qual_layout=="2ZYX" || r.qual_layout=="ZYX2"),
                "streamed Qual requires whole single-grid channels and support");
    }
    require(bool(r.reference) == bool(r.reference_weight), "incomplete streamed reference");
    require(r.fixed.key.empty() && r.reference.key.empty() && r.reference_weight.key.empty(),
            "streaming cannot decompress an NPZ member");

    wf_global_v1 state{};
    state.chunk = chunk;
    state.rtol = r.solver.rtol;
    std::copy(r.shape.begin(),r.shape.end(),state.shape);
    Window box;
    require(next(state, box), "empty verification grid");
    GridSource field(files.solved/"field.npy",r.shape), weights(files.weights,r.shape);
    GridSource observed(files.mask,r.shape), saved(files.solved/"observed.npy",r.shape);
    require(array_shape(files.target) == Dims{r.shape[0],r.shape[1],r.shape[2],3},
            "streamed target shape mismatch");
    std::optional<GridSource> fixed, reference, penalty;
    if (r.fixed) fixed.emplace(r.fixed,r.shape);
    if (r.reference) {
        reference.emplace(r.reference,r.shape);
        penalty.emplace(r.reference_weight,r.shape,true);
    }
    const auto count = r.shape[0]*r.shape[1]*r.shape[2];
    disk::StencilStore archive;
    if (r.fibre_pairs)
        require(!r.afv && !r.qual && !r.constraints && r.fibre_pairs.key.empty() &&
                r.fibre_pairs.lo.empty() && r.fibre_pairs.hi.empty(),
                "streamed fibre pairs require one whole SPZPAIR1 file");
    if (r.constraints || r.afv || r.qual || r.fibre_pairs)
        archive.read(r,files.mask,count,std::filesystem::temp_directory_path());
    std::size_t pairs = 0;
    if (r.pairs) {
        require(r.pairs.key.empty() && r.pairs.lo.empty() && r.pairs.hi.empty(),
                "streamed pairs require a whole NPY or Zarr array");
        const auto shape = array_shape(r.pairs.path);
        require(shape.size() == 2 && shape[1] == 2, "expected [pairs,2]");
        require(std::isfinite(r.pair_weight) && r.pair_weight >= 0, "invalid pair weight");
        pairs = shape[0];
    }
    const bool gauge = needs_gauge(state,fixed,penalty) && !archive.absolute(r.solver.dtype=="float32");
    const bool joined = files.mode == ObservedFiles::Mode::merge;
    require(!joined || (gauge && !fixed && !reference && !r.pairs && !r.constraints && !r.afv && !r.qual && !r.fibre_pairs),
            "merged audit requires an unconstrained gradient objective");
    // A join centers the tile offsets. Its global additive constant is free,
    // whereas a saved solve has to preserve its exact stored gauge.
    const double offset = joined ? field.sample({}) : 0;
    require(std::isfinite(offset), "nonfinite merge gauge");
    std::size_t max_nodes = 0, paged_windows = 0;
    do {
        auto mask = observed.read(box);
        require(mask == saved.read(box), "streamed support changed");
        std::vector<uint8_t> flags;
        flags.reserve(mask.size());
        for (const auto m : mask) {
            require(m == 0 || m == 1, "streamed support is not binary");
            flags.push_back(static_cast<uint8_t>(m));
        }
        auto pins = fixed ? fixed->read(box) : Values(mask.size(),free_value);
        if (gauge && box.lo == Shape{}) {
            require(std::isnan(pins.front()), "invalid value at implicit gauge");
            pins.front() = 0;
        }
        auto x = field.read(box);
        if (joined)
            for (auto& value : x) value -= offset;
        const auto w = weights.read(box);
        const auto target = load_crop(files.target,
            Dims{box.lo[0],box.lo[1],box.lo[2],0}, Dims{box.hi[0],box.hi[1],box.hi[2],3});
        disk::Rows rows;
        rows.stream_audit(x.size(),r.resources.spill_rows);
        if (reference) {
            const auto prior = reference->read(box), lambda = penalty->read(box);
            for (std::size_t i = 0; i < x.size(); ++i) {
                require(std::isfinite(prior[i]) && std::isfinite(lambda[i]) && lambda[i] >= 0,
                        "invalid streamed reference");
                if (lambda[i]) rows.add(i,lambda[i],prior[i],prior[i]);
            }
        }
        if (pairs || archive.size()) {
            disk::Crop crop(r.shape,box.lo,box.hi,files.solved/"field.npy",fixed ? &fixed->reader : nullptr);
            if (fixed) crop.fixed_origin = fixed->origin;
            rows.pairs(crop,r.pairs.path,pairs,count,r.pair_weight);
            archive.restrict_to(crop,rows);
        }
        max_nodes = std::max(max_nodes,x.size());
        wf_field_input_v1 input{};
        for (std::size_t d = 0; d < 3; ++d) {
            input.shape_zyx[d] = box.hi[d]-box.lo[d];
            input.spacing_xyz[d] = r.geometry.spacing[d];
        }
        input.nodes = x.size();
        input.weights = w.data();
        input.target_xyz = target.data.data();
        input.fixed = pins.data();
        input.initial = x.data();
        input.device = -1;
        input.rtol = r.solver.rtol;
        wf_global_norm_v1 region{};
        if (rows.replay) {
            rows.replay->append(rows);
            wf::detail::replay_global(state,input,flags.data(),flags.size(),region,*rows.replay);
            ++paged_windows;
        } else {
            rows.bind(input,false);
            auto rhs = input;
            rows.bind(rhs,true);
            char error[256]{};
            const auto status_code=wf_global_add_v1(&state,&input,&rhs,flags.data(),flags.size(),&region,error);
            require(!status_code,wf::error_text(error).c_str());
        }
    } while (next(state,box));

    require(state.fixed_error == 0, "streamed field changed a fixed anchor");
    require(files.mode != ObservedFiles::Mode::solve || state.converged,
            "streamed global residual exceeded tolerance");
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << std::setprecision(17) << std::boolalpha
         << R"({"global_converged":)" << bool(state.converged)
         << R"(,"rtol":)" << state.rtol
         << R"(,"gauge_offset":)" << offset
         << R"(,"chunk":)" << chunk
         << R"(,"windows":)" << state.completed
         << R"(,"paged_windows":)" << paged_windows
         << R"(,"max_window_nodes":)" << max_nodes
         << R"(,"free_nodes":)" << state.total.free_nodes
         << R"(,"observed_nodes":)" << state.total.observed_nodes
         << R"(,"implicit_gauge":)" << gauge
         << R"(,"max_anchor_error":)" << state.fixed_error
         << R"(,"residual":)" << state.total.norm
         << R"(,"rhs_norm":)" << state.total.rhs_norm
         << R"(,"relative":)";
    if (std::isfinite(state.relative) && state.relative >= 0) json << state.relative;
    else json << "null";
    json << '}';
    return json.str();
}

struct ScrollLease {
    int fd;
    explicit ScrollLease(const Path& root)
        : fd(open(root.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW)) {
        wf::sys::require_io(fd>=0, "cannot open scroll directory");
        if (flock(fd,LOCK_SH|LOCK_NB)) {
            close(fd);
            throw std::runtime_error("scroll is busy");
        }
    }
    ~ScrollLease() { close(fd); }
    ScrollLease(const ScrollLease&) = delete;
    ScrollLease& operator=(const ScrollLease&) = delete;
};
} // namespace

std::string verify_streamed(const Recipe& r, const Path& workspace, std::size_t chunk) {
    const auto prep = workspace/"prepare/data";
    return measure(r,{prep/"target.npy",prep/"weights.npy",prep/"observed.npy",workspace/"field/data"},chunk);
}

std::string verify_scroll(const Path& root, std::size_t chunk, const std::string& binary_sha256) {
    require(chunk && chunk <= 65536, "scroll audit requires a chunk in 1..65536");
    ScrollLease lock(root);
    // Verify all committed stage chains and replay the pinned plan before
    // trusting its source paths, solver policy or merge identity.
    const auto seal = parse_json(verify_scroll_seal(root,binary_sha256));
    require(!seal.at("merged_receipt").is_null(), "scroll has no merged result");
    const auto manifest = read_json(root/"SCROLL.json");
    const auto& sources = manifest.at("sources");
    require(sources.has("target") && sources.has("weights") && sources.has("observed"),
            "scroll audit requires explicit global observations");
    const auto& plan = manifest.at("plan");
    const bool refined = seal.has("refined_receipt") && !seal.at("refined_receipt").is_null();
    const auto selected = root/(refined ? "refined" : "merged");
    const auto recipe_dir = refined ? selected :
        root/("tile-"+plan.at("tiles").array().at(0).at("id").str());
    const auto run = read_json(recipe_dir/"RUN.json");
    const auto source = read_recipe(run.at("recipe"),run.at("base").str());
    require(source.target && source.weights && source.mask, "scroll observation recipe mismatch");
    const auto solved = selected/"field/data";
    const auto payload = read_json(selected/"field/receipt.json").at("payload_sha256").str();
    const auto receipt_hash = file_hash(root/"complete/receipt.json");
    Json::Object report;
    if (refined) {
        // Check the actual final iterate against its full global objective.
        // A refined solver has already fixed its gauge or absolute anchors.
        const auto prep = selected/"prepare/data";
        const auto prepared = read_json(selected/"prepare/receipt.json").at("payload_sha256").str();
        report = parse_json(measure(source,{prep/"target.npy",prep/"weights.npy",prep/"observed.npy",
                                           solved,ObservedFiles::Mode::refined},chunk)).object();
        require(artifact_hash(prep)==prepared, "prepared scroll changed during audit");
        report["refined_receipt_sha256"] = seal.at("refined_receipt");
    } else {
        // The first crop starts at the global origin. Use its solver policy
        // and geometry, but read full source paths without tile crop bounds.
        require(source.digest==manifest.at("first_recipe").str(), "scroll first recipe changed");
        Recipe grid;
        grid.solver = source.solver;
        grid.geometry = source.geometry;
        const auto& dims = plan.at("grid").at("shape_zyx").array();
        for (std::size_t d=0; d<3; ++d) grid.shape[d] = dims.at(d).size_value();
        report = parse_json(measure(grid,{source.target.path,source.weights.path,source.mask.path,
                                         solved,ObservedFiles::Mode::merge},chunk)).object();
    }
    confirm_sources(source);
    require(artifact_hash(solved)==payload &&
            file_hash(manifest.at("config_path").str())==manifest.at("config_sha256").str() &&
            file_hash(root/"SCROLL.json")==seal.at("plan_sha256").str() &&
            file_hash(root/"complete/receipt.json")==receipt_hash,
            "scroll changed during audit");
    report["schema"] = Json(std::string("sprezzatura-scroll-audit-v1"));
    report["field_source"] = Json(std::string(refined ? "refined" : "merged"));
    report["physical_review"] = Json(std::string("unassessed"));
    report["scroll_receipt_sha256"] = Json(receipt_hash);
    report["merged_receipt_sha256"] = seal.at("merged_receipt");
    return Json(std::move(report)).dump();
}

} // namespace wf::flow
