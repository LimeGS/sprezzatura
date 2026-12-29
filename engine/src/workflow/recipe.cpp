#include "host_budget.hpp"
#include "wf/pipeline.hpp"
#include "projection.hpp"
#include "wf/arrays.hpp"
#include "arrays_detail.hpp"
#include "wf/afv.hpp"
#include "fibre_pair_pages.hpp"
#include "afv_recipe.hpp"
#include "wf/qual.hpp"
#include "wf/prediction.hpp"
#include "wf/inference.hpp"
#include "wf/winding_import.hpp"
#include "wf/observations.hpp"
#include "prepare_detail.hpp"
#include "wf/session.hpp"

#include <openssl/evp.h>
#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <future>
#include <thread>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>

namespace wf::flow {
namespace fs = std::filesystem;
namespace {
using Error = std::invalid_argument;
class Hasher {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx_{EVP_MD_CTX_new(), EVP_MD_CTX_free};
public:
    Hasher() {
        if (!ctx_ || EVP_DigestInit_ex(ctx_.get(), EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("cannot start SHA-256");
    }
    void feed(std::string_view value) {
        if (EVP_DigestUpdate(ctx_.get(), value.data(), value.size()) != 1)
            throw std::runtime_error("cannot update SHA-256");
    }
    std::string finish() {
        unsigned char bytes[EVP_MAX_MD_SIZE];
        unsigned n = 0;
        if (EVP_DigestFinal_ex(ctx_.get(), bytes, &n) != 1 || n != 32)
            throw std::runtime_error("cannot finish SHA-256");
        std::string result;
        constexpr char hex[] = "0123456789abcdef";
        for (unsigned k=0; k<n; ++k) {
            result += hex[bytes[k] >> 4];
            result += hex[bytes[k] & 15];
        }
        return result;
    }
};

void keys(const Json& obj, std::initializer_list<std::string_view> names) {
    for (const auto& [k, v] : obj.object())
        if (std::find(names.begin(), names.end(), k) == names.end())
            throw Error("unrecognized recipe parameter: " + k);
}
const Json& section(const Json& j, const char* name) {
    static const Json empty(Json::Object{});
    return j.has(name) ? j.at(name) : empty;
}
double real(const Json& j, const std::string& k, double fallback) {
    return j.has(k) ? j.at(k).number() : fallback;
}
std::size_t count(const Json& j, const std::string& k, std::size_t fallback) {
    return j.has(k) ? j.at(k).size_value() : fallback;
}
std::string string(const Json& j, const std::string& k, std::string fallback) {
    return j.has(k) ? j.at(k).str() : fallback;
}
double positive(double x) {
    if (!(x > 0) || !std::isfinite(x)) throw Error("expected positive finite value");
    return x;
}
Shape dimensions(const Json& j) {
    const auto& a = j.array();
    if (a.size() != 3) throw Error("expected three ZYX indices");
    return {a[0].size_value(),a[1].size_value(),a[2].size_value()};
}
Vec point(const Json& j) {
    const auto& a = j.array();
    if (a.size() != 3) throw Error("expected three XYZ coordinates");
    return {a[0].number(), a[1].number(), a[2].number()};
}
Geometry geometry(const Json& j) {
    Geometry g;
    if (j.has("origin_xyz")) g.origin = point(j.at("origin_xyz"));
    if (j.has("spacing_xyz")) g.spacing = point(j.at("spacing_xyz"));
    for (auto x : g.spacing) positive(x);
    return g;
}

Source source(Recipe& r, const Json& j, const std::string& key, bool array=true) {
    if (!j.has(key)) return {};
    const auto& spec = j.at(key);
    check_afv_path(key,spec);
    if (!spec.is_string()) {
        if (array && !r.legacy) keys(spec, {"path","key","sha256","lo","hi"});
        else keys(spec, {"path","sha256"});
    }
    const bool mapped = !spec.is_string();
    if (r.legacy && (!mapped || !spec.has("sha256"))) throw Error("expected a SHA-256 pinned input");
    auto name = (mapped ? spec.at("path") : spec).str();
    if (name.empty() || name.find('\0') != std::string::npos) throw Error("invalid input path");
    Source s;
    s.path = fs::canonical(r.base / name);
    r.ordered_sources.push_back(s.path);
    if (mapped && spec.has("key")) {
        s.key = spec.at("key").str();
        if (s.key.empty()) throw Error("empty NPZ key");
    }
    if (mapped && (spec.has("lo") || spec.has("hi"))) {
        if (!s.key.empty()) throw Error("crop not supported for NPZ members");
        for (const auto& n : spec.at("lo").array()) s.lo.push_back(n.size_value());
        for (const auto& n : spec.at("hi").array()) s.hi.push_back(n.size_value());
        if (s.lo.empty() || s.lo.size() != s.hi.size()) throw Error("invalid crop rank");
        for (std::size_t i=0; i<s.lo.size(); ++i)
            if (s.lo[i] >= s.hi[i]) throw Error("invalid crop interval");
    }
    auto [p, fresh] = r.inputs.try_emplace(s.path);
    if (fresh) p->second = artifact_hash(s.path);
    s.digest = p->second;
    if (mapped && spec.has("sha256") && spec.at("sha256").str() != s.digest)
        throw Error("input checksum mismatch: " + key);
    return s;
}
void require_shape(const Array& a, const Shape& shape, bool vector=false) {
    if (a.shape.size() != (vector ? 4 : 3) || !std::equal(shape.begin(),shape.end(),a.shape.begin())
        || (vector && a.shape[3] != 3)) throw Error("array and declared grid differ");
}
void validate_shape(const Shape& shape, bool vectors) {
    const auto limit = arrays::resident_values() / (vectors ? 3 : 1);
    std::size_t count = 1;
    for (auto n : shape) {
        if (n < 2 || n > limit / count) throw Error("invalid or oversized resident grid");
        count *= n;
    }
}

void parse_solve(Recipe& r, const Json& input) {
    auto& s = r.solver;
    auto& p = r.resources;
    const auto& j = section(input,"solver");
    if (r.legacy) {
        keys(j,{"device","dtype","rtol","maxiter","preconditioner","kernel","nonconvergence_policy"});
        if (string(j,"kernel","eager") != "eager" || string(j,"nonconvergence_policy","fail") != "fail")
            throw Error("incompatible historical kernel or nonconvergence policy");
        const auto& e = input.at("execution");
        keys(e,{"chunk","halo","sweeps","read_workers","cache_bytes","constraint_cache_bytes",
                "prepared_cache_bytes","reserve_bytes","max_bytes","status_policy","field_advice"});
        const auto chunk = e.at("chunk").size_value(), halo = e.at("halo").size_value();
        if (!chunk || !e.at("sweeps").size_value()
            || (!halo && *std::max_element(r.shape.begin(), r.shape.end()) > chunk))
            throw Error("invalid historical chunk, halo or sweep policy");
        if (count(e,"cache_bytes",0) || count(e,"constraint_cache_bytes",0) ||
            count(e,"prepared_cache_bytes",0) || count(e,"read_workers",1)!=1 ||
            count(e,"reserve_bytes",0) || (e.has("max_bytes") && !e.at("max_bytes").is_null())
            || (e.has("field_advice") && e.at("field_advice").boolean())
            || string(e,"status_policy","all") != "all")
            throw Error("cannot honor historical resource or advice settings");
    } else {
        keys(j,{"device","dtype","rtol","maxiter","preconditioner","mode","workers","profile",
                "block_size","coarse_factor","spill_rows","reserve_bytes","method","field_atol","robust_delta",
                "chunk","halo","local_rtol","local_maxiter","outer_iterations",
                "direct_coarse_limit","restricted","reuse_local","coarse_kind"});
    }
    s.method = string(j,"method","pcg");
    if (s.method!="pcg" && s.method!="schwarz" && s.method!="relations")
        throw Error("solver.method: expected pcg, schwarz or relations method");
    r.solver_profile=string(j,"profile","native-v1");
    s=SolveOptions::profile(r.solver_profile,s.method);
    if (j.has("field_atol")) s.field_atol=positive(j.at("field_atol").number());
    if (j.has("robust_delta")) s.robust_delta=positive(j.at("robust_delta").number());
    if (s.method!="relations" && (r.lower || s.robust_delta || j.has("outer_iterations")))
        throw Error("hinges and robust settings require relations");
    if (s.method!="schwarz" && (j.has("chunk") || j.has("halo") || j.has("local_rtol") || j.has("local_maxiter") ||
        j.has("direct_coarse_limit") || j.has("restricted") || j.has("reuse_local") || j.has("coarse_kind")))
        throw Error("local solver options require schwarz");
    s.outer_iterations=count(j,"outer_iterations",20);
    if (!s.outer_iterations || s.outer_iterations>wf::iteration_limit) throw Error("invalid outer iteration budget");
    s.chunk=count(j,"chunk",32);
    s.halo=count(j,"halo",4);
    s.local_rtol=positive(real(j,"local_rtol",s.local_rtol));
    s.local_maxiter=count(j,"local_maxiter",4000);
    s.direct_coarse_limit=count(j,"direct_coarse_limit",200000);
    if (j.has("restricted")) s.restricted=j.at("restricted").boolean();
    if (j.has("reuse_local")) s.reuse_local=j.at("reuse_local").boolean();
    s.coarse_kind=string(j,"coarse_kind","trilinear");
    s.device = string(j,"device","cpu");
    s.dtype = string(j,"dtype","float64");
    s.rtol = positive(real(j,"rtol", r.legacy ? 1e-5 : s.rtol));
    s.maxiter = count(j,"maxiter",s.maxiter);
    s.preconditioner = string(j,"preconditioner",s.preconditioner);
    auto mode = string(j,"mode", r.legacy ? "session" : "resident");
    if (mode != "session" && mode != "resident") throw Error("unknown solver mode");
    r.persistent = mode == "session";
    if (r.persistent) {
        if (j.has("profile")) throw Error("solver.profile requires resident mode");
        if (!r.legacy && j.has("rtol") && s.rtol!=wf::tolerance)
            throw Error("WFROWS1 session requires rtol 1e-12, use resident for custom tolerances");
        if (s.rtol < wf::tolerance) throw Error("requested tolerance below the WFROWS1 session limit");
        if (!r.legacy) s.rtol=wf::tolerance;
    }
    if (s.method=="schwarz") s.coarse_factor=count(j,"coarse_factor",s.coarse_factor);
    if (s.method=="schwarz" && ((!s.halo && *std::max_element(r.shape.begin(),r.shape.end())>s.chunk) ||
        s.preconditioner=="spectral" || r.constraints || r.reference ||
        r.afv || r.qual || r.fibre_pairs || !s.chunk || s.coarse_factor==1 ||
        (s.coarse_kind!="trilinear" && s.coarse_kind!="aggregation")))
        throw Error("Schwarz requires compatible local settings and discrete pairs");
    p.workers = count(j,"workers",1);
    p.block_size = count(j,"block_size",0);
    if (s.method!="schwarz") p.coarse_factor=count(j,"coarse_factor",0);
    p.spill_rows = j.has("spill_rows") && j.at("spill_rows").boolean();
    p.reserve_bytes = count(j,"reserve_bytes",0);
    if (!p.workers || p.workers>32 || (p.workers != 1 && !p.block_size) ||
        (p.coarse_factor && (!p.block_size || p.coarse_factor<2 || p.coarse_factor>65536)) ||
        (s.maxiter > wf::iteration_limit) || s.rtol >= 1 || (s.dtype!="float32" && s.dtype!="float64")
        || (s.preconditioner!="jacobi" && s.preconditioner!="spectral" && s.preconditioner!="amg" &&
            s.preconditioner!="auto" && s.preconditioner!="geometric"))
        throw Error("invalid solver settings");
    if ((s.method!="pcg" || s.field_atol>0) &&
        (r.persistent || s.dtype!="float64" || s.device!="cpu"))
        throw Error("selected solver requires resident CPU FP64");
    if (r.persistent) {
        const auto nodes=r.shape[0]*r.shape[1]*r.shape[2];
        const auto edges=3*nodes-nodes/r.shape[0]-nodes/r.shape[1]-nodes/r.shape[2];
        if (r.legacy && (nodes>65536 || edges>131072)) p.spill_rows=true;
        if (nodes>(p.spill_rows?wf::spill_nodes:65536) || edges>(p.spill_rows?wf::spill_rows:131072) ||
            (s.preconditioner=="amg" && nodes>8192))
            throw Error("prepared session grid exceeds selected storage profile");
        if (s.device!="cpu" || s.dtype!="float64" || (s.preconditioner!="jacobi" && s.preconditioner!="amg") || r.initial ||
            (s.preconditioner=="amg" && (p.spill_rows || p.block_size)))
            throw Error("incompatible prepared CPU session settings");
    } else if (p.block_size || p.spill_rows || (s.dtype=="float32" && s.preconditioner!="jacobi")) {
        throw Error("invalid resident solver policy");
    }
    if (s.device != "cpu") {
        if (!s.device.starts_with("cuda:") || s.device.size()==5 ||
            s.device.find_first_not_of("0123456789",5)!=std::string::npos ||
            (s.preconditioner!="jacobi" && s.preconditioner!="geometric"))
            throw Error("native CUDA requires cuda:N and Jacobi or FP64 geometric");
        if ((s.device.size()>6 && s.device[5]=='0') || s.device.size()>15 ||
            std::stoull(s.device.substr(5))>std::numeric_limits<int>::max()) throw Error("invalid CUDA ordinal");
        const auto* lib = std::getenv("WF_CUDA_LIBRARY");
        if (!lib || !*lib) throw Error("explicit CUDA selection requires WF_CUDA_LIBRARY");
        r.cuda_library=fs::canonical(lib);
        if (r.cuda_library!=Path(lib)) throw Error("WF_CUDA_LIBRARY must be a canonical absolute path");
        r.inputs.emplace(r.cuda_library,file_hash(r.cuda_library));
    }
}
void parse_surface(Recipe& r, const Json& j) {
    keys(j,{"level","pitch_um","width","height","offsets_um","flattening","seed","iterations","rtol","cudss",
            "surface_cuda","surface_precision","spiral","turn","recover_cut","slab_cells",
            "jump_guard_turns","min_target_cosine","target","max_sheet_fraction",
            "extractor","unmasked_guide","sheet_lock","fibre_align","tiff_compression_level"});
    auto& s = r.surface;
    if (j.has("level")) s.level = j.at("level").number();
    if (j.has("slab_cells")) {
        s.slab_cells=j.at("slab_cells").size_value();
        if (!s.level || !s.slab_cells || s.slab_cells>r.shape[0]-1 || r.mesh || r.tifxyz)
            throw Error("slab_cells must be in 1..Z-1 for a field surface");
        if (r.field && (!r.field.key.empty() || !r.field.lo.empty() ||
                        !r.mask.key.empty() || !r.mask.lo.empty()))
            throw Error("slabs require standalone field and mask arrays");
        if (r.shape[2]>arrays::resident_values()/(s.slab_cells+1)/r.shape[1])
            throw Error("slab exceeds input limits");
    }
    if (j.has("jump_guard_turns")) {
        if (!j.at("jump_guard_turns").is_number() || !(j.at("jump_guard_turns").number()>0))
            throw Error("expected positive surface.jump_guard_turns");
        s.jump_guard_turns=positive(j.at("jump_guard_turns").number());
        if (!s.level || r.mesh || r.tifxyz)
            throw Error("jump_guard_turns requires a field surface");
    }
    if (j.has("min_target_cosine")) {
        const double c=j.at("min_target_cosine").number();
        if (!std::isfinite(c) || c<-1 || c>1 || !s.level || r.mesh || r.tifxyz)
            throw Error("min_target_cosine must be in [-1, 1] for a field surface");
        if (s.slab_cells && r.shape[2]>arrays::resident_values()/3/(s.slab_cells+1)/r.shape[1])
            throw Error("slab target exceeds input limits");
        s.min_target_cosine=c;
    }
    if (j.has("target")) {
        if (!s.min_target_cosine) throw Error("surface.target requires min_target_cosine");
        s.target=source(r,j,"target");
        if (s.slab_cells && (!s.target.key.empty() || !s.target.lo.empty()))
            throw Error("slabs require standalone target array");
    }
    if (j.has("max_sheet_fraction")) {
        if (!j.at("max_sheet_fraction").is_number()) throw Error("expected numeric surface.max_sheet_fraction");
        s.max_sheet_fraction=j.at("max_sheet_fraction").number();
        if (!(s.max_sheet_fraction>0 && s.max_sheet_fraction<=1) || !s.level || r.mesh || r.tifxyz)
            throw Error("max_sheet_fraction must be in (0, 1] for a field surface");
    }
    if (j.has("turn")) {
        if (r.tifxyz || r.mesh || !s.level) throw Error("turn extraction requires a field and integer level");
        s.turn=parse_turn(j.at("turn"));
        (void)turn_level(*s.level,*s.turn);
    }
    if (j.has("recover_cut")) {
        const auto& cut=j.at("recover_cut");
        keys(cut,{"head","tail","tolerance_um"});
        s.recover_head=cut.has("head") && cut.at("head").boolean();
        s.recover_tail=cut.has("tail") && cut.at("tail").boolean();
        if (!s.turn || !j.has("spiral") || !(s.recover_head || s.recover_tail))
            throw Error("cut recovery requires turn extraction, spiral projection and a flank");
        s.cut_tolerance=positive(cut.at("tolerance_um").number());
    }
    s.flattening=string(j,"flattening",j.has("spiral")?"spiral":"lscm");
    if (s.flattening!="lscm" && s.flattening!="slim" && s.flattening!="cuda-slim" &&
        s.flattening!="fibre-slim" && s.flattening!="spiral" && s.flattening!="existing")
        throw Error("invalid flattening mode");
    const bool slim=s.flattening=="slim" || s.flattening=="cuda-slim";
    if (j.has("extractor")) {
        s.extractor = j.at("extractor").str();
        if (s.extractor != "tetra" && s.extractor != "surface-nets")
            throw Error("surface.extractor must be tetra or surface-nets");
        if (!s.level || r.mesh || r.tifxyz)
            throw Error("surface.extractor requires a field surface");
    }
    if (j.has("unmasked_guide")) {
        s.unmasked_guide = j.at("unmasked_guide").boolean();
        if (s.unmasked_guide && s.extractor != "surface-nets")
            throw Error("surface.unmasked_guide requires surface.extractor=surface-nets");
    }
    if (j.has("sheet_lock")) {
        const auto& sl = j.at("sheet_lock");
        if (sl.is_bool()) {
            s.sheet_lock = sl.boolean();
            s.sheet_lock_options.enabled = s.sheet_lock;
        } else {
            keys(sl,{"enabled","max_shift_sheets","max_shift_um","ct_sigma_um","smoothness","huber_um",
                     "surface_side","side_offset_um","pixel_lock","pixel_max_shift_um","pixel_smoothness",
                     "pixel_iterations","pixel_max_stretch","anti_fold_min_cos","mesh_max_stretch"});
            auto& o = s.sheet_lock_options;
            o.enabled = sl.has("enabled") ? sl.at("enabled").boolean() : true;
            if (sl.has("max_shift_sheets")) o.max_shift_sheets = positive(sl.at("max_shift_sheets").number());
            if (sl.has("max_shift_um")) o.max_shift_um = positive(sl.at("max_shift_um").number());
            if (sl.has("ct_sigma_um")) o.ct_sigma_um = positive(sl.at("ct_sigma_um").number());
            if (sl.has("smoothness")) o.smoothness = real(sl,"smoothness",o.smoothness);
            if (sl.has("huber_um")) o.huber_um = positive(sl.at("huber_um").number());
            if (sl.has("surface_side")) o.surface_side = sl.at("surface_side").str();
            if (o.surface_side!="mid" && o.surface_side!="recto" && o.surface_side!="verso")
                throw Error("invalid surface.sheet_lock.surface_side");
            if (sl.has("side_offset_um")) o.side_offset_um = sl.at("side_offset_um").number();
            if (sl.has("pixel_lock")) o.pixel_lock = sl.at("pixel_lock").boolean();
            if (sl.has("pixel_max_shift_um")) o.pixel_max_shift_um = positive(sl.at("pixel_max_shift_um").number());
            if (sl.has("pixel_smoothness")) o.pixel_smoothness = real(sl,"pixel_smoothness",o.pixel_smoothness);
            if (sl.has("pixel_iterations")) o.pixel_iterations = count(sl,"pixel_iterations",o.pixel_iterations);
            if (sl.has("pixel_max_stretch")) {
                o.pixel_max_stretch = real(sl,"pixel_max_stretch",o.pixel_max_stretch);
                if (!(o.pixel_max_stretch == 0.0 ||
                      (o.pixel_max_stretch >= 1.05 && o.pixel_max_stretch <= 10.0)))
                    throw Error("invalid surface.sheet_lock.pixel_max_stretch");
            }
            if (sl.has("anti_fold_min_cos")) {
                o.anti_fold_min_cos = real(sl,"anti_fold_min_cos",o.anti_fold_min_cos);
                if (!(o.anti_fold_min_cos >= 0.0 && o.anti_fold_min_cos <= 0.99))
                    throw Error("invalid surface.sheet_lock.anti_fold_min_cos");
            }
            if (sl.has("mesh_max_stretch")) {
                o.mesh_max_stretch = real(sl,"mesh_max_stretch",o.mesh_max_stretch);
                if (!(o.mesh_max_stretch == 0.0 ||
                      (o.mesh_max_stretch >= 1.05 && o.mesh_max_stretch <= 10.0)))
                    throw Error("invalid surface.sheet_lock.mesh_max_stretch");
            }
            s.sheet_lock = o.enabled;
        }
        if (s.sheet_lock && (!s.level || r.mesh || r.tifxyz))
            throw Error("surface.sheet_lock requires a field surface");
    }
    if (j.has("fibre_align")) {
        if (s.flattening != "fibre-slim")
            throw Error("surface.fibre_align requires surface.flattening=fibre-slim");
        const auto& fa = j.at("fibre_align");
        keys(fa,{"align_weight","iterations","rtol","umbilicus","frame_smooth_passes","max_p95_stretch","solver"});
        auto& o = s.fibre_align_options;
        if (fa.has("align_weight")) o.align_weight = real(fa,"align_weight",o.align_weight);
        if (fa.has("iterations")) o.iterations = count(fa,"iterations",o.iterations);
        if (fa.has("rtol")) o.rtol = real(fa,"rtol",o.rtol);
        if (fa.has("frame_smooth_passes")) o.frame_smooth_passes = count(fa,"frame_smooth_passes",o.frame_smooth_passes);
        if (fa.has("max_p95_stretch")) o.max_p95_stretch = positive(fa.at("max_p95_stretch").number());
        if (fa.has("solver")) {
            o.solver = fa.at("solver").str();
            if (o.solver != "auto" && o.solver != "direct" && o.solver != "amg")
                throw Error("invalid surface.fibre_align.solver");
        }
        if (fa.has("umbilicus")) {
            for (const auto& pt : fa.at("umbilicus").array()) o.umbilicus.push_back(point(pt));
        }
    }
    if (s.flattening == "fibre-slim" && j.has("spiral"))
        throw Error("incompatible surface settings");
    s.seed=string(j,"seed","lscm");
    if ((!slim && j.has("seed")) || (s.seed=="existing" && !r.mesh) ||
        (s.seed!="lscm" && s.seed!="existing" && s.seed!="mvc" && s.seed!="tutte" && s.seed!="pca" && s.seed!="arap"))
        throw Error("invalid SLIM seed");
    if (s.flattening=="cuda-slim" && !j.has("cudss") && !j.has("surface_cuda"))
        throw Error("surface.cudss is required exactly when surface.flattening is cuda-slim");
    if (j.has("cudss") && s.flattening!="cuda-slim" && s.flattening!="fibre-slim")
        throw Error("surface.cudss is required exactly when surface.flattening is cuda-slim");
    if ((!slim && (j.has("iterations") || j.has("rtol"))) ||
        ((s.flattening=="spiral") != j.has("spiral")) || (s.flattening=="existing" && !r.mesh) ||
        (r.tifxyz && (j.has("flattening") || j.has("spiral"))) ||
        (!r.ct && j.has("offsets_um"))) throw Error("incompatible surface settings");
    s.iterations=count(j,"iterations",200);
    s.rtol=real(j,"rtol",1e-6);
    if (!s.iterations || s.iterations>10000 || s.rtol<0 || s.rtol>=1) throw Error("invalid SLIM budget");
    if (j.has("cudss")) {
        const auto& pin=j.at("cudss");
        if (!pin.is_string() || pin.str().size()!=64 ||
            pin.str().find_first_not_of("0123456789abcdef")!=std::string::npos)
            throw Error("surface.cudss: expected a lowercase SHA-256 digest");
        // Recipe data cannot choose arbitrary libraries for execution.
        const auto* lib=std::getenv("WF_SLIM_LIBRARY");
        if (!lib || !*lib) throw Error("CUDA SLIM requires trusted WF_SLIM_LIBRARY");
        s.cudss=fs::canonical(lib);
        if (s.cudss!=Path(lib)) throw Error("WF_SLIM_LIBRARY must be a canonical absolute path");
        auto digest=file_hash(s.cudss);
        if (pin.str()!=digest) throw Error("surface.cudss: CUDA SLIM library hash mismatch");
        r.inputs.emplace(s.cudss,digest);
    }
    if (j.has("surface_cuda")) {
        const auto& pin=j.at("surface_cuda");
        if (!pin.is_string() || pin.str().size()!=64 ||
            pin.str().find_first_not_of("0123456789abcdef")!=std::string::npos)
            throw Error("surface.surface_cuda: expected a lowercase SHA-256 digest");
        const auto* lib=std::getenv("WF_SURFACE_CUDA_LIBRARY");
        if (!lib || !*lib) throw Error("surface.surface_cuda requires trusted WF_SURFACE_CUDA_LIBRARY");
        s.surface_cuda=fs::canonical(lib);
        if (s.surface_cuda!=Path(lib)) throw Error("WF_SURFACE_CUDA_LIBRARY must be a canonical absolute path");
        auto digest=file_hash(s.surface_cuda);
        if (pin.str()!=digest) throw Error("surface.surface_cuda: GPU surface library hash mismatch");
        r.inputs.emplace(s.surface_cuda,digest);
    }
    if (j.has("surface_precision")) {
        s.surface_precision = j.at("surface_precision").str();
        if (s.surface_precision != "auto" && s.surface_precision != "fp64" && s.surface_precision != "mixed")
            throw Error("surface.surface_precision must be auto, fp64, or mixed");
    }
    if (j.has("tiff_compression_level")) {
        const auto lvl = j.at("tiff_compression_level").size_value();
        if (lvl < 1 || lvl > 9)
            throw Error("surface.tiff_compression_level must be in [1, 9]");
        s.tiff_compression_level = static_cast<int>(lvl);
    }
    if (j.has("spiral")) {
        const auto& spec=j.at("spiral");
        keys(spec,{"umbilicus","columns","rows","z_start","z_step","seam_radians","min_radius",
                   "max_radius","min_area_mm2","smoothing_um"});
        if (j.has("pitch_um") || j.has("width") || j.has("height"))
            throw Error("spiral projection has independent dimensions");
        auto& u=s.spiral.emplace();
        for (const auto& p:spec.at("umbilicus").array()) u.umbilicus.push_back(point(p));
        u.columns=spec.at("columns").size_value();
        u.rows=spec.at("rows").size_value();
        u.z_start=spec.at("z_start").number();
        u.z_step=positive(spec.at("z_step").number());
        u.seam_radians=real(spec,"seam_radians",0);
        u.min_radius=real(spec,"min_radius",0);
        u.max_radius=real(spec,"max_radius",u.max_radius);
        u.min_area_mm2=real(spec,"min_area_mm2",0);
        u.smoothing_um=real(spec,"smoothing_um",u.smoothing_um);
        validate_spiral(u);
        if (s.cut_tolerance) validate_cut_geometry(r.shape,r.geometry,*s.turn,u);
        if (u.rows > arrays::max_values/3/u.columns) throw Error("oversized spiral raster");
    }
    if (j.has("pitch_um")) s.pitch_um = positive(j.at("pitch_um").number());
    if (j.has("width") || j.has("height")) {
        const auto dimension=[&](const std::string& key) {
            try { return j.at(key).size_value(); }
            catch (const Error& e) { throw Error("surface."+key+": "+e.what()); }
        };
        s.width = dimension("width");
        s.height = dimension("height");
        if (s.width<2) throw Error("surface.width must be at least 2");
        if (s.height<2) throw Error("surface.height must be at least 2");
        if (s.pitch_um) throw Error("surface.pitch_um conflicts with pixel dimensions");
        if (s.height > arrays::max_values/3/s.width)
            throw Error("surface.width times surface.height exceeds raster limit");
    }
    if (j.has("offsets_um")) {
        s.offsets_um.clear();
        for (const auto& x : j.at("offsets_um").array()) s.offsets_um.push_back(x.number());
        if (s.offsets_um.empty() || s.offsets_um.size()>1024) throw Error("invalid CT layer count");
    }
    if (r.mesh || r.tifxyz) {
        if (s.level || (r.tifxyz && (s.pitch_um || s.width))) throw Error("incompatible supplied surface");
    } else if (!s.level && !j.object().empty()) throw Error("external field or solve requires explicit surface level");
}

void parse_tiles(Recipe& r, const Json& input) {
    const auto& j = input.at("merge");
    keys(j,{"tiles","overlap","prior","prior_grid","phase_weights","join","align_signs","coarse_sigma_mm"});
    for (const auto& it : j.at("tiles").array()) {
        keys(it,{"lo","field","mask"});
        TileInput tile{dimensions(it.at("lo")),source(r,it,"field"),source(r,it,"mask")};
        if (!tile.field) throw Error("missing tile field");
        r.tiles.push_back(std::move(tile));
    }
    if (r.tiles.empty()) throw Error("empty tile list");
    r.overlap = j.at("overlap").size_value();
    r.prior = source(r,j,"prior");
    r.phase_weights = source(r,j,"phase_weights");
    r.join = string(j,"join","overlap");
    r.coarse_sigma_mm = real(j,"coarse_sigma_mm",0.5);
    r.align_signs = j.has("align_signs") ? j.at("align_signs").boolean() : r.join=="overlap";
    if ((r.join!="coarse" && r.join!="overlap" && r.join!="none") ||
        r.coarse_sigma_mm<0 || (r.join!="coarse" && j.has("coarse_sigma_mm")) ||
        (r.join!="overlap" && r.align_signs) || (r.join=="coarse" && !r.prior) ||
        (r.prior && r.join!="coarse" && !r.align_signs))
        throw Error("incompatible merge options");
    if (j.has("prior_grid")) {
        if (!r.prior) throw Error("prior_grid requires prior");
        keys(j.at("prior_grid"),{"origin_xyz","spacing_xyz"});
        r.prior_geometry = geometry(j.at("prior_grid"));
    }
}

void prediction(Recipe& r,const Json& j,bool tile) {
    if (tile) keys(j,{"probability","normal","phase","lo","embedding","feather"});
    else keys(j,{"probability","normal","phase","sign","embedding","feather","confidence_weights"});
    Predictions p{source(r,j,"probability"),source(r,j,"normal"),source(r,j,"phase"),{},
                  source(r,j,"embedding"),source(r,j,"feather"),{}};
    if (!p.probability || !p.normal || !p.phase) throw Error("incomplete winding-surface inputs");
    if (tile) p.offset = dimensions(j.at("lo"));
    else {
        if (j.has("sign")) {
            auto v = j.at("sign").integer();
            if (v != 1 && v != -1) throw Error("orientation sign must be 1 or -1");
            r.sign = static_cast<int>(v);
        }
        if (j.has("confidence_weights")) r.winding_confidence_weights = j.at("confidence_weights").boolean();
    }
    r.predictions.push_back(std::move(p));
}
} // namespace

std::string file_hash(const Path& path) {
    if (!fs::is_regular_file(fs::symlink_status(path))) throw Error("expected regular input: " + path.string());
    std::ifstream f(path,std::ios::binary);
    if (!f) throw Error("cannot open " + path.string());
    std::array<char,65536> buf;
    Hasher h;
    while (f.read(buf.data(),buf.size()) || f.gcount())
        h.feed({buf.data(),static_cast<std::size_t>(f.gcount())});
    if (!f.eof() || f.bad()) throw Error("read error hashing " + path.string());
    return h.finish();
}

namespace {
// Eight default Linux thread stacks can reserve 64 MiB before the first
// read. Leave at least half a tight address space for the workflow. Avoid
// creating even a partial pool: joined stacks can stay mapped on resume.
bool serial_hashing() {
    constexpr rlim_t stack_budget = 8 * (8U << 20);
    struct rlimit limit{};
    return getrlimit(RLIMIT_AS, &limit) != 0 || limit.rlim_cur <= 2 * stack_budget;
}

// SHA-256 of several regular files on up to eight threads. The result order
// follows the request and does not depend on the thread count.
std::vector<std::string> file_hashes(const std::vector<Path>& paths) {
    std::vector<std::string> result(paths.size());
    const std::size_t workers=std::min<std::size_t>({paths.size(),8,
        host::inspect().threads});
    if (workers<2 || serial_hashing()) {
        for (std::size_t i=0;i<paths.size();++i) result[i]=file_hash(paths[i]);
        return result;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::future<void>> jobs;
    for (std::size_t w=0;w<workers;++w)
        jobs.push_back(std::async(std::launch::async,[&] {
            for (auto i=next++;i<paths.size();i=next++) result[i]=file_hash(paths[i]);
        }));
    // Collect every job before reporting the first failure in request order.
    std::exception_ptr failure;
    for (auto& job:jobs) try { job.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
    if (failure) std::rethrow_exception(failure);
    return result;
}

std::string directory_hash(const Path& path) {
    std::vector<std::string> keys;
    std::vector<Path> members;
    for (const auto& it : fs::recursive_directory_iterator(path)) {
        if (it.is_symlink()) throw Error("symlinks are not valid artifact members");
        if (it.is_directory()) continue;
        if (members.size() >= 2000000) throw Error("directory exceeds manifest limit");
        keys.push_back(it.path().lexically_relative(path).generic_string());
        members.push_back(it.path());
    }
    const auto digests=file_hashes(members);
    std::map<std::string,std::string> files;
    for (std::size_t i=0;i<keys.size();++i) files.emplace(keys[i],digests[i]);
    Hasher entries;
    entries.feed("sprezzatura-directory-v1\n");
    for (const auto& [key,digest] : files) {
        entries.feed(quote_json(key));
        entries.feed(digest);
    }
    return entries.finish();
}
} // namespace

std::string artifact_hash(const Path& path) {
    if (!fs::is_directory(fs::symlink_status(path))) return file_hash(path);
    return directory_hash(path);
}

void confirm_sources(const Recipe& r) {
    // Regular files share the thread pool. A directory uses it for its members.
    std::vector<Path> files;
    std::vector<const std::string*> expected;
    for (const auto& [path,digest] : r.inputs) {
        if (fs::is_directory(fs::symlink_status(path))) {
            if (directory_hash(path)!=digest) throw Error("input changed during operation: " + path.string());
        } else {
            files.push_back(path);
            expected.push_back(&digest);
        }
    }
    const auto digests=file_hashes(files);
    for (std::size_t i=0;i<files.size();++i)
        if (digests[i]!=*expected[i]) throw Error("input changed during operation: " + files[i].string());
}

Array Source::read() const {
    if (!*this) return {};
    if (winding_shape[0]) return read_winding_member(*this);
    if (!key.empty()) return load_npz(path,key);
    if (!lo.empty()) return load_crop(path,lo,hi);
    return load_array(path);
}

Recipe projection::preview(const Json& source,const Json& volume,const Path& ct,bool shared) {
    Recipe r;
    const auto& grid=source.at("grid");
    keys(grid,{"shape_zyx","origin_xyz","spacing_xyz"});
    if (!grid.has("origin_xyz") || !grid.has("spacing_xyz")) throw Error("explicit field geometry required");
    r.frame=source.at("frame").str();
    r.sheet_step=positive(source.at("sheet_step").number());
    r.geometry=geometry(grid);
    r.shape=dimensions(grid.at("shape_zyx"));
    for (const auto n:r.shape) if (n<2) throw Error("invalid field dimension");
    r.ct.path=ct;
    const auto dims=array_shape(ct);
    if (dims.size()!=3) throw Error("expected a three-dimensional rendering CT");
    if (!volume.has("ct_grid") && !std::equal(dims.begin(),dims.end(),r.shape.begin()))
        throw Error("rendering CT has different extents, supply its original ct_grid");
    r.ct_geometry=r.geometry;
    if (volume.has("ct_grid")) {
        const auto& cg=volume.at("ct_grid");
        keys(cg,{"origin_xyz","spacing_xyz"});
        if (!cg.has("origin_xyz") || !cg.has("spacing_xyz")) throw Error("explicit CT geometry required");
        r.ct_geometry=geometry(cg);
        if (shared && (r.ct_geometry.origin!=r.geometry.origin || r.ct_geometry.spacing!=r.geometry.spacing))
            throw Error("same CT cannot have different calibrations");
    }
    auto surface=volume.at("surface").object();
    if (surface.contains("levels")) {
        const auto& levels=volume.at("surface").at("levels").array();
        validate_levels(levels);
        surface.erase("levels");
        surface["level"]=levels.front();
        parse_surface(r,Json(std::move(surface)));
        (void)validate_stitch(r,volume,levels);
    } else parse_surface(r,Json(std::move(surface)));
    return r;
}

void parse_fibre_pairs(const Json& f, Recipe& r, bool has_winding, bool has_embedding) {
    keys(f,{"fibre_pairs","spacing_um","origin_um","weight","min_weight","lags","lag_scales","max_pairs",
            "winding_cuts","cut_phase_turns","cut_min_cosine","soft_phase_turns","path_cuts","require_support"});
    auto vec=[&](const char* key, Vec& out) {
        const auto& values=f.at(key).array();
        if (values.size()!=3) throw Error("expected three fibre pair values");
        for (std::size_t k=0;k<3;++k) out[k]=values[k].number();
    };
    vec("spacing_um",r.fibre_pair_spacing);
    if (f.has("origin_um")) vec("origin_um",r.fibre_pair_origin);
    for (std::size_t k=0;k<3;++k)
        if (!(r.fibre_pair_spacing[k]>0) || !std::isfinite(r.fibre_pair_spacing[k]) ||
            !std::isfinite(r.fibre_pair_origin[k])) throw Error("invalid fibre pair geometry");
    r.fibre_pair_floor=real(f,"min_weight",0.2);
    if (!(r.fibre_pair_floor>=0 && r.fibre_pair_floor<=1)) throw Error("invalid least fibre pair weight");
    if (f.has("lags")) {
        for (const auto& lag:f.at("lags").array()) {
            if (lag.size_value()>255) throw Error("invalid fibre pair lag index");
            r.fibre_pair_lags.push_back(static_cast<unsigned>(lag.size_value()));
        }
        if (r.fibre_pair_lags.empty()) throw Error("expected at least one fibre pair lag");
    }
    if (f.has("lag_scales")) {
        for (const auto& s : f.at("lag_scales").array())
            r.fibre_pair_lag_scales.push_back(positive(s.number()));
        if (r.fibre_pair_lag_scales.size()>256) throw Error("too many fibre pair lag scales");
        for (auto lag : r.fibre_pair_lags)
            if (lag >= r.fibre_pair_lag_scales.size()) throw Error("missing fibre pair lag scale");
    }
    r.winding_cuts = f.has("winding_cuts") && f.at("winding_cuts").boolean();
    if (f.has("cut_min_cosine") && !has_embedding)
        throw Error("cut_min_cosine requires at least one embedding");
    if ((r.winding_cuts && !has_winding) ||
        (!r.winding_cuts && (f.has("cut_phase_turns") || f.has("cut_min_cosine") || f.has("soft_phase_turns") ||
                             f.has("path_cuts"))))
        throw Error("fibre pair winding cuts require aligned winding predictions");
    r.cut_phase_turns = positive(real(f,"cut_phase_turns",0.45));
    r.cut_min_cosine = real(f,"cut_min_cosine",0.25);
    if (std::abs(r.cut_min_cosine)>1) throw Error("invalid cut cosine");
    r.soft_phase_turns = real(f,"soft_phase_turns",0.0);
    if (!std::isfinite(r.soft_phase_turns) || r.soft_phase_turns<0 ||
        (r.soft_phase_turns>0 && r.soft_phase_turns>=r.cut_phase_turns))
        throw Error("invalid soft fibre pair phase threshold");
    r.path_cuts = f.has("path_cuts") && f.at("path_cuts").boolean();
    r.fibre_pair_require_support = !f.has("require_support") || f.at("require_support").boolean();
    r.max_pairs=count(f,"max_pairs",std::size_t(1)<<26);
    r.fibre_weight=positive(real(f,"weight",250));
    if (!r.max_pairs || r.max_pairs>std::vector<double>().max_size()/16)
        throw Error("invalid fibre pair limit");
}

Recipe read_recipe(const Json& input, const Path& base) {
    Recipe r;
    r.base = fs::canonical(base);
    const auto& schema = input.at("schema").str();
    r.legacy = schema=="winding-field-run-v1";
    if (r.legacy) {
        keys(input,{"schema","frame","voxel_um","grid","sheet_step","calibration","observations",
                    "fixed","constraints","execution","solver","source_identity"});
        positive(input.at("voxel_um").number());
        (void)input.at("observations").object();
        if (input.has("source_identity")) (void)input.at("source_identity").object();
    } else {
        if (schema!="sprezzatura-native-v1") throw Error("unsupported recipe schema");
        keys(input,{"schema","frame","grid","map_grid","ct","ct_grid","sheet_step","calibration","observations",
                    "threshold","winding","winding_tiles","winding_manifest","winding_confidence_weights","winding_robust_sync","unobserved_weight","inpaint_target_passes","ct_pitch","prob_peaks","presence","lasagna","fixed","constraints","solver","pairs",
                    "pair_weight","reference","reference_weight","initial","field","mask","merge","surface",
                    "mesh","tifxyz","lower","fibres","prediction_receipt"});
    }
    r.requested = input.dump();
    r.frame = input.at("frame").str();
    r.calibration = input.at("calibration").str();
    if (r.frame.find_first_not_of(" \t\n\r")==std::string::npos ||
        r.calibration.find_first_not_of(" \t\n\r")==std::string::npos)
        throw Error("missing coordinate frame or calibration");
    r.sheet_step = positive(input.at("sheet_step").number());
    r.ct = source(r,input,"ct");
    r.mesh = source(r,input,"mesh",false);
    try { r.tifxyz = source(r,input,"tifxyz",false); }
    catch (const Error& e) { throw Error(std::string("tifxyz: ")+e.what()); }
    r.field = source(r,input,"field");
    r.mask = source(r,input,"mask");
    if (r.mask && !r.field) throw Error("top-level mask requires field");
    if (r.tifxyz && !r.ct) throw Error("TIFXYZ resampling requires CT");
    int routes=0;
    for (const char* name : {"observations","winding","winding_tiles","winding_manifest","presence","lasagna","field","merge","mesh","tifxyz"})
        routes += input.has(name);
    if (routes>1 || (routes==0 && !r.ct) || (routes && input.has("threshold")))
        throw Error("select exactly one reconstruction input and optional sampling CT");
    const auto& g = input.at("grid");
    keys(g,{"origin_xyz","spacing_xyz","shape_zyx"});
    r.geometry = geometry(g);
    r.shape = dimensions(g.at("shape_zyx"));
    const bool direct_slabs=r.field && input.has("surface") && input.at("surface").has("slab_cells");
    if (direct_slabs) {
        for (auto n:r.shape) if (n<2 || n>std::numeric_limits<std::size_t>::max()/8)
            throw Error("invalid field dimension");
        const auto dims=std::vector<std::size_t>(r.shape.begin(),r.shape.end());
        if (array_shape(r.field.path)!=dims || (r.mask && array_shape(r.mask.path)!=dims))
            throw Error("slab source shape differs from grid");
    } else validate_shape(r.shape, !input.has("merge") && !r.mesh && !r.tifxyz && !r.field);
    if (input.has("map_grid")) {
        if (!r.needs_solve() || input.has("merge") || input.has("observations"))
            throw Error("map_grid requires CT or predictions");
        const auto& m=input.at("map_grid");
        keys(m,{"origin_xyz","spacing_xyz","shape_zyx"});
        if (!m.has("origin_xyz") || !m.has("spacing_xyz") ||
            !g.has("origin_xyz") || !g.has("spacing_xyz")) throw Error("supply both calibrated grids");
        r.map_shape=dimensions(m.at("shape_zyx"));
        r.map_geometry=geometry(m);
        validate_shape(*r.map_shape,true);
        for (std::size_t a=0;a<3;++a) {
            const auto lo=(r.geometry.origin[a]-r.map_geometry.origin[a])/r.map_geometry.spacing[a];
            const auto hi=lo+(r.shape[2-a]-1)*r.geometry.spacing[a]/r.map_geometry.spacing[a];
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo < -1e-8 || hi > (*r.map_shape)[2-a]-1+1e-8)
                throw Error("solver grid outside map_grid");
        }
    }
    if (r.legacy && (!g.has("origin_xyz") || !g.has("spacing_xyz"))) throw Error("missing prepared geometry");
    if (input.has("ct_grid")) {
        if (!r.ct || !routes) throw Error("ct_grid requires CT sampling separate from observation preparation");
        keys(input.at("ct_grid"),{"origin_xyz","spacing_xyz"});
        r.ct_geometry = geometry(input.at("ct_grid"));
    } else r.ct_geometry = r.source_geometry();
    if (input.has("threshold")) r.threshold=input.at("threshold").number();
    if (input.has("merge")) parse_tiles(r,input);
    if (input.has("observations")) {
        const auto& j=input.at("observations");
        keys(j,{"target","weights","observed"});
        r.target=source(r,j,"target");
        r.weights=source(r,j,"weights");
        r.mask=source(r,j,"observed");
        if (!r.target || !r.weights || !r.mask) throw Error("missing prepared observation");
    }
    if (input.has("winding_manifest")) {
        r.winding_manifest=source(r,input,"winding_manifest",false);
        import_winding(r,r.winding_manifest.path);
        if (r.predictions.empty()) throw Error("empty winding manifest");
    }
    if (input.has("presence")) {
        const auto& p=input.at("presence");
        keys(p,{"probability","validity"});
        r.presence=source(r,p,"probability");
        r.validity=source(r,p,"validity");
        if (!r.presence) throw Error("missing presence probability");
    }
    if (input.has("lasagna")) {
        const auto& p=input.at("lasagna");
        keys(p,{"grad_mag","nx","ny","cos","validity","encode_scale","grad_mag_factor","sampling","presence"});
        if (p.has("sampling")) r.lasagna_sampling=parse_lasagna_sampling(p.at("sampling"));
        r.lasagna_presence=source(r,p,"presence");
        if (bool(r.lasagna_presence)!=bool(r.lasagna_sampling && r.lasagna_sampling->presence))
            throw Error("Lasagna presence requires a matching sampling scale");
        r.grad_mag=source(r,p,"grad_mag");
        r.nx=source(r,p,"nx");
        r.ny=source(r,p,"ny");
        r.cosine=source(r,p,"cos");
        r.validity=source(r,p,"validity");
        r.encode_scale=positive(p.at("encode_scale").number());
        r.grad_mag_factor=positive(p.at("grad_mag_factor").number());
        if (!r.grad_mag || !r.nx || !r.ny || !r.cosine || !r.validity)
            throw Error("incomplete aligned Lasagna products");
    }
    if (input.has("winding")) prediction(r,input.at("winding"),false);
    if (input.has("winding_tiles")) {
        for (const auto& it : input.at("winding_tiles").array()) prediction(r,it,true);
        if (r.predictions.empty()) throw Error("empty winding tile list");
    }
    if (input.has("winding_confidence_weights")) {
        if (input.has("winding") && input.at("winding").has("confidence_weights"))
            throw Error("duplicate confidence_weights setting");
        if (!input.has("winding") && !input.has("winding_tiles") && !input.has("winding_manifest"))
            throw Error("winding_confidence_weights requires winding inputs");
        r.winding_confidence_weights = input.at("winding_confidence_weights").boolean();
    }
    if (input.has("winding_robust_sync")) {
        if (!input.has("winding_tiles") && !input.has("winding_manifest"))
            throw Error("winding_robust_sync requires winding tiles");
        r.winding_robust_sync = input.at("winding_robust_sync").boolean();
    }
    if (input.has("unobserved_weight")) {
        if (!input.has("winding") && !input.has("winding_tiles") && !input.has("winding_manifest"))
            throw Error("unobserved_weight requires winding inputs");
        r.unobserved_weight = input.at("unobserved_weight").number();
        if (!(r.unobserved_weight > 0 && r.unobserved_weight <= 1)) throw Error("invalid unobserved_weight");
    }
    if (input.has("inpaint_target_passes")) {
        if (!input.has("winding") && !input.has("winding_tiles") && !input.has("winding_manifest"))
            throw Error("inpaint_target_passes requires winding inputs");
        r.inpaint_target_passes = input.at("inpaint_target_passes").size_value();
        if (r.inpaint_target_passes > 64) throw Error("invalid inpaint_target_passes");
    }
    if (input.has("ct_pitch")) {
        if (!input.has("winding") && !input.has("winding_tiles") && !input.has("winding_manifest"))
            throw Error("ct_pitch requires winding inputs");
        const auto& cp = input.at("ct_pitch");
        r.ct_pitch_options = prep::parse_ct_pitch_options(cp);
        r.ct_pitch_ct = source(r, cp, "ct", false);
        if (!r.ct_pitch_ct) throw Error("ct_pitch requires ct");
        const auto ct_dims = array_shape(r.ct_pitch_ct.path);
        if (ct_dims.size() != 3 || ct_dims[0] < 2 || ct_dims[1] < 2 || ct_dims[2] < 2)
            throw Error("ct_pitch.ct must be a 3D volume with extents >= 2");
        if (cp.has("ct_grid")) {
            keys(cp.at("ct_grid"), {"origin_xyz", "spacing_xyz"});
            if (!cp.at("ct_grid").has("origin_xyz") || !cp.at("ct_grid").has("spacing_xyz"))
                throw Error("ct_pitch.ct_grid requires origin_xyz and spacing_xyz");
            r.ct_pitch_geometry = geometry(cp.at("ct_grid"));
            r.ct_pitch_has_grid = true;
        } else {
            r.ct_pitch_geometry = r.source_geometry();
            const auto& sh = r.source_shape();
            if (!std::equal(ct_dims.begin(), ct_dims.end(), sh.begin()))
                throw Error("ct_pitch.ct shape differs from grid; supply ct_pitch.ct_grid");
        }
    }
    if (input.has("prob_peaks")) {
        if (!input.has("winding") && !input.has("winding_tiles") && !input.has("winding_manifest"))
            throw Error("prob_peaks requires winding inputs");
        if (input.has("ct_pitch"))
            throw Error("choose either prob_peaks or ct_pitch, not both");
        r.prob_peaks_options = prep::parse_prob_peaks_options(input.at("prob_peaks"));
        r.use_prob_peaks = true;
    }
    if (input.has("prediction_receipt")) {
        if (!r.presence && !r.grad_mag && r.predictions.empty())
            throw Error("prediction receipt without predictions");
        if (!input.at("prediction_receipt").has("sha256")) throw Error("pin the prediction receipt");
        const auto receipt=read_json(source(r,input,"prediction_receipt",false).path);
        if (receipt.has("device")) {
            try { detail::check_inference_device(receipt.at("device").str()); }
            catch (const Error& e) { throw Error(std::string("prediction_receipt.device: ")+e.what()); }
        }
        if (receipt.at("schema").str()!="sprezzatura-predictions-v1" ||
            receipt.at("frame").str()!=r.frame || receipt.at("calibration").str()!=r.calibration ||
            receipt.at("sheet_step").number()!=r.sheet_step || receipt.at("grid").dump()!=(r.map_shape?input.at("map_grid"):g).dump())
            throw Error("prediction receipt geometry mismatch");
        for (auto key:{"provider_sha256","checkpoint_sha256","source_recipe_sha256","ct_sha256"}) {
            const auto& digest=receipt.at(key).str();
            if (digest.size()!=64 || digest.find_first_not_of("0123456789abcdef")!=std::string::npos)
                throw Error("invalid prediction digest");
        }
        if (r.ct && (r.ct.digest!=receipt.at("ct_sha256").str() || !r.ct.lo.empty() ||
                     !r.ct.key.empty() || input.has("ct_grid"))) throw Error("prediction CT mismatch");
        const auto& model=receipt.at("model").str();
        Json::Object expected;
        auto check=[&](const char* name,const Json& data) {
            keys(data,{"sha256","path"});
            expected.emplace(name,data.at("sha256"));
        };
        if (model=="winding-surface") {
            const auto& p=input.at("winding");
            check("surface_prob.npy",p.at("probability"));
            check("normal_xyz.npy",p.at("normal"));
            check("phase.npy",p.at("phase"));
        } else if (model=="sd2") {
            check("presence.npy",input.at("presence").at("probability"));
        } else throw Error("unknown model in receipt");
        if (receipt.at("predictions").dump()!=Json(std::move(expected)).dump())
            throw Error("prediction sources disagree with receipt");
    }
    if (!r.needs_solve()) {
        for (const auto& k : {"solver","fixed","constraints","lower","fibres","pairs","reference","reference_weight","initial","pair_weight"})
            if (input.has(k)) throw Error("solver inputs on a non-solve route");
    } else {
        r.fixed = source(r,input,"fixed");
        r.constraints = source(r,input,"constraints",false);
        r.lower = source(r,input,"lower",false);
        if (input.has("fibres")) {
            if (r.constraints) throw Error("choose explicit stencils or fibres");
            const auto& f=input.at("fibres");
            if (f.has("afv")) {
                keys(f,{"afv","geometry","weight","profile","source","max_pairs","winding_cuts",
                        "cut_phase_turns","cut_min_cosine","lags_um","long_weight","winding","winding_manifest"});
                // Prepared observations retain predictions solely for AFV cuts.
                if (f.has("winding") || f.has("winding_manifest")) {
                    if (!r.target || (f.has("winding") && f.has("winding_manifest")) ||
                        (f.has("winding_cuts") && !f.at("winding_cuts").boolean()))
                        throw Error("expected a single AFV cut source with prepared observations");
                    if (f.has("winding_manifest")) {
                        r.winding_manifest=source(r,f,"winding_manifest",false);
                        import_winding(r,r.winding_manifest.path);
                    } else {
                        const auto& w=f.at("winding");
                        keys(w,{"probability","phase","embedding","feather"});
                        auto& tile=r.predictions.emplace_back();
                        tile.probability=source(r,w,"probability",false);
                        tile.phase=source(r,w,"phase",false);
                        tile.embedding=source(r,w,"embedding",false);
                        tile.feather=source(r,w,"feather",false);
                        if (!tile.probability || !tile.phase) throw Error("incomplete AFV cut source");
                    }
                }
                parse_afv_cuts(f,r,!r.predictions.empty(),
                    std::any_of(r.predictions.begin(),r.predictions.end(),[](const auto& p){return bool(p.embedding);}));
                r.afv=source(r,f,"afv",false);
                r.afv_geometry=source(r,f,"geometry",false);
                parse_afv_terms(f,r);
            } else if (f.has("fibre_pairs")) {
                const bool has_emb=std::any_of(r.predictions.begin(),r.predictions.end(),
                                               [](const auto& p){return bool(p.embedding);});
                parse_fibre_pairs(f,r,!r.predictions.empty(),has_emb);
                r.fibre_pairs=source(r,f,"fibre_pairs",false);
            } else {
                keys(f,{"qual","weight","downsample","layout","support"});
                r.qual_layout=string(f,"layout","2ZYX");
                if (r.qual_layout!="2ZYX" && r.qual_layout!="ZYX2") throw Error("invalid Qual layout");
                r.qual=source(r,f,"qual");
                r.qual_support=source(r,f,"support");
                auto factor=count(f,"downsample",2);
                if (!r.qual || (factor!=2 && factor!=4)) throw Error("expected Qual and downsample 2 or 4");
                r.downsample=static_cast<int>(factor);
            }
            if (r.qual) r.fibre_weight=positive(real(f,"weight",3));
        }
        if (!r.winding_cuts && !r.winding_manifest)
            for (const auto& tile:r.predictions)
                if (tile.embedding || tile.feather) throw Error("AFV winding cuts required for embedding and feather");
        r.pairs = source(r,input,"pairs");
        if (input.has("pair_weight") && !r.pairs) throw Error("pair_weight requires pairs");
        r.pair_weight = real(input,"pair_weight",3);
        if (r.pair_weight < 0) throw Error("negative pair weight");
        r.reference = source(r,input,"reference");
        r.reference_weight = source(r,input,"reference_weight");
        if (bool(r.reference)!=bool(r.reference_weight)) throw Error("incomplete reference");
        r.initial = source(r,input,"initial");
        parse_solve(r,input);
    }
    parse_surface(r,section(input,"surface"));
    if (r.surface.min_target_cosine) {
        if (!r.surface.target && !r.needs_solve())
            throw Error("min_target_cosine on an imported or merged field requires surface.target");
        if (r.surface.target) {
            const std::vector<std::size_t> expected{r.shape[0],r.shape[1],r.shape[2],3};
            const auto dims = (r.surface.target.key.empty() && r.surface.target.lo.empty())
                ? array_shape(r.surface.target.path) : r.surface.target.read().shape;
            if (dims!=expected) throw Error("surface.target shape differs from grid");
        }
    }
    if (routes && r.ct && !r.mesh && !r.tifxyz && !r.surface.level)
        throw Error("a secondary CT requires an explicit surface for sampling");
    Hasher identity;
    identity.feed("sprezzatura-recipe-v1\n");
    identity.feed(r.requested);
    identity.feed(quote_json(r.base.string()));
    for (const auto& path : r.ordered_sources) identity.feed(quote_json(path.string()));
    for (const auto& [path,hash] : r.inputs) {
        identity.feed(quote_json(path.string()));
        identity.feed(hash);
    }
    r.digest = identity.finish();
    return r;
}

Observations observe(const Recipe& r, Array* map_support) {
    if (!r.needs_solve()) throw Error("observation stage not applicable");
    Observations obs;
    const auto& m=r.source_geometry();
    const auto& shape=r.source_shape();
    if (r.target) {
        obs={r.target.read(),r.weights.read(),r.mask.read()};
        if (r.legacy) {
            for (auto* a : {&obs.target,&obs.weights}) {
                if (!a->dtype.ends_with("f4") && !a->dtype.ends_with("f8")) throw Error("expected FP32 or FP64 input");
                for (auto& v : a->data) v = static_cast<float>(v);
            }
            if (!obs.mask.dtype.ends_with("b1")) throw Error("expected boolean observation mask");
        }
    } else if (r.presence) {
        obs=from_presence(r.presence.read(),m,r.sheet_step,r.validity.read());
    } else if (r.grad_mag) {
        if (r.lasagna_sampling)
            obs=sample_lasagna(r.grad_mag.read(),r.nx.read(),r.ny.read(),r.cosine.read(),r.validity.read(),
                               *r.lasagna_sampling,shape,m,r.sheet_step,r.encode_scale,r.grad_mag_factor,
                               r.lasagna_presence.read());
        else obs=lasagna(r.grad_mag.read(),r.nx.read(),r.ny.read(),r.cosine.read(),r.validity.read(),
                         m,r.sheet_step,r.encode_scale,r.grad_mag_factor);
    } else if (!r.predictions.empty()) {
        std::vector<std::array<Array,5>> held;
        std::vector<WindingTile> views;
        held.reserve(r.predictions.size());
        auto zeros = [](const Shape& sh, int channels, const char* dtype) {
            Array a;
            a.shape = {sh[0], sh[1], sh[2]};
            std::size_t n = sh[0] * sh[1] * sh[2];
            if (channels > 1) {
                a.shape.push_back(static_cast<std::size_t>(channels));
                n *= static_cast<std::size_t>(channels);
            }
            a.dtype = dtype;
            a.data.assign(n, 0.0);
            return a;
        };
        for (const auto& tile : r.predictions) {
            const bool reduced = bool(tile.gradient) || tile.air;
            if (tile.air) {
                const Shape& sh = tile.probability.winding_shape;
                held.push_back({zeros(sh, 1, "<f4"), zeros(sh, 3, "<f4"), zeros(sh, 1, "<f4"),
                                zeros(sh, 3, "<f8"), read_winding_member(tile.feather)});
            } else {
                held.push_back({tile.probability.read(),tile.normal.read(),tile.phase.read(),
                                reduced ? tile.gradient.read() : Array{},
                                reduced ? tile.feather.read() : Array{}});
            }
            const auto& v = held.back();
            views.push_back({v[0],v[1],v[2],tile.offset,reduced ? &v[3] : nullptr,
                             reduced ? &v[4] : nullptr,tile.sign});
        }
        Array blended_prob;
        Array* prob_out = r.use_prob_peaks ? &blended_prob : nullptr;
        if (views.size()==1 && views.front().offset_zyx==Shape{} && !views.front().gradient) {
            const auto& v = views.front();
            obs=winding(v.probability,v.normal,v.phase,m,r.sheet_step,r.sign,r.winding_confidence_weights,
                        r.unobserved_weight, prob_out);
        } else obs=winding_tiles(views,shape,m,r.sheet_step,nullptr,r.winding_confidence_weights,
                                 r.winding_robust_sync,r.unobserved_weight, prob_out);
        if (r.use_prob_peaks) {
            (void)correct_target_pitch_from_prob(obs, blended_prob, m, r.sheet_step, r.prob_peaks_options);
        } else if (r.ct_pitch_ct) {
            const Geometry& cg = r.ct_pitch_has_grid ? r.ct_pitch_geometry : m;
            (void)correct_target_pitch_from_ct(obs, m, r.sheet_step, r.ct_pitch_ct.path, cg, r.ct_pitch_options);
        }
        if (r.inpaint_target_passes) inpaint_target(obs, r.inpaint_target_passes);
    } else {
        auto ct=r.ct.read();
        require_shape(ct,shape);
        obs = r.threshold ? classical(ct,m,r.sheet_step,*r.threshold) :
                            classical(ct,m,r.sheet_step);
    }
    if (r.map_shape) {
        require_shape(obs.weights,shape);
        require_shape(obs.target,shape,true);
        require_shape(obs.mask,shape);
        if (map_support) *map_support=obs.mask;
        obs=resample_observations(std::move(obs),m,r.shape,r.geometry);
    }
    require_shape(obs.weights,r.shape);
    require_shape(obs.target,r.shape,true);
    require_shape(obs.mask,r.shape);
    for (const auto v : obs.target.data) if (!std::isfinite(v)) throw Error("invalid target");
    for (const auto v : obs.weights.data) positive(v);
    for (const auto v : obs.mask.data) if (v!=0 && v!=1) throw Error("invalid mask");
    return obs;
}

Constraints constraints_for(const Recipe& r, const Array& support, const Array* map_support,
                            bool sources_confirmed) {
    Constraints c;
    std::vector<std::array<Array,4>> held;
    std::vector<AfvTile> tiles;
    auto load_winding=[&] {
        if (!tiles.empty() || !r.winding_cuts) return;
        held.reserve(r.predictions.size());
        for (const auto& tile:r.predictions) {
            if (tile.air) continue;
            const bool archived=tile.embedding.winding_shape[0]!=0;
            held.push_back({tile.probability.read(),tile.phase.read(),
                            archived ? Array{} : tile.embedding.read(),tile.feather.read()});
            const auto& a=held.back();
            if (r.target && !r.winding_manifest) require_shape(a[0],r.shape);
            tiles.push_back({a[0],a[1],tile.offset,tile.embedding && !archived ? &a[2] : nullptr,
                             tile.feather?&a[3]:nullptr});
            if (archived) tiles.back().embedding_at=winding_embedding(tile.embedding);
        }
    };
    if (r.afv) {
        AfvOptions options;
        options.caller_confirms=sources_confirmed;
        options.geometry_path=r.afv_geometry.path;
        options.source=r.afv_source;
        options.lags_um=r.lags_um;
        options.long_weight=r.long_weight;
        options.max_pairs=r.max_pairs;
        options.support=&support;
        if (r.winding_cuts) {
            load_winding();
            options.winding=tiles;
            if (r.map_shape) {
                options.winding_shape=*r.map_shape;
                options.winding_grid=&r.map_geometry;
            }
            options.cut_phase_turns=r.cut_phase_turns;
            options.cut_min_cosine=r.cut_min_cosine;
        }
        c=afv_constraints(r.afv.path,r.shape,r.geometry,r.fibre_weight,options);
    }
    if (r.fibre_pairs) {
        auto options=fibre_pair_options(r);
        options.caller_confirms=sources_confirmed;
        options.support=&support;
        if (r.winding_cuts) {
            load_winding();
            options.winding=tiles;
            if (r.map_shape) {
                options.winding_shape=*r.map_shape;
                options.winding_grid=&r.map_geometry;
            }
            options.cut_phase_turns=r.cut_phase_turns;
            options.cut_min_cosine=r.cut_min_cosine;
            options.soft_phase_turns=r.soft_phase_turns;
            options.path_cuts=r.path_cuts;
        }
        c=fibre_pair_constraints(r.fibre_pairs.path,r.shape,r.geometry,r.fibre_weight,options);
    }
    if (r.qual) {
        auto probabilities=qual_channels(r.qual.read(),r.qual_layout);
        require_shape(support,r.shape);
        const auto& dims=r.source_shape();
        if (probabilities.shape!=std::vector<std::size_t>{2,dims[0],dims[1],dims[2]})
            throw Error("Qual prediction grid mismatch");
        Array held;
        if (r.qual_support) {
            held=r.qual_support.read();
            if (!held.dtype.ends_with("b1")) throw Error("expected boolean Qual support");
            map_support=&held;
        } else if (!r.map_shape) map_support=&support;
        else if (!map_support) {
            (void)observe(r,&held);
            map_support=&held;
        }
        require_shape(*map_support,dims);
        const auto n=map_support->data.size();
        if (!n || probabilities.data.size()!=2*n) throw Error("Qual support size mismatch");
        for (std::size_t i=0;i<2*n;++i) {
            auto& v=probabilities.data[i];
            if (!(v>=0 && v<=1)) throw Error("invalid Qual probability");
            if (!map_support->data[i%n]) v=0;
        }
        auto result=qual_constraints(probabilities,r.source_geometry(),r.shape,r.geometry,
                                     r.fibre_weight,r.downsample);
        // Interpolation at a support boundary may still include unobserved
        // corners. The legacy single-grid path requires complete support.
        // Mixed grids use the physical clipping of source-supported fibres.
        std::size_t rows=0;
        for (std::size_t i=0;i<result.weights.data.size();++i) {
            bool keep=true;
            for (std::size_t k=16*i;!r.map_shape && k<16*i+16;++k)
                if (result.coefficients.data[k] && !support.data.at(static_cast<std::size_t>(result.nodes.data[k])))
                    keep=false;
            if (!keep) continue;
            if (i!=rows) {
                for (auto a:{&result.nodes,&result.coefficients})
                    std::copy_n(a->data.begin()+16*i,16,a->data.begin()+16*rows);
                result.weights.data[rows]=result.weights.data[i];
            }
            ++rows;
        }
        if (rows) {
            for (auto a:{&result.nodes,&result.coefficients,&result.weights}) {
                a->shape[0]=rows;
                a->data.resize(rows*(a==&result.weights ? 1 : 16));
            }
            c.nodes=std::move(result.nodes);
            c.coefficients=std::move(result.coefficients);
            c.weights=std::move(result.weights);
        }
    }
    c.fixed=r.fixed.read();
    if (r.legacy && r.fixed && !c.fixed.dtype.ends_with("f4") && !c.fixed.dtype.ends_with("f8"))
        throw Error("expected floating-point fixed values");
    c.reference=r.reference.read();
    c.reference_weight=r.reference_weight.read();
    c.pairs=r.pairs.read();
    if (r.pairs && c.pairs.dtype.find_first_of("iu")==std::string::npos)
        throw Error("pair indices must use an integer dtype");
    c.pair_weight=r.pair_weight;
    c.initial=r.initial.read();
    auto offsets=[&](const Path& path, std::set<std::string> required, Array& ptr) {
        const auto keys=npz_keys(path);
        const std::set<std::string> names(keys.begin(),keys.end());
        if (names.contains("indptr_v1") && !r.legacy) required.insert("indptr_v1");
        if (keys.size()!=required.size() || names!=required)
            throw Error("invalid stencil NPZ members");
        if (names.contains("indptr_v1")) {
            ptr=load_npz(path,"indptr_v1");
            if (ptr.dtype.find_first_of("iu")==std::string::npos || ptr.shape.size()!=1 || ptr.data.empty())
                throw Error("expected a nonempty integer CSR offset vector");
            for (std::size_t i=1;i<ptr.data.size();++i)
                if (ptr.data[i]-ptr.data[i-1]>65536) throw Error("CSR row exceeds 65536 columns");
        }
    };
    if (r.constraints) {
        const auto& path=r.constraints.path;
        offsets(path,{"nodes","coefficients","shape_zyx","weights","targets","groups"},c.indptr);
        const auto dims=load_npz(path,"shape_zyx");
        if (dims.shape!=std::vector<std::size_t>{3} ||
            !std::equal(dims.data.begin(),dims.data.end(),r.shape.begin()))
            throw Error("constraint grid differs");
        c.nodes=load_npz(path,"nodes");
        c.coefficients=load_npz(path,"coefficients");
        c.weights=load_npz(path,"weights");
        c.targets=load_npz(path,"targets");
        c.groups=load_npz(path,"groups");
        for (auto a:std::array<const Array*,3>{&dims,&c.nodes,&c.groups})
            if (a->dtype.find_first_of("iu")==std::string::npos)
                throw Error("constraint indices must use integer dtypes");
        for (auto a:{&c.weights,&c.coefficients,&c.targets})
            if (a->dtype.ends_with("b1")) throw Error("expected numeric constraint values");
    }
    if (r.lower) {
        const auto& path=r.lower.path;
        offsets(path,{"nodes","coefficients","weights","targets"},c.lower_indptr);
        c.lower_nodes=load_npz(path,"nodes");
        c.lower_coefficients=load_npz(path,"coefficients");
        c.lower_weights=load_npz(path,"weights");
        c.lower_targets=load_npz(path,"targets");
        if (c.lower_nodes.dtype.find_first_of("iu")==std::string::npos)
            throw Error("lower bound indices must use an integer dtype");
        for (auto a:{&c.lower_weights,&c.lower_coefficients,&c.lower_targets})
            if (a->dtype.ends_with("b1")) throw Error("expected numeric lower bound values");
    }
    return c;
}
} // namespace wf::flow
