#include "transactions.hpp"
#include "session_grid.hpp"
#include "mesh_detail.hpp"
#include "slabs_detail.hpp"
#include "surface_pool.hpp"
#include <type_traits>
#include "wf/pipeline.hpp"
#include "wf/events.hpp"
#include "wf/arrays.hpp"
#include "wf/stream_verify.hpp"
#include "wf/inference.hpp"
#include "wf/mesh.hpp"
#include "wf/disk.hpp"
#include "wf/slabs.hpp"
#include "wf/render.hpp"
#include "wf/session.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/slim_cpu.hpp"
#include "wf/tile_merge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace wf::flow {
namespace fs = std::filesystem;

namespace {
using Failure = std::runtime_error;
using Stages = std::vector<std::string>;
using Text = std::ostringstream;

void require(bool ok, std::string_view message) {
    if (!ok) throw Failure(std::string(message));
}

Stages stages(const Recipe& r) {
    Stages steps;
    if (r.needs_solve()) steps.push_back("prepare");
    if (!r.mesh && !r.tifxyz && !(r.surface.slab_cells && r.field)) steps.push_back("field");
    if (r.mesh || r.surface.level) {
        steps.push_back("mesh");
        steps.push_back("flatten");
        if (r.ct) steps.push_back("render");
    } else if (r.tifxyz) steps.push_back("render");
    return steps;
}

template <class Range> std::string numbers(const Range& list) {
    Text s;
    s << '[' << std::setprecision(17);
    bool first = true;
    for (const auto& value : list) {
        require(std::isfinite(value),"invalid nonfinite metric");
        if (!first) s << ',';
        first = false;
        s << value;
    }
    s << ']';
    return s.str();
}

using transaction::Lease;
using transaction::save_json;
using transaction::Staging;

std::string metadata(const Recipe& r,const RunOptions& options,const Path& plan_path) {
    require(options.binary_sha256.size()==64 &&
            options.binary_sha256.find_first_not_of("0123456789abcdef")==std::string::npos,
            "missing executable identity");
    return R"({"schema":"sprezzatura-workspace-v1","recipe":)" + r.requested
        + R"(,"base":)" + quote_json(r.base.string()) + R"(,"recipe_sha256":)" + quote_json(r.digest)
        + R"(,"plan_sha256":)" + quote_json(file_hash(plan_path))
        + R"(,"executable_sha256":)" + quote_json(options.binary_sha256) + "}";
}

Recipe recover(const RunOptions& options) {
    const auto path=options.output/"RUN.json";
    require(!fs::is_symlink(path),"invalid workspace metadata link");
    const auto manifest=read_json(path);
    const auto r=read_recipe(manifest.at("recipe"),manifest.at("base").str());
    const auto plan_path=options.output/"PLAN.json";
    require(manifest.dump()==parse_json(metadata(r,options,plan_path)).dump(),"input or executable identity changed");
    require(read_json(plan_path).dump()==parse_json(plan(r)).dump(),"plan changed");
    return r;
}

std::string identity(const Path& path, std::string_view step, std::string_view previous) {
    require(fs::is_directory(fs::symlink_status(path)) &&
        fs::is_directory(fs::symlink_status(path/"data")) && !fs::is_symlink(path/"receipt.json"),
        "invalid stage directory");
    const auto hash=file_hash(path/"receipt.json");
    require(fs::is_regular_file(fs::symlink_status(path/"COMMITTED")) &&
            read_json(path/"COMMITTED").str()==hash,"damaged receipt");
    auto receipt=read_json(path/"receipt.json");
    require(receipt.at("stage").str()==step && receipt.at("parent_sha256").str()==previous &&
            receipt.at("payload_sha256").str()==artifact_hash(path/"data"),"damaged or stale stage");
    return hash;
}

Observations saved_observations(const Path& dir) {
    return {load_array(dir/"target.npy"),load_array(dir/"weights.npy"),load_array(dir/"observed.npy")};
}

bool paged_grid(const Recipe& r);

// Rows built by the prepare stage for a resident solve later in the same invocation.
// The field stage would rebuild the same rows from the same recipe, mask and
// sources, which the stage loop confirms unchanged after each stage.
struct CarriedRows { std::string recipe; Constraints rows; };
thread_local std::optional<CarriedRows> carried_rows;
struct CarriedMesh { std::string recipe; Path obj_path; Mesh mesh; std::vector<Vec> normals; };
thread_local std::optional<CarriedMesh> carried_mesh;

std::string prepare(const Recipe& r,const Path& dir) {
    auto full_npy = [](const Source& s) {
        return s && s.key.empty() && s.lo.empty() && s.hi.empty() && !s.winding_shape[0] &&
               s.path.extension()==".npy" && fs::is_regular_file(s.path);
    };
    if (paged_grid(r) && !r.legacy && !r.map_shape &&
        (!r.reference || (full_npy(r.reference) && full_npy(r.reference_weight))) &&
        full_npy(r.target) && full_npy(r.weights) && full_npy(r.mask) &&
        (!r.fixed || full_npy(r.fixed))) {
        const auto grid = session_grid::stage_grid(dir,r.shape,r.target.path,r.weights.path,
                                                   r.mask.path,r.fixed.path,
                                                   r.reference.path,r.reference_weight.path);
        session_grid::prepare_grid_rows(dir/"problem.rows",r.shape,r.geometry,grid);
        return R"({"source":"prepared","observed":)" + std::to_string(grid.observed)
            + R"(,"stencil_rows":0})";
    }
    Array map_support;
    auto obs=observe(r,r.save_map_support()?&map_support:nullptr);
    // The stage loop confirms every source after this stage.
    auto c=constraints_for(r,obs.mask,&map_support,true);
    if (r.save_map_support()) save_array(dir/"map_support.npy",map_support,"|b1");
    if (r.persistent) prepare_rows(dir/"problem.rows",obs,r.geometry,c,r.resources.spill_rows);
    save_array(dir/"target.npy",obs.target);
    save_array(dir/"weights.npy",obs.weights);
    save_array(dir/"observed.npy",obs.mask,"|b1");
    std::string kind=r.target ? "prepared" : r.grad_mag ? "lasagna" : r.presence ? "presence" :
                       r.predictions.empty() ? "classical" : "winding-surface";
    const auto rows=c.indptr.data.empty() ? (c.nodes.shape.empty()?0:c.nodes.shape[0]) : c.indptr.data.size()-1;
    auto summary=R"({"source":)" + quote_json(kind) + R"(,"observed":)"
        + std::to_string(std::count(obs.mask.data.begin(),obs.mask.data.end(),1.0))
        + R"(,"stencil_rows":)" + std::to_string(rows) + "}";
    carried_rows.reset();
    if (!r.persistent && !paged_grid(r)) carried_rows=CarriedRows{r.digest,std::move(c)};
    return summary;
}

void check_grid(const Recipe& r, const Array& a) {
    require(a.shape.size()==3 && std::equal(a.shape.begin(),a.shape.end(),r.shape.begin()),"inconsistent grid");
}
std::string external_field(const Recipe& r,const Path& dir) {
    Array field,mask;
    Text result;
    result << std::setprecision(17);
    if (r.field) {
        field=r.field.read();
        check_grid(r,field);
        mask=r.mask ? r.mask.read() : Array{field.shape,std::vector<double>(field.data.size(),1.0)};
        result << R"({"method":"import","converged":null)";
    } else {
        std::vector<Tile> tiles;
        for (const auto& t:r.tiles) tiles.push_back({t.lo,t.field.read(),t.mask.read()});
        auto phase=r.phase_weights.read();
        MergeOptions settings{r.join,r.align_signs,r.coarse_sigma_mm,r.prior_geometry,
                              r.phase_weights ? &phase : nullptr};
        // Seam statistics and circular phase are defined in turns. The
        // published array and requested surface levels use raw field units.
        auto prior=r.prior.read();
        for (auto& t:tiles) for (double& x:t.field.data) x/=r.sheet_step;
        for (double& x:prior.data) x/=r.sheet_step;
        auto merged=merge_tiles(tiles,r.shape,r.geometry,prior,r.overlap,settings);
        for (auto& x:merged.field.data) x*=r.sheet_step;
        for (auto& x:merged.levels) x*=r.sheet_step;
        field=std::move(merged.field);
        mask=std::move(merged.mask);
        Json::List anchors;
        for (const auto& anchor:merged.anchors) anchors.emplace_back(anchor);
        result << R"({"method":"tile-merge","converged":null,"statistics_unit":"turns","signs":)" << numbers(merged.signs)
               << R"(,"anchors":)" << Json(std::move(anchors)).dump()
               << R"(,"pairs":)" << merged.pairs << R"(,"frustrated":)" << merged.frustrated
               << R"(,"components":)" << merged.components << R"(,"stored":)" << merged.stored
               << R"(,"worst_p95_abs_dW":)" << merged.worst_p95_abs_dW
               << R"(,"concentration":)" << merged.concentration << R"(,"levels":)" << numbers(merged.levels)
               << R"(,"affine":[)";
        for (std::size_t k=0;k<merged.affine.size();++k)
            result << (k?",":"") << numbers(merged.affine[k]);
        result << ']';
        if (merged.phase_offset) result << R"(,"phase_offset":)" << *merged.phase_offset;
    }
    check_grid(r,field);
    check_grid(r,mask);
    for (std::size_t i=0;i<field.data.size();++i)
        require(mask.data[i]==0 || (mask.data[i]==1 && std::isfinite(field.data[i])),"invalid observed field");
    save_array(dir/"field.npy",field);
    save_array(dir/"observed.npy",mask,"|b1");
    result << R"(,"observed":)" << std::count(mask.data.begin(),mask.data.end(),1.0) << '}';
    return result.str();
}

bool stop(const RunOptions& options) {
    return (options.stop && options.stop()) || fs::exists(options.output/"STOP");
}

wf::Problem problem(const Recipe& r,const RunOptions& options,std::size_t chunk=0) {
    const auto rows=options.output/"prepare/data/problem.rows";
    // AMG requires its resident matrix and hierarchy. Preserve that profile.
    auto p=chunk && r.solver.preconditioner!="amg"
        ? wf::Problem::load_paged_file(rows.c_str(),r.resources.spill_rows)
        : wf::Problem::load_file(rows.c_str(),r.resources.spill_rows);
    if (r.solver.preconditioner=="amg") p.use_amg();
    if (r.resources.block_size) p.partition(r.resources.block_size,r.resources.workers,r.resources.coarse_factor);
    return p;
}

// The native solver owns the cursor. Initial publication and resume use the
// same lease for the complete advance, including the final readback.
Solution advance(const Recipe& r,const RunOptions& o,std::string& generation,wf::PagedVector* pending) {
    auto p=problem(r,o);
    auto home=o.output/"state";
    const auto budget=o.iterations.value_or(r.solver.maxiter);
    require(budget<=wf::iteration_limit,"iteration limit exceeded");
    bool fresh=!fs::exists(fs::symlink_status(home));
    require(fresh || fs::is_directory(fs::symlink_status(home)),"invalid session path");
    wf::Session session(home.c_str(),fresh,false);
    std::size_t last=0;
    auto execute=[&](auto state,auto reload) {
        require(budget>=state.iterations,"cannot rewind committed cursor");
        last=state.iterations;
        if (fresh) session.publish(p,state);
        auto remaining=budget-last;
        state=p.advance_until(std::move(state),remaining,[&](const auto& step) {
            const auto checkpoint=stop(o);
            if (step.iterations!=last) events::progress("field",step.iterations,budget);
            if (step.iterations!=last && (p.block_size() || checkpoint || step.iterations%32==0)) {
                session.publish(p,step);
                last=step.iterations;
            }
            return checkpoint;
        });
        if (state.iterations!=last) {
            session.publish(p,state);
            events::progress("field",state.iterations,budget);
        }
        auto saved=reload();
        auto report=p.verify(saved);
        Solution answer;
        answer.iterations=saved.iterations;
        answer.converged=report.converged;
        if constexpr (std::is_same_v<decltype(saved.field),wf::PagedVector>) {
            if (pending) {
                *pending=std::move(saved.field);
                return answer;
            }
        }
        answer.field.shape.assign(r.shape.begin(),r.shape.end());
        answer.field.data.resize(p.nodes());
        for (std::size_t i=0;i<p.nodes();++i) answer.field.data[i]=saved.field[i];
        return answer;
    };
    if (r.resources.spill_rows)
        return execute(fresh?p.initial_paged():session.load_paged(p),
                       [&]{return session.load_paged(p,&generation);});
    return execute(fresh?p.initial():session.load(p),[&]{return session.load(p,&generation);});
}

Constraints saved_constraints(const Recipe& r,const Path& dir,const Array& mask,bool sources_confirmed=false) {
    if (!r.save_map_support()) return constraints_for(r,mask,nullptr,sources_confirmed);
    auto source_mask=load_array(dir/"map_support.npy");
    return constraints_for(r,mask,&source_mask,sources_confirmed);
}

bool paged_grid(const Recipe& r) {
    // Other constraint layouts still need the resident independent check.
    auto grid = [&](const Source& s) {
        return !s || (!r.legacy && s.key.empty() && s.lo.empty() && s.hi.empty() &&
                      !s.winding_shape[0] && s.path.extension()==".npy");
    };
    return r.persistent && r.resources.spill_rows && grid(r.fixed) && grid(r.reference) &&
           grid(r.reference_weight) && !r.pairs && !r.constraints && !r.lower && !r.afv &&
           !r.fibre_pairs && !r.qual && !r.initial && !r.winding_cuts && !r.solver.robust_delta && !r.solver.field_atol;
}

std::string solve_stage(const Recipe& r,const RunOptions& o,const Path& dir,bool& paused) {
    const auto prepared=o.output/"prepare/data";
    const bool paged=paged_grid(r);
    Observations obs;
    Constraints c;
    wf::PagedVector pending;
    if (!paged) {
        obs=saved_observations(prepared);
        // The stage loop confirms every source after this stage.
        if (carried_rows && carried_rows->recipe==r.digest) c=std::move(carried_rows->rows);
        else c=saved_constraints(r,prepared,obs.mask,true);
        carried_rows.reset();
    }
    std::string generation;
    if (!r.cuda_library.empty()) {
        const auto* lib=std::getenv("WF_CUDA_LIBRARY");
        require(lib && r.cuda_library==Path(lib) && file_hash(r.cuda_library)==r.inputs.at(r.cuda_library),
                "CUDA field library changed");
    }
    Solution solution;
    if (r.persistent) solution=advance(r,o,generation,paged ? &pending : nullptr);
    else if (r.solver.method=="schwarz") {
        auto solved=solve_schwarz(obs,r.geometry,r.solver,c,[&](std::size_t iteration,double residual) {
            events::progress("field",iteration,r.solver.maxiter,residual);
            return stop(o);
        });
        if (!solved) {
            paused=true;
            return "null";
        }
        solution=std::move(*solved);
    } else solution=solve(obs,r.geometry,r.solver,c);
    const auto check=paged ? session_grid::verify(prepared,dir,r.shape,r.geometry,r.solver,&pending,r.fixed.path,
                                                  r.reference.path,r.reference_weight.path)
                           : verify_field(obs,r.geometry,solution.field,r.solver,c);
    const bool ok=solution.converged && check.converged &&
                  (!r.legacy || check.rhs_norm>0 || check.residual==0);
    Text result;
    result << std::setprecision(17) << std::boolalpha
           << R"({"method":)" << quote_json(r.resources.block_size?"multiplicative-schwarz":r.solver.method)
           << R"(,"mode":)" << quote_json(r.persistent?"session":"resident")
           << R"(,"preconditioner":)" << quote_json(r.solver.preconditioner)
           << R"(,"device":)" << quote_json(r.solver.device)
           << R"(,"verification_rtol":)" << r.solver.rtol
          << R"(,"spill_rows":)" << std::boolalpha << r.resources.spill_rows
          << R"(,"dtype":)" << quote_json(r.solver.dtype)
           << R"(,"iterations":)" << solution.iterations << R"(,"converged":)" << ok
           << R"(,"maxiter":)" << o.iterations.value_or(r.solver.maxiter)
           << R"(,"solver_converged":)" << solution.converged
           << R"(,"verification_converged":)" << check.converged
           << R"(,"residual":)" << check.residual << R"(,"scale":)" << check.scale
           << R"(,"max_anchor_error":)" << check.max_anchor_error;
    if (r.persistent) result << R"(,"generation_sha256":)" << quote_json(generation);
    else {
        result << R"(,"profile":)" << quote_json(r.solver_profile)
               << R"(,"solver_reason":)" << quote_json(solution.reason);
        if (r.solver.method=="relations") {
            std::uint64_t total=0;
            for (auto n:solution.inner_history) total+=n;
            result << R"(,"iterations_unit":"outer","outer_iterations":)" << solution.iterations
                   << R"(,"inner_iterations":)" << solution.inner_iterations
                   << R"(,"total_inner_iterations":)" << total;
            if (solution.iterations<=4096) {
                result << R"(,"inner_history":[)";
                for (std::size_t i=0;i<solution.iterations;++i)
                    result << (i ? "," : "") << solution.inner_history[i];
                result << ']';
            } else if (ok) {
                // Bound the JSON receipt even at the maximum outer budget.
                Array counts{{solution.iterations},{}};
                for (auto n:solution.inner_history) counts.data.push_back(static_cast<double>(n));
                save_array(dir/"inner_history.npy",counts,"<i8");
                result << R"(,"inner_history_file":"inner_history.npy")";
            }
        }
        if (r.solver.method=="schwarz")
            result << R"(,"local_rtol":)" << solution.local_rtol;
    }
    if (std::isfinite(check.field_error_bound))
        result << R"(,"field_error_bound":)" << check.field_error_bound;
    if (!r.persistent && !solution.converged && !check.converged && !r.solver.field_atol &&
        r.solver.method=="pcg" && solution.iterations==r.solver.maxiter && check.max_anchor_error==0 &&
        check.residual>r.solver.rtol*check.scale)
        result << R"(,"reason":"iteration_limit")";
    result << '}';
    if (!ok) {
        if (!r.persistent || solution.converged)
            throw Failure("field failed convergence or independent verification: " + result.str());
        paused=true;
        return result.str();
    }
    if (paged) {
        session_grid::save_field(dir/"field.npy",r.shape,pending);
        fs::copy_file(prepared/"observed.npy",dir/"observed.npy");
    } else {
        save_array(dir/"field.npy",solution.field);
        save_array(dir/"observed.npy",obs.mask,"|b1");
    }
    return result.str();
}

std::string verify_solve(const Recipe& r,const RunOptions& o,const Path& dir,std::size_t chunk) {
    const auto stored_field=dir/"data/field.npy";
    std::string report;
    if (chunk) {
        report=verify_streamed(r,o.output,chunk);
    } else {
        const auto prepared=o.output/"prepare/data";
        Verification check;
        if (paged_grid(r)) {
            check=session_grid::verify(prepared,dir/"data",r.shape,r.geometry,r.solver,nullptr,r.fixed.path,
                                       r.reference.path,r.reference_weight.path);
        } else {
            auto obs=saved_observations(prepared);
            auto c=saved_constraints(r,prepared,obs.mask);
            auto field=load_array(stored_field);
            require(obs.mask.data==load_array(dir/"data/observed.npy").data,"support changed");
            check=verify_field(obs,r.geometry,field,r.solver,c);
        }
        require(check.converged && (!r.legacy || check.rhs_norm>0 || check.residual==0),
                "decoded field failed verification");
    }
    if (r.persistent) {
        auto p=problem(r,o,chunk);
        wf::Session stored((o.output/"state").c_str(),false,true);
        std::string hash;
        auto compare=[&](const auto& state) {
            require(p.verify(state).converged,"unconverged checkpoint");
            ArrayReader reader(stored_field);
            std::size_t n=0;
            const auto width=chunk ? chunk : std::min<std::size_t>(r.shape[2],8192);
            for (std::size_t z=0;z<r.shape[0];++z)
                for (std::size_t y=0;y<r.shape[1];++y)
                    for (std::size_t x=0;x<r.shape[2];x+=width) {
                        const auto line=reader.crop(Shape{z,y,x},Shape{z+1,y+1,std::min(x+width,r.shape[2])});
                        for (double value:line.data) {
                            require(n<p.nodes() && state.field[n]==value,"checkpoint mismatch");
                            ++n;
                        }
                    }
            require(n==p.nodes(),"wrong field size");
        };
        if (p.paged()) compare(stored.load_paged(p,&hash));
        else compare(stored.load(p,&hash));
        require(hash==read_json(dir/"receipt.json").at("result").at("generation_sha256").str(),
                "checkpoint generation changed");
    }
    return report;
}

std::string mesh_stage(const Recipe& r,const RunOptions& o,const Path& dir) {
    carried_mesh.reset();
    Mesh mesh;
    std::vector<Vec> mesh_normals;
    std::optional<std::size_t> excised;
    std::optional<SheetLockReport> lock_report;
    const auto& s=r.surface;
    const auto target_path = [&]() -> Path {
        if (!s.min_target_cosine) return {};
        return s.target ? s.target.path : (o.output/"prepare/data/target.npy");
    };
    const auto read_target = [&]() -> Array {
        if (!s.min_target_cosine) return {};
        return s.target ? s.target.read() : load_array(target_path());
    };
    const bool use_surface_nets = (s.extractor == "surface-nets") || s.sheet_lock;
    if (r.mesh) mesh=read_obj(r.mesh.path);
    else {
        if (!s.level) throw std::invalid_argument("missing surface level");
        const double level_val=*s.level;
        if (use_surface_nets) {
            const auto field_path = (r.field && s.slab_cells) ? r.field.path : (o.output/"field/data/field.npy");
            const auto mask_path = (r.field && s.slab_cells) ? r.mask.path : (o.output/"field/data/observed.npy");
            auto field = load_array(field_path);
            auto mask = mask_path.empty() ? Array{} : load_array(mask_path);
            if (s.jump_guard_turns>0 || s.min_target_cosine) {
                std::size_t cut=0;
                mask=guard_surface_cells(field,mask,r.geometry,s.jump_guard_turns*std::abs(r.sheet_step),
                                         read_target(),s.min_target_cosine,&cut);
                excised=cut;
            }
            SurfaceNetsOptions sn_opt;
            sn_opt.require_mask = !s.unmasked_guide;
            sn_opt.turn = s.turn;
            if (!s.surface_cuda.empty()) {
                require(file_hash(s.surface_cuda) == r.inputs.at(s.surface_cuda), "GPU surface library changed");
                sn_opt.cuda_surface = s.surface_cuda;
            }
            Array scaled_field;
            const Array* extract_ptr = &field;
            if (s.turn && std::abs(r.sheet_step - 1.0) > 1e-12) {
                scaled_field = field;
                for (double& x : scaled_field.data) x /= r.sheet_step;
                extract_ptr = &scaled_field;
            }
            auto extracted = extract_surface_nets(*extract_ptr, mask, r.geometry, level_val, sn_opt);
            mesh = std::move(extracted.mesh);
            mesh_normals = std::move(extracted.normals);
            if (s.sheet_lock && r.ct) {
                SheetEvidence ev;
                Array ct_resident;
                if (r.ct.key.empty() && r.ct.lo.empty()) {
                    ev.ct_path = r.ct.path;
                } else {
                    ct_resident = r.ct.read();
                    ev.ct = &ct_resident;
                }
                ev.ct_geometry = r.ct_geometry;
                auto sl_opt = s.sheet_lock_options;
                if (!s.surface_cuda.empty()) sl_opt.cuda_surface = s.surface_cuda;
                lock_report = lock_mesh_to_sheet(mesh, mesh_normals, field, r.geometry,
                                                 r.sheet_step, ev, sl_opt, s.turn,
                                                 s.level ? std::optional<double>(level_val) : std::nullopt);
            }
        } else if (s.slab_cells) {
            const auto field=r.field ? r.field.path : o.output/"field/data/field.npy";
            const auto mask=r.field ? r.mask.path : o.output/"field/data/observed.npy";
            const SlabGuardOptions guard{s.jump_guard_turns*std::abs(r.sheet_step),
                                         target_path(),s.min_target_cosine};
            std::size_t cut=0;
            mesh=extract_slabs(field,mask,r.geometry,level_val,s.slab_cells,
                               r.sheet_step,s.turn,guard,guard.active()?&cut:nullptr);
            if (guard.active()) excised=cut;
        } else {
            auto field=load_array(o.output/"field/data/field.npy");
            auto mask=load_array(o.output/"field/data/observed.npy");
            if (s.jump_guard_turns>0 || s.min_target_cosine) {
                std::size_t cut=0;
                mask=guard_surface_cells(field,mask,r.geometry,s.jump_guard_turns*std::abs(r.sheet_step),
                                         read_target(),s.min_target_cosine,&cut);
                excised=cut;
            }
            if (s.turn) {
                mesh=slabs::extract_turn_move(std::move(field),std::move(mask),r.geometry,
                                              r.sheet_step,level_val,*s.turn);
            } else {
                mesh=extract_mesh(field,mask,r.geometry,level_val);
            }
        }
    }
    detail::write_validated_obj(dir/"mesh.obj",mesh);
    Text extra;
    extra << std::setprecision(17);
    if (lock_report) {
        extra << R"(,"sheet_lock_shift_p95_um":)" << lock_report->shift_um_p95
              << R"(,"sheet_lock_max_delta_sheets":)" << lock_report->max_abs_delta_sheets;
    }
    const std::string summary = R"({"vertices":)" + std::to_string(mesh.vertices.size())
        + R"(,"faces":)" + std::to_string(mesh.faces.size())
        + (excised ? R"(,"excised_nodes":)" + std::to_string(*excised) : std::string())
        + extra.str() + "}";
    if (!detail::surface_address_constrained()) {
        carried_mesh = CarriedMesh{r.digest, o.output/"mesh/data/mesh.obj", std::move(mesh), std::move(mesh_normals)};
    }
    return summary;
}
std::string flatten_stage(const Recipe& r,const RunOptions& o,const Path& dir) {
    Mesh mesh;
    std::vector<Vec> mesh_normals;
    const auto mesh_obj_path = o.output/"mesh/data/mesh.obj";
    if (carried_mesh && carried_mesh->recipe==r.digest && carried_mesh->obj_path==mesh_obj_path) {
        mesh=std::move(carried_mesh->mesh);
        mesh_normals=std::move(carried_mesh->normals);
    } else {
        mesh=read_obj(mesh_obj_path);
    }
    carried_mesh.reset();
    Grid grid;
    const auto& s=r.surface;
    Text report;
    report << std::setprecision(17) << std::boolalpha << R"({"projection":)" << quote_json(s.flattening);
    if (s.flattening == "fibre-slim") {
        if (mesh_normals.size() != mesh.vertices.size()) {
            mesh_normals.assign(mesh.vertices.size(), {0.0, 0.0, 0.0});
            for (const auto& f : mesh.faces) {
                const Vec a{mesh.vertices[f[1]][0]-mesh.vertices[f[0]][0],
                            mesh.vertices[f[1]][1]-mesh.vertices[f[0]][1],
                            mesh.vertices[f[1]][2]-mesh.vertices[f[0]][2]};
                const Vec b{mesh.vertices[f[2]][0]-mesh.vertices[f[0]][0],
                            mesh.vertices[f[2]][1]-mesh.vertices[f[0]][1],
                            mesh.vertices[f[2]][2]-mesh.vertices[f[0]][2]};
                const Vec fn{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
                for (int k = 0; k < 3; ++k)
                    for (int d = 0; d < 3; ++d) mesh_normals[f[k]][d] += fn[d];
            }
            for (auto& n : mesh_normals) {
                const double len = std::hypot(n[0], n[1], n[2]);
                if (len > 1e-30) { n[0]/=len; n[1]/=len; n[2]/=len; }
                else n = {0.0, 0.0, 1.0};
            }
        }
        auto fa_opt = s.fibre_align_options;
        if (fa_opt.umbilicus.empty() && s.turn) fa_opt.umbilicus = s.turn->umbilicus;
        if (!s.cudss.empty()) {
            require(file_hash(s.cudss) == r.inputs.at(s.cudss), "cuDSS library changed");
            fa_opt.cudss = s.cudss;
        }
        if (!s.surface_cuda.empty()) {
            require(file_hash(s.surface_cuda) == r.inputs.at(s.surface_cuda), "GPU surface library changed");
            fa_opt.cuda_surface = s.surface_cuda;
            fa_opt.precision = s.surface_precision;
        }
        const auto metrics = flatten_fibre_aligned(mesh, mesh_normals, fa_opt);
        if (metrics.components > 1 || mesh_normals.size() != mesh.vertices.size()) {
            mesh_normals.assign(mesh.vertices.size(), {0.0, 0.0, 0.0});
            for (const auto& f : mesh.faces) {
                const Vec a{mesh.vertices[f[1]][0]-mesh.vertices[f[0]][0],
                            mesh.vertices[f[1]][1]-mesh.vertices[f[0]][1],
                            mesh.vertices[f[1]][2]-mesh.vertices[f[0]][2]};
                const Vec b{mesh.vertices[f[2]][0]-mesh.vertices[f[0]][0],
                            mesh.vertices[f[2]][1]-mesh.vertices[f[0]][1],
                            mesh.vertices[f[2]][2]-mesh.vertices[f[0]][2]};
                const Vec fn{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
                for (int k = 0; k < 3; ++k)
                    for (int d = 0; d < 3; ++d) mesh_normals[f[k]][d] += fn[d];
            }
            for (auto& n : mesh_normals) {
                const double len = std::hypot(n[0], n[1], n[2]);
                if (len > 1e-30) { n[0]/=len; n[1]/=len; n[2]/=len; }
                else n = {0.0, 0.0, 1.0};
            }
        }
        double pitch = s.pitch_um > 0 ? s.pitch_um : *std::min_element(r.ct_geometry.spacing.begin(),
                                                                        r.ct_geometry.spacing.end());
        grid = rasterize_smooth_grid(mesh, mesh_normals, pitch, 67'108'864,
                                     s.surface_cuda.empty() ? nullptr : &s.surface_cuda);
        if (s.sheet_lock && s.sheet_lock_options.pixel_lock && r.ct) {
            const auto field_path = (r.field && s.slab_cells) ? r.field.path : (o.output/"field/data/field.npy");
            auto field = load_array(field_path);
            SheetEvidence ev;
            Array ct_resident;
            if (r.ct.key.empty() && r.ct.lo.empty()) ev.ct_path = r.ct.path;
            else { ct_resident = r.ct.read(); ev.ct = &ct_resident; }
            ev.ct_geometry = r.ct_geometry;
            SheetLockReport px_report;
            refine_grid_to_sheet(grid, field, r.geometry, r.sheet_step, ev,
                                 s.sheet_lock_options, px_report, s.turn,
                                 s.level, pitch);
            report << R"(,"pixels_refined":)" << px_report.pixels_refined
                   << R"(,"pixel_shift_p95_um":)" << px_report.pixel_shift_um_p95;
        }
        detail::write_validated_obj(dir/"uv.obj",mesh);
        report << R"(,"components":)" << metrics.components
               << R"(,"iterations":)" << metrics.iterations
               << R"(,"flipped_faces":)" << metrics.flipped_faces
               << R"(,"used_poisson_seed":)" << metrics.used_poisson_seed
               << R"(,"stretch_p95":)" << metrics.stretch_p95
               << R"(,"ortho_error_deg_p95":)" << metrics.ortho_error_deg_p95
               << R"(,"aspect_error_p95":)" << metrics.aspect_error_p95
               << R"(,"frame_angle_deg_p95":)" << metrics.frame_angle_deg_p95
               << R"(,"converged":)" << metrics.converged;
    } else if (s.spiral) {
        grid=spiral_grid(mesh,*s.spiral);
        if (s.cut_tolerance>0) {
            if (!s.level || !s.turn) throw std::invalid_argument("missing turn recovery options");
            const double level_val=*s.level;
            const auto& turn_opts=*s.turn;
            const auto& spiral_opts=*s.spiral;
            mesh={};
            const auto field=r.field && s.slab_cells ? r.field.path : o.output/"field/data/field.npy";
            const auto mask=r.field && s.slab_cells ? r.mask.path : o.output/"field/data/observed.npy";
            const auto target_path = [&]() -> Path {
                if (!s.min_target_cosine) return {};
                return s.target ? s.target.path : (o.output/"prepare/data/target.npy");
            };
            std::size_t added=0;
            if (s.slab_cells) {
                const SlabGuardOptions guard{s.jump_guard_turns*std::abs(r.sheet_step),
                                             target_path(),s.min_target_cosine};
                added=recover_turn_neighbors(grid,field,mask,r.geometry,r.sheet_step,level_val,
                    turn_opts,spiral_opts,s.cut_tolerance,s.recover_head,s.recover_tail,s.slab_cells,guard);
            } else {
                const auto f=load_array(field);
                auto m=load_array(mask);
                if (s.jump_guard_turns>0 || s.min_target_cosine) {
                    const Array tgt=s.min_target_cosine ? (s.target ? s.target.read() : load_array(target_path())) : Array{};
                    m=guard_surface_cells(f,m,r.geometry,s.jump_guard_turns*std::abs(r.sheet_step),
                                          tgt,s.min_target_cosine);
                }
                added=recover_turn_neighbors(grid,f,m,r.geometry,r.sheet_step,level_val,
                    turn_opts,spiral_opts,s.cut_tolerance,s.recover_head,s.recover_tail);
            }
            report << R"(,"recovered_nodes":)" << added;
        }
    } else {
        std::optional<detail::ValidatedChart> chart_box;
        if (!s.surface_cuda.empty()) {
            require(file_hash(s.surface_cuda) == r.inputs.at(s.surface_cuda), "GPU surface library changed");
        }
        if (s.flattening=="slim" || s.flattening=="cuda-slim") {
            if (s.seed=="lscm") {
                if (!s.surface_cuda.empty()) seed_lscm_cuda(mesh, s.surface_cuda, s.surface_precision);
                else seed_lscm(mesh);
            }
            else if (s.seed=="existing") {
                if (!s.surface_cuda.empty()) (void)check_chart_cuda(mesh, s.surface_cuda, false);
                else (void)detail::check_chart_bounds(mesh,false);
            }
            else {
                auto disk=prepare_disk(mesh,s.seed);
                mesh=std::move(disk.mesh);
                save_array(dir/"parent.npy",{{disk.parent.size()},
                    std::vector<double>(disk.parent.begin(),disk.parent.end())},"<i8");
            }
            if (s.seed!="lscm") report << R"(,"seed":)" << quote_json(s.seed);
            const bool direct = s.flattening == "cuda-slim";
            const bool use_cudss = direct && !s.cudss.empty();
            const bool use_surf_cuda = !use_cudss && !s.surface_cuda.empty();
            if (direct) require(use_cudss || use_surf_cuda, "SLIM backend and library disagree");
            if (use_cudss)
                require(file_hash(s.cudss)==r.inputs.at(s.cudss),"cuDSS library changed");
            const auto metrics = use_cudss
                                     ? refine_cudss(mesh,s.iterations,s.rtol,s.cudss)
                                     : (use_surf_cuda
                                            ? refine_surface_cuda(mesh,s.iterations,s.rtol,s.surface_cuda,s.surface_precision)
                                            : refine_slim(mesh,s.iterations,s.rtol));
            report << R"(,"slim_backend":)" << quote_json(use_cudss ? "cudss" : (use_surf_cuda ? "surface-cuda" : "cpu"))
                   << R"(,"metric_pass":)" << metrics.metric_pass
                   << R"(,"accepted":)" << metrics.accepted
                   << R"(,"clipped":)" << metrics.clipped
                   << R"(,"backtracks":)" << metrics.backtracks;
            if (use_cudss) {
                const auto& digest = r.inputs.at(s.cudss);
                require(file_hash(s.cudss)==digest,"cuDSS library changed during refinement");
                report << R"(,"cudss_sha256":)" << quote_json(digest);
            }
            report << R"(,"iterations":)" << metrics.iterations << R"(,"energy":)" << metrics.final_energy
                   << R"(,"initial_energy":)" << metrics.initial_energy
                   << R"(,"converged":)" << metrics.converged;
            if (!s.surface_cuda.empty()) {
                (void)check_chart_cuda(mesh, s.surface_cuda, true);
                std::array<double,2> lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
                std::array<double,2> hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
                for (const auto& p : mesh.uv) {
                    lo[0] = std::min(lo[0], p[0]); lo[1] = std::min(lo[1], p[1]);
                    hi[0] = std::max(hi[0], p[0]); hi[1] = std::max(hi[1], p[1]);
                }
                chart_box = detail::ValidatedChart{lo, hi, true};
            } else {
                chart_box=detail::check_chart_bounds(mesh,true);
            }
        } else if (s.flattening!="existing") {
            if (!s.surface_cuda.empty()) {
                flatten_cuda(mesh, s.surface_cuda, s.surface_precision);
                std::array<double,2> lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
                std::array<double,2> hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
                for (const auto& p : mesh.uv) {
                    lo[0] = std::min(lo[0], p[0]); lo[1] = std::min(lo[1], p[1]);
                    hi[0] = std::max(hi[0], p[0]); hi[1] = std::max(hi[1], p[1]);
                }
                chart_box = detail::ValidatedChart{lo, hi, true};
            } else {
                chart_box=detail::flatten_validated(mesh,true);
            }
        } else {
            chart_box=detail::check_chart_bounds(mesh,true);
        }
        double pitch=s.pitch_um>0 ? s.pitch_um : *std::min_element(r.ct_geometry.spacing.begin(),
                                                                  r.ct_geometry.spacing.end());
        grid=s.width ? detail::rasterize_validated(mesh,*chart_box,s.width,s.height)
                     : detail::rasterize_validated(mesh,*chart_box,pitch);
        detail::write_validated_obj(dir/"uv.obj",mesh);
    }
    save_array(dir/"xyz.npy",grid.xyz);
    save_array(dir/"normals.npy",grid.normals);
    save_array(dir/"mask.npy",grid.mask,"|b1");
    report << R"(,"shape":)" << numbers(grid.mask.shape) << R"(,"covered":)"
           << std::count(grid.mask.data.begin(),grid.mask.data.end(),1.0) << '}';
    return report.str();
}

std::string render_stage(const Recipe& r,const RunOptions& o,const Path& dir) {
    auto base=o.output/"flatten/data";
    auto grid = r.tifxyz ? read_tifxyz(r.tifxyz.path) :
        Grid{load_array(base/"xyz.npy"),load_array(base/"normals.npy"),load_array(base/"mask.npy")};
    std::optional<std::size_t> cleared;
    if (r.surface.max_sheet_fraction>0) {
        const bool imported=r.field && r.surface.slab_cells;
        const auto field=imported ? r.field.path : o.output/"field/data/field.npy";
        const auto mask=imported ? r.mask.path : o.output/"field/data/observed.npy";
        if (r.surface.slab_cells)
            cleared=clear_render_offsets(grid,field,mask,r.geometry,r.sheet_step,r.surface.offsets_um,
                                         r.surface.max_sheet_fraction,r.surface.slab_cells);
        else
            cleared=clear_render_offsets(grid,load_array(field),mask.empty()?Array{}:load_array(mask),
                                         r.geometry,r.sheet_step,r.surface.offsets_um,r.surface.max_sheet_fraction);
    }
    auto target=dir/"tifxyz";
    if (r.ct.key.empty() && r.ct.lo.empty())
        export_tifxyz(target,grid,r.ct_geometry,r.ct.path,r.surface.offsets_um,r.surface.tiff_compression_level);
    else export_tifxyz(target,grid,r.ct_geometry,r.ct.read(),r.surface.offsets_um,r.surface.tiff_compression_level);
    verify_tifxyz(target);
    return R"({"offsets_um":)" + numbers(r.surface.offsets_um) + R"(,"shape":)" + numbers(grid.mask.shape)
        + (cleared ? R"(,"cleared_pixels":)" + std::to_string(*cleared) : std::string()) + "}";
}

std::string process(const Recipe& r,const RunOptions& o,bool read_only,std::size_t chunk=0) {
    std::string streamed;
    if (chunk && (!read_only || !r.needs_solve() || chunk>65536))
        throw VerificationRefused("streamed verification needs a solved grid and chunk in 1..65536");
    auto list=stages(r);
    struct ResetCarried {
        ResetCarried() { carried_rows.reset(); carried_mesh.reset(); }
        ResetCarried(const ResetCarried&) = delete;
        ResetCarried& operator=(const ResetCarried&) = delete;
        ~ResetCarried() { carried_rows.reset(); carried_mesh.reset(); }
    } reset_carried; // rows/meshes never pass from one invocation to the next
    auto parent=file_hash(o.output/"RUN.json");
    std::string latest,summary="null",status="COMPLETE",reason="finished";
    std::optional<std::size_t> cursor;
    // Validate a contiguous history before creating anything. A gap must
    // never be silently repaired, even when it would reproduce the old bytes.
    bool gap=false;
    for (const auto& name:list) {
        const bool present=fs::exists(fs::symlink_status(o.output/name));
        require(!gap || !present,"stage present without its predecessor");
        gap=!present;
    }
    const auto state=o.output/"state";
    const auto has_state=fs::exists(fs::symlink_status(state));
    if (has_state)
        require(r.persistent && fs::is_directory(fs::symlink_status(state)) &&
                fs::is_directory(fs::symlink_status(o.output/"prepare")),"orphan checkpoint");
    const auto limit=std::find(list.begin(),list.end(),o.until);
    for (auto it=list.begin();it!=list.end();++it) {
        const auto& name=*it;
        auto dir=o.output/name;
        const bool present=fs::exists(fs::symlink_status(dir));
        if (!present) {
            const bool stopped=!read_only && stop(o);
            if (read_only || stopped || it>limit) {
                if (name=="field" && has_state) {
                    auto p=problem(r,o,chunk);
                    wf::Session stored(state.c_str(),false,true);
                    const auto verify_cursor=[&](const auto& saved) {
                        (void)p.verify(saved);
                        cursor=saved.iterations;
                    };
                    if (p.paged()) verify_cursor(stored.load_paged(p));
                    else verify_cursor(stored.load(p));
                }
                status="PAUSED";
                reason=read_only?"incomplete":stopped?"stop":"stage_limit";
                break;
            }
            require(fs::space(o.output).available >= r.resources.reserve_bytes,"disk reserve reached");
            Staging txn(o.output);
            auto data=txn.path()/"data";
            fs::create_directory(data);
            bool paused=false;
            events::Stage watched(name);
            if (name=="prepare") summary=prepare(r,data);
            else if (name=="field") summary=r.needs_solve() ? solve_stage(r,o,data,paused) : external_field(r,data);
            else if (name=="mesh") summary=mesh_stage(r,o,data);
            else if (name=="flatten") summary=flatten_stage(r,o,data);
            else if (name=="render") summary=render_stage(r,o,data);
            if (paused) {
                if (r.persistent) cursor=parse_json(summary).at("iterations").size_value();
                reason=!r.persistent || stop(o)?"stop":"iteration_limit";
                events::log_warn("pipeline." + name, "stage paused reason=" + reason,
                                 summary != "null" ? summary : std::string{});
                watched.done("paused");
                status="PAUSED";
                break;
            }
            if (name=="prepare" || name=="render" || name=="field" || r.mesh || r.surface.slab_cells) confirm_sources(r);
            require(fs::space(o.output).available >= r.resources.reserve_bytes,"disk reserve reached");
            auto receipt=R"({"stage":)" + quote_json(name) + R"(,"parent_sha256":)" + quote_json(parent)
                + R"(,"payload_sha256":)" + quote_json(artifact_hash(data)) + R"(,"result":)" + summary + "}";
            save_json(txn.path()/"receipt.json",receipt);
            save_json(txn.path()/"COMMITTED",quote_json(file_hash(txn.path()/"receipt.json")));
            if (name=="field" && !r.persistent && stop(o)) {
                events::log_warn("pipeline.field", "stage paused reason=stop", summary);
                watched.done("paused");
                status="PAUSED";
                reason="stop";
                break;
            }
            txn.publish(dir);
            events::log_info("pipeline." + name, "stage committed", summary);
            watched.done();
        }
        parent=identity(dir,name,parent);
        if (present) {
            if (name=="field" && r.needs_solve()) streamed=verify_solve(r,o,dir,chunk);
            if (name=="render") verify_tifxyz(dir/"data/tifxyz");
            summary=read_json(dir/"receipt.json").at("result").dump();
            if (!read_only) events::log_debug("pipeline." + name, "reusing committed stage", summary);
        }
        latest=name;
    }
    return R"({"status":)" + quote_json(status) + R"(,"last_stage":)" + quote_json(latest)
        + R"(,"reason":)" + quote_json(reason) + R"(,"result":)" + summary
        + (cursor ? R"(,"session_cursor":{"iterations":)" + std::to_string(*cursor)
                    + R"(,"default_iterations":)" + std::to_string(r.solver.maxiter) + "}" : "")
        + (streamed.empty()?std::string{}:R"(,"streamed":)"+parse_json(streamed).dump())
        + R"(,"physical_review":"unassessed","receipt_sha256":)" + quote_json(parent) + "}";
}

void validate_request(const Recipe& r,const RunOptions& o) {
    require(!o.keep_sweeps,"sweep retention requires scroll solve or scroll run");
    const auto selected=stages(r);
    if (!o.until.empty())
        require(std::find(selected.begin(),selected.end(),o.until)!=selected.end(),"stage is not in selected route");
    if (o.iterations) require(r.persistent && *o.iterations<=wf::iteration_limit,
                              "absolute iteration budget requires CPU session");
}
} // namespace

std::string plan(const Recipe& r) {
    Text s;
    s << R"({"status":"PLANNED","recipe_sha256":)" << quote_json(r.digest)
      << R"(,"shape_zyx":)" << numbers(r.shape) << R"(,"frame":)" << quote_json(r.frame)
      << R"(,"inputs":)" << r.inputs.size() << R"(,"stages":[)";
    bool first=true;
    for (const auto& step:stages(r)) {
        if (!first) s << ',';
        first=false;
        s << quote_json(step);
    }
    s << R"(],"solver":)";
    if (r.needs_solve()) {
        s << R"({"mode":)" << quote_json(r.persistent?"session":"resident")
          << R"(,"device":)" << quote_json(r.solver.device)
          << R"(,"rtol":)" << std::setprecision(17) << (r.persistent?wf::tolerance:r.solver.rtol)
          << R"(,"verification_rtol":)" << r.solver.rtol
          << R"(,"spill_rows":)" << std::boolalpha << r.resources.spill_rows
          << R"(,"dtype":)" << quote_json(r.solver.dtype)
          << R"(,"method":)" << quote_json(r.resources.block_size?"multiplicative-schwarz":r.solver.method)
          << R"(,"preconditioner":)" << quote_json(r.solver.preconditioner)
          << R"(,"maxiter":)" << r.solver.maxiter;
        if (!r.persistent) s << R"(,"profile":)" << quote_json(r.solver_profile);
        if (r.solver.field_atol) s << R"(,"field_atol":)" << r.solver.field_atol;
        if (r.solver.method=="relations")
            s << R"(,"outer_iterations":)" << r.solver.outer_iterations
              << R"(,"robust_delta":)" << r.solver.robust_delta;
        if (r.solver.method=="schwarz")
            s << R"(,"chunk":)" << r.solver.chunk << R"(,"halo":)" << r.solver.halo
              << R"(,"local_rtol":)" << r.solver.local_rtol << R"(,"local_maxiter":)" << r.solver.local_maxiter
              << R"(,"coarse_factor":)" << r.solver.coarse_factor
              << R"(,"coarse_kind":)" << quote_json(r.solver.coarse_kind)
              << R"(,"direct_coarse_limit":)" << r.solver.direct_coarse_limit
              << R"(,"restricted":)" << r.solver.restricted << R"(,"reuse_local":)" << r.solver.reuse_local;
        s << '}';
    } else s << "null";
    s << R"(,"physical_review":"unassessed"})";
    return s.str();
}

void initialize_workspace(const Recipe& r,const RunOptions& o) {
    validate_request(r,o);
    require(!o.output.empty() && o.output.has_filename(),"choose a new workflow directory");
    const auto output=fs::weakly_canonical(o.output);
    for (const auto& [path,hash]:r.inputs) {
        auto rel=output.lexically_relative(path);
        require(rel.empty() || *rel.begin()=="..","output inside an input");
    }
    require(!fs::exists(fs::symlink_status(o.output)),"workflow exists, use resume");
    Staging txn(output.parent_path());
    save_json(txn.path()/"PLAN.json",plan(r));
    save_json(txn.path()/"RUN.json",metadata(r,o,txn.path()/"PLAN.json"));
    txn.publish(output);
}

std::string run_initialized(const Recipe& r,const RunOptions& o) {
    const auto output=fs::weakly_canonical(o.output);
    Lease lease(output,false);
    return process(r,o,false);
}

std::string run(const Recipe& r,const RunOptions& o) {
    initialize_workspace(r,o);
    return run_initialized(r,o);
}
// The provider writes only into the new private staging directory. The
// generated recipe must be consumable offline before it becomes visible.
Json prepare_predictions(const Path&,const Path&,const Path&,const std::string&,
                         const std::string&,const RunOptions&,const Path&);
std::string infer(const Path& config,const Path& provider,const Path& checkpoint,
                  const std::string& model,const std::string& device,const RunOptions& o) {
    require(!o.keep_sweeps,"inference has no sweep retention");
    require(o.output.has_filename() && o.output.filename()!="." && o.output.filename()!=".." &&
            !fs::exists(fs::symlink_status(o.output)),"choose a new prediction directory");
    const auto out=fs::canonical(fs::absolute(o.output).parent_path())/o.output.filename();
    events::Stage watched("infer");
    events::log_info("infer", "starting single-volume inference",
                     R"({"model":)" + quote_json(model) + R"(,"device":)" + quote_json(device) +
                     R"(,"output":)" + quote_json(out.string()) + "}");
    Staging txn(out.parent_path());
    auto request=prepare_predictions(config,provider,checkpoint,model,device,o,txn.path());
    const auto r=read_recipe(request,txn.path());
    Array map_support;
    auto obs=observe(r,r.save_map_support()?&map_support:nullptr);
    (void)constraints_for(r,obs.mask,&map_support);
    confirm_sources(r);
    save_json(txn.path()/"recipe.json",request.dump());
    require(!o.stop || !o.stop(),"inference interrupted");
    txn.publish(out);
    events::log_info("infer", "single-volume inference complete",
                     R"({"model":)" + quote_json(model) + R"(,"recipe":)" +
                     quote_json((out/"recipe.json").string()) + "}");
    watched.done("ok");
    return R"({"status":"PREDICTED","recipe":)"+quote_json((out/"recipe.json").string())+
           R"(,"model":)"+quote_json(model)+"}";
}

std::string resume(const RunOptions& o) {
    Lease lease(o.output,false);
    auto r=recover(o);
    validate_request(r,o);
    // A stage killed before publication leaves only a hidden staging copy.
    if (const auto n=transaction::remove_stale(o.output,".flow-"))
        events::warning("stale_staging","removed "+std::to_string(n)+" unpublished stage copies");
    return process(r,o,false);
}
std::string verify(const RunOptions& o,std::size_t chunk) {
    require(!o.keep_sweeps,"verification has no sweep retention");
    Lease lease(o.output,true);
    auto r=recover(o);
    return process(r,o,true,chunk);
}
std::string status(const Path& output) {
    Lease lease(output,true);
    auto hash=file_hash(output/"RUN.json");
    require(read_json(output/"RUN.json").at("plan_sha256").str()==file_hash(output/"PLAN.json"),"plan changed");
    const auto p=read_json(output/"PLAN.json");
    std::string last;
    bool missing=false;
    for (const auto& stage:p.at("stages").array()) {
        auto name=stage.str();
        require(name=="prepare" || name=="field" || name=="mesh" || name=="flatten" || name=="render",
                "unknown stage");
        if (fs::exists(fs::symlink_status(output/name))) {
            require(!missing,"incomplete stage history");
            hash=identity(output/name,name,hash);
            last=name;
        } else missing=true;
    }
    return R"({"status":)" + quote_json(missing?"PAUSED":"COMPLETE")
          + R"(,"last_stage":)" + quote_json(last)
          + R"(,"physical_review":"unassessed","numerical_recheck":false,"receipt_sha256":)" + quote_json(hash) + "}";
}
} // namespace wf::flow
