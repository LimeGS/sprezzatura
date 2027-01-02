#include "wf/prepare_grid.hpp"
#include "wf/events.hpp"
#include "wf/arrays.hpp"
#include "qual_pages.hpp"
#include "fibre_pair_pages.hpp"
#include "afv_recipe.hpp"
#include "sweep_archive.hpp"
#include "wf/winding_import.hpp"
#include "wf/session.hpp"
#include "arrays_detail.hpp"
#include "prepare_detail.hpp"
#include "winding_cut.hpp"
#include "stream_devices.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Object=Json::Object;
using Index=std::size_t;
constexpr Index edge=64;

void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(std::string("scroll prepare: ")+message);
}

void keys(const Json& obj,std::initializer_list<std::string_view> allowed) {
    for (const auto& [name,value]:obj.object())
        if (std::find(allowed.begin(),allowed.end(),name)==allowed.end())
            throw std::invalid_argument("unsupported preparation input: "+name);
}

template<class T> Json number(T value) {
    char buf[64];
    auto [end,ec]=std::to_chars(buf,buf+sizeof buf,value);
    check(ec==std::errc{} && std::isfinite(value),"invalid number");
    return Json(Json::Number{std::string(buf,end)});
}

bool inside(const Path& path,const Path& base) {
    const auto rel=path.lexically_relative(base);
    return !rel.empty() && *rel.begin()!="..";
}

bool present(const Path& path) { return fs::exists(fs::symlink_status(path)); }

Json pin(const Path& path,const std::string& hash) {
    return Json(Object{{"path",Json(path.string())},{"sha256",Json(hash)}});
}

struct Region {
    Shape start{},extent{},lo{},hi{},local{};
    Index count=1;
    Region(Shape at,Shape shape,Index halo):start(at) {
        for (Index i=0;i<3;++i) {
            extent[i]=std::min(edge,shape[i]-start[i]);
            lo[i]=start[i]-std::min(halo,start[i]);
            hi[i]=std::min(shape[i],start[i]+extent[i]+halo);
            local[i]=start[i]-lo[i];
            count*=extent[i];
        }
    }
};

// Stream overlapping boxes in strict ZYX order. Keep at most 65536 rows
// per active tile. Reduced tiles carry a ninth value for the stored feather.
struct Cached {
    Path data;
    Shape lo,hi,shape;
    bool reduced;

    Index width() const { return reduced ? 9 : 8; }
    Array read(Shape from,Shape until) const {
        arrays::Dims a,b;
        for (Index d=0;d<3;++d) {
            a.push_back(from[d]-lo[d]);
            b.push_back(until[d]-lo[d]);
        }
        a.push_back(0);
        b.push_back(width());
        return load_crop(data,a,b);
    }
    double weight(Shape at,const double* row) const {
        return reduced ? row[8] : prep::feather(at,shape,lo);
    }
};

template<class Visit>
void region_rows(Shape lo,Shape hi,Visit visit) {
    Index capacity=65536;
    Shape step{};
    for (int d=2;d>=0;--d) {
        step[d]=std::min(capacity,hi[d]-lo[d]);
        capacity/=step[d];
    }
    for (Index z=lo[0];z<hi[0];z+=step[0])
        for (Index y=lo[1];y<hi[1];y+=step[1])
            for (Index x=lo[2];x<hi[2];x+=step[2]) {
                Shape first{z,y,x},end{};
                for (int d=0;d<3;++d) end[d]=std::min(hi[d],first[d]+step[d]);
                visit(first,end);
            }
}

template<class Visit>
void pixels(Shape lo,Shape hi,Visit visit) {
    Index i=0;
    for (Index z=lo[0];z<hi[0];++z)
        for (Index y=lo[1];y<hi[1];++y)
            for (Index x=lo[2];x<hi[2];++x,++i) visit(Shape{z,y,x},i);
}

double agreement(const Cached& a,const Cached& b,bool robust) {
    Shape lo{},hi{};
    for (Index d=0;d<3;++d) {
        lo[d]=std::max(a.lo[d],b.lo[d]);
        hi[d]=std::min(a.hi[d],b.hi[d]);
        if (hi[d]<=lo[d]+1) return 0;
    }
    prep::Moments moments;
    for (int pass=0;pass<2;++pass) {
        region_rows(lo,hi,[&](Shape start,Shape end) {
            const auto left=a.read(start,end),right=b.read(start,end);
            pixels(start,end,[&](Shape at,Index i) {
                const auto* u=left.data.data()+i*a.width();
                const auto* v=right.data.data()+i*b.width();
                double w=a.weight(at,u)*b.weight(at,v)*u[3]*v[3];
                if (robust) w*=prep::robust_weight(u[3],v[3]);
                if (!(w>0)) return;
                if (pass) moments.covariance(u[7],v[7],w);
                else {
                    prep::Record r,s;
                    std::copy_n(u,8,r.data());
                    std::copy_n(v,8,s.data());
                    moments.add(r,s,w);
                }
            });
        });
        if (!pass && !moments.centre()) return 0;
    }
    return moments.score();
}

prep::Records blend(const std::vector<Cached>& tiles,const std::vector<int>& signs,
                    const std::vector<Index>& candidates,const Region& box, bool confidence_weights) {
    prep::Records result(box.count);
    for (Index i:candidates) {
        const auto& t=tiles[i];
        Shape lo{},hi{};
        bool overlap=true;
        for (Index d=0;d<3;++d) {
            lo[d]=std::max(t.lo[d],box.start[d]);
            hi[d]=std::min(t.hi[d],box.start[d]+box.extent[d]);
            overlap=overlap && hi[d]>lo[d];
        }
        if (!overlap) continue;
        region_rows(lo,hi,[&](Shape start,Shape end) {
            const auto block=t.read(start,end);
            pixels(start,end,[&](Shape at,Index j) {
                const auto* a=block.data.data()+j*t.width();
                auto& r=result[((at[0]-box.start[0])*box.extent[1]+at[1]-box.start[1])
                               *box.extent[2]+at[2]-box.start[2]];
                const double p=a[3], w=t.weight(at,a);
                const double projection=std::max(0.,a[4]*a[0]+a[5]*a[1]+a[6]*a[2]);
                for (Index d=0;d<3;++d)
                    r[d]+=signs[i]*w*((1-p)*a[d+4]+p*projection*a[d]);
                r[3]+=w*p;
                r[4]+=w;
                if (confidence_weights) r[5]+=w*std::hypot(a[4],a[5],a[6]);
            });
        });
    }
    for (const auto& value:result) check(value[4]>1.e-12,"winding tiles leave a gap");
    return result;
}

struct Plan {
    Shape shape{};
    Geometry geo;
    Index count=1,blocks=1;
    double step=1,cut=0;
    int sign=0;
    bool presence=false,confidence_weights=false,robust_sync=false,fast_fsync=false;
    double unobserved_weight=1.e-3f;
    Index inpaint_target_passes=0;
    Path ct_pitch_path;
    Geometry ct_pitch_geo{};
    CtPitchOptions ct_pitch_options{};
    bool ct_pitch_has_grid=false;
    bool use_prob_peaks=false;
    ProbPeaksOptions prob_peaks_options{};
    Path source,validity,normal,phase,winding_embedding,winding_feather,fibre_pairs_path;
    std::unique_ptr<ArrayReader> source_reader,validity_reader,normal_reader,phase_reader;
    Recipe fibre_settings;
    std::map<Path,std::string> terms;
    Object solve;
    Json manifest;
    std::vector<Predictions> blobs;
    std::vector<Cached> tiles;
    std::map<Shape,std::vector<Index>> by_block;

    void index_tiles() {
        // Preserve manifest order in each bucket for identical sums. Avoid
        // scanning every signed tile for every block of a whole scroll.
        const auto available=host::inspect().available;
        Index remaining=std::min<std::uint64_t>(8U<<20,available/16/128);
        if (available==std::numeric_limits<std::uint64_t>::max()) remaining=0;
        for (Index i=0;i<tiles.size();++i) {
            const auto& t=tiles[i];
            for (Index z=t.lo[0]/edge; z<=(t.hi[0]-1)/edge; ++z)
                for (Index y=t.lo[1]/edge; y<=(t.hi[1]-1)/edge; ++y)
                    for (Index x=t.lo[2]/edge; x<=(t.hi[2]-1)/edge; ++x) {
                        if (!remaining) {
                            by_block.clear();
                            return;
                        }
                        --remaining;
                        by_block[{z,y,x}].push_back(i);
                    }
        }
    }
    std::vector<int> signs;

    Plan(const Path& file,const Path& root,const std::string& binary) {
        check(!inside(file,root) && binary.size()==64 &&
              binary.find_first_not_of("0123456789abcdef")==std::string::npos,
              "invalid source location or binary identity");
        terms[file]=file_hash(file);
        const auto j=read_json(file);
        keys(j,{"schema","frame","calibration","sheet_step","grid","solver",
                "ct","threshold","winding","winding_manifest","winding_confidence_weights","winding_robust_sync","fast_fsync","unobserved_weight","inpaint_target_passes","ct_pitch","prob_peaks","presence","fixed","initial","pairs","pair_weight",
                "reference","reference_weight","constraints","fibres"});
        for (auto field:{"schema","frame","calibration","sheet_step","grid"})
            solve[field]=j.at(field);
        step=j.at("sheet_step").number();
        check(step>0 && j.at("schema").str()=="sprezzatura-native-v1","invalid schema or sheet step");
        for (auto name:{"frame","calibration"})
            check(j.at(name).str().find_first_not_of(" \t\r\n")!=std::string::npos,
                  "frame and calibration required");
        const auto& g=j.at("grid");
        keys(g,{"shape_zyx","origin_xyz","spacing_xyz"});
        for (auto k:{"shape_zyx","origin_xyz","spacing_xyz"})
            check(g.at(k).array().size()==3,"expected three grid dimensions");
        for (Index i=0;i<3;++i) {
            shape[i]=g.at("shape_zyx").array()[i].size_value();
            geo.origin[i]=g.at("origin_xyz").array()[i].number();
            geo.spacing[i]=g.at("spacing_xyz").array()[i].number();
            check(shape[i]>=2 && shape[i]<=INT64_MAX/64/count && geo.spacing[i]>0,
                  "invalid grid dimensions or spacing");
            count*=shape[i];
            blocks*=(shape[i]+edge-1)/edge;
        }
        Object paths;
        auto input=[&](const Json& parent,const std::string& key,bool grid=true,bool vector=false) {
            const auto& spec=parent.at(key);
            check_afv_path(key,spec);
            if (!spec.is_string()) keys(spec,{"path","sha256"});
            const auto& name=(spec.is_string()?spec:spec.at("path")).str();
            check(!name.empty() && name.find('\0')==std::string::npos,"invalid input path");
            const auto path=fs::canonical(file.parent_path()/name);
            check(!inside(root,path) && !inside(path,root),"inputs and output must be disjoint");
            if (grid) {
                arrays::Dims dims(shape.begin(),shape.end());
                if (vector) dims.push_back(3);
                check(array_shape(path)==dims,"expected aligned input grid");
            }
            if (!terms.contains(path)) terms[path]=artifact_hash(path);
            const auto& digest=terms.at(path);
            check(spec.is_string() || !spec.has("sha256") || digest==spec.at("sha256").str(),
                  "source checksum mismatch");
            paths[key]=pin(path,digest);
            return path;
        };
        if (j.has("fibres") && j.at("fibres").has("afv")) {
            check(!j.has("constraints"),"choose explicit stencils or AFV fibres");
            const auto& f=j.at("fibres");
            keys(f,{"afv","geometry","source","weight","profile","max_pairs","lags_um","long_weight",
                    "winding_cuts","cut_phase_turns","cut_min_cosine"});
            parse_afv_terms(f,fibre_settings);
            fibre_settings.shape=shape;
            fibre_settings.geometry=geo;
            fibre_settings.afv.path=input(f,"afv",false);
            auto fibres=f.object();
            fibres["afv"]=paths.at("afv");
            if (f.has("geometry")) {
                fibre_settings.afv_geometry.path=input(f,"geometry",false);
                fibres["geometry"]=paths.at("geometry");
            }
            // Check calibration before publishing the resumable records file.
            afv_detail::checkpointed(fibre_settings.afv.path);
            auto db=afv_detail::open_database(fibre_settings.afv.path);
            afv_detail::calibration(afv_detail::header(db.get()),
                                    {fibre_settings.afv_geometry.path,fibre_settings.afv_source});
            solve["fibres"]=Json(std::move(fibres));
        } else if (j.has("fibres") && !j.at("fibres").has("fibre_pairs")) {
            check(!j.has("constraints"),"choose explicit stencils or Qual fibres");
            const auto& f=j.at("fibres");
            keys(f,{"qual","layout","weight","downsample","support"});
            const auto factor=f.has("downsample") ? f.at("downsample").size_value() : 2;
            check(factor==2 || factor==4,"expected Qual downsample 2 or 4");
            check(disk::qual_supported(shape,static_cast<int>(factor)),"grid outside Qual tracing limits");
            const auto layout=f.has("layout") ? f.at("layout").str() : "2ZYX";
            check(layout=="2ZYX" || layout=="ZYX2","invalid Qual layout");
            check(!f.has("weight") || f.at("weight").number()>0,"expected positive Qual weight");
            auto fibres=f.object();
            arrays::Dims expected(shape.begin(),shape.end());
            expected.insert(layout=="2ZYX" ? expected.begin() : expected.end(),2);
            check(array_shape(input(f,"qual",false))==expected,"Qual probability shape mismatch");
            fibres["qual"]=paths.at("qual");
            if (f.has("support")) {
                const auto mask=input(f,"support");
                check(load_crop(mask,Shape{},Shape{1,1,1}).dtype.ends_with("b1"),
                      "expected boolean Qual support");
                fibres["support"]=paths.at("support");
            }
            solve["fibres"]=Json(std::move(fibres));
        }
        check(j.has("ct")+j.has("presence")+j.has("winding")+j.has("winding_manifest")==1 &&
              (!j.has("threshold") || j.has("ct")),"select one preparation route");
        if (j.has("ct")) {
            source=input(j,"ct");
            source_reader=std::make_unique<ArrayReader>(source);
            cut=j.has("threshold") ? j.at("threshold").number() : otsu();
        } else if (j.has("presence")) {
            const auto& p=j.at("presence");
            keys(p,{"probability","validity"});
            source=input(p,"probability");
            source_reader=std::make_unique<ArrayReader>(source);
            if (p.has("validity")) {
                validity=input(p,"validity");
                validity_reader=std::make_unique<ArrayReader>(validity);
            }
            presence=true;
            cut=std::nextafter(0.5,0.);
        } else if (j.has("winding_manifest")) {
            source=input(j,"winding_manifest",false);
            Recipe metadata;
            metadata.frame=j.at("frame").str();
            metadata.shape=shape;
            metadata.geometry=geo;
            index_winding(metadata,source);
            // The alignment receipt stores one JSON sign per tile. Keep it
            // below the parser object budget. Only global signed pages can
            // skip the bounded pairwise alignment graph.
            if (metadata.predictions.size()>65536)
                check(metadata.predictions.size()<=450000 && metadata.predictions.front().sign &&
                      read_json(source).at("schema").str()=="winding-tiles-paged-v1",
                      "too many winding tiles for this manifest");
            blobs=std::move(metadata.predictions);
            for (const auto& [path,digest]:metadata.inputs) {
                check(!inside(path,root),"tile inside output workspace");
                if (terms.contains(path)) check(terms.at(path)==digest,"changed tile digest");
                terms[path]=digest;
            }
            sign=prep::mosaic;
        } else {
            const auto& w=j.at("winding");
            keys(w,{"probability","normal","phase","sign","embedding","feather","confidence_weights"});
            source=input(w,"probability");
            normal=input(w,"normal",true,true);
            phase=input(w,"phase");
            source_reader=std::make_unique<ArrayReader>(source);
            normal_reader=std::make_unique<ArrayReader>(normal);
            phase_reader=std::make_unique<ArrayReader>(phase);
            if (w.has("embedding")) {
                winding_embedding=input(w,"embedding",false);
                const auto dims=array_shape(winding_embedding);
                check(dims.size()==4 && dims[0]==shape[0] && dims[1]==shape[1] && dims[2]==shape[2] && dims[3]>0,
                      "invalid winding embedding shape");
            }
            if (w.has("feather")) winding_feather=input(w,"feather");
            if (w.has("confidence_weights")) confidence_weights=w.at("confidence_weights").boolean();
            const auto direction=w.has("sign")?w.at("sign").integer():1;
            check(direction==1 || direction==-1,"expected winding sign +1 or -1");
            sign=static_cast<int>(direction);
        }
        if (j.has("winding_confidence_weights")) {
            check(j.has("winding") || j.has("winding_manifest"),
                  "winding_confidence_weights requires winding inputs");
            check(!j.has("winding") || !j.at("winding").has("confidence_weights"),
                  "duplicate confidence_weights setting");
            confidence_weights=j.at("winding_confidence_weights").boolean();
        }
        if (j.has("winding_robust_sync")) {
            check(j.has("winding_manifest"),"winding_robust_sync requires a winding manifest");
            robust_sync=j.at("winding_robust_sync").boolean();
        }
        if (j.has("fast_fsync")) fast_fsync=j.at("fast_fsync").boolean();
        if (j.has("unobserved_weight")) {
            check(j.has("winding") || j.has("winding_manifest"),"unobserved_weight requires winding inputs");
            unobserved_weight=j.at("unobserved_weight").number();
            check(unobserved_weight>0 && unobserved_weight<=1,"invalid unobserved_weight");
        }
        if (j.has("inpaint_target_passes")) {
            check(j.has("winding") || j.has("winding_manifest"),"inpaint_target_passes requires winding inputs");
            inpaint_target_passes=j.at("inpaint_target_passes").size_value();
            check(inpaint_target_passes<=64,"invalid inpaint_target_passes");
        }
        if (j.has("ct_pitch")) {
            check(j.has("winding") || j.has("winding_manifest"),"ct_pitch requires winding inputs");
            const auto& cp=j.at("ct_pitch");
            ct_pitch_options=prep::parse_ct_pitch_options(cp);
            ct_pitch_path=input(cp,"ct",false);
            const auto ct_dims=array_shape(ct_pitch_path);
            check(ct_dims.size()==3 && ct_dims[0]>=2 && ct_dims[1]>=2 && ct_dims[2]>=2,
                  "ct_pitch.ct must be a 3D volume with extents >= 2");
            if (cp.has("ct_grid")) {
                const auto& cg=cp.at("ct_grid");
                keys(cg,{"origin_xyz","spacing_xyz"});
                check(cg.at("origin_xyz").array().size()==3 && cg.at("spacing_xyz").array().size()==3,
                      "expected three ct_pitch.ct_grid dimensions");
                for (Index i=0;i<3;++i) {
                    ct_pitch_geo.origin[i]=cg.at("origin_xyz").array()[i].number();
                    ct_pitch_geo.spacing[i]=cg.at("spacing_xyz").array()[i].number();
                    check(std::isfinite(ct_pitch_geo.origin[i]) && std::isfinite(ct_pitch_geo.spacing[i]) &&
                          ct_pitch_geo.spacing[i]>0,"invalid ct_pitch.ct_grid geometry");
                }
                ct_pitch_has_grid=true;
            } else {
                ct_pitch_geo=geo;
                check(ct_dims==arrays::Dims(shape.begin(),shape.end()),
                      "expected aligned ct_pitch CT grid");
            }
        }
        if (j.has("prob_peaks")) {
            check(j.has("winding") || j.has("winding_manifest"),"prob_peaks requires winding inputs");
            check(!j.has("ct_pitch"),"choose either prob_peaks or ct_pitch, not both");
            prob_peaks_options=prep::parse_prob_peaks_options(j.at("prob_peaks"));
            use_prob_peaks=true;
        }
        const bool has_emb=!winding_embedding.empty() ||
            std::any_of(blobs.begin(),blobs.end(),[](const auto& p){return bool(p.embedding);});
        if (fibre_settings.afv) {
            parse_afv_cuts(j.at("fibres"),fibre_settings,sign!=0,has_emb);
            if (fibre_settings.winding_cuts) {
                auto fibres=solve.at("fibres").object();
                if (!blobs.empty()) fibres["winding_manifest"]=paths.at("winding_manifest");
                else {
                    Object aligned;
                    for (auto key:{"probability","phase","embedding","feather"})
                        if (paths.contains(key)) aligned[key]=paths.at(key);
                    fibres["winding"]=Json(std::move(aligned));
                    auto& tile=fibre_settings.predictions.emplace_back();
                    tile.probability.path=source;
                    tile.phase.path=phase;
                    tile.embedding.path=winding_embedding;
                    tile.feather.path=winding_feather;
                }
                solve["fibres"]=Json(std::move(fibres));
            }
        }
        if (j.has("fibres") && j.at("fibres").has("fibre_pairs")) {
            check(!j.has("constraints"),"choose explicit stencils or fibre pairs");
            const auto& f=j.at("fibres");
            parse_fibre_pairs(f,fibre_settings,sign!=0,has_emb);
            fibre_pairs_path=input(f,"fibre_pairs",false);
            check(fs::is_regular_file(fibre_pairs_path),"expected a fibre pair file");
            auto fibres=f.object();
            fibres["fibre_pairs"]=paths.at("fibre_pairs");
            solve["fibres"]=Json(std::move(fibres));
        }
        check(fibre_settings.winding_cuts || (winding_embedding.empty() && winding_feather.empty()),
              "winding cuts required for embedding and feather");
        prep::validate_sweep_controls(j,shape);
        if (j.has("solver")) solve["solver"]=j.at("solver");
        // Bind each external term to the same canonical path and digest in
        // both the restart manifest and the recipe consumed by scroll solve.
        auto forward=[&](const char* key,bool grid=false) {
            const auto path=input(j,key,grid);
            solve[key]=paths.at(key);
            return path;
        };
        check(j.has("reference")==j.has("reference_weight"),"incomplete reference");
        for (auto key:{"fixed","initial","reference"})
            if (j.has(key)) forward(key,true);
        if (j.has("reference_weight")) {
            const auto path=forward("reference_weight");
            const auto axes=array_shape(path);
            if (axes.empty()) {
                const auto value=load_array(path).data.at(0);
                check(std::isfinite(value) && value>=0,"invalid scalar reference weight");
            } else check(axes==arrays::Dims(shape.begin(),shape.end()),"reference weight shape mismatch");
        }
        if (j.has("pairs")) (void)arrays::pair_count(forward("pairs"));
        if (j.has("constraints")) {
            const auto path=forward("constraints");
            fibre_settings.constraints.path=path;
            fibre_settings.shape=shape;
            auto names=npz_keys(path);
            std::sort(names.begin(),names.end());
            check(names==std::vector<std::string>{"coefficients","groups","nodes","shape_zyx","targets","weights"} ||
                  names==std::vector<std::string>{"coefficients","groups","indptr_v1","nodes","shape_zyx","targets","weights"},
                  "invalid constraint NPZ members");
            // A grid descriptor contains exactly three integer values.
            const auto dims=arrays::bounded_npz(path,"shape_zyx",arrays::max_header+12+3*8);
            check(dims.dtype.find_first_of("iu")!=std::string::npos && dims.shape==arrays::Dims{3} &&
                  std::equal(dims.data.begin(),dims.data.end(),shape.begin()),"constraint grid differs");
        }
        if (j.has("pair_weight")) {
            check(j.has("pairs") && j.at("pair_weight").number()>=0,"invalid pair_weight");
            solve["pair_weight"]=j.at("pair_weight");
        }
        Object meta{{"schema",Json(std::string("sprezzatura-prepare-grid-v1"))},
                    {"executable_sha256",Json(binary)},{"config",pin(file,terms.at(file))},
                    {"inputs",Json(std::move(paths))},{"blocks",number(blocks)},{"edge",number(edge)},
                    {"threshold",sign ? Json{} : number(cut)}};
        if (confidence_weights) meta["confidence_weights"]=Json(true);
        if (robust_sync) meta["robust_sync"]=Json(true);
        if (j.has("unobserved_weight")) meta["unobserved_weight"]=number(unobserved_weight);
        if (inpaint_target_passes) meta["inpaint_target_passes"]=number(inpaint_target_passes);
        if (!ct_pitch_path.empty()) {
            const auto& cp=j.at("ct_pitch");
            Object cpm;
            cpm["ct"]=pin(ct_pitch_path,terms.at(ct_pitch_path));
            if (ct_pitch_has_grid) cpm["ct_grid"]=cp.at("ct_grid");
            cpm["min_pitch_um"]=number(ct_pitch_options.min_pitch_um);
            cpm["max_pitch_um"]=number(ct_pitch_options.max_pitch_um);
            cpm["window_um"]=number(ct_pitch_options.window_um);
            cpm["probe_spacing_um"]=number(ct_pitch_options.probe_spacing_um);
            cpm["min_prominence"]=number(ct_pitch_options.min_prominence);
            cpm["min_coherence"]=number(ct_pitch_options.min_coherence);
            cpm["min_obs_fraction"]=number(ct_pitch_options.min_obs_fraction);
            cpm["min_scale"]=number(ct_pitch_options.min_scale);
            cpm["max_scale"]=number(ct_pitch_options.max_scale);
            cpm["smooth_passes"]=number(ct_pitch_options.smooth_passes);
            cpm["prior_weight"]=number(ct_pitch_options.prior_weight);
            meta["ct_pitch"]=Json(std::move(cpm));
        }
        if (use_prob_peaks) {
            Object ppm;
            ppm["window_um"]=number(prob_peaks_options.window_um);
            ppm["sample_step_um"]=number(prob_peaks_options.sample_step_um);
            ppm["probe_spacing_um"]=number(prob_peaks_options.probe_spacing_um);
            ppm["min_height"]=number(prob_peaks_options.min_height);
            ppm["min_prominence"]=number(prob_peaks_options.min_prominence);
            ppm["min_peak_distance_um"]=number(prob_peaks_options.min_peak_distance_um);
            ppm["min_coherence"]=number(prob_peaks_options.min_coherence);
            ppm["min_obs_fraction"]=number(prob_peaks_options.min_obs_fraction);
            ppm["min_scale"]=number(prob_peaks_options.min_scale);
            ppm["max_scale"]=number(prob_peaks_options.max_scale);
            ppm["smooth_passes"]=number(prob_peaks_options.smooth_passes);
            ppm["prior_weight"]=number(prob_peaks_options.prior_weight);
            meta["prob_peaks"]=Json(std::move(ppm));
        }
        manifest=Json(std::move(meta));
    }

    void finalize_fibres(const Path& dir) {
        if (fibre_pairs_path.empty() || !fibre_settings.winding_cuts) return;
        auto fibres=solve.at("fibres").object();
        fibres["fibre_pairs"]=pin("pairs.bin",file_hash(dir/"pairs.bin"));
        for (auto k:{"winding_cuts","cut_phase_turns","cut_min_cosine","soft_phase_turns","path_cuts"})
            fibres.erase(k);
        solve["fibres"]=Json(std::move(fibres));
    }

    double otsu() const {
        std::array<std::vector<Index>,3> starts;
        Shape width;
        for (Index i=0;i<3;++i) {
            width[i]=std::min<Index>(16,shape[i]);
            const auto end=shape[i]-width[i];
            starts[i]={0,end/2,end};
            starts[i].erase(std::unique(starts[i].begin(),starts[i].end()),starts[i].end());
        }
        std::vector<double> data;
        std::string dtype;
        std::unique_ptr<ArrayReader> fallback_reader;
        const ArrayReader& reader = source_reader ? *source_reader : *(fallback_reader = std::make_unique<ArrayReader>(source));
        for (auto z:starts[0]) for (auto y:starts[1]) for (auto x:starts[2]) {
            auto a=reader.crop({z,y,x},{z+width[0],y+width[1],x+width[2]});
            data.insert(data.end(),a.data.begin(),a.data.end());
            dtype=a.dtype;
        }
        return prep::threshold(std::move(data),dtype);
    }

    prep::Records compute(const Region& box) const {
        if (!blobs.empty()) {
            if (!by_block.empty()) {
                const auto& at=box.start;
                const auto it=by_block.find({at[0]/edge,at[1]/edge,at[2]/edge});
                check(it!=by_block.end(),"winding tiles leave an empty block");
                return blend(tiles,signs,it->second,box,confidence_weights);
            }
            std::vector<Index> all(tiles.size());
            std::iota(all.begin(),all.end(),0);
            return blend(tiles,signs,all,box,confidence_weights);
        }
        const auto values=source_reader ? source_reader->crop(box.lo,box.hi) : load_crop(source,box.lo,box.hi);
        if (!sign) {
            const auto mask=validity.empty()?Array{}:(validity_reader ? validity_reader->crop(box.lo,box.hi) : load_crop(validity,box.lo,box.hi));
            return prep::material(values,mask,box.local,box.extent,geo,cut,presence);
        }
        arrays::Dims lo(box.lo.begin(),box.lo.end()),hi(box.hi.begin(),box.hi.end());
        lo.push_back(0);
        hi.push_back(3);
        const auto norm=normal_reader ? normal_reader->crop(lo,hi) : load_crop(normal,lo,hi);
        const auto ph=phase_reader ? phase_reader->crop(box.lo,box.hi) : load_crop(phase,box.lo,box.hi);
        return prep::winding_core(values,norm,ph,box.local,box.extent,geo);
    }

    void confirm() const {
        for (const auto& [path,hash]:terms)
            check(artifact_hash(path)==hash,"input changed during preparation");
    }
};

struct Lock {
    int fd;
    explicit Lock(const Path& dir):fd(open(dir.c_str(),O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC)) {
        check(fd>=0,"cannot open workspace");
        if (flock(fd,LOCK_EX|LOCK_NB)) {
            close(fd);
            throw std::runtime_error("preparation workspace busy");
        }
    }
    Lock(const Lock&)=delete;
    Lock& operator=(const Lock&)=delete;
    ~Lock() { close(fd); }
};

void sync_path(const Path& path) {
    const int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    check(fd>=0,"cannot open for sync");
    const auto result=::fsync(fd);
    check(!::close(fd) && !result,"sync failed");
}

void save(const Path& path,const Json& value) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<value.dump()<<'\n';
    out.close();
    check(read_json(path).dump()==value.dump(),"manifest readback failed");
    sync_path(path);
}

struct Stage {
    Path dir;
    explicit Stage(const Path& parent) {
        auto s=(parent/".grid-XXXXXX").string();
        check(mkdtemp(s.data()),"cannot create temporary grid");
        dir=s;
    }
    ~Stage() {
        if (!dir.empty()) {
            std::error_code ec;
            fs::remove_all(dir,ec);
        }
    }
    void publish(const Path& target) {
        sync_path(dir);
#ifdef __linux__
        check(!renameat2(AT_FDCWD,dir.c_str(),AT_FDCWD,target.c_str(),RENAME_NOREPLACE),
              "cannot publish checkpoint without replacement");
#elif defined(__APPLE__)
        check(!renamex_np(dir.c_str(),target.c_str(),RENAME_EXCL),"cannot publish checkpoint");
#else
        throw std::runtime_error("atomic directory publication unavailable");
#endif
        dir.clear();
        sync_path(target.parent_path());
    }
};

// Fixed-size, private staging records permit a C-order reduction without
// collecting all tiles in RAM. CT directors and rates already have FP32
// precision; winding gradients and orientation scores need FP64.
class RecordsFile {
    const arrays::Type type;
    const Index channels, width;
    const Shape shape;
    int fd;

    void transfer(Index offset,unsigned char* ptr,Index bytes,bool write) const {
        while (bytes) {
            auto n=write ? ::pwrite(fd,ptr,bytes,offset) : ::pread(fd,ptr,bytes,offset);
            if (n<0 && errno==EINTR) continue;
            check(n>0,"staging file I/O error");
            offset+=n;
            bytes-=n;
            ptr+=n;
        }
    }
public:
    RecordsFile(const Plan& plan,const Path& root,bool create)
        :type(plan.sign?"<f8":"<f4"),channels(plan.sign?8:4),width(channels*type.width),
         shape(plan.shape),fd(open((root/"records.bin").c_str(),
            O_CLOEXEC|O_NOFOLLOW|O_RDWR|(create?O_CREAT|O_EXCL:0),0600)) {
        check(fd>=0,"cannot open staging file");
        struct stat state{};
        const auto size=static_cast<off_t>(width*plan.count);
        if (fstat(fd,&state) || !S_ISREG(state.st_mode) || state.st_nlink!=1 ||
            (create ? ftruncate(fd,size)!=0 : state.st_size!=size)) {
            close(fd);
            throw std::runtime_error("invalid staging file");
        }
    }
    ~RecordsFile() { close(fd); }
    RecordsFile(const RecordsFile&)=delete;
    RecordsFile& operator=(const RecordsFile&)=delete;

    // For a committed block reread and hash its exact bytes. An interrupted
    // write has no receipt and is always replaced in its entirety on resume.
    std::string block(const Region& box,const prep::Records& values={},bool do_sync=true) const {
        const bool write=!values.empty();
        check(!write || values.size()==box.count,"incorrect block size");
        arrays::Bytes bytes(box.count*width);
        if (write)
            for (Index i=0;i<box.count;++i)
                for (Index k=0;k<channels;++k)
                    type.encode(values[i][k],bytes.data()+i*width+k*type.width);
        Index position=0;
        for (Index z=box.start[0];z<box.start[0]+box.extent[0];++z)
            for (Index y=box.start[1];y<box.start[1]+box.extent[1];++y) {
                const auto node=(z*shape[1]+y)*shape[2]+box.start[2];
                transfer(node*width,bytes.data()+position,box.extent[2]*width,write);
                position+=box.extent[2]*width;
            }
        if (write && do_sync) check(!fsync(fd),"block sync failed");
        return wf::sha256({reinterpret_cast<const char*>(bytes.data()),bytes.size()});
    }
    void sync_all() const { check(!fsync(fd),"staging sync failed"); }

    template<class Stop,class Action>
    bool scan(Index count,Stop stop,Action action) const {
        constexpr Index batch=16384;
        arrays::Bytes data(width*batch);
        for (Index first=0;first<count;first+=batch) {
            if (stop()) return false;
            const auto n=std::min(count-first,batch);
            transfer(first*width,data.data(),n*width,false);
            for (Index j=0;j<n;++j) {
                prep::Record r{};
                for (Index k=0;k<channels;++k)
                    r[k]=type.decode(data.data()+j*width+k*type.width);
                action(first+j,r);
            }
        }
        return true;
    }
};

class Product {
    Path path;
    std::ofstream stream;
    arrays::Type type;
    arrays::Bytes buffer;
    Index cursor=0;
    void flush() {
        stream.write(reinterpret_cast<const char*>(buffer.data()),cursor);
        cursor=0;
    }
public:
    Product(const Path& dir,const char* name,const char* dtype,Shape shape,Index channels=0)
        :path(dir/name),stream(path,std::ios::binary),type(dtype),buffer(65536) {
        stream.exceptions(std::ios::badbit|std::ios::failbit);
        constexpr Index header_size=256;
        std::string header("\x93NUMPY\x01\x00",8);
        header+=static_cast<char>(header_size-10);
        header+='\0';
        header+="{'descr': '"+type.name+"', 'fortran_order': False, 'shape': (";
        for (auto n:shape) header+=std::to_string(n)+", ";
        if (channels) header+=std::to_string(channels)+", ";
        header+="), }";
        check(header.size()<header_size,"output header overflow");
        header.resize(header_size-1,' ');
        header+='\n';
        stream.write(header.data(),header.size());
    }
    void append(double v) {
        type.encode(v,buffer.data()+cursor);
        cursor+=type.width;
        if (cursor==buffer.size()) flush();
    }
    Json finish() {
        flush();
        stream.close();
        sync_path(path);
        return pin(path.filename(),file_hash(path));
    }
};

Json stored(const Path& path) {
    check(fs::is_regular_file(fs::symlink_status(path)) && fs::hard_link_count(path)==1,
          "invalid manifest file");
    return read_json(path);
}

// Write the orientation products of each full encoder window once.
// Rolling receipts bind the sign solution to exactly these tile bytes.
template<class Stop>
bool align_manifest(Plan& plan,const Path& root,std::string& chain,bool must_exist,Stop stop) {
    const Index n_tiles=plan.blobs.size();
    const Index workers=std::clamp<Index>(host::inspect().threads,1,16);
    for (Index wave=0;wave<n_tiles;wave+=workers) {
        if (stop()) return false;
        const Index end=std::min(n_tiles,wave+workers);
        // Prepare missing tiles in parallel across the wave, then commit receipts in strict order.
        std::vector<Index> to_build;
        for (Index i=wave;i<end;++i) {
            const auto dir=root/("aligned-"+std::to_string(i));
            if (!present(dir)) {
                check(!must_exist,"missing aligned tile");
                to_build.push_back(i);
            }
        }
        std::vector<std::unique_ptr<Stage>> staged(to_build.size());
        std::vector<Json> files(to_build.size());
        if (!to_build.empty()) {
            std::atomic<Index> next{0};
            std::exception_ptr err;
            std::mutex err_mu;
            auto worker_fn=[&] {
                try {
                    for (Index k;(k=next.fetch_add(1))<to_build.size();) {
                        const Index i=to_build[k];
                        const auto& p=plan.blobs[i];
                        const auto shape=p.phase.winding_shape;
                        auto txn=std::make_unique<Stage>(root);
                        const bool reduced=bool(p.gradient) || p.air;
                        Product output(txn->dir,"tile.npy","<f8",shape,reduced ? 9 : 8);
                        if (p.air) {
                            const auto feather=read_winding_member(p.feather);
                            const Index total_nodes=shape[0]*shape[1]*shape[2];
                            for (Index node=0;node<total_nodes;++node) {
                                for (int ch=0;ch<8;++ch) output.append(0.0);
                                if (reduced) output.append(feather.data.at(node));
                            }
                        } else {
                            const auto gradient=reduced ? read_winding_member(p.gradient) : Array{};
                            const auto feather=p.feather && !p.feather.key.empty() ? read_winding_member(p.feather) : Array{};
                            Index node=0;
                            prep::cache_tile({read_winding_member(p.probability),read_winding_member(p.normal),
                                              read_winding_member(p.phase),{},reduced ? &gradient : nullptr,
                                              reduced ? &feather : nullptr},plan.geo,[&](const prep::Record& r){
                                for (double v:r) output.append(v);
                                if (reduced) output.append(feather.data.at(node++));
                            });
                        }
                        files[k]=output.finish();
                        staged[k]=std::move(txn);
                    }
                } catch (...) {
                    std::lock_guard lk(err_mu);
                    if (!err) err=std::current_exception();
                    next=to_build.size();
                }
            };
            std::vector<std::thread> pool;
            for (Index t=1;t<std::min(workers,to_build.size());++t) pool.emplace_back(worker_fn);
            worker_fn();
            for (auto& th:pool) th.join();
            if (err) std::rethrow_exception(err);
        }
        Index build_pos=0;
        for (Index i=wave;i<end;++i) {
            const auto& p=plan.blobs[i];
            const auto dir=root/("aligned-"+std::to_string(i));
            const auto shape=p.phase.winding_shape;
            auto receipt=[&](Json file) {
                return Json(Object{{"input_sha256",Json(p.phase.digest)},{"tile",number(i)},
                                   {"previous_sha256",Json(chain)},{"data",std::move(file)}});
            };
            const auto path=dir/"tile.npy";
            if (present(dir)) {
                check(fs::is_directory(fs::symlink_status(dir)) &&
                      stored(dir/"receipt.json").dump()==receipt(pin("tile.npy",file_hash(path))).dump(),
                      "altered winding tile cache");
            } else {
                auto& txn=*staged[build_pos];
                save(txn.dir/"receipt.json",receipt(std::move(files[build_pos])));
                txn.publish(dir);
                ++build_pos;
            }
            chain=file_hash(dir/"receipt.json");
            Shape hi{};
            for (Index d=0;d<3;++d) hi[d]=p.offset[d]+shape[d];
            plan.tiles.push_back({path,p.offset,hi,shape,bool(p.gradient) || p.air});
        }
    }
    if (plan.blobs.empty()) return true;
    const auto dir=root/"alignment";
    const auto path=dir/"receipt.json";
    if (present(dir)) {
        check(fs::is_directory(fs::symlink_status(dir)) &&
              stored(dir/"COMMITTED").str()==file_hash(path),"invalid alignment seal");
        const auto meta=stored(path);
        check(meta.at("previous_sha256").str()==chain,"alignment input changed");
        for (const auto& item:meta.at("signs").array()) {
            const auto sign=item.integer();
            check(sign==1 || sign==-1,"invalid sign in alignment");
            plan.signs.push_back(static_cast<int>(sign));
        }
        check(plan.signs.size()==plan.tiles.size(),"missing alignment signs");
        for (Index i=0;i<plan.signs.size();++i)
            check(!plan.blobs[i].sign || plan.blobs[i].sign==plan.signs[i],"changed global winding sign");
    } else {
        check(!must_exist,"missing sign solution");
        if (plan.blobs.front().sign) {
            // Cropping can remove overlap edges. Preserve the whole-scroll orientation.
            for (const auto& p:plan.blobs) plan.signs.push_back(p.sign);
        } else {
            std::vector<prep::Edge> edges;
            std::vector<Index> order(plan.tiles.size());
            std::iota(order.begin(),order.end(),0);
            std::sort(order.begin(),order.end(),[&](Index i,Index j){
                return plan.tiles[i].lo<plan.tiles[j].lo;
            });
            for (Index a=0;a<order.size();++a)
                for (Index b=a+1;b<order.size();++b) {
                    if (plan.tiles[order[b]].lo[0]>=plan.tiles[order[a]].hi[0]) break;
                    const auto [i,j]=std::minmax(order[a],order[b]);
                    const auto& first=plan.tiles[i];
                    const auto& last=plan.tiles[j];
                    if (first.lo[1]>=last.hi[1] || last.lo[1]>=first.hi[1] ||
                        first.lo[2]>=last.hi[2] || last.lo[2]>=first.hi[2]) continue;
                    if (stop()) return false;
                    const auto w=agreement(first,last,plan.robust_sync);
                    if (w) edges.push_back({i,j,w});
                    check(edges.size()<=262144,"too many winding overlap edges");
                }
            std::sort(edges.begin(),edges.end(),[](const auto& a,const auto& b){
                return a.i==b.i ? a.j<b.j : a.i<b.i;
            });
            std::vector<double> outward;
            if (plan.robust_sync) {
                std::vector<prep::Radial> radial(plan.tiles.size());
                for (Index t=0;t<plan.tiles.size();++t) {
                    const auto& tile=plan.tiles[t];
                    if (stop()) return false;
                    region_rows(tile.lo,tile.hi,[&](Shape start,Shape end) {
                        const auto rows=tile.read(start,end);
                        pixels(start,end,[&](Shape at,Index i) {
                            const auto* u=rows.data.data()+i*tile.width();
                            if (!(u[3]>=0.2)) return;
                            radial[t].add(double(at[2]),double(at[1]),u[0],u[1],tile.weight(at,u)*u[3]*u[3]);
                        });
                    });
                }
                outward=prep::outward_coherence(radial);
            }
            plan.signs=prep::sync_tiles(plan.tiles.size(),std::move(edges),outward);
        }
        Json::List signs;
        for (auto sign:plan.signs) signs.push_back(number(sign));
        Stage txn(root);
        save(txn.dir/"receipt.json",Json(Object{{"signs",Json(std::move(signs))},
                                              {"previous_sha256",Json(chain)}}));
        save(txn.dir/"COMMITTED",Json(file_hash(txn.dir/"receipt.json")));
        txn.publish(dir);
    }
    chain=file_hash(path);
    plan.index_tiles();
    return true;
}

Json products(const Path& dir) {
    Object files;
    for (auto name:{"target","weights","observed"}) {
        const auto file=std::string(name)+".npy";
        files[name]=pin(file,file_hash(dir/file));
    }
    return Json(std::move(files));
}

Json completed(const Plan& plan,const Path& dir,const std::string& chain,Index observed) {
    check(observed && observed<=plan.count,"no supported observations");
    return Json(Object{{"schema",Json(std::string("sprezzatura-grid-receipt-v1"))},
                {"status",Json(std::string("COMPLETE"))},{"blocks",number(plan.blocks)},
                {"observed_nodes",number(observed)},{"chain_sha256",Json(chain)},
                {"solve_sha256",Json(file_hash(dir/"solve.json"))},
                {"recipe",Json(std::string("complete/solve.json"))}});
}
template<class Stop>
bool filter_fibre_pairs(const Plan& plan,const Path& dst,Stop stop) {
    constexpr Index rec_bytes=32, batch_recs=16384;
    const auto& src=plan.fibre_pairs_path;
    const auto size=fs::file_size(src);
    check(size>=8 && (size-8)%rec_bytes==0,"invalid fibre pair file size");
    const Index total=(size-8)/rec_bytes;
    std::ifstream in(src,std::ios::binary);
    char magic[8]{};
    check(bool(in.read(magic,8)) && std::string_view(magic,8)=="SPZPAIR1","invalid fibre pair magic");

    const Vec& so=plan.fibre_settings.fibre_pair_origin;
    const Vec& ss=plan.fibre_settings.fibre_pair_spacing;
    const double cut_phase=plan.fibre_settings.cut_phase_turns;
    const double cut_cos=plan.fibre_settings.cut_min_cosine;
    const double soft_phase=plan.fibre_settings.soft_phase_turns;
    const bool path_cuts=plan.fibre_settings.path_cuts;
    const double floor_w=plan.fibre_settings.fibre_pair_floor;

    auto map_pair=[&](const float* values,Vec& wa,Vec& wb) {
        for (int k=0;k<3;++k) {
            const double a=afv_detail::checked(so[k]+ss[k]*double(values[k]));
            const double b=afv_detail::checked(so[k]+ss[k]*double(values[3+k]));
            wa[k]=afv_detail::checked((a-plan.geo.origin[k])/plan.geo.spacing[k]);
            wb[k]=afv_detail::checked((b-plan.geo.origin[k])/plan.geo.spacing[k]);
        }
    };
    auto decode_f4=[&](const char* p) {
        float v=0;
        std::copy_n(p,4,reinterpret_cast<char*>(&v));
        return v;
    };
    auto decode_u32=[&](const char* p) {
        std::uint32_t v=0;
        std::copy_n(p,4,reinterpret_cast<char*>(&v));
        return v;
    };

    std::vector<char> bytes(batch_recs*rec_bytes);
    auto open_out=[&] {
        std::ofstream out(dst,std::ios::binary|std::ios::trunc);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.write("SPZPAIR1",8);
        return out;
    };
    auto eval_stream=[&](const winding_cut_detail::TileView& view,std::vector<double>* best_strength,
                         std::vector<double>* best_factor,std::ofstream* out) -> bool {
        in.clear();
        in.seekg(8,std::ios::beg);
        for (Index done=0;done<total;) {
            if (stop()) return false;
            const Index count=std::min(batch_recs,total-done);
            check(bool(in.read(bytes.data(),std::streamsize(count*rec_bytes))),"cannot read fibre pairs");
            for (Index i=0;i<count;++i) {
                char* rec=bytes.data()+i*rec_bytes;
                float values[7]{};
                for (int k=0;k<7;++k) values[k]=decode_f4(rec+4*k);
                const std::uint32_t tag=decode_u32(rec+28);
                for (float v:values) afv_detail::checked(v);
                const double w=values[6];
                check(w>=0 && w<=1 && (tag&0xff)<=1 && !(tag>>16),"invalid fibre pair record");
                const Index idx=done+i;
                const double prev_strength=best_strength ? (*best_strength)[idx] : -1.0;
                Vec wa{},wb{};
                map_pair(values,wa,wb);
                const auto hit=winding_cut_detail::evaluate_tile(
                    view,wa,wb,prev_strength,cut_phase,cut_cos,soft_phase,path_cuts);
                double factor=best_factor ? (*best_factor)[idx] : 1.0;
                if (hit.covered) {
                    if (best_strength) (*best_strength)[idx]=hit.strength;
                    if (best_factor) (*best_factor)[idx]=hit.factor;
                    factor=hit.factor;
                }
                if (out) {
                    if (factor<=0.0) continue;
                    if (factor<1.0) {
                        const float nw=static_cast<float>(w*factor);
                        if (!(double(nw)>=floor_w) || nw==0.0f) continue;
                        std::copy_n(reinterpret_cast<const char*>(&nw),4,rec+24);
                    }
                    out->write(rec,std::streamsize(rec_bytes));
                }
            }
            done+=count;
        }
        return true;
    };

    if (plan.blobs.empty()) {
        const Array prob=load_array(plan.source);
        const Array ph=load_array(plan.phase);
        const Array emb=plan.winding_embedding.empty() ? Array{} : load_array(plan.winding_embedding);
        const Array feather=plan.winding_feather.empty() ? Array{} : load_array(plan.winding_feather);
        const AfvTile tile{prob,ph,{},emb.data.empty()?nullptr:&emb,feather.data.empty()?nullptr:&feather};
        const winding_cut_detail::TileView view(tile,plan.shape);
        auto out=open_out();
        if (!eval_stream(view,nullptr,nullptr,&out)) return false;
        out.close();
        sync_path(dst);
        return true;
    }

    if (plan.blobs.size()==1) {
        const auto& blob=plan.blobs.front();
        if (blob.air) {
            auto out=open_out();
            if (size>8) {
                in.clear();
                in.seekg(8,std::ios::beg);
                out<<in.rdbuf();
            }
            out.close();
            sync_path(dst);
            return true;
        }
        const Array prob=read_winding_member(blob.probability);
        const Array ph=read_winding_member(blob.phase);
        const Array feather=blob.feather ? read_winding_member(blob.feather) : Array{};
        AfvTile tile{prob,ph,blob.offset,nullptr,blob.feather ? &feather : nullptr};
        if (blob.embedding) tile.embedding_at=winding_embedding(blob.embedding);
        const winding_cut_detail::TileView view(tile,plan.shape);
        auto out=open_out();
        if (!eval_stream(view,nullptr,nullptr,&out)) return false;
        out.close();
        sync_path(dst);
        return true;
    }

    std::vector<double> best_strength(total,-1.0),best_factor(total,1.0);
    for (const auto& blob:plan.blobs) {
        if (blob.air) continue;
        if (stop()) return false;
        const Array prob=read_winding_member(blob.probability);
        const Array ph=read_winding_member(blob.phase);
        const Array feather=blob.feather ? read_winding_member(blob.feather) : Array{};
        AfvTile tile{prob,ph,blob.offset,nullptr,blob.feather ? &feather : nullptr};
        if (blob.embedding) tile.embedding_at=winding_embedding(blob.embedding);
        const winding_cut_detail::TileView view(tile,plan.shape);
        if (!eval_stream(view,&best_strength,&best_factor,nullptr)) return false;
    }
    in.clear();
    in.seekg(8,std::ios::beg);
    auto out=open_out();
    for (Index done=0;done<total;) {
        if (stop()) return false;
        const Index count=std::min(batch_recs,total-done);
        check(bool(in.read(bytes.data(),std::streamsize(count*rec_bytes))),"cannot read fibre pairs");
        for (Index i=0;i<count;++i) {
            char* rec=bytes.data()+i*rec_bytes;
            const double factor=best_factor[done+i];
            if (factor<=0.0) continue;
            if (factor<1.0) {
                const float w=decode_f4(rec+24);
                const float nw=static_cast<float>(double(w)*factor);
                if (!(double(nw)>=floor_w) || nw==0.0f) continue;
                std::copy_n(reinterpret_cast<const char*>(&nw),4,rec+24);
            }
            out.write(rec,std::streamsize(rec_bytes));
        }
        done+=count;
    }
    out.close();
    sync_path(dst);
    return true;
}
} // namespace

std::string scroll_prepare(const Path& config,const RunOptions& options) {
    check(options.output.has_filename() && options.output.filename()!="." &&
          options.output.filename()!=".." && options.until.empty() && !options.iterations && !options.keep_sweeps,
          "expected a preparation workspace without solver limits");
    const auto root=fs::canonical(fs::absolute(options.output).parent_path())/options.output.filename();
    const auto file=fs::canonical(config);
    Plan plan(file,root,options.binary_sha256);
    const auto identity=root/"PREPARE.json";
    const auto output=root/"complete";
    if (!present(root)) {
        Stage txn(root.parent_path());
        save(txn.dir/"PREPARE.json",plan.manifest);
        RecordsFile raw(plan,txn.dir,true);
        sync_path(txn.dir/"records.bin");
        txn.publish(root);
    }
    Lock lease(root);
    check(stored(identity).dump()==plan.manifest.dump(),"changed configuration, input or executable");
    RecordsFile raw(plan,root,false);
    const auto sealed=present(output);
    Index done=0,existing=0;
    for (const auto& item:fs::directory_iterator(root))
        if (item.path().filename().string().starts_with("block-")) ++existing;
    check(existing<=plan.blocks && (!sealed || existing==plan.blocks),"invalid preparation history");
    std::string chain=file_hash(identity);
    events::Stage watched("scroll.prepare");
    events::log_info("scroll.prepare", "starting grid observation preparation",
                     R"({"blocks":)" + std::to_string(plan.blocks) +
                     R"(,"existing_blocks":)" + std::to_string(existing) +
                     R"(,"nodes":)" + std::to_string(plan.count) +
                     R"(,"winding_tiles":)" + std::to_string(plan.blobs.size()) +
                     R"(,"inpaint_passes":)" + std::to_string(plan.inpaint_target_passes) +
                     R"(,"sealed":)" + (sealed ? "true" : "false") + "}");
    const auto stop=[&] {return !sealed && ((options.stop && options.stop()) || present(root/"STOP"));};
    auto pause=[&] {
        events::log_warn("scroll.prepare", "preparation paused",
                         R"({"prepared_blocks":)" + std::to_string(done) +
                         R"(,"blocks":)" + std::to_string(plan.blocks) + "}");
        watched.done("paused");
        return Json(Object{{"status",Json(std::string("PAUSED"))},{"blocks",number(plan.blocks)},
                           {"prepared_blocks",number(done)}}).dump();
    };
    if (!align_manifest(plan,root,chain,sealed || existing,stop)) return pause();
    // A small CT can straddle several publication blocks. Compute it once
    // within the original scratch bound. Preserve block hashes and stop points.
    prep::Records shared;
    const auto compute=[&](const Region& region) {
        if (plan.sign || !plan.blobs.empty() || plan.blocks==1 || plan.count>edge*edge*edge ||
            *std::max_element(plan.shape.begin(),plan.shape.end())>94)
            return plan.compute(region);
        if (shared.empty()) {
            const auto ct=load_crop(plan.source,{},plan.shape);
            const auto mask=plan.validity.empty()?Array{}:load_crop(plan.validity,{},plan.shape);
            shared=prep::material(ct,mask,{},plan.shape,plan.geo,plan.cut,plan.presence);
        }
        prep::Records result;
        result.reserve(region.count);
        const auto [z0,y0,x0]=region.start;
        const auto [nz,ny,nx]=region.extent;
        for (Index z=z0;z<z0+nz;++z)
            for (Index y=y0;y<y0+ny;++y) {
                const auto* row=shared.data()+(z*plan.shape[1]+y)*plan.shape[2]+x0;
                result.insert(result.end(),row,row+nx);
            }
        return result;
    };
    std::vector<Shape> block_starts;
    for (Index z=0;z<plan.shape[0];z+=edge)
        for (Index y=0;y<plan.shape[1];y+=edge)
            for (Index x=0;x<plan.shape[2];x+=edge)
                block_starts.push_back({z,y,x});
    const Index bworkers=std::clamp<Index>(host::inspect().threads,1,16);
    const bool use_par_blocks=(!plan.blobs.empty() && bworkers>1 && block_starts.size()>existing);
    for (Index wave=0;wave<block_starts.size();) {
        if (stop()) return pause();
        const Index step_w=(use_par_blocks && wave>=existing) ? std::min(bworkers,block_starts.size()-wave) : 1;
        std::vector<prep::Records> wave_recs(step_w);
        if (step_w>1) {
            std::atomic<Index> next{0};
            std::exception_ptr err;
            std::mutex err_mu;
            auto bfn=[&] {
                try {
                    for (Index k;(k=next.fetch_add(1))<step_w;) {
                        const Region region(block_starts[wave+k],plan.shape,plan.sign?5:40);
                        wave_recs[k]=compute(region);
                    }
                } catch (...) {
                    std::lock_guard lk(err_mu);
                    if (!err) err=std::current_exception();
                    next=step_w;
                }
            };
            std::vector<std::thread> pool;
            for (Index t=1;t<step_w;++t) pool.emplace_back(bfn);
            bfn();
            for (auto& th:pool) th.join();
            if (err) std::rethrow_exception(err);
        }
        for (Index k=0;k<step_w;++k) {
            if (stop()) return pause();
            const auto dir=root/("block-"+std::to_string(done));
            const auto receipt=dir/"receipt.json";
            const bool resume=done<existing;
            check(resume ? fs::is_directory(fs::symlink_status(dir)) : !present(dir),
                  "non-contiguous preparation history");
            const Region region(block_starts[wave+k],plan.shape,plan.sign?5:40);
            const auto hash=resume ? raw.block(region)
                                   : raw.block(region,step_w>1 ? wave_recs[k] : compute(region),!plan.fast_fsync);
            const Json record(Object{{"block",number(done)},{"records_sha256",Json(hash)},
                                     {"previous_sha256",Json(chain)}});
            if (resume) check(stored(receipt).dump()==record.dump(),"invalid prepared block");
            else {
                Stage txn(root);
                save(txn.dir/"receipt.json",record);
                txn.publish(dir);
            }
            chain=file_hash(receipt);
            ++done;
        }
        wave+=step_w;
        events::progress("prepare.blocks", done, plan.blocks);
    }
    if (plan.fast_fsync && existing<plan.blocks) raw.sync_all();
    if (sealed) {
        check(fs::is_directory(fs::symlink_status(output)),"missing preparation outputs");
        const auto receipt=stored(output/"receipt.json");
        check(stored(output/"COMMITTED").str()==file_hash(output/"receipt.json"),
              "changed preparation receipt");
        plan.solve["observations"]=products(output);
        plan.finalize_fibres(output);
        check(stored(output/"solve.json").dump()==Json(plan.solve).dump() &&
              receipt.dump()==completed(plan,output,chain,receipt.at("observed_nodes").size_value()).dump(),
              "changed output");
        plan.confirm();
        events::log_info("scroll.prepare", "verified sealed preparation workspace", receipt.dump());
        watched.done("ok");
        return receipt.dump();
    }

    prep::Summary summary;
    if (plan.blobs.empty() && !raw.scan(plan.count,stop,[&](Index i,const prep::Record& r){
        summary.accumulate(r,plan.shape,i,plan.sign!=0);
    })) return pause();
    summary.finish(plan.sign!=0);
    Stage stage(root);
    Product target(stage.dir,"target.npy","<f8",plan.shape,3);
    Product weights(stage.dir,"weights.npy","<f8",plan.shape);
    Product mask(stage.dir,"observed.npy","|b1",plan.shape);
    Index observed=0;
    if (!raw.scan(plan.count,stop,[&](Index i,prep::Record& r) {
        const bool valid=summary.project(r,plan.shape,i,plan.geo,plan.step,plan.sign,plan.confidence_weights,
                                       plan.unobserved_weight);
        for (Index d=0;d<3;++d) target.append(r[d]);
        weights.append(r[3]);
        mask.append(valid);
        observed+=valid;
    })) return pause();
    Json target_pin=target.finish();
    Json weights_pin=weights.finish();
    Json mask_pin=mask.finish();
    if (plan.use_prob_peaks) {
        const Path t_path=stage.dir/"target.npy";
        const Path o_path=stage.dir/"observed.npy";
        const auto field=prep::build_prob_peaks_field_disk(
            t_path,o_path,root/"records.bin",plan.sign==prep::mosaic,
            plan.shape,plan.geo,plan.step,plan.prob_peaks_options,stop);
        if (field.stopped) return pause();
        if (field.report.probes_valid>0) {
            const Path t_tmp_path=stage.dir/".prob_peaks_t1.npy";
            const Index nz=plan.shape[0], ny=plan.shape[1], nx=plan.shape[2];
            {
                ArrayReader tr(t_path);
                ArrayReader mr(o_path);
                Product tout(stage.dir,".prob_peaks_t1.npy","<f8",plan.shape,3);
                for (Index z=0;z<nz;++z) {
                    if (stop()) return pause();
                    const auto tp=tr.crop(arrays::Dims{z,0,0,0},arrays::Dims{z+1,ny,nx,3});
                    const auto op=mr.crop({z,0,0},{z+1,ny,nx});
                    for (Index y=0;y<ny;++y) {
                        const Index rb=y*nx;
                        for (Index x=0;x<nx;++x) {
                            const Index i=rb+x;
                            if (op.data[i]!=0.) {
                                const double s=field.sample(z,y,x);
                                tout.append(tp.data[3*i]*s);
                                tout.append(tp.data[3*i+1]*s);
                                tout.append(tp.data[3*i+2]*s);
                            } else {
                                tout.append(tp.data[3*i]);
                                tout.append(tp.data[3*i+1]);
                                tout.append(tp.data[3*i+2]);
                            }
                        }
                    }
                }
                (void)tout.finish();
            }
            fs::rename(t_tmp_path,t_path);
            sync_path(t_path);
            target_pin=pin(t_path.filename(),file_hash(t_path));
        }
    } else if (!plan.ct_pitch_path.empty()) {
        const Path t_path=stage.dir/"target.npy";
        const Path o_path=stage.dir/"observed.npy";
        const auto field=prep::build_ct_pitch_field_disk(
            t_path,o_path,plan.shape,plan.geo,plan.step,
            plan.ct_pitch_path,plan.ct_pitch_geo,plan.ct_pitch_options,stop);
        if (field.stopped) return pause();
        if (field.report.probes_valid>0) {
            const Path t_tmp_path=stage.dir/".ct_pitch_t1.npy";
            const Index nz=plan.shape[0], ny=plan.shape[1], nx=plan.shape[2];
            {
                ArrayReader tr(t_path);
                ArrayReader mr(o_path);
                Product tout(stage.dir,".ct_pitch_t1.npy","<f8",plan.shape,3);
                for (Index z=0;z<nz;++z) {
                    if (stop()) return pause();
                    const auto tp=tr.crop(arrays::Dims{z,0,0,0},arrays::Dims{z+1,ny,nx,3});
                    const auto op=mr.crop({z,0,0},{z+1,ny,nx});
                    for (Index y=0;y<ny;++y) {
                        const Index rb=y*nx;
                        for (Index x=0;x<nx;++x) {
                            const Index i=rb+x;
                            if (op.data[i]!=0.) {
                                const double s=field.sample(z,y,x);
                                tout.append(tp.data[3*i]*s);
                                tout.append(tp.data[3*i+1]*s);
                                tout.append(tp.data[3*i+2]*s);
                            } else {
                                tout.append(tp.data[3*i]);
                                tout.append(tp.data[3*i+1]);
                                tout.append(tp.data[3*i+2]);
                            }
                        }
                    }
                }
                (void)tout.finish();
            }
            fs::rename(t_tmp_path,t_path);
            sync_path(t_path);
            target_pin=pin(t_path.filename(),file_hash(t_path));
        }
    }
    if (plan.inpaint_target_passes>0) {
        // Bounded-memory 3-plane streaming masked 6-neighbour harmonic diffusion
        // strictly on unobserved nodes (observed nodes remain bit-for-bit unchanged).
        const Index nz=plan.shape[0], ny=plan.shape[1], nx=plan.shape[2];
        const Index plane=ny*nx;
        const Path t_path=stage.dir/"target.npy";
        const Path o_path=stage.dir/"observed.npy";
        const Path v_cur_path=stage.dir/".inpaint_v0.bin";
        const Path v_nxt_path=stage.dir/".inpaint_v1.bin";
        const Path t_tmp_path=stage.dir/".inpaint_t1.npy";
        {
            ArrayReader mr(o_path);
            std::ofstream vf(v_cur_path,std::ios::binary|std::ios::trunc);
            vf.exceptions(std::ios::badbit|std::ios::failbit);
            std::vector<unsigned char> row_v(plane);
            for (Index z=0;z<nz;++z) {
                const auto p=mr.crop({z,0,0},{z+1,ny,nx});
                for (Index i=0;i<plane;++i) row_v[i]=p.data[i]!=0. ? 1 : 0;
                vf.write(reinterpret_cast<const char*>(row_v.data()),static_cast<std::streamsize>(plane));
            }
        }
        ArrayReader obs_r(o_path);
        std::vector<double> tp_prev(plane*3),tp_cur(plane*3),tp_next(plane*3);
        std::vector<unsigned char> vp_prev(plane),vp_cur(plane),vp_next(plane),op_cur(plane),vn_out(plane);
        for (Index pass=0;pass<plan.inpaint_target_passes;++pass) {
            if (stop()) return pause();
            {
                ArrayReader tr(t_path);
                std::ifstream vr(v_cur_path,std::ios::binary);
                vr.exceptions(std::ios::badbit|std::ios::failbit);
                std::ofstream vw(v_nxt_path,std::ios::binary|std::ios::trunc);
                vw.exceptions(std::ios::badbit|std::ios::failbit);
                Product tout(stage.dir,".inpaint_t1.npy","<f8",plan.shape,3);
                auto read_plane=[&](Index z,std::vector<double>& td,std::vector<unsigned char>& vd) {
                    auto a=tr.crop(arrays::Dims{z,0,0,0},arrays::Dims{z+1,ny,nx,3});
                    td=std::move(a.data);
                    vr.seekg(static_cast<std::streamoff>(z*plane));
                    vr.read(reinterpret_cast<char*>(vd.data()),static_cast<std::streamsize>(plane));
                };
                read_plane(0,tp_cur,vp_cur);
                if (nz>1) read_plane(1,tp_next,vp_next);
                for (Index z=0;z<nz;++z) {
                    if (stop()) return pause();
                    const auto op=obs_r.crop({z,0,0},{z+1,ny,nx});
                    for (Index i=0;i<plane;++i) op_cur[i]=op.data[i]!=0. ? 1 : 0;
                    for (Index y=0;y<ny;++y) {
                        const Index rb=y*nx;
                        for (Index x=0;x<nx;++x) {
                            const Index i=rb+x;
                            if (op_cur[i]) {
                                tout.append(tp_cur[3*i]);
                                tout.append(tp_cur[3*i+1]);
                                tout.append(tp_cur[3*i+2]);
                                vn_out[i]=1;
                                continue;
                            }
                            double s0=0.,s1=0.,s2=0.;
                            int cnt=0;
                            auto acc=[&](const std::vector<double>& td,const std::vector<unsigned char>& vd,Index j) {
                                if (vd[j]) { s0+=td[3*j]; s1+=td[3*j+1]; s2+=td[3*j+2]; ++cnt; }
                            };
                            if (x>0) acc(tp_cur,vp_cur,i-1);
                            if (x+1<nx) acc(tp_cur,vp_cur,i+1);
                            if (y>0) acc(tp_cur,vp_cur,i-nx);
                            if (y+1<ny) acc(tp_cur,vp_cur,i+nx);
                            if (z>0) acc(tp_prev,vp_prev,i);
                            if (z+1<nz) acc(tp_next,vp_next,i);
                            if (cnt>0) {
                                const double inv=1./double(cnt);
                                tout.append(s0*inv);
                                tout.append(s1*inv);
                                tout.append(s2*inv);
                                vn_out[i]=1;
                            } else {
                                tout.append(0.); tout.append(0.); tout.append(0.);
                                vn_out[i]=0;
                            }
                        }
                    }
                    vw.write(reinterpret_cast<const char*>(vn_out.data()),static_cast<std::streamsize>(plane));
                    if (z+1<nz) {
                        tp_prev.swap(tp_cur); vp_prev.swap(vp_cur);
                        tp_cur.swap(tp_next); vp_cur.swap(vp_next);
                        if (z+2<nz) read_plane(z+2,tp_next,vp_next);
                    }
                }
                (void)tout.finish();
                vw.close();
                vr.close();
            }
            fs::rename(t_tmp_path,t_path);
            fs::rename(v_nxt_path,v_cur_path);
        }
        std::error_code ec;
        fs::remove(v_cur_path,ec);
        fs::remove(v_nxt_path,ec);
        sync_path(t_path);
        target_pin=pin(t_path.filename(),file_hash(t_path));
    }
    plan.solve["observations"]=Json(Object{{"target",target_pin},{"weights",weights_pin},
                                          {"observed",mask_pin}});
    if (plan.fibre_settings.afv || plan.fibre_settings.constraints) {
        if (plan.fibre_settings.winding_cuts && !plan.blobs.empty())
            plan.fibre_settings.predictions=std::move(plan.blobs);
        disk::StencilStore rows;
        rows.read(plan.fibre_settings,stage.dir/"observed.npy",plan.count,stage.dir);
        rows.validate_loss(plan.solve.contains("solver") && plan.solve.at("solver").has("robust_delta"));
    }
    if (!plan.fibre_pairs_path.empty() && plan.fibre_settings.winding_cuts) {
        if (!filter_fibre_pairs(plan,stage.dir/"pairs.bin",stop)) return pause();
        plan.finalize_fibres(stage.dir);
    }
    save(stage.dir/"solve.json",Json(plan.solve));
    const auto receipt=completed(plan,stage.dir,chain,observed);
    save(stage.dir/"receipt.json",receipt);
    save(stage.dir/"COMMITTED",Json(file_hash(stage.dir/"receipt.json")));
    plan.confirm();
    if (stop()) return pause();
    stage.publish(output);
    events::log_info("scroll.prepare", "grid preparation complete", receipt.dump());
    watched.done("ok");
    return receipt.dump();
}
} // namespace wf::flow
