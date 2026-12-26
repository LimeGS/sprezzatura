#include "wf/error.h"
#include "system_error.hpp"
#include "wf/sweeps.hpp"
#include "wf/winding_import.hpp"
#include "wf/events.hpp"
#include "wf/arrays.hpp"
#include "qual_pages.hpp"
#include "wf/field.h"
#include "wf/global.h"
#include "wf/session.hpp"
#include "arrays_detail.hpp"
#include "sweep_archive.hpp"
#include "prepare_detail.hpp"
#include "afv_recipe.hpp"
#include "cuda_field.hpp"
#include "../solvers/field_replay_cuda.hpp"
#include <future>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <sys/file.h>
#include <unistd.h>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Index=std::size_t;
using Object=Json::Object;
using Values=std::vector<double>;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(std::string("scroll solve: ")+reason);
}

void keys(const Json& obj, std::initializer_list<std::string_view> allowed) {
    for (const auto& [name,value] : obj.object())
        if (std::find(allowed.begin(),allowed.end(),name)==allowed.end())
            throw std::invalid_argument("unsupported global sweep option: "+name);
}

template<class T> Json number(T value) {
    char buf[64];
    auto [end,ec]=std::to_chars(buf,buf+sizeof buf,value);
    require(ec==std::errc{} && std::isfinite(value),"invalid number");
    return Json(Json::Number{std::string(buf,end)});
}

bool inside(const Path& a, const Path& b) {
    auto rel=a.lexically_relative(b);
    return !rel.empty() && *rel.begin()!="..";
}

struct SweepControls {
    Index chunk=32, maxiter=32, local_maxiter=4000;
    double rtol=1e-8, local_rtol=1e-12, robust_delta=0, min_normal_rate=0;
    bool spill_rows=false;
    int policy=WF_FIELD_JACOBI;
    std::vector<int> devices{-1};

    void read_controls(const Json& j,Shape grid) {
        if (j.has("solver")) {
            const auto& s=j.at("solver");
            keys(s,{"method","device","workers","dtype","preconditioner","chunk","halo",
                    "rtol","maxiter","local_rtol","local_maxiter","spill_rows","robust_delta",
                    "min_normal_rate"});
            auto expect=[&](const char* key,const char* value) {
                if (s.has(key) && (!s.at(key).is_string() || s.at(key).str()!=value))
                    throw std::invalid_argument(std::string("solver.")+key+" must be "+value);
            };
            expect("method","schwarz");
            devices=device::sweep_devices(s);
            if (s.has("spill_rows")) spill_rows=s.at("spill_rows").boolean();
            if (s.has("robust_delta")) {
                robust_delta=s.at("robust_delta").number();
                require(std::isfinite(robust_delta) && robust_delta>0,"invalid robust_delta");
            }
            if (s.has("min_normal_rate")) {
                min_normal_rate=s.at("min_normal_rate").number();
                require(std::isfinite(min_normal_rate) && min_normal_rate>0 && min_normal_rate<=0.9,
                        "invalid min_normal_rate");
            }
            expect("dtype","float64");
            if (s.has("preconditioner")) {
                const auto& name=s.at("preconditioner").str();
                if (name=="amg") policy=WF_FIELD_AMG;
                else if (name=="spectral") policy=WF_FIELD_SPECTRAL;
                else if (name=="geometric") policy=WF_FIELD_GEOMETRIC;
                else if (name=="auto") policy=WF_FIELD_AUTO;
                else require(name=="jacobi","unknown local preconditioner");
            }
            require(devices.front()<0 || policy==WF_FIELD_JACOBI || policy==WF_FIELD_GEOMETRIC,
                    "CUDA windows require Jacobi or geometric");
            require(devices.front()<0 || policy!=WF_FIELD_GEOMETRIC || !spill_rows,
                    "CUDA geometric requires resident window rows");
            require(!s.has("halo") || s.at("halo").size_value()==1,"expected halo one");
            if (s.has("chunk")) chunk=s.at("chunk").size_value();
            const auto budget=[&](const std::string& key,Index& value) {
                if (!s.has(key)) return;
                try { value=s.at(key).size_value(); }
                catch (const std::invalid_argument& e) { throw std::invalid_argument("solver."+key+": "+e.what()); }
            };
            budget("maxiter",maxiter);
            budget("local_maxiter",local_maxiter);
            if (s.has("rtol")) rtol=s.at("rtol").number();
            if (s.has("local_rtol")) local_rtol=s.at("local_rtol").number();
        }
        require(maxiter<=wf::iteration_limit,"invalid solver.maxiter");
        require(local_maxiter && local_maxiter<=wf::iteration_limit,"invalid solver.local_maxiter");
        require(chunk && chunk<=arrays::max_values && rtol>0 && rtol<1 &&
                local_rtol>0 && local_rtol<1,"invalid solver controls");
        Shape extent{};
        for (Index d=0; d<3; ++d) extent[d]=std::min(grid[d],chunk+2);
        (void)arrays::product(extent,arrays::max_values/3);
    }
};

struct Plan : SweepControls {
    Shape shape{};
    Vec spacing{};
    Index count=1;
    Path target,weights,mask,pairs;
    Path scratch;
    Index pair_count=0,hard_count=0;
    double pair_weight=3;
    bool gauge=true;
    decltype(&wf_field_solve_preconditioned_v1) preconditioned=wf_field_solve_preconditioned_v1;
    std::optional<ArrayReader> fixed,initial,reference,penalty;
    std::optional<double> scalar_penalty;
    Json::List hardware;
    bool cuda_graph=false;
    std::unique_ptr<void,device::CloseLibrary> cuda;
    device::Solver solve=wf_field_solve_v1;
    decltype(&wf_field_solve_replay_v1) cuda_replay=nullptr;
    disk::StencilStore archive;
    std::optional<Index> afv_cuts;
    std::map<Path,std::string> inputs;
    std::string digest;

    Plan(const Path& config, const Path& root, const std::string& binary) {
        require(binary.size()==64 && binary.find_first_not_of("0123456789abcdef")==std::string::npos,
                "invalid binary identity");
        require(!inside(config,root),"configuration in workspace");
        scratch=root.parent_path();
        inputs[config]=file_hash(config);
        const auto j=read_json(config);
        keys(j,{"schema","frame","calibration","sheet_step","grid","observations","solver",
                "fixed","initial","reference","reference_weight","pairs","pair_weight","constraints","fibres"});
        require(!j.has("constraints") || !j.has("fibres"),"choose explicit stencils or fibres");
        require(j.at("schema").str()=="sprezzatura-native-v1" && j.at("sheet_step").number()>0,
                "expected native prepared recipe");
        for (auto name : {"frame","calibration"})
            require(j.at(name).str().find_first_not_of(" \t\n\r")!=std::string::npos,
                    "missing frame or calibration");
        const auto& g=j.at("grid");
        keys(g,{"shape_zyx","origin_xyz","spacing_xyz"});
        for (auto name : {"shape_zyx","spacing_xyz","origin_xyz"})
            require(g.at(name).array().size()==3,"expected three coordinates");
        Vec origin{};
        for (Index d=0; d<3; ++d) {
            shape[d]=g.at("shape_zyx").array()[d].size_value();
            spacing[d]=g.at("spacing_xyz").array()[d].number();
            origin[d]=g.at("origin_xyz").array()[d].number();
            require(shape[d]>=2 && shape[d]<=(INT64_MAX-128)/8/count && spacing[d]>0,
                    "invalid or oversized grid");
            count*=shape[d];
        }
        read_controls(j,shape);
        const auto& obs=j.at("observations");
        keys(obs,{"target","weights","observed"});
        std::string identity="sprezzatura-sweeps-v1\n"+binary+quote_json(config.string());
        auto pin=[&](const Json& src) {
            if (!src.is_string()) keys(src,{"path","sha256"});
            const auto& name=(src.is_string() ? src : src.at("path")).str();
            require(!name.empty() && name.find('\0')==std::string::npos,"invalid source path");
            const auto path=fs::canonical(config.parent_path()/name);
            require(!inside(path,root) && !inside(root,path),"source overlaps workspace");
            identity+=quote_json(path.string());
            if (!inputs.contains(path)) inputs[path]=artifact_hash(path);
            require(src.is_string() || !src.has("sha256") || src.at("sha256").str()==inputs.at(path),
                    "source checksum mismatch");
            return path;
        };
        const arrays::Dims dims(shape.begin(),shape.end());
        target=pin(obs.at("target"));
        weights=pin(obs.at("weights"));
        mask=pin(obs.at("observed"));
        require(array_shape(target)==arrays::Dims{shape[0],shape[1],shape[2],3} &&
                array_shape(weights)==dims && array_shape(mask)==dims,"observation shape mismatch");

        auto grid=[&](const char* name,std::optional<ArrayReader>& reader) {
            if (!j.has(name)) return;
            reader.emplace(pin(j.at(name)));
            require(reader->shape()==dims,"constraint grid shape mismatch");
        };
        grid("fixed",fixed);
        grid("initial",initial);
        grid("reference",reference);
        require(bool(reference)==j.has("reference_weight"),"incomplete reference");
        if (reference) {
            const auto path=pin(j.at("reference_weight"));
            if (array_shape(path).empty()) {
                scalar_penalty=load_array(path).data.at(0);
                require(std::isfinite(*scalar_penalty) && *scalar_penalty>=0,"invalid reference weight");
                if (*scalar_penalty>0) gauge=false;
            } else {
                penalty.emplace(path);
                require(penalty->shape()==dims,"reference weight shape mismatch");
            }
        }
        if (j.has("pairs")) {
            pairs=pin(j.at("pairs"));
            pair_count=arrays::pair_count(pairs);
        }
        if (j.has("pair_weight")) {
            pair_weight=j.at("pair_weight").number();
            require(j.has("pairs") && std::isfinite(pair_weight) && pair_weight>=0,
                    "invalid pair weight");
        }
        if (j.has("constraints") || j.has("fibres")) {
            Recipe r;
            r.shape=shape;
            r.geometry={origin,spacing};
            if (j.has("constraints")) r.constraints.path=pin(j.at("constraints"));
            else {
                // Trace once over the entire aligned map. Cropping per
                // window would change ridge seeds and cut crossing curves.
                const auto& f=j.at("fibres");
                if (f.has("weight")) r.fibre_weight=f.at("weight").number();
                require(std::isfinite(r.fibre_weight) && r.fibre_weight>0,"invalid fibre weight");
                if (f.has("fibre_pairs")) {
                    parse_fibre_pairs(f,r);
                    r.fibre_pairs.path=pin(f.at("fibre_pairs"));
                } else if (f.has("afv")) {
                    keys(f,{"afv","geometry","source","weight","profile","max_pairs","lags_um","long_weight",
                            "winding","winding_manifest","winding_cuts","cut_phase_turns","cut_min_cosine"});
                    r.afv.path=pin(f.at("afv"));
                    if (f.has("geometry")) r.afv_geometry.path=pin(f.at("geometry"));
                    parse_afv_terms(f,r);
                    if (f.has("winding")) {
                        const auto& w=f.at("winding");
                        keys(w,{"probability","phase","embedding","feather"});
                        auto& tile=r.predictions.emplace_back();
                        tile.probability.path=pin(w.at("probability"));
                        tile.phase.path=pin(w.at("phase"));
                        if (w.has("embedding")) tile.embedding.path=pin(w.at("embedding"));
                        if (w.has("feather")) tile.feather.path=pin(w.at("feather"));
                    }
                    if (f.has("winding_manifest")) {
                        r.frame=j.at("frame").str();
                        index_winding(r,pin(f.at("winding_manifest")));
                        // AFV cuts read the scalar members. Validate the remaining vector fields once per tile.
                        for (const auto& tile:r.predictions) {
                            if (tile.air) continue;
                            (void)read_winding_member(tile.normal);
                            if (tile.gradient) (void)read_winding_member(tile.gradient);
                        }
                        for (const auto& [path,hash]:r.inputs) {
                            require(!inside(path,root) && !inside(root,path),"winding source overlaps workspace");
                            require(inputs.emplace(path,hash).first->second==hash,"changed winding source");
                        }
                    }
                    parse_afv_cuts(f,r,!r.predictions.empty(),std::any_of(r.predictions.begin(),r.predictions.end(),
                        [](const auto& p){return bool(p.embedding);}));
                    require(r.winding_cuts || r.predictions.empty(),"unused AFV predictions");
                    if (r.winding_cuts) afv_cuts=0;
                } else {
                    keys(f,{"qual","layout","weight","downsample","support"});
                    if (f.has("layout")) r.qual_layout=f.at("layout").str();
                    const auto factor=f.has("downsample") ? f.at("downsample").size_value() : 2;
                    require((r.qual_layout=="2ZYX" || r.qual_layout=="ZYX2") &&
                            (factor==2 || factor==4),"invalid Qual options");
                    r.downsample=static_cast<int>(factor);
                    require(disk::qual_supported(shape,r.downsample),"invalid Qual map extent");
                    r.qual.path=pin(f.at("qual"));
                    if (f.has("support")) r.qual_support.path=pin(f.at("support"));
                }
            }
            archive.read(r,mask,count,root.parent_path(),afv_cuts ? &*afv_cuts : nullptr);
        }
        archive.validate_loss(robust_delta>0);

        // A single remote prior or hard point fixes the constant mode
        // everywhere. Scan bounded *cores* only, before any local solve.
        if (fixed || penalty) cores([&](Shape lo,Shape hi) {
            if (fixed) {
                const auto pins=fixed->crop(lo,hi);
                for (double x:pins.data) {
                    require(!std::isinf(x),"invalid fixed value");
                    hard_count+=std::isfinite(x);
                }
            }
            if (penalty) {
                const auto values=penalty->crop(lo,hi);
                for (double x:values.data) {
                    require(std::isfinite(x) && x>=0,"invalid reference weight");
                    if (x>0) gauge=false;
                }
            }
        });
        gauge=gauge && !hard_count && !archive.absolute();
        if (devices.front()>=0) {
            const char* lib=std::getenv("WF_CUDA_LIBRARY");
            require(lib && Path(lib).is_absolute() && fs::canonical(lib)==Path(lib) &&
                    fs::is_regular_file(lib) && !inside(lib,root),"expected canonical WF_CUDA_LIBRARY");
            inputs[lib]=file_hash(lib);
            for (int ordinal:devices) {
                solve=device::cuda_solver(false,ordinal,cuda);
                const auto query=reinterpret_cast<decltype(&wf_cuda_get_identity_v1)>(
                    dlsym(cuda.get(),"wf_cuda_get_identity_v1"));
                require(query,"rebuild the CUDA plugin to enable device-bound checkpoints");
                wf_cuda_identity_v1 card{};
                char error[256]{};
                require(query(ordinal,&card,error)==0,error);
                std::string uuid;
                for (unsigned byte:card.uuid) {
                    constexpr char hex[]="0123456789abcdef";
                    uuid+=hex[byte>>4];
                    uuid+=hex[byte&15];
                }
                require(uuid.find_first_not_of('0')!=std::string::npos && card.major>0 &&
                        card.minor>=0 && card.runtime_version>0 && card.driver_version>0,
                        "incomplete CUDA identity");
                for (const auto& seen:hardware)
                    require(seen.at("uuid").str()!=uuid,"CUDA ordinals refer to the same device");
                hardware.emplace_back(Object{{"uuid",Json(uuid)},{"major",number(card.major)},
                    {"minor",number(card.minor)},{"runtime",number(card.runtime_version)},
                    {"driver_api",number(card.driver_version)}});
            }
            if (policy==WF_FIELD_GEOMETRIC) {
                preconditioned=device::cuda_preconditioned(cuda);
            }
            if (spill_rows) {
                cuda_replay=reinterpret_cast<decltype(cuda_replay)>(dlsym(cuda.get(),"wf_field_solve_replay_v1"));
                require(cuda_replay,"CUDA plugin lacks FP64 row replay");
            }
            const auto* mode=std::getenv("WF_CUDA_PCG_GRAPH");
            cuda_graph=mode && std::string_view(mode)=="1" && !spill_rows && policy==WF_FIELD_JACOBI;
            identity+=Json(hardware).dump();
            identity+=cuda_graph ? ":graph=1" : ":graph=0";
            require(inputs.at(lib)==file_hash(lib),"CUDA library changed during probe");
        }
        for (const auto& [path,hash] : inputs) identity+=quote_json(path.string())+hash;
        digest=wf::sha256(identity);
    }

    template<class F> void cores(F action) const {
        for (Index z=0;z<shape[0];z+=chunk)
            for (Index y=0;y<shape[1];y+=chunk)
                for (Index x=0;x<shape[2];x+=chunk) {
                    Shape lo{z,y,x},hi{};
                    for (Index d=0;d<3;++d) hi[d]=std::min(lo[d]+chunk,shape[d]);
                    action(lo,hi);
                }
    }

    void confirm() const {
        for (const auto& [path,hash] : inputs)
            require(artifact_hash(path)==hash,"changed observation or configuration");
    }
};

// One private NPY per sweep. Every write replaces complete FP64 row
// fragments. No mapping or buffer scales with the full volume size.
class Field {
    int fd;
    Path path_;
    static constexpr Index header_size=128;
    const arrays::Type type{"<f8"};

    void transfer(Index pos, unsigned char* data, Index bytes, bool writing) const {
        while (bytes) {
            auto n=writing ? ::pwrite(fd,data,bytes,pos) : ::pread(fd,data,bytes,pos);
            if (n<0 && errno==EINTR) continue;
            wf::sys::require_io(n>0,writing ? "cannot write sweep field" : "cannot read sweep field",path_);
            bytes-=n;
            data+=n;
            pos+=n;
        }
    }
public:
    explicit Field(const Path& path):fd(::open(path.c_str(),O_CREAT|O_EXCL|O_RDWR|O_NOFOLLOW|O_CLOEXEC,0600)),path_(path) {
        wf::sys::require_io(fd>=0,"cannot stage field",path);
    }
    ~Field(){ ::close(fd); }
    Field(const Field&)=delete;
    Field& operator=(const Field&)=delete;

    static std::string header_for(const Plan& p) {
        std::string header("\x93NUMPY\x01\x00",8);
        header+=static_cast<char>(header_size-10);
        header+='\0';
        header+="{'descr': '<f8', 'fortran_order': False, 'shape': (";
        for (auto n : p.shape) header+=std::to_string(n)+", ";
        header+="), }";
        require(header.size()<header_size,"grid header overflow");
        header.resize(header_size-1,' ');
        header+='\n';
        return header;
    }

    void create(const Plan& p) {
        auto header=header_for(p);
        transfer(0,reinterpret_cast<unsigned char*>(header.data()),header.size(),true);
#ifdef __linux__
        // Reserve every block now. A full disk then fails when the sweep
        // starts, not hours later in the middle of it.
        if (const int rc=::posix_fallocate(fd,0,static_cast<off_t>(header_size+p.count*8))) {
            errno=rc;
            wf::sys::require_io(false,"cannot reserve sweep field",path_);
        }
#else
        wf::sys::require_io(!::ftruncate(fd,header_size+p.count*8),"cannot size field",path_);
#endif
    }

    static Index bytes(const Plan& p) { return header_size+p.count*8; }

    void write(Index index, std::span<const double> values) {
        arrays::Bytes bytes(8*values.size());
        for (Index i=0; i<values.size(); ++i) type.encode(values[i],bytes.data()+8*i);
        transfer(header_size+8*index,bytes.data(),bytes.size(),true);
    }

    void seed(const Plan& p,bool include_initial) {
        if (!p.fixed && !(include_initial && p.initial)) return;
        p.cores([&](Shape lo,Shape hi) {
            const auto width=hi[2]-lo[2];
            Values x((hi[0]-lo[0])*(hi[1]-lo[1])*width);
            if (include_initial && p.initial) x=p.initial->crop(lo,hi).data;
            for (double v:x) require(std::isfinite(v),"invalid initial field");
            if (p.fixed) {
                const auto pins=p.fixed->crop(lo,hi);
                for (Index i=0;i<x.size();++i)
                    if (!std::isnan(pins.data[i])) x[i]=pins.data[i];
            }
            Index cursor=0;
            for (Index z=lo[0];z<hi[0];++z)
                for (Index y=lo[1];y<hi[1];++y) {
                    write((z*p.shape[1]+y)*p.shape[2]+lo[2],std::span(x).subspan(cursor,width));
                    cursor+=width;
                }
        });
        if (p.gauge) normalize(p.count);
    }

    void restore(const Path& path,Index count) {
        const arrays::File previous(path);
        require(previous.size()==header_size+8*count,"invalid field size");
        for (Index pos=header_size; pos<previous.size();) {
            auto b=previous.read(pos,std::min<Index>(1U<<20,previous.size()-pos));
            transfer(pos,b.data(),b.size(),true);
            pos+=b.size();
        }
    }

    void normalize(Index count) {
        arrays::Bytes bytes(65536);
        double shift=0;
        for (Index start=0; start<count; start+=bytes.size()/8) {
            const auto n=std::min(count-start,bytes.size()/8);
            transfer(header_size+start*8,bytes.data(),8*n,false);
            if (!start) shift=type.decode(bytes.data());
            if (!shift) break;
            for (Index i=0; i<n; ++i) {
                auto* ptr=bytes.data()+i*8;
                const auto x=type.decode(ptr)-shift;
                require(std::isfinite(x),"nonfinite gauge shift");
                type.encode(x,ptr);
            }
            transfer(header_size+start*8,bytes.data(),8*n,true);
        }
    }
    void sync() const { wf::sys::require_io(!::fsync(fd),"cannot sync staged field",path_); }
};

struct Window {
    Shape lo{},hi{},core_lo{},core_hi{},extent{};
    Values target,weights,x,fixed;
    disk::Rows rows;
    std::vector<uint8_t> support;

    Window(const Plan& p, const Path& field, Shape key, bool solve) {
        bool single=true;
        for (Index d=0; d<3; ++d) {
            core_lo[d]=key[d]*p.chunk;
            core_hi[d]=std::min(core_lo[d]+p.chunk,p.shape[d]);
            lo[d]=core_lo[d]-(core_lo[d]!=0);
            hi[d]=core_hi[d]+(core_hi[d]!=p.shape[d]);
            extent[d]=hi[d]-lo[d];
            single=single && p.chunk>=p.shape[d];
        }
        target=load_crop(p.target,arrays::Dims{lo[0],lo[1],lo[2],0},
                         arrays::Dims{hi[0],hi[1],hi[2],3}).data;
        weights=load_crop(p.weights,lo,hi).data;
        auto mask=load_crop(p.mask,lo,hi);
        x=load_crop(field,lo,hi).data;
        for (auto v : target) require(std::isfinite(v),"nonfinite target");
        for (auto v : weights) require(v>0 && std::isfinite(v),"invalid weight");
        support.reserve(x.size());
        for (auto v : mask.data) {
            require(v==0 || v==1,"nonbinary observed mask");
            support.push_back(static_cast<uint8_t>(v));
        }
        if (p.fixed) fixed=p.fixed->crop(lo,hi).data;
        else fixed.assign(x.size(),std::numeric_limits<double>::quiet_NaN());
        rows.robust_delta=p.robust_delta;
        if (p.spill_rows) {
            rows.replay=std::make_unique<disk::RowReplay>(p.scratch,x.size());
            if (!solve && p.robust_delta>0)
                rows.rhs_replay=std::make_unique<disk::RowReplay>(p.scratch,x.size());
        }
        if (!solve && p.gauge && lo==Shape{}) fixed.front()=0;
        if (p.reference) {
            const auto prior=p.reference->crop(lo,hi);
            auto lambda=p.penalty ? p.penalty->crop(lo,hi).data : Values(x.size(),*p.scalar_penalty);
            for (Index i=0;i<x.size();++i) {
                require(std::isfinite(prior.data[i]),"invalid reference value");
                if (lambda[i]) rows.add(i,lambda[i],prior.data[i],prior.data[i]);
            }
        }
        if (p.pair_count || p.archive.size()) {
            const disk::Crop crop(p.shape,lo,hi,field,p.fixed ? &*p.fixed : nullptr);
            rows.pairs(crop,p.pairs,p.pair_count,p.count,p.pair_weight);
            p.archive.restrict_to(crop,rows,x,solve ? std::span<const double>{} : std::span<const double>(fixed));
        }
        rows.monotonicity(extent,core_lo,core_hi,lo,p.spacing,p.min_normal_rate,target,weights,support,x,fixed);
        rows.flush_replays();
        if (solve && !single) {
            // Freeze the complete exterior, including a final singleton
            // neighbour whose outer face lies on the physical boundary.
            Index i=0;
            for (Index z=lo[0]; z<hi[0]; ++z)
                for (Index y=lo[1]; y<hi[1]; ++y)
                    for (Index a=lo[2]; a<hi[2]; ++a,++i)
                        if (z<core_lo[0] || z>=core_hi[0] || y<core_lo[1] || y>=core_hi[1] ||
                            a<core_lo[2] || a>=core_hi[2]) fixed[i]=x[i];
        } else if (p.gauge && lo==Shape{}) fixed.front()=0;
    }

    wf_field_input_v1 input(const Plan& p) const {
        wf_field_input_v1 in{};
        std::copy(extent.begin(),extent.end(),in.shape_zyx);
        std::copy(p.spacing.begin(),p.spacing.end(),in.spacing_xyz);
        in.nodes=x.size();
        in.initial=x.data();
        in.target_xyz=target.data();
        in.weights=weights.data();
        in.fixed=fixed.data();
        in.rtol=p.local_rtol;
        in.maxiter=p.local_maxiter;
        in.device=-1;
        rows.bind(in,false);
        return in;
    }

    Values compute(const Plan& p,int device_id) const {
        auto in=input(p);
        in.device=device_id;
        Values result(in.nodes);
        wf_field_report_v1 report{};
        char error[256]{};
        // Name the window and lane, so a failure in a long sweep can be found.
        const auto where=[&] {
            std::string text=" (window at z="+std::to_string(lo[0])+" y="+std::to_string(lo[1])+
                " x="+std::to_string(lo[2])+" on ";
            return text+(device_id<0 ? std::string("cpu") : "cuda:"+std::to_string(device_id))+")";
        };
        auto failed=[&] {
            error[sizeof(error)-1]=0;
            return std::runtime_error((device_id<0 ? wf::error_text(error) : std::string(error))+where());
        };
        if (rows.replay && device_id>=0) {
            const wf::detail::ReplaySource source{*rows.replay,in.nodes};
            require(p.cuda_replay,"missing CUDA replay solver");
            if (p.cuda_replay(&in,&source,wf::detail::ReplaySource::visit,result.data(),
                              result.size(),&report,error))
                throw failed();
        } else if (rows.replay) {
            try {
                report=wf::detail::replay_solve(in,result.data(),*rows.replay,p.policy,
                    [&](const auto& visit) { rows.replay->visit_rows(visit); });
            } catch (const std::exception& e) { throw std::runtime_error(std::string(e.what())+where()); }
        } else if (p.policy!=WF_FIELD_JACOBI) {
            wf_field_preconditioner_v1 metadata{};
            if (p.preconditioned(&in,p.policy,result.data(),result.size(),&report,&metadata,error))
                throw failed();
        } else if (p.solve(&in,result.data(),result.size(),&report,error))
            throw failed();
        if (!(report.converged && std::isfinite(report.residual_norm) && report.residual_norm>=0 &&
              std::isfinite(report.residual_scale) && report.residual_scale>0 &&
              report.residual_norm<=in.rtol*report.residual_scale))
            throw std::runtime_error("local PCG budget exhausted after "+std::to_string(report.iterations)+
                                     " iterations"+where());
        if (device_id>=0)
            for (Index i=0;i<result.size();++i)
                if (!(std::isfinite(result[i]) && (std::isnan(fixed[i]) || fixed[i]==result[i])))
                    throw std::runtime_error("invalid CUDA field or altered fixed value"+where());
        return result;
    }

    void commit(const Plan& p,Field& file,const Values& result) const {
        for (Index z=core_lo[0]; z<core_hi[0]; ++z)
            for (Index y=core_lo[1]; y<core_hi[1]; ++y) {
                const auto src=((z-lo[0])*extent[1]+y-lo[1])*extent[2]+core_lo[2]-lo[2];
                const auto dst=(z*p.shape[1]+y)*p.shape[2]+core_lo[2];
                file.write(dst,std::span(result).subspan(src,core_hi[2]-core_lo[2]));
            }
    }
};

// The one-node halo reads at most the 26 adjacent cores. For any earlier
// neighbour in ZYX order, 4*dz+2*dy+dx is strictly negative. Equal ranks
// are independent. Keep reads and writes on the coordinator and bound
// outstanding solves by the number of lanes. Cross-core sparse constraints
// may reach beyond the halo, so they retain the original serial order.
template<class Stop>
bool update_windows(const Plan& p,const Path& path,Field& file,Stop stop) {
    const auto lanes=p.devices.size();
    Index total=1, finished=0;
    for (Index d=0;d<3;++d) total*=(p.shape[d]-1)/p.chunk+1;
    if (lanes==1 || p.pair_count || p.archive.size()) {
        Index slot=0;
        for (Index z=0; z<p.shape[0]; z+=p.chunk)
            for (Index y=0; y<p.shape[1]; y+=p.chunk)
                for (Index x=0; x<p.shape[2]; x+=p.chunk) {
                    if (stop()) return false;
                    Window window(p,path,{z/p.chunk,y/p.chunk,x/p.chunk},true);
                    window.commit(p,file,window.compute(p,p.devices[slot++%lanes]));
                    events::progress("windows",++finished,total);
                }
        return true;
    }
    const Index zmax=(p.shape[0]-1)/p.chunk, ymax=(p.shape[1]-1)/p.chunk,
                xmax=(p.shape[2]-1)/p.chunk;
    std::vector<Window> windows;
    windows.reserve(lanes);
    std::vector<std::future<Values>> results;
    auto flush=[&] {
        for (Index i=0;i<results.size();++i) windows[i].commit(p,file,results[i].get());
        finished+=results.size();
        if (!results.empty()) events::progress("windows",finished,total);
        results.clear();
        windows.clear();
    };
    Index slot=0;
    for (Index rank=0;rank<=4*zmax+2*ymax+xmax;++rank) {
        const Index tail=2*ymax+xmax;
        const Index first_z=rank>tail ? (rank-tail+3)/4 : 0;
        for (Index z=first_z;z<=std::min(rank/4,zmax);++z) {
            const Index r=rank-4*z;
            const Index first_y=r>xmax ? (r-xmax+1)/2 : 0;
            for (Index y=first_y;y<=std::min(r/2,ymax);++y) {
                if (stop()) return false;
                auto& w=windows.emplace_back(p,path,Shape{z,y,r-2*y},true);
                const int ordinal=p.devices[slot++%lanes];
                results.push_back(std::async(std::launch::async,[&w,&p,ordinal] {
                    return w.compute(p,ordinal);
                }));
                if (windows.size()==lanes) flush();
            }
        }
        flush();
    }
    return true;
}

// Check the reopened, gauge-normalized field. A node counted as a halo
// never contributes twice to the global residual.
wf_global_v1 verify_global(const Plan& p,const Path& field) {
    wf_global_v1 state{};
    state.chunk=p.chunk;
    state.rtol=p.rtol;
    std::copy(p.shape.begin(),p.shape.end(),state.shape);
    for (;;) {
        Shape key{},lo{},hi{};
        char error[256]{};
        auto rc=wf_global_next_v1(&state,key.data(),lo.data(),hi.data(),error);
        if (rc==2) break;
        require(!rc,wf::error_text(error).c_str());
        const Window zone(p,field,key,false);
        require(lo==zone.lo && hi==zone.hi,"wrong verification window");
        const auto in=zone.input(p);
        auto rhs=in;
        zone.rows.bind(rhs,true);
        wf_global_norm_v1 region{};
        if (zone.rows.replay) {
            if (zone.rows.rhs_replay)
                wf::detail::replay_global(state,in,rhs,zone.support.data(),zone.support.size(),
                                          region,*zone.rows.replay,*zone.rows.rhs_replay);
            else wf::detail::replay_global(state,in,zone.support.data(),zone.support.size(),region,*zone.rows.replay);
        } else require(!wf_global_add_v1(&state,&in,&rhs,zone.support.data(),zone.support.size(),&region,error),error);
    }
    require(state.fixed_error==0 && state.total.free_nodes==p.count-p.hard_count-Index(p.gauge),
            "invalid global anchors");
    return state;
}

struct Lock {
    int fd;
    Lock(const Path& root,int mode):fd(open(root.c_str(),O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC)) {
        wf::sys::require_io(fd>=0,"invalid workspace");
        if (flock(fd,mode|LOCK_NB)) {
            close(fd);
            throw std::runtime_error("sweep workspace is busy");
        }
    }
    ~Lock(){ close(fd); }
    Lock(const Lock&)=delete;
    Lock& operator=(const Lock&)=delete;
};

void sync_path(const Path& path) {
    int fd=open(path.c_str(),O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
    wf::sys::require_io(fd>=0,"cannot open for sync",path);
    auto result=fsync(fd);
    wf::sys::require_io(!close(fd) && !result,"cannot sync checkpoint",path);
}

struct Stage {
    Path dir;
    explicit Stage(const Path& root) {
        auto path=(root/".sweep-XXXXXX").string();
        wf::sys::require_io(mkdtemp(path.data()),"cannot stage sweep");
        dir=path;
    }
    ~Stage(){
        if (!dir.empty()) {
            std::error_code ec;
            fs::remove_all(dir,ec);
        }
    }
    void publish(const Path& destination,const Json& receipt) {
        const auto path=dir/"receipt.json";
        std::ofstream out(path);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out<<receipt.dump()<<'\n';
        out.close();
        require(read_json(path).dump()==receipt.dump(),"checkpoint readback failed");
        sync_path(path);
        sync_path(dir);
#ifdef __linux__
        wf::sys::require_io(!renameat2(AT_FDCWD,dir.c_str(),AT_FDCWD,destination.c_str(),RENAME_NOREPLACE),
                "cannot publish sweep");
#elif defined(__APPLE__)
        wf::sys::require_io(!renamex_np(dir.c_str(),destination.c_str(),RENAME_EXCL),"cannot publish sweep");
#else
        throw std::runtime_error("atomic directory publication unavailable");
#endif
        dir.clear();
        sync_path(destination.parent_path());
    }
};

// A killed writer can leave a full-size unpublished copy. Only reclaim
// private stage files after the caller has validated the entire workspace.
void reclaim_stages(const Path& root) {
    for (const auto& entry:fs::directory_iterator(root)) {
        const auto name=entry.path().filename().string();
        if (!name.starts_with(".sweep-") || name.size()!=13 ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",7)
                !=std::string::npos ||
            !fs::is_directory(entry.symlink_status())) continue;
        const auto known=[](const fs::directory_entry& item) {
            const auto file=item.path().filename();
            return (file=="field.npy" || file=="receipt.json" || file=="PRUNED") &&
                   fs::is_regular_file(item.symlink_status());
        };
        if (!std::all_of(fs::directory_iterator(entry.path()),fs::directory_iterator{},known)) continue;
        fs::remove(entry.path()/"field.npy");
        fs::remove(entry.path()/"receipt.json");
        fs::remove(entry.path()/"PRUNED");
        fs::remove(entry.path());
        events::warning("stale_staging","removed unpublished sweep copy "+name);
    }
}

Path generation(const Path& root,Index sweep) {
    return root/("sweep-"+std::to_string(sweep));
}

constexpr std::string_view pruning_notice="field removed by --keep-sweeps; receipt.json keeps its sha256\n";

bool marked_for_pruning(const Path& dir) {
    const auto marker=dir/"PRUNED";
    if (!fs::exists(fs::symlink_status(marker))) return false;
    const arrays::File file(marker);
    require(file.size()==pruning_notice.size(),"invalid sweep retention marker");
    const auto bytes=file.read(0,file.size());
    require(std::equal(bytes.begin(),bytes.end(),pruning_notice.begin()),"invalid sweep retention marker");
    return true;
}

// A restart may need the space before it can allocate even one new
// generation. The caller holds the exclusive lock and verified all fields.
void retain_fields(const Path& root,Index stored,Index keep,Index& cursor) {
    if (stored<=keep) return;
    for (;cursor<stored-keep;++cursor) {
        const auto old=generation(root,cursor);
        if (!fs::exists(fs::symlink_status(old/"field.npy"))) continue;
        if (!marked_for_pruning(old)) {
            Stage stage(root);
            const auto path=stage.dir/"PRUNED";
            std::ofstream marker(path);
            marker.exceptions(std::ios::failbit|std::ios::badbit);
            marker<<pruning_notice;
            marker.close();
            sync_path(path);
            fs::rename(path,old/"PRUNED");
        }
        // After a crash either the original field or the durable marker
        // must remain. Replaying the case with both present is safe.
        sync_path(old);
        fs::remove(old/"field.npy");
        sync_path(old);
    }
}

Json report(const Plan& p,const wf_global_v1& state,Index n,
            const std::string& hash,const std::string& parent) {
    Object receipt{{"schema",Json(std::string("sprezzatura-sweeps-v1"))},
        {"problem_sha256",Json(p.digest)},{"previous_sha256",Json(parent)},
        {"sweeps",number(n)},{"chunk",number(p.chunk)},{"windows",number(state.completed)},
        {"field_sha256",Json(hash)},{"field",Json((generation({},n)/"field.npy").string())},
        {"residual",number(state.total.norm)},{"rhs_norm",number(state.total.rhs_norm)},
        {"implicit_gauge",Json(p.gauge)},{"max_anchor_error",number(state.fixed_error)},
        {"relative",state.relative<0 || !std::isfinite(state.relative) ? Json{} : number(state.relative)},
        {"free_nodes",number(state.total.free_nodes)},
        {"pair_rows",number(p.pair_count)},{"stencil_rows",number(p.archive.size())},
        {"observed_nodes",number(state.total.observed_nodes)},{"rtol",number(p.rtol)},
        {"status",Json(std::string(state.converged ? "COMPLETE" : "PAUSED"))},
        {"global_converged",Json(bool(state.converged))},{"physical_review",Json(std::string("unassessed"))}};
    if (p.afv_cuts) receipt["afv_cuts"]=number(*p.afv_cuts);
    if (p.spill_rows) receipt["spill_rows"]=Json(true);
    if (p.robust_delta>0) receipt["robust_delta"]=number(p.robust_delta);
    if (p.min_normal_rate>0) receipt["min_normal_rate"]=number(p.min_normal_rate);
    if (p.policy!=WF_FIELD_JACOBI)
        receipt["preconditioner"]=Json(std::string(p.policy==WF_FIELD_AMG ? "amg" :
            p.policy==WF_FIELD_AUTO ? "auto" : p.policy==WF_FIELD_GEOMETRIC ? "geometric" : "spectral"));
    if (p.cuda_replay) receipt["row_operator"]=Json(std::string("host-paged-fp64"));
    if (p.devices.front()>=0 || p.devices.size()>1) {
        Json::List lanes;
        for (int id:p.devices) lanes.emplace_back(id<0?std::string("cpu"):"cuda:"+std::to_string(id));
        receipt["lanes"]=Json(std::move(lanes));
        if (!p.hardware.empty()) {
            receipt["cuda_identity"]=Json(p.hardware);
            receipt["cuda_graph"]=Json(p.cuda_graph);
        }
        receipt["schedule"]=Json(std::string(p.devices.size()>1 && !p.pair_count && !p.archive.size()
            ? "wavefront":"zyx"));
    }
    return Json(std::move(receipt));
}

Path workspace(const Path& output) {
    require(output.has_filename() && output.filename()!="." && output.filename()!="..",
            "invalid sweep workspace");
    return fs::canonical(fs::absolute(output).parent_path())/output.filename();
}

Json run_identity(const Plan& p,const Path& path,const std::string& binary) {
    return Json(Object{{"schema",Json(std::string("sprezzatura-sweep-run-v1"))},
        {"problem_sha256",Json(p.digest)},{"binary_sha256",Json(binary)},
        {"config",Json(path.string())},{"config_sha256",Json(p.inputs.at(path))}});
}

struct History {
    Index stored;
    Json result;
    std::string parent;
    bool sealed;
};

// Both readers hold a workspace lease. This path never allocates a new
// generation or repairs a missing completion record.
History check_history(const Path& root,const Plan& p,const Json& identity) {
    std::string parent=file_hash(root/"receipt.json");
    require(read_json(root/"receipt.json").dump()==identity.dump(),"changed inputs or executable");
    Index stored=0;
    for (const auto& item : fs::directory_iterator(root))
        if (item.path().filename().string().starts_with("sweep-")) ++stored;
    require(stored<=wf::iteration_limit+1,"invalid sweep history");
    Json result;
    for (Index n=0; n<stored; ++n) {
        const auto dir=generation(root,n);
        require(fs::is_directory(fs::symlink_status(dir)),"missing or invalid sweep generation");
        // --keep-sweeps removes old fields after writing PRUNED. The receipt
        // chain still binds their hashes. The latest field always stays.
        const bool marked=marked_for_pruning(dir);
        require(!marked || n+1<stored,"latest sweep marked for pruning");
        const bool pruned=marked && !fs::exists(fs::symlink_status(dir/"field.npy"));
        const auto receipt=file_hash(dir/"receipt.json");
        result=read_json(dir/"receipt.json");
        const auto hash=pruned ? result.at("field_sha256").str() : file_hash(dir/"field.npy");
        require(result.at("schema").str()=="sprezzatura-sweeps-v1" &&
                result.at("field").str()==(generation({},n)/"field.npy").string() &&
                hash.size()==64 && hash.find_first_not_of("0123456789abcdef")==std::string::npos &&
                result.at("sweeps").size_value()==n && result.at("previous_sha256").str()==parent &&
                result.at("problem_sha256").str()==p.digest && result.at("field_sha256").str()==hash &&
                (n+1==stored || !result.at("global_converged").boolean()),"damaged sweep history");
        if (n+1==stored) {
            // The continuation reader uses a fixed offset and raw C-order
            // FP64. Reject even a rehashed NPY with a different layout.
            const arrays::File field(dir/"field.npy");
            const auto header=Field::header_for(p);
            const auto bytes=field.read(0,header.size());
            require(field.size()==Field::bytes(p) &&
                    std::string(bytes.begin(),bytes.end())==header,"invalid sweep field layout");
            const auto state=verify_global(p,dir/"field.npy");
            require(report(p,state,n,hash,parent).dump()==result.dump(),"saved global residual changed");
        }
        parent=receipt;
    }
    const auto seal=root/"complete";
    const bool sealed=fs::exists(fs::symlink_status(seal));
    if (sealed) {
        require(stored && result.at("global_converged").boolean() &&
                fs::is_directory(fs::symlink_status(seal)) &&
                fs::is_regular_file(fs::symlink_status(seal/"receipt.json")) &&
                read_json(seal/"receipt.json").dump()==result.dump(),"invalid completion seal");
    }
    p.confirm();
    return {stored,std::move(result),std::move(parent),sealed};
}

} // namespace

void prep::validate_sweep_controls(const Json& recipe,Shape grid) {
    SweepControls{}.read_controls(recipe,grid);
}

std::string verify_sweeps(const Path& config,const Path& output,const std::string& binary_sha256) {
    const auto root=workspace(output);
    Lock lock(root,LOCK_SH);
    const auto path=fs::canonical(config);
    const Plan p(path,root,binary_sha256);
    const auto history=check_history(root,p,run_identity(p,path,binary_sha256));
    require(history.stored,"no committed sweep");
    const auto& result=history.result;
    require(history.sealed==result.at("global_converged").boolean(),"missing sweep completion seal");
    const auto dir=generation(root,history.stored-1);
    require(file_hash(dir/"field.npy")==result.at("field_sha256").str() &&
            file_hash(dir/"receipt.json")==history.parent,"sweep changed during audit");
    return result.dump();
}

std::string scroll_solve(const Path& config,const RunOptions& options) {
    require(options.until.empty(),"invalid sweep workspace");
    require(!options.keep_sweeps || *options.keep_sweeps>0,"must keep at least one sweep");
    const auto root=workspace(options.output);
    const auto path=fs::canonical(config);
    const Plan p(path,root,options.binary_sha256);
    const auto target=options.iterations.value_or(p.maxiter);
    require(target<=wf::iteration_limit,"too many sweeps");
    const auto identity=run_identity(p,path,options.binary_sha256);
    if (!fs::exists(fs::symlink_status(root))) Stage(root.parent_path()).publish(root,identity);
    Lock lock(root,LOCK_EX);
    auto [stored,result,parent,sealed]=check_history(root,p,identity);
    require(!options.iterations || !stored || target>=stored-1,"cannot rewind sweep cursor");
    events::Stage watched("scroll.solve");
    events::log_info("scroll.solve", "starting global sweep solve",
                     R"({"stored_sweeps":)" + std::to_string(stored) +
                     R"(,"target_sweeps":)" + std::to_string(target) +
                     R"(,"chunk":)" + std::to_string(p.chunk) +
                     R"(,"nodes":)" + std::to_string(p.count) +
                     R"(,"pair_rows":)" + std::to_string(p.pair_count) +
                     R"(,"stencil_rows":)" + std::to_string(p.archive.size()) +
                     R"(,"lanes":)" + std::to_string(p.devices.size()) +
                     R"(,"cuda_graph":)" + (p.cuda_graph ? "true" : "false") +
                     R"(,"sealed":)" + (sealed ? "true" : "false") + "}");
    const auto seal=root/"complete";
    const auto stop=[&]{return (options.stop && options.stop()) || fs::exists(fs::symlink_status(root/"STOP"));};
    reclaim_stages(root);
    Index prune_cursor=0;
    if (options.keep_sweeps) retain_fields(root,stored,*options.keep_sweeps,prune_cursor);
    bool paused_mid_sweep = false;
    for (Index n=stored; n<=target; ++n) {
        if (n && (result.at("global_converged").boolean() || stop())) break;
        {
            // Fail before the sweep, not hours into it.
            const auto need=Field::bytes(p);
            const auto free=fs::space(root).available;
            if (free<need)
                throw std::system_error(ENOSPC,std::generic_category(),
                    "sweep "+std::to_string(n)+" needs "+std::to_string(need)+" bytes, "+
                    std::to_string(free)+" free in "+root.string()+
                    (options.keep_sweeps ? "" : " (use --keep-sweeps to drop old sweep fields)"));
        }
        Stage stage(root);
        const auto path=stage.dir/"field.npy";
        {
            Field file(path);
            file.create(p);
            if (!n) file.seed(p,true);
            else if (result.at("rhs_norm").number()==0) {
                // A homogeneous reduced system has the exact zero solution.
                // Discard a nonzero warm start instead of chasing zero rtol.
                file.seed(p,false);
            } else {
                file.restore(generation(root,n-1)/"field.npy",p.count);
                require(file_hash(path)==result.at("field_sha256").str(),"sweep seed changed");
                if (!update_windows(p,path,file,stop)) {
                    paused_mid_sweep = true;
                    break;
                }
                // Preserve all absolute terms. A shift is valid only for
                // a translation-invariant objective.
                if (p.gauge) file.normalize(p.count);
            }
            file.sync();
        }
        const auto state=verify_global(p,path);
        result=report(p,state,n,file_hash(path),parent);
        events::progress("sweeps",n,target,state.relative<0 ? std::optional<double>{} : state.relative);
        events::log_info("scroll.solve", "completed sweep " + std::to_string(n),
                         R"({"sweep":)" + std::to_string(n) +
                         R"(,"windows":)" + std::to_string(state.completed) +
                         R"(,"residual":)" + result.at("residual").dump() +
                         R"(,"rhs_norm":)" + result.at("rhs_norm").dump() +
                         R"(,"relative":)" + result.at("relative").dump() +
                         R"(,"converged":)" + (state.converged ? "true" : "false") + "}");
        p.confirm();
        require(parent==file_hash((n ? generation(root,n-1) : root)/"receipt.json"),
                "checkpoint changed during sweep");
        auto dir=generation(root,n);
        stage.publish(dir,result);
        parent=file_hash(dir/"receipt.json");
        if (options.keep_sweeps) retain_fields(root,n+1,*options.keep_sweeps,prune_cursor);
    }
    if (paused_mid_sweep) {
        events::log_warn("scroll.solve", "sweep solve paused mid-sweep");
        watched.done("paused");
        return result.dump();
    }
    const bool converged = result.at("global_converged").boolean();
    if (converged && !sealed) Stage(root).publish(seal,result);
    watched.done(converged ? "ok" : "paused");
    return result.dump();
}
} // namespace wf::flow
