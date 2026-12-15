#include "wf/recovery.hpp"
#include "wf/session.hpp"
#include "wf/sweeps.hpp"
#include "arrays_detail.hpp"
#include "transactions.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <openssl/evp.h>
#include <memory>
#include <sys/stat.h>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Index=std::size_t;
using Object=Json::Object;
using arrays::Dims;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(std::string("recover-field: ")+message);
}

void keys(const Json& j,std::initializer_list<std::string_view> allowed) {
    for (const auto& [key,value]:j.object())
        check(std::find(allowed.begin(),allowed.end(),key)!=allowed.end(),"unknown request key");
}

bool present(const Path& path) { return fs::exists(fs::symlink_status(path)); }

bool nested(const Path& path,const Path& dir) {
    auto relative=path.lexically_relative(dir);
    return !relative.empty() && *relative.begin()!="..";
}

Path local(const Path& base,const Json& source) {
    const auto& name=source.str();
    check(!name.empty() && name.find('\0')==std::string::npos,"invalid input path");
    const Path path=base/name;
    check(!fs::is_symlink(fs::symlink_status(path)),"symbolic link input");
    return fs::canonical(path);
}

bool digest(const std::string& s) {
    return s.size()==64 && s.find_first_not_of("0123456789abcdef")==std::string::npos;
}

// Never create historical locks. An offline tile can have no writer lock.
// Refuse replacement, removal or late acquisition of an absent lock file.
class Shared {
    Path path;
    int fd=-1;
public:
    Shared(const Path& path,bool required):path(path) {
        if (!required && !present(path)) return;
        fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
        if (fd<0) throw std::runtime_error("cannot open historical lock");
        try {
            check(flock(fd,LOCK_SH|LOCK_NB)==0,"checkpoint in use");
            confirm();
        } catch (...) {
            close(fd);
            throw;
        }
    }
    ~Shared() { if (fd>=0) close(fd); }
    Shared(const Shared&)=delete;
    Shared& operator=(const Shared&)=delete;
    void confirm() const {
        if (fd<0) { check(!present(path),"checkpoint lock appeared"); return; }
        struct stat a{},b{};
        check(fstat(fd,&a)==0 && lstat(path.c_str(),&b)==0 && S_ISREG(a.st_mode) &&
              a.st_dev==b.st_dev && a.st_ino==b.st_ino,"invalid or replaced checkpoint lock");
    }
};

// One row at a time into a private, uncommitted C-order NPY volume.
class Volume {
    std::ofstream file;
    Shape shape;
    arrays::Type type;
    Index channels;
    static constexpr Index header=128;
public:
    Volume(const Path& path,Shape shape,const char* dtype,Index channels=1):
        file(path,std::ios::binary),shape(shape),type(dtype),channels(channels) {
        file.exceptions(std::ios::badbit|std::ios::failbit);
        arrays::product(shape,(std::numeric_limits<std::streamoff>::max()-header)/channels/type.width);
        std::string s("\x93NUMPY\x01\x00",8);
        s.push_back(char(header-10));
        s.push_back('\0');
        s+="{'descr': '"+type.name+"', 'fortran_order': False, 'shape': (";
        for (auto n:shape) s+=std::to_string(n)+",";
        if (channels!=1) s+=std::to_string(channels)+",";
        s+="), }";
        check(s.size()<header,"oversized volume header");
        s.resize(header-1,' ');
        s.push_back('\n');
        file.write(s.data(),s.size());
    }
    void store(Shape lo,Shape hi,std::span<const double> data) {
        Index width=channels*(hi[2]-lo[2]),cursor=0;
        check(data.size()==width*(hi[0]-lo[0])*(hi[1]-lo[1]),"invalid core size");
        arrays::Bytes row(width*type.width);
        for (Index z=lo[0];z<hi[0];++z) for (Index y=lo[1];y<hi[1];++y) {
            Index offset=(z*shape[1]+y)*shape[2]+lo[2];
            for (Index i=0;i<width;++i) type.encode(data[cursor++],row.data()+type.width*i);
            file.seekp(header+offset*channels*type.width);
            file.write(reinterpret_cast<const char*>(row.data()),row.size());
        }
    }
    void finish() { file.close(); }
};

struct Domain {
    Shape shape{};
    Index chunk=0,cores=1,sweep=0,next=0,stored=0;
    bool coarse=false,pending_correction=false;
    std::map<Path,std::string> auxiliary;

    void confirm_auxiliary(const Path& root) const {
        for (const auto& [name,sha]:auxiliary) {
            const auto path=root/name;
            check(fs::is_regular_file(fs::symlink_status(path)) && file_hash(path)==sha,
                  "missing or changed coarse sidecar");
        }
    }

    Object geometry;
    bool implicit_gauge=false;

    Domain(const Json& checkpoint,bool detached,bool committed) {
        const auto& id=checkpoint.at("identity");
        const auto& source=id.at("source_identity");
        const auto& grid=source.at(detached?"geometry":"grid");
        const auto& frame=detached?grid:source;
        check(id.at("schema").str()=="winding-block-solve-v1","unknown checkpoint schema");
        check(!id.has("order_scope"),"partial-domain checkpoint");
        coarse=id.has("coarse");
        check(!coarse || committed,"coarse checkpoint requires committed_seed");
        const auto& boundary=id.at("boundary").str();
        implicit_gauge=boundary=="natural-zero-gauge" || boundary=="caller-fixed-auto-zero-gauge";
        check(implicit_gauge || boundary=="natural-constraint-offset" || boundary=="caller-fixed",
              "unknown historical boundary");
        for (auto key:{"checkpoint_codec_revision","exterior_constraints_revision"}) if (id.has(key)) {
            const auto revision=id.at(key).size_value();
            check(revision==1 || revision==2,"unknown historical revision");
        }
        chunk=id.at("chunk").size_value();
        check(chunk && chunk==checkpoint.at("chunk").size_value(),"invalid chunk");
        const auto& dims=grid.at("shape_zyx");
        check(dims.array().size()==3 && dims.dump()==id.at("shape").dump() &&
              dims.dump()==checkpoint.at("shape").dump(),"checkpoint domain mismatch");
        for (Index d=0;d<3;++d) {
            shape[d]=dims.array()[d].size_value();
            check(shape[d]>=2 && shape[d]<=INT64_MAX/8/cores,"unsupported grid shape");
            cores*=1+(shape[d]-1)/chunk;
        }

        geometry["shape_zyx"]=dims;
        for (auto key:{"origin_xyz","spacing_xyz"}) {
            const auto& a=grid.at(key).array();
            const auto& b=id.at(key).array();
            check(a.size()==3 && b.size()==3,"invalid grid geometry");
            for (Index d=0;d<3;++d)
                check(a[d].number()==b[d].number() &&
                      (std::string_view(key)!="spacing_xyz" || a[d].number()>0),"grid geometry mismatch");
            geometry[key]=grid.at(key);
        }
        check(!frame.at("frame").str().empty() && frame.at("voxel_um").number()>0 &&
              frame.at("sheet_step").number()>0,"invalid historical frame");
        for (auto key:{"frame","voxel_um","sheet_step"}) geometry[key]=frame.at(key);
        const auto& progress=checkpoint.at("progress");
        sweep=progress.at("sweep").size_value();
        const auto& history=progress.at("completed_sweeps").array();
        next=progress.at("next_block").size_value();
        check(sweep && sweep<=id.at("sweeps").size_value() && next && next<=cores &&
              history.size()==sweep-Index(next<cores),"invalid historical cursor");
        check(next==cores || committed,"unfinished sweep requires committed_seed");
        stored=sweep==1?next:cores;
        check(checkpoint.at("chunks").object().size()==stored,"incomplete core inventory");
        if (committed) {
            check(!source.has("order") && !id.has("colours") &&
                  id.at("sweeps").size_value()==source.at("execution").at("sweeps").size_value() &&
                  progress.at("sweep_max_update").number()>=0,
                  "committed seed requires standard sequential traversal");
        }
        if (coarse) {
            const auto& spec=id.at("coarse");
            const auto& state=progress.at("coarse");
            const auto& op=progress.at("coarse_operator");
            const auto& sha=state.at("correction_sha256").str();
            const auto& op_sha=op.at("sha256").str();
            // The operator can publish the next correction before the
            // first block write advances the durable sweep cursor.
            const auto correction_sweep=state.at("sweep").size_value();
            const bool upcoming=next==cores && sweep<id.at("sweeps").size_value() &&
                                correction_sweep==sweep+1;
            pending_correction=upcoming || next<cores;
            check(spec.at("kind").str()=="trilinear" && spec.at("revision").size_value()==2 &&
                  spec.at("factor").size_value()>=2 && spec.at("floor").number()>=0 &&
                  spec.at("floor").number()<1 &&
                  (spec.at("step").str()=="energy" || spec.at("step").str()=="unit") &&
                  state.at("stage").str()=="apply" && (correction_sweep==sweep || upcoming) &&
                  digest(sha) && digest(op_sha),"invalid coarse state");
            std::string name="COARSE_CORRECTION.npy";
            if (state.has("correction_file")) {
                name=state.at("correction_file").str();
                check(name=="COARSE_CORRECTION."+sha+".npy","invalid correction generation");
            }
            auxiliary.emplace(name,sha);
            auxiliary.emplace("COARSE_OPERATOR.npz",op_sha);
        } else check(!progress.has("coarse") && !progress.has("coarse_operator"),
                     "unexpected coarse state");
        for (Index i=0;i<history.size();++i) {
            const auto& item=history[i];
            check(item.at("sweep").size_value()==i+1 && item.at("cores").size_value()==cores &&
                  item.at("max_core_update").number()>=0,"invalid sweep history");
        }
    }

    template<class Fn> void visit(Fn fn) const {
        Shape last{};
        for (Index d=0;d<3;++d) last[d]=(shape[d]-1)/chunk;
        for (Index z=0;z<=last[0];++z)
            for (Index y=0;y<=last[1];++y)
                for (Index x=0;x<=last[2];++x) {
                    Shape lo{z*chunk,y*chunk,x*chunk},hi{};
                    for (Index i=0;i<3;++i) hi[i]=lo[i]+std::min(shape[i]-lo[i],chunk);
                    fn(std::to_string(z)+"-"+std::to_string(y)+"-"+std::to_string(x),lo,hi);
                }
    }

    // Historical order_sha256 hashes an Nx3 little-endian int64 matrix.
    // Verify the entire traversal before interpreting a sparse prefix.
    void validate_order(const std::string& sha) const {
        std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
        check(ctx && EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)==1,"cannot start order hash");
        visit([&](const auto&,Shape lo,Shape) {
            unsigned char bytes[24];
            for (Index d=0;d<3;++d) {
                auto key=std::uint64_t(lo[d]/chunk);
                for (Index k=0;k<8;++k) bytes[8*d+k]=static_cast<unsigned char>(key>>(8*k));
            }
            check(EVP_DigestUpdate(ctx.get(),bytes,sizeof bytes)==1,"cannot hash order");
        });
        unsigned char hash[32];
        unsigned n=0;
        check(digest(sha) && EVP_DigestFinal_ex(ctx.get(),hash,&n)==1 && n==32,"invalid traversal digest");
        constexpr char hex[]="0123456789abcdef";
        for (Index i=0;i<n;++i)
            check(sha[i*2]==hex[hash[i]>>4] && sha[i*2+1]==hex[hash[i]&15],"different historical order");
    }
};

void confirm_file(const Path& file,const Json& record) {
    check(fs::is_regular_file(fs::symlink_status(file)) && fs::file_size(file)==record.at("bytes").size_value()
          && file_hash(file)==record.at("sha256").str(),"changed historical payload");
}

struct Core {
    Array field;
    std::vector<double> mask;

    // Only unvisited cores in the first sweep use the historical zero seed.
    // Load support and prescribed values from pinned prepared inputs below.
    Core(Shape lo,Shape hi) {
        field.shape={hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]};
        field.data.resize(arrays::product(field.shape,arrays::resident_values()));
    }

    Core(const Path& root,const Json& record,const std::string& label,Shape lo,Shape hi) {
        Dims shape{hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]};
        const auto count=arrays::product(shape,arrays::resident_values());
        const auto& name=record.at("path").str();
        const auto prefix=label+".g";
        check(name.starts_with(prefix) && name.ends_with(".npz") && name.size()>prefix.size()+4 &&
              name.find_first_not_of("0123456789abcdef",prefix.size())==name.size()-4,
              "invalid generation basename");
        check(record.at("bytes").size_value()<=9*count+65536 &&
              record.at("quantization_max").number()>=0,"invalid generation record");
        const auto path=root/name;
        confirm_file(path,record);
        auto keys=npz_keys(path);
        std::sort(keys.begin(),keys.end());
        check(keys==std::vector<std::string>{"delta","observed","offset"},"unexpected chunk members");
        field=arrays::bounded_npz(path,"delta",8*count+10016);
        auto offset=arrays::bounded_npz(path,"offset",8+10016);
        const auto bytes=(count+7)/8;
        auto bits=arrays::bounded_npz(path,"observed",bytes+10016);
        check(field.shape==shape && (field.dtype=="<f4" || field.dtype=="<f8") &&
              offset.shape.empty() && offset.dtype=="<f8" && std::isfinite(offset.data.at(0)) &&
              (field.dtype!="<f8" || offset.data[0]==0),"invalid checkpoint codec");
        check(bits.dtype=="|u1" && bits.shape.size()==1 &&
              (bits.data.empty() || bits.data.size()==bytes),"invalid observation mask");
        if (!bits.data.empty() && count%8)
            check(!(unsigned(bits.data.back()) & ((1U<<(8-count%8))-1)),"nonzero mask padding");
        mask.resize(count);
        for (Index i=0;i<count;++i) {
            field.data[i]+=offset.data[0];
            check(std::isfinite(field.data[i]),"nonfinite decoded field");
            if (!bits.data.empty()) mask[i]=(unsigned(bits.data[i/8])>>(7-i%8))&1;
        }
    }
};

Json pin(const Path& path,const std::string& hash) {
    return Json(Object{{"path",Json(path.string())},{"sha256",Json(hash)}});
}

std::string bounds(Shape p) {
    return std::to_string(p[0])+","+std::to_string(p[1])+","+std::to_string(p[2]);
}

std::string crop_hash(const Array& a,const std::string& dtype) {
    arrays::Type t(dtype);
    std::string bytes(a.data.size()*t.width,'\0');
    for (Index i=0;i<a.data.size();++i)
        t.encode(a.data[i],reinterpret_cast<unsigned char*>(bytes.data()+i*t.width));
    return wf::sha256(bytes);
}

// Import only data supplied by the caller. An old absolute path is a receipt
// label, never an instruction to read a file on the current host.
class Inputs {
    const Json& source;
    const Json& receipts;
    const Domain& grid;
    std::map<std::string,Path> paths;
    std::map<std::string,std::string> expected;
    Index halo;
    Volume target,weights;
    const std::string& boundary;
    bool anchors=false;

    void record(const std::string& name,const std::string& hash) {
        check(receipts.at(name).str()==hash,"historical observation receipt differs");
        expected[name]=hash;
    }
public:
    Inputs(const Path& base,const Path& stage,const Json& request,const Json& manifest,const Domain& grid):
        source(manifest.at("identity").at("source_identity")),
        receipts(manifest.at("progress").at("source_receipts")),grid(grid),
        halo(manifest.at("identity").at("halo").size_value()),
        target(stage/"target.npy",grid.shape,"<f4",3),weights(stage/"weights.npy",grid.shape,"<f4"),
        boundary(manifest.at("identity").at("boundary").str()) {
        keys(request,{"target","weights","observed","fixed","constraints"});
        const auto& obs=source.at("observations");
        keys(obs,{"target","weights","observed"});
        check(halo && halo==source.at("execution").at("halo").size_value() &&
              grid.chunk==source.at("execution").at("chunk").size_value(),"historical layout mismatch");
        check(!boundary.starts_with("caller-fixed") || source.has("fixed"),
              "historical fixed inventory differs");
        check(!source.has("order"),"custom historical order is not supported for restart");
        const auto& constraints=manifest.at("identity").at("constraints");
        check(source.has("constraints")?digest(constraints.str()):constraints.is_null(),
              "constraint binding mismatch");
        for (const auto* name:{"target","weights","observed","fixed","constraints"}) {
            const auto& entries=(std::string_view(name)=="fixed" || std::string_view(name)=="constraints")?
                source:obs;
            check(request.has(name)==entries.has(name),"historical input inventory differs");
            if (!request.has(name)) continue;
            const auto& entry=entries.at(name);
            const auto& hash=entry.at("sha256").str();
            auto path=local(base,request.at(name));
            check(file_hash(path)==hash,"historical input hash differs");
            paths[name]=path;
            if (obs.has(name)) record(entry.at("path").str(),hash);
            if (std::string_view(name)!="constraints") {
                Dims dims(grid.shape.begin(),grid.shape.end());
                if (std::string_view(name)=="target") dims.push_back(3);
                check(array_shape(path)==dims,"historical input dimensions differ");
            }
        }
    }

    void verify(Shape lo,Shape hi,Core& core,bool written) {
        // Unvisited windows need not have receipts yet. A coarse pass can
        // read those windows early. Check every receipt that is present.
        auto verify_crop=[&](const std::string& name,const Array& array,const std::string& dtype) {
            if (written || receipts.has(name)) record(name,crop_hash(array,dtype));
        };
        Shape a{},b{};
        for (Index i=0;i<3;++i) {
            a[i]=lo[i]-std::min(halo,lo[i]);
            b[i]=hi[i]+std::min(halo,grid.shape[i]-hi[i]);
        }
        auto region=bounds(a)+":"+bounds(b);
        for (const auto* key:{"target","weights","observed"}) {
            const auto& path=paths.at(key);
            const auto& entry=source.at("observations").at(key);
            bool vector=std::string_view(key)=="target";
            auto read=[&](Shape min,Shape max) {
                if (!vector) return load_crop(path,min,max);
                return load_crop(path,Dims{min[0],min[1],min[2],0},Dims{max[0],max[1],max[2],3});
            };
            auto crop=read(a,b);
            verify_crop(entry.at("path").str()+"#crop:"+region,crop,crop.dtype);
            if (std::string_view(key)=="observed") {
                check(crop.dtype=="|b1","expected boolean mask");
                if (written) check(read(lo,hi).data==core.mask,"observation support differs");
                else core.mask=read(lo,hi).data;
            } else {
                check(crop.dtype=="<f4" || crop.dtype=="<f8","expected floating observations");
                // The historical loader narrows even float64 observations to float32.
                (vector?target:weights).store(lo,hi,read(lo,hi).data);
            }
        }
        if (paths.contains("fixed")) {
            const auto& path=paths.at("fixed");
            auto crop=load_crop(path,a,b);
            check(crop.dtype=="<f4" || crop.dtype=="<f8","expected floating anchors");
            // The managed workflow records an all-NaN file in its identity
            // but omits the fixed callback (and its crop receipts).
            if (boundary.starts_with("caller-fixed"))
                verify_crop("fixed:"+bounds(a)+","+bounds(b),crop,"<f8");
            auto pins=load_crop(path,lo,hi);
            for (Index i=0;i<pins.data.size();++i) if (!std::isnan(pins.data[i])) {
                anchors=true;
                if (!written) core.field.data[i]=pins.data[i];
                check(core.field.data[i]==pins.data[i],"historical anchor drift");
            }
        }
    }

    Json restart(const Path& stage,const Path& output,const std::string& binary,Object solver) {
        check(expected.size()==receipts.object().size(),"incomplete observation receipts");
        check(anchors==(boundary=="caller-fixed"),"historical anchors differ");
        target.finish();
        weights.finish();
        solver["chunk"]=source.at("execution").at("chunk");
        Object recipe{{"schema",Json(std::string("sprezzatura-native-v1"))},
                      {"frame",source.at("frame")},{"calibration",source.at("calibration")},
                      {"sheet_step",source.at("sheet_step")},{"grid",source.at("grid")},
                      {"solver",Json(solver)}};
        for (auto key:{"fixed","constraints"}) if (paths.contains(key)) {
            const auto& path=paths.at(key);
            recipe[key]=pin(path,source.at(key).at("sha256").str());
        }
        Object pins;
        for (auto key:{"target","weights","observed","field"})
            pins[key]=Json(file_hash(stage/(std::string(key)+".npy")));
        auto bind=[&](const Path& dir) {
            Object observations;
            for (auto key:{"target","weights","observed"})
                observations[key]=pin(dir/(std::string(key)+".npy"),pins.at(key).str());
            recipe["observations"]=Json(observations);
            recipe["initial"]=pin(dir/"field.npy",pins.at("field").str());
            return Json(recipe).dump();
        };

        // Recompute sweep zero from the new solver. No old status, tolerance,
        // iteration count or recurrence is carried into the native workspace.
        transaction::Staging scratch(stage.parent_path());
        auto job=scratch.path()/"seed.json";
        transaction::save_json(job,bind(stage));
        RunOptions opt;
        opt.output=scratch.path()/"replay";
        opt.iterations=0;
        opt.binary_sha256=binary;
        auto replay=parse_json(scroll_solve(job,opt));
        check(replay.at("implicit_gauge").boolean()==grid.implicit_gauge,"historical gauge differs");
        auto initial=opt.output/replay.at("field").str();
        grid.visit([&](const auto&,Shape lo,Shape hi) {
            check(load_crop(initial,lo,hi).data==load_crop(stage/"field.npy",lo,hi).data,
                  "native restart would modify the seed or gauge");
        });
        for (const auto& [key,path]:paths) {
            const auto& metadata=source.has(key)?source:source.at("observations");
            check(file_hash(path)==metadata.at(key).at("sha256").str(),"historical input changed");
        }
        transaction::save_json(stage/"solve.json",bind(output));
        return Json(Object{{"solve_sha256",Json(file_hash(stage/"solve.json"))},
                           {"residual",replay.at("residual")},{"rhs_norm",replay.at("rhs_norm")},
                           {"zero_sweep_converged",replay.at("global_converged")}});
    }
};

void validate_run(const Json& manifest,const Json& run) {
    const auto& source=manifest.at("identity").at("source_identity");
    check(run.at("schema").str()=="winding-field-construction-v1" &&
          run.at("identity").dump()==source.dump() && digest(run.at("config_sha256").str()),
          "historical run identity differs");
    for (const auto* name:{"grid","frame","sheet_step","voxel_um","calibration"})
        check(run.at(name).dump()==source.at(name).dump(),"run geometry or calibration differs");
    for (const auto* name:{"block_solver.py","field_store.py","field_workflow.py"})
        check(digest(source.at("library_sha256").at(name).str()),"invalid historical library identity");
    for (const auto* name:{"numpy","scipy","torch"})
        check(!source.at("numeric_versions").at(name).str().empty(),"invalid historical numerical version");
}

} // namespace

std::string recover_field(const Path& config,const Path& destination,const std::string& binary) {
    check(digest(binary),"missing binary identity");
    const auto request_hash=file_hash(config);
    const auto request=read_json(config);
    keys(request,{"schema","source","checkpoint_sha256","run_sha256","detached_tile","inputs","committed_seed",
                  "restart_solver"});
    Object solver;
    if (request.has("restart_solver")) {
        check(request.has("inputs"),"restart_solver requires managed inputs");
        const auto& controls=request.at("restart_solver");
        keys(controls,{"device","workers","preconditioner","spill_rows"});
        solver=controls.object();
    }
    check(request.at("schema").str()=="sprezzatura-recover-field-v1","wrong recovery schema");
    const auto base=fs::canonical(config).parent_path();
    const auto root=local(base,request.at("source"));
    const auto file=root/"CHECKPOINT.json",run=root/"RUN.json";
    check(fs::is_directory(root) && destination.has_filename() && destination.filename()!=".." &&
          destination.filename()!="." && !present(destination),"expected historical directory and fresh output");
    const auto output=fs::canonical(fs::absolute(destination).parent_path())/destination.filename();
    check(!nested(output,root) && !nested(root,output),"source and destination overlap");
    const bool detached=request.has("detached_tile") && request.at("detached_tile").boolean();
    Shared supervisor(root/".supervisor.lock",false), writer(root/".writer.lock",!detached);
    const auto& sha=request.at("checkpoint_sha256").str();
    check(file_hash(file)==sha,"checkpoint digest differs");
    const auto checkpoint=read_json(file);
    const bool committed=request.has("committed_seed") && request.at("committed_seed").boolean();
    check(!committed || (!detached && request.has("inputs")),"committed_seed requires managed inputs");
    Domain grid(checkpoint,detached,committed);
    grid.confirm_auxiliary(root);
    Object report{{"schema",Json(std::string("sprezzatura-field-recovery-v1"))},
                  {"status",Json(std::string("FIELD_RECOVERED"))},{"physical_acceptance",Json(false)},
                  {"binary_sha256",Json(binary)},{"request_sha256",Json(request_hash)},
                  {"checkpoint_sha256",Json(sha)},{"geometry",Json(grid.geometry)},
                  {"source_sweeps",checkpoint.at("progress").at("sweep")}};
    if (committed) {
        auto number=[](Index i){ return Json(Json::Number{std::to_string(i)}); };
        report["status"]=Json(std::string("SEED_RECOVERED"));
        report["source_sweeps"]=number(checkpoint.at("progress").at("completed_sweeps").array().size());
        report["source_next_block"]=number(grid.next);
        report["source_coarse"]=Json(grid.coarse);
        report["initialized_cores"]=number(grid.cores-grid.stored);
        report["discarded_pending_correction"]=Json(grid.pending_correction);
    }
    if (detached) {
        check(!present(run) && !request.has("run_sha256") && !request.has("inputs"),
              "detached tile must be a standalone snapshot");
    } else {
        check(file_hash(run)==request.at("run_sha256").str(),"historical RUN digest differs");
        validate_run(checkpoint,read_json(run));
        report["run_sha256"]=request.at("run_sha256");
    }
    transaction::Staging stage(output.parent_path());
    const auto& work=stage.path();
    std::optional<Inputs> inputs;
    if (request.has("inputs")) inputs.emplace(base,work,request.at("inputs"),checkpoint,grid);
    if (committed) grid.validate_order(checkpoint.at("identity").at("order_sha256").str());
    Volume field(work/"field.npy",grid.shape,"<f8"),observed(work/"observed.npy",grid.shape,"|b1");
    const auto& chunks=checkpoint.at("chunks");
    Index position=0;
    grid.visit([&](const auto& label,Shape lo,Shape hi) {
        const bool written=position++<grid.stored;
        check(chunks.has(label)==written,"historical core prefix differs");
        Core core=written?Core(root,chunks.at(label),label,lo,hi):Core(lo,hi);
        if (inputs) inputs->verify(lo,hi,core,written);
        field.store(lo,hi,core.field.data);
        observed.store(lo,hi,core.mask);
    });
    field.finish();
    observed.finish();
    if (inputs) report["restart"]=inputs->restart(work,output,binary,std::move(solver));
    report["field_sha256"]=Json(file_hash(work/"field.npy"));
    report["observed_sha256"]=Json(file_hash(work/"observed.npy"));
    const auto result=Json(report).dump();
    transaction::save_json(work/"RECOVERY.json",result);
    for (const auto& [label,record]:chunks.object()) confirm_file(root/record.at("path").str(),record);
    check(file_hash(config)==request_hash && file_hash(file)==sha &&
          (detached?!present(run):file_hash(run)==request.at("run_sha256").str()),"source changed during recovery");
    grid.confirm_auxiliary(root);
    supervisor.confirm();
    writer.confirm();
    stage.publish(output);
    return result;
}
} // namespace wf::flow
