#include "wf/sweeps.hpp"
#include "wf/arrays.hpp"
#include "wf/field.h"
#include "wf/global.h"
#include "wf/session.hpp"
#include "arrays_detail.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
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

struct Plan {
    Shape shape{};
    Vec spacing{};
    Index chunk=32, maxiter=32, local_maxiter=4000, count=1;
    double rtol=1e-8, local_rtol=1e-12;
    Path target,weights,mask;
    std::map<Path,std::string> inputs;
    std::string digest;

    Plan(const Path& config, const Path& root, const std::string& binary) {
        require(binary.size()==64 && binary.find_first_not_of("0123456789abcdef")==std::string::npos,
                "invalid binary identity");
        require(!inside(config,root),"configuration in workspace");
        inputs[config]=file_hash(config);
        const auto j=read_json(config);
        keys(j,{"schema","frame","calibration","sheet_step","grid","observations","solver"});
        require(j.at("schema").str()=="sprezzatura-native-v1" && j.at("sheet_step").number()>0,
                "expected native prepared recipe");
        for (auto name : {"frame","calibration"})
            require(j.at(name).str().find_first_not_of(" \t\n\r")!=std::string::npos,
                    "missing frame or calibration");
        const auto& g=j.at("grid");
        keys(g,{"shape_zyx","origin_xyz","spacing_xyz"});
        for (auto name : {"shape_zyx","spacing_xyz","origin_xyz"})
            require(g.at(name).array().size()==3,"expected three coordinates");
        for (Index d=0; d<3; ++d) {
            shape[d]=g.at("shape_zyx").array()[d].size_value();
            spacing[d]=g.at("spacing_xyz").array()[d].number();
            (void)g.at("origin_xyz").array()[d].number();
            require(shape[d]>=2 && shape[d]<=(INT64_MAX-128)/8/count && spacing[d]>0,
                    "invalid or oversized grid");
            count*=shape[d];
        }
        if (j.has("solver")) {
            const auto& s=j.at("solver");
            keys(s,{"method","device","dtype","preconditioner","chunk","halo",
                    "rtol","maxiter","local_rtol","local_maxiter"});
            auto expect=[&](const char* key,const char* value) {
                require(!s.has(key) || s.at(key).str()==value,"unsupported solver profile");
            };
            expect("method","schwarz");
            expect("device","cpu");
            expect("dtype","float64");
            expect("preconditioner","jacobi");
            require(!s.has("halo") || s.at("halo").size_value()==1,"expected halo one");
            if (s.has("chunk")) chunk=s.at("chunk").size_value();
            if (s.has("maxiter")) maxiter=s.at("maxiter").size_value();
            if (s.has("local_maxiter")) local_maxiter=s.at("local_maxiter").size_value();
            if (s.has("rtol")) rtol=s.at("rtol").number();
            if (s.has("local_rtol")) local_rtol=s.at("local_rtol").number();
        }
        require(chunk && chunk<=arrays::max_values && maxiter<=wf::iteration_limit &&
                local_maxiter && local_maxiter<=wf::iteration_limit && rtol>0 && rtol<1 &&
                local_rtol>0 && local_rtol<1,"invalid solver controls");
        Shape extent{};
        for (Index d=0; d<3; ++d) extent[d]=std::min(shape[d],chunk+2);
        (void)arrays::product(extent,arrays::max_values/3);
        const auto& obs=j.at("observations");
        keys(obs,{"target","weights","observed"});
        auto pin=[&](const char* key,bool vector) {
            const auto& src=obs.at(key);
            if (!src.is_string()) keys(src,{"path","sha256"});
            const auto& name=(src.is_string() ? src : src.at("path")).str();
            require(!name.empty() && name.find('\0')==std::string::npos,"invalid source path");
            const auto path=fs::canonical(config.parent_path()/name);
            require(!inside(path,root) && !inside(root,path),"source overlaps workspace");
            arrays::Dims dims(shape.begin(),shape.end());
            if (vector) dims.push_back(3);
            require(array_shape(path)==dims,"observation shape mismatch");
            inputs[path]=artifact_hash(path);
            require(src.is_string() || !src.has("sha256") || src.at("sha256").str()==inputs.at(path),
                    "observation checksum mismatch");
            return path;
        };
        target=pin("target",true);
        weights=pin("weights",false);
        mask=pin("observed",false);
        std::string identity="sprezzatura-sweeps-v1\n"+binary;
        for (const auto& path : {config,target,weights,mask}) identity+=quote_json(path.string());
        for (const auto& [path,hash] : inputs) identity+=quote_json(path.string())+hash;
        digest=wf::sha256(identity);
    }

    void confirm() const {
        for (const auto& [path,hash] : inputs)
            require(artifact_hash(path)==hash,"changed observation or configuration");
    }
};

// One private, sparse NPY per sweep. Every write replaces complete FP64
// row fragments. No mapping or buffer scales with the full volume size.
class Field {
    int fd;
    static constexpr Index header_size=128;
    const arrays::Type type{"<f8"};

    void transfer(Index pos, unsigned char* data, Index bytes, bool writing) const {
        while (bytes) {
            auto n=writing ? ::pwrite(fd,data,bytes,pos) : ::pread(fd,data,bytes,pos);
            if (n<0 && errno==EINTR) continue;
            require(n>0,"field IO failure");
            bytes-=n;
            data+=n;
            pos+=n;
        }
    }
public:
    explicit Field(const Path& path):fd(::open(path.c_str(),O_CREAT|O_EXCL|O_RDWR|O_NOFOLLOW|O_CLOEXEC,0600)) {
        require(fd>=0,"cannot stage field");
    }
    ~Field(){ ::close(fd); }
    Field(const Field&)=delete;
    Field& operator=(const Field&)=delete;

    void create(const Plan& p) {
        std::string header("\x93NUMPY\x01\x00",8);
        header+=static_cast<char>(header_size-10);
        header+='\0';
        header+="{'descr': '<f8', 'fortran_order': False, 'shape': (";
        for (auto n : p.shape) header+=std::to_string(n)+", ";
        header+="), }";
        require(header.size()<header_size,"grid header overflow");
        header.resize(header_size-1,' ');
        header+='\n';
        transfer(0,reinterpret_cast<unsigned char*>(header.data()),header.size(),true);
        require(!::ftruncate(fd,header_size+p.count*8),"cannot size field");
    }

    void write(Index index, std::span<const double> values) {
        arrays::Bytes bytes(8*values.size());
        for (Index i=0; i<values.size(); ++i) type.encode(values[i],bytes.data()+8*i);
        transfer(header_size+8*index,bytes.data(),bytes.size(),true);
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
    void sync() const { require(!::fsync(fd),"cannot sync staged field"); }
};

struct Window {
    Shape lo{},hi{},core_lo{},core_hi{},extent{};
    Values target,weights,x,fixed;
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
        fixed.assign(x.size(),std::numeric_limits<double>::quiet_NaN());
        if (solve && !single) {
            // Freeze the complete exterior, including a final singleton
            // neighbour whose outer face lies on the physical boundary.
            Index i=0;
            for (Index z=lo[0]; z<hi[0]; ++z)
                for (Index y=lo[1]; y<hi[1]; ++y)
                    for (Index a=lo[2]; a<hi[2]; ++a,++i)
                        if (z<core_lo[0] || z>=core_hi[0] || y<core_lo[1] || y>=core_hi[1] ||
                            a<core_lo[2] || a>=core_hi[2]) fixed[i]=x[i];
        } else if (lo==Shape{}) fixed.front()=0;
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
        return in;
    }

    void update(const Plan& p,Field& file) const {
        const auto in=input(p);
        Values result(in.nodes);
        wf_field_report_v1 report{};
        char error[256]{};
        require(!wf_field_solve_v1(&in,result.data(),result.size(),&report,error),error);
        require(report.converged,"local PCG budget exhausted");
        for (Index z=core_lo[0]; z<core_hi[0]; ++z)
            for (Index y=core_lo[1]; y<core_hi[1]; ++y) {
                const auto src=((z-lo[0])*extent[1]+y-lo[1])*extent[2]+core_lo[2]-lo[2];
                const auto dst=(z*p.shape[1]+y)*p.shape[2]+core_lo[2];
                file.write(dst,std::span(result).subspan(src,core_hi[2]-core_lo[2]));
            }
    }
};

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
        require(!rc,error);
        const Window zone(p,field,key,false);
        require(lo==zone.lo && hi==zone.hi,"wrong verification window");
        const auto in=zone.input(p);
        wf_global_norm_v1 region{};
        require(!wf_global_add_v1(&state,&in,&in,zone.support.data(),zone.support.size(),&region,error),error);
    }
    require(state.fixed_error==0 && state.total.free_nodes==p.count-1,"invalid global gauge");
    return state;
}

struct Lock {
    int fd;
    explicit Lock(const Path& root):fd(open(root.c_str(),O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC)) {
        require(fd>=0,"invalid workspace");
        if (flock(fd,LOCK_EX|LOCK_NB)) {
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
    require(fd>=0,"cannot open for sync");
    auto result=fsync(fd);
    require(!close(fd) && !result,"cannot sync checkpoint");
}

struct Stage {
    Path dir;
    explicit Stage(const Path& root) {
        auto path=(root/".sweep-XXXXXX").string();
        require(mkdtemp(path.data()),"cannot stage sweep");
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
        require(!renameat2(AT_FDCWD,dir.c_str(),AT_FDCWD,destination.c_str(),RENAME_NOREPLACE),
                "cannot publish sweep");
#elif defined(__APPLE__)
        require(!renamex_np(dir.c_str(),destination.c_str(),RENAME_EXCL),"cannot publish sweep");
#else
        throw std::runtime_error("atomic directory publication unavailable");
#endif
        dir.clear();
        sync_path(destination.parent_path());
    }
};

Path generation(const Path& root,Index sweep) {
    return root/("sweep-"+std::to_string(sweep));
}

Json report(const Plan& p,const wf_global_v1& state,Index n,
            const std::string& hash,const std::string& parent) {
    return Json(Object{{"schema",Json(std::string("sprezzatura-sweeps-v1"))},
        {"problem_sha256",Json(p.digest)},{"previous_sha256",Json(parent)},
        {"sweeps",number(n)},{"chunk",number(p.chunk)},{"windows",number(state.completed)},
        {"field_sha256",Json(hash)},{"field",Json((generation({},n)/"field.npy").string())},
        {"residual",number(state.total.norm)},{"rhs_norm",number(state.total.rhs_norm)},
        {"relative",number(state.relative)},{"free_nodes",number(state.total.free_nodes)},
        {"observed_nodes",number(state.total.observed_nodes)},{"rtol",number(p.rtol)},
        {"status",Json(std::string(state.converged ? "COMPLETE" : "PAUSED"))},
        {"global_converged",Json(bool(state.converged))},{"physical_review",Json(std::string("unassessed"))}});
}

} // namespace

std::string scroll_solve(const Path& config,const RunOptions& options) {
    require(options.until.empty() && options.output.has_filename() &&
            options.output.filename()!="." && options.output.filename()!="..","invalid sweep workspace");
    const auto root=fs::canonical(fs::absolute(options.output).parent_path())/options.output.filename();
    const auto path=fs::canonical(config);
    const Plan p(path,root,options.binary_sha256);
    const auto target=options.iterations.value_or(p.maxiter);
    require(target<=wf::iteration_limit,"too many sweeps");
    const Json identity(Object{{"schema",Json(std::string("sprezzatura-sweep-run-v1"))},
        {"problem_sha256",Json(p.digest)},{"binary_sha256",Json(options.binary_sha256)},
        {"config",Json(path.string())},{"config_sha256",Json(p.inputs.at(path))}});
    if (!fs::exists(fs::symlink_status(root))) Stage(root.parent_path()).publish(root,identity);
    Lock lock(root);
    std::string parent=file_hash(root/"receipt.json");
    require(read_json(root/"receipt.json").dump()==identity.dump(),"changed inputs or executable");
    Index stored=0;
    for (const auto& item : fs::directory_iterator(root))
        if (item.path().filename().string().starts_with("sweep-")) ++stored;
    require(stored<=wf::iteration_limit+1,"invalid sweep history");
    const auto stop=[&]{return (options.stop && options.stop()) || fs::exists(fs::symlink_status(root/"STOP"));};
    Json result;
    for (Index n=0; n<stored; ++n) {
        const auto dir=generation(root,n);
        require(fs::is_directory(fs::symlink_status(dir)),"missing or invalid sweep generation");
        const auto hash=file_hash(dir/"field.npy"), receipt=file_hash(dir/"receipt.json");
        result=read_json(dir/"receipt.json");
        require(result.at("sweeps").size_value()==n && result.at("previous_sha256").str()==parent &&
                result.at("problem_sha256").str()==p.digest && result.at("field_sha256").str()==hash &&
                (n+1==stored || !result.at("global_converged").boolean()),"damaged sweep history");
        if (n+1==stored) {
            const auto state=verify_global(p,dir/"field.npy");
            require(report(p,state,n,hash,parent).dump()==result.dump(),"saved global residual changed");
        }
        parent=receipt;
    }
    require(!options.iterations || !stored || target>=stored-1,"cannot rewind sweep cursor");
    const auto seal=root/"complete";
    const bool sealed=fs::exists(fs::symlink_status(seal));
    if (sealed) {
        require(stored && result.at("global_converged").boolean() &&
                fs::is_directory(fs::symlink_status(seal)) &&
                fs::is_regular_file(fs::symlink_status(seal/"receipt.json")) &&
                read_json(seal/"receipt.json").dump()==result.dump(),"invalid completion seal");
    }
    p.confirm();
    for (Index n=stored; n<=target; ++n) {
        if (n && (result.at("global_converged").boolean() || stop())) break;
        Stage stage(root);
        const auto path=stage.dir/"field.npy";
        {
            Field file(path);
            file.create(p);
            if (n) {
                file.restore(generation(root,n-1)/"field.npy",p.count);
                require(file_hash(path)==result.at("field_sha256").str(),"sweep seed changed");
                for (Index z=0; z<p.shape[0]; z+=p.chunk)
                    for (Index y=0; y<p.shape[1]; y+=p.chunk)
                        for (Index x=0; x<p.shape[2]; x+=p.chunk) {
                            if (stop()) return result.dump();
                            const Shape key{z/p.chunk,y/p.chunk,x/p.chunk};
                            Window(p,path,key,true).update(p,file);
                        }
                // The objective contains only edge differences. Choose one
                // common gauge after the sweep, never a separate tile gauge.
                file.normalize(p.count);
            }
            file.sync();
        }
        const auto state=verify_global(p,path);
        result=report(p,state,n,file_hash(path),parent);
        p.confirm();
        require(parent==file_hash((n ? generation(root,n-1) : root)/"receipt.json"),
                "checkpoint changed during sweep");
        auto dir=generation(root,n);
        stage.publish(dir,result);
        parent=file_hash(dir/"receipt.json");
    }
    if (result.at("global_converged").boolean() && !sealed) Stage(root).publish(seal,result);
    return result.dump();
}
} // namespace wf::flow
