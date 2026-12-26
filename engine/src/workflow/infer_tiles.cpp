#include "wf/infer_tiles.hpp"
#include "wf/events.hpp"
#include "system_error.hpp"
#include "subprocess_log.hpp"
#include "qual_pages.hpp"
#include "wf/winding_import.hpp"
#include "arrays_detail.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <csignal>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <poll.h>
#include <set>
#include <spawn.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <zlib.h>

extern char** environ;

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Object=Json::Object;
using List=Json::List;
using Index=std::size_t;
using arrays::require;
using arrays::Dims;
using Stop=std::function<bool()>;

void keys(const Json& j,std::initializer_list<std::string_view> allowed) {
    for (const auto& [key,value]:j.object())
        if (std::find(allowed.begin(),allowed.end(),key)==allowed.end())
            throw std::invalid_argument("unexpected inference option: "+key);
}
Json word(const std::string& s) { return Json(s); }
Json number(Index n) { return Json(Json::Number{std::to_string(n)}); }
Json real(double x) {
    char buffer[64];
    auto [end,ec]=std::to_chars(buffer,buffer+sizeof buffer,x);
    require(ec==std::errc{} && std::isfinite(x),"invalid coordinate");
    return Json(Json::Number{std::string(buffer,end)});
}
Json triple(const Shape& s) { return Json(List{number(s[0]),number(s[1]),number(s[2])}); }
Shape dimensions(const Json& j) {
    const auto& a=j.array();
    require(a.size()==3,"expected three dimensions");
    return {a[0].size_value(),a[1].size_value(),a[2].size_value()};
}
bool exists_entry(const Path& file) { return fs::exists(fs::symlink_status(file)); }
bool inside(const Path& item,const Path& dir) {
    auto rel=item.lexically_relative(dir);
    return !rel.empty() && *rel.begin()!="..";
}
void regular(const Path& file) {
    require(fs::is_regular_file(fs::symlink_status(file)) && fs::hard_link_count(file)==1,
            "missing, linked or special provider output");
}
void sync_path(const Path& path) {
    const auto fd=open(path.c_str(),O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
    wf::sys::require_io(fd>=0,"cannot sync prediction output");
    const auto rc=fsync(fd);
    require(close(fd)==0 && rc==0,"prediction sync failed");
}
void write_json(const Path& path,const Json& value) {
    require(!exists_entry(path),"refusing to replace prediction output");
    std::ofstream file(path);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file<<value.dump()<<'\n';
    file.close();
    require(read_json(path).dump()==value.dump(),"prediction readback failed");
    sync_path(path);
}
void publish(const Path& from,const Path& dest) {
    sync_path(from);
#ifdef __linux__
    wf::sys::require_io(!renameat2(AT_FDCWD,from.c_str(),AT_FDCWD,dest.c_str(),RENAME_NOREPLACE),
            "cannot publish inference directory");
#elif defined(__APPLE__)
    wf::sys::require_io(!renamex_np(from.c_str(),dest.c_str(),RENAME_EXCL),"cannot publish inference directory");
#else
    throw std::runtime_error("atomic publication unavailable");
#endif
    sync_path(dest.parent_path());
}
struct Stage {
    Path dir;
    explicit Stage(const Path& parent) {
        auto pattern=(parent/".prediction-XXXXXX").string();
        wf::sys::require_io(mkdtemp(pattern.data()),"cannot stage predictions");
        dir=pattern;
    }
    Stage(const Stage&)=delete;
    Stage& operator=(const Stage&)=delete;
    ~Stage() {
        std::error_code ec;
        if (!dir.empty()) fs::remove_all(dir,ec);
    }
    void commit(const Path& dest) { publish(dir,dest); dir.clear(); }
};
struct Lock {
    int fd;
    explicit Lock(const Path& root):fd(open(root.c_str(),O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_DIRECTORY)) {
        wf::sys::require_io(fd>=0,"invalid inference directory");
        if (flock(fd,LOCK_EX|LOCK_NB)) {
            close(fd);
            throw std::runtime_error("busy inference workspace");
        }
    }
    ~Lock(){ close(fd); }
    Lock(const Lock&)=delete;
    Lock& operator=(const Lock&)=delete;
};

// The provider loads weights once. A private duplex socket at child fd 0
// carries one byte per request/ack. No executable is taken from JSON.
class Provider {
    int fd=-1;
    pid_t pid=-1;
    SubprocessLogPipe log_pipe;
public:
    Provider(const Path& executable,const Path& checkpoint,const std::string& model,
             const std::string& device,const Path& stage) : log_pipe("infer_tiles.provider", true) {
        std::string a[]{executable.string(),model,device,checkpoint.string(),stage.string(),"--tiles"};
        char* argv[]{a[0].data(),a[1].data(),a[2].data(),a[3].data(),a[4].data(),a[5].data(),nullptr};
        int pair[2];
        require(!socketpair(AF_UNIX,SOCK_STREAM,0,pair),"cannot open provider socket");
        posix_spawn_file_actions_t actions;
        int rc=posix_spawn_file_actions_init(&actions);
        if (!rc) {
            rc=posix_spawn_file_actions_addclose(&actions,pair[0]);
            if (!rc) rc=posix_spawn_file_actions_adddup2(&actions,pair[1],STDIN_FILENO);
            if (!rc) rc=posix_spawn_file_actions_addclose(&actions,pair[1]);
            if (!rc) rc=log_pipe.attach(actions);
            if (!rc) rc=posix_spawn(&pid,executable.c_str(),&actions,nullptr,argv,environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        close(pair[1]);
        if (rc) {
            log_pipe.cancel();
            close(pair[0]);
            throw std::runtime_error("cannot launch tile provider");
        }
        log_pipe.start();
        fd=pair[0];
        events::log_info("infer_tiles", "launched tile provider pid=" + std::to_string(pid) +
                         " model=" + model + " device=" + device);
    }
    Provider(const Provider&)=delete;
    Provider& operator=(const Provider&)=delete;
    ~Provider() {
        if (fd>=0) close(fd);
        if (pid>0) {
            kill(pid,SIGKILL);
            while (waitpid(pid,nullptr,0)<0 && errno==EINTR) {}
        }
        log_pipe.finish();
    }
    bool predict(const Stop& stop) {
#ifdef MSG_NOSIGNAL
        constexpr int flags=MSG_NOSIGNAL;
#else
        constexpr int flags=0;
        int yes=1;
        require(!setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&yes,sizeof yes),"provider socket options");
#endif
        require(send(fd,"P",1,flags)==1,"provider unavailable");
        while (!stop()) {
            pollfd p{fd,POLLIN,0};
            int rc=poll(&p,1,100);
            if (!rc || (rc<0 && errno==EINTR)) continue;
            char ack;
            require(rc>0 && recv(fd,&ack,1,0)==1 && ack=='Y',"provider prediction failed");
            return true;
        }
        return false;
    }
    void finish() {
        close(fd);
        fd=-1;
        int status=0;
        for (int i=0;i<600;++i) {
            const auto child=waitpid(pid,&status,WNOHANG);
            if (child==pid) {
                pid=-1;
                log_pipe.finish();
                const bool ok = WIFEXITED(status) && !WEXITSTATUS(status);
                if (!ok) {
                    const auto tail = log_pipe.tail();
                    if (!tail.empty()) events::log_error("infer_tiles", "tile provider stderr tail: " + tail);
                }
                require(ok,"provider failed on shutdown");
                return;
            }
            require(child==0 || errno==EINTR,"cannot reap provider");
            usleep(50000);
        }
        throw std::runtime_error("provider shutdown timeout");
    }
};

struct Tile {
    std::string id;
    Shape start{},extent{},input{},skip{};
};

struct Plan {
    Shape shape{},base{};
    Recipe source;
    std::vector<Tile> tiles;
    bool winding,qual;
    std::optional<double> invalid;
    bool resident;
    Plan(const Json& request,const Path& dir,const std::string& model)
        : winding(model=="winding-surface"),qual(model=="fibre-maps") {
        require(winding || qual || model=="sd2","unsupported tiled model");
        keys(request,{"schema","grid","ct","frame","sheet_step","calibration",
                      "inference_tiles","surface","solver"});
        const auto& opts=request.at("inference_tiles");
        if (winding) keys(opts,{"shape_zyx","overlap_zyx","invalid_value"});
        else keys(opts,{"invalid_value"});
        if (opts.has("invalid_value")) invalid=opts.at("invalid_value").number();
        const auto& grid=request.at("grid");
        require(grid.has("origin_xyz") && grid.has("spacing_xyz"),"explicit grid geometry required");
        shape=dimensions(grid.at("shape_zyx"));
        for (auto n:shape) require(n>=2 && n<=(1ULL<<48),"invalid prediction extent");
        const auto total=arrays::product(shape,(INT64_MAX-256)/8);
        resident=total<=arrays::max_values/3 && (!qual || qual_grid_supported(shape,2));
        Object spec=request.object();
        spec.erase("inference_tiles");
        if (!resident) {
            // The frozen products are reusable by bounded observation preparation.
            // Check the remaining recipe contract without allocating the full grid.
            require(!request.has("surface") && !request.has("solver"),
                    "request a separate bounded solve for a large prediction grid");
            auto probe=grid.object();
            probe["shape_zyx"]=triple({2,2,2});
            spec["grid"]=Json(std::move(probe));
        }
        source=read_recipe(Json(std::move(spec)),dir);
        require(source.ct && source.ct.key.empty() && source.surface.cudss.empty() &&
                source.cuda_library.empty(),"tiled inference needs NPY or Zarr CT and CPU reconstruction");
        require(!qual || source.solver.method!="schwarz","Qual needs a compatible fibre solver");
        const auto extent=array_shape(source.ct.path);
        require(extent.size()==3,"expected ZYX CT");
        if (!source.ct.lo.empty()) {
            require(source.ct.lo.size()==3,"expected ZYX CT crop");
            std::copy_n(source.ct.lo.begin(),3,base.begin());
        }
        const Index core=qual?48:32;
        const auto window=opts.has("shape_zyx") ? dimensions(opts.at("shape_zyx")) : Shape{192,192,192};
        const auto overlap=opts.has("overlap_zyx") ? dimensions(opts.at("overlap_zyx")) :
            Shape{window[0]/3,window[1]/3,window[2]/3};
        std::array<std::vector<Index>,3> axes;
        Index count=1;
        for (Index d=0;d<3;++d) {
            const auto upper=source.ct.hi.empty()?extent[d]:source.ct.hi[d];
            require(upper<=extent[d] && upper>=base[d] && upper-base[d]==shape[d] &&
                    extent[d]<=(1ULL<<48),"CT selection and grid differ");
            auto& axis=axes[d];
            if (winding) {
                require(window[d]>=2 && window[d]<=192 && overlap[d]<window[d] &&
                        (window[d]>=shape[d] || overlap[d]>=1),"invalid winding window or overlap");
                const auto last=shape[d]-std::min(shape[d],window[d]);
                for (Index pos=0;;pos=std::min(last,pos+window[d]-overlap[d])) {
                    axis.push_back(pos);
                    require(axis.size()<=16384/count,"too many prediction tiles");
                    if (pos==last) break;
                }
            } else {
                for (Index pos=base[d]/core*core;pos<upper;pos+=core) {
                    axis.push_back(pos);
                    require(axis.size()<=16384/count,"too many prediction tiles");
                }
            }
            count*=axis.size();
        }
        auto label=[](Index i) {
            auto s=std::to_string(i);
            return std::string(s.size()<3?3-s.size():0,'0')+s;
        };
        for (Index z=0;z<axes[0].size();++z)
            for (Index y=0;y<axes[1].size();++y)
                for (Index x=0;x<axes[2].size();++x) {
                    Tile tile{"z"+label(z)+"_y"+label(y)+"_x"+label(x)};
                    Shape key{z,y,x};
                    for (Index d=0;d<3;++d) {
                        const Index pos=axes[d][key[d]];
                        if (winding) {
                            tile.start[d]=pos;
                            tile.input[d]=tile.extent[d]=std::min(shape[d],window[d]);
                        } else {
                            const Index first=std::max(base[d],pos);
                            tile.start[d]=first-base[d];
                            tile.extent[d]=std::min(pos+core,base[d]+shape[d])-first;
                            tile.input[d]=core+80;
                            tile.skip[d]=40+first-pos;
                        }
                    }
                    tiles.push_back(std::move(tile));
                }
    }
    bool supports_fibres() const { return disk::qual_supported(shape,2); }

    Json original_ct_grid() const {
        List origin;
        for (Index a=0;a<3;++a) {
            const auto pitch=source.geometry.spacing[a];
            const auto x=source.geometry.origin[a]-pitch*base[2-a];
            require(std::isfinite(x) &&
                    std::abs((source.geometry.origin[a]-x)/pitch-base[2-a])<=1e-8,
                    "unrepresentable original CT origin");
            origin.push_back(real(x));
        }
        const auto& s=source.geometry.spacing;
        return Json(Object{{"origin_xyz",Json(std::move(origin))},
                           {"spacing_xyz",Json(List{real(s[0]),real(s[1]),real(s[2])})}});
    }

    Json qual_status() const {
        if (qual_grid_supported(shape,2)) return word("INCLUDED");
        if (supports_fibres()) return word("DISK_ONLY");
        return word(*std::min_element(shape.begin(),shape.end())<4 ?
                    "AXIS_OUT_OF_RANGE" : "VOLUME_OUT_OF_RANGE");
    }

    Array crop(ArrayReader& ct,const Tile& t) const {
        Shape lo{},hi{},padding{};
        for (Index d=0;d<3;++d) {
            const auto first=base[d]+t.start[d];
            padding[d]=t.skip[d]>first ? t.skip[d]-first : 0;
            lo[d]=first+padding[d]-t.skip[d];
            hi[d]=std::min(lo[d]+t.input[d]-padding[d],ct.shape()[d]);
        }
        auto out=ct.crop(lo,hi);
        if (winding) return out;
        require(out.dtype.ends_with("u1"),"SD2 and Qual require uint8 CT");
        if (out.shape==Dims(t.input.begin(),t.input.end())) return out;
        Array padded{Dims(t.input.begin(),t.input.end()),{},out.dtype};
        padded.data.resize(arrays::product(t.input,arrays::max_values));
        auto at=[&](Index d,Index i){return std::min(out.shape[d]-1,std::max(i,padding[d])-padding[d]);};
        for (Index i=0;i<padded.data.size();++i) {
            const auto z=i/t.input[2]/t.input[1],y=i/t.input[2]%t.input[1],x=i%t.input[2];
            padded.data[i]=out.data[(at(0,z)*out.shape[1]+at(1,y))*out.shape[2]+at(2,x)];
        }
        return padded;
    }
};

// Write flat, uncompressed NPZ members. Each source is streamed once and
// CRC32 is backpatched into the header, keeping FP16 embeddings on disk.
std::string little(std::uint64_t n,int width) {
    std::string result;
    for (int i=0;i<width;++i) { result+=static_cast<char>(n&255); n>>=8; }
    require(!n,"ZIP32 member too large");
    return result;
}
void archive(const Path& out,const Path& dir,Shape shape) {
    std::ofstream stream(out,std::ios::binary);
    stream.exceptions(std::ios::badbit|std::ios::failbit);
    std::string central;
    for (const std::string name:{"surface_prob.npy","normal_xyz.npy","phase.npy","embedding.npy"}) {
        auto path=dir/name;
        regular(path);
        auto dims=array_shape(path);
        const bool vector=name=="normal_xyz.npy" || name=="embedding.npy";
        require(dims.size()==(vector?4:3) && std::equal(shape.begin(),shape.end(),dims.begin()) &&
                (!vector || (name=="normal_xyz.npy"?dims.back()==3:dims.back()>=2)),
                "invalid winding prediction shape");
        arrays::File file(path);
        require(file.size()<=arrays::max_payload,"winding prediction exceeds NPZ member limit");
        const auto size=little(file.size(),4), offset=little(stream.tellp(),4);
        auto header=little(20,2)+little(0,8);
        stream<<little(0x04034b50,4)<<header;
        const auto crc_at=stream.tellp();
        stream<<little(0,4)<<size<<size<<little(name.size(),2)<<little(0,2)<<name;
        auto crc=crc32(0,nullptr,0);
        for (Index i=0;i<file.size();i+=65536) {
            auto bytes=file.read(i,std::min<Index>(65536,file.size()-i));
            crc=crc32(crc,bytes.data(),static_cast<uInt>(bytes.size()));
            stream.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
        }
        auto end=stream.tellp();
        stream.seekp(crc_at);
        stream<<little(crc,4);
        stream.seekp(end);
        central+=little(0x02014b50,4)+little(20,2)+header+little(crc,4)+size+size+
                 little(name.size(),2)+little(0,12)+offset+name;
    }
    const auto start=little(stream.tellp(),4);
    stream<<central<<little(0x06054b50,4)<<little(0,4)<<little(4,2)<<little(4,2)
          <<little(central.size(),4)<<start<<little(0,2);
    stream.close();
    // Exercise the same reader as the scientific workflow, including the
    // full finite check for embeddings larger than the resident array limit.
    for (const std::string key:{"surface_prob","normal_xyz","phase","embedding"}) {
        Source member{out,"",key,{},{},shape};
        if (key=="embedding") (void)winding_embedding(member);
        else (void)read_winding_member(member);
    }
}

void inventory(const Path& dir,std::set<std::string> names) {
    require(fs::is_directory(fs::symlink_status(dir)),"linked prediction directory");
    for (const auto& e:fs::directory_iterator(dir)) {
        require(names.erase(e.path().filename().string())==1,"unexpected prediction file");
        regular(e.path());
    }
    require(names.empty(),"missing prediction file");
}

using Names=std::set<std::string>;
Names maps(const Plan& p) {
    Names names{"presence.npy"};
    if (p.qual) names.insert("qual.npy");
    if (p.invalid) names.insert("validity.npy");
    return names;
}

void store_tile(const Plan& p,const Tile& tile,const Path& dir,const Path& dest,const Array& ct) {
    if (p.winding) {
        inventory(dir,{"surface_prob.npy","phase.npy","normal_xyz.npy","embedding.npy","ct.npy"});
        if (p.invalid) {
            auto values=load_array(dir/"surface_prob.npy");
            require(values.shape==ct.shape,"invalid probability shape");
            for (Index i=0;i<values.data.size();++i) {
                require(values.data[i]>=0 && values.data[i]<=1,"invalid winding probability");
                if (ct.data[i]==*p.invalid) values.data[i]=0;
            }
            fs::remove(dir/"surface_prob.npy");
            save_array(dir/"surface_prob.npy",values,"<f4");
        }
        archive(dest/"tile.npz",dir,tile.input);
        return;
    }
    Names expected{"ct.npy","presence.npy"};
    if (p.qual) expected.insert("qual.npy");
    inventory(dir,std::move(expected));
    for (const auto& name:maps(p)) {
        const bool valid=name=="validity.npy";
        const Index channels=name=="qual.npy"?2:1;
        Array data;
        if (!valid) {
            data=load_array(dir/name);
            auto shape=ct.shape;
            if (channels==2) shape.push_back(channels);
            require(shape==data.shape,"incorrect map shape");
            for (double v:data.data) require(v>=0 && v<=1,"invalid map probability");
        }
        Array owned{Dims(tile.extent.begin(),tile.extent.end()),{}};
        if (channels==2) owned.shape.push_back(2);
        owned.data.reserve(arrays::product(owned.shape,arrays::max_values));
        for (Index z=0;z<tile.extent[0];++z)
            for (Index y=0;y<tile.extent[1];++y)
                for (Index x=0;x<tile.extent[2];++x) {
                    const auto i=((z+tile.skip[0])*tile.input[1]+y+tile.skip[1])*tile.input[2]+x+tile.skip[2];
                    const bool keep=!p.invalid || ct.data[i]!=*p.invalid;
                    for (Index c=0;c<channels;++c)
                        owned.data.push_back(valid ? double(keep) : keep ? data.data[channels*i+c] : 0);
                }
        save_array(dest/name,owned,valid?"|b1":"<f4");
    }
}

// Stitch only the nonoverlapping canonical cores into a C-order NPY.
// Sparse writes never expose a partial map to a reader of complete/.
void assemble(const Plan& p,const Path& src,const Path& dest,const std::string& name) {
    const Index channels=name=="qual.npy"?2:1;
    arrays::Type type(name=="validity.npy"?"|b1":"<f4");
    std::string header="{'descr': '"+type.name+"', 'fortran_order': False, 'shape': (";
    for (auto d:p.shape) header+=std::to_string(d)+", ";
    if (channels==2) header+="2, ";
    header+="), }";
    require(header.size()<=117,"map header too long");
    header.resize(117,' ');
    std::ofstream out(dest/name,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write("\223NUMPY\001\000\166\000",10);
    out<<header<<'\n';
    for (const auto& t:p.tiles) {
        auto map=load_array(src/t.id/name);
        auto dims=Dims(t.extent.begin(),t.extent.end());
        if (channels==2) dims.push_back(2);
        require(dims==map.shape,"retained map shape changed");
        Index i=0;
        const auto n=t.extent[2]*channels;
        arrays::Bytes line(n*type.width);
        for (Index z=0;z<t.extent[0];++z)
            for (Index y=0;y<t.extent[1];++y) {
                auto offset=((t.start[0]+z)*p.shape[1]+t.start[1]+y)*p.shape[2]+t.start[2];
                out.seekp(128+offset*channels*type.width);
                for (Index j=0;j<n;++j) type.encode(map.data[i++],line.data()+j*type.width);
                out.write(reinterpret_cast<const char*>(line.data()),line.size());
            }
    }
    out.close();
    sync_path(dest/name);
}

Json descriptor(const Path& dir,const std::string& name) {
    return Json(Object{{"path",word(name)},{"sha256",word(file_hash(dir/name))}});
}
Json record(const Plan& p,const Tile& t,const Path& dir,const std::string& identity,
            const std::string& hash) {
    Object files;
    for (const auto& name:p.winding ? Names{"tile.npz"}:maps(p))
        files[name]=word(file_hash(dir/name));
    return Json(Object{{"identity_sha256",word(identity)},{"ct_sha256",word(hash)},
        {"start_zyx",triple(t.start)},{"shape_zyx",triple(t.extent)},{"files",Json(std::move(files))}});
}

Json finish(const Plan& p,const Json& request,const Json& identity,
            const Path& data,const List& records,bool sealed) {
    Object prepare;
    for (const auto name:{"schema","frame","calibration","grid","sheet_step"})
        prepare.emplace(name,request.at(name));
    Object products;
    auto emit=[&](const std::string& name,const Json& doc) {
        if (!sealed) write_json(data/name,doc);
        regular(data/name);
        require(read_json(data/name).dump()==doc.dump(),"prediction metadata changed");
        products[name]=word(file_hash(data/name));
    };
    if (p.winding) {
        List items;
        for (Index i=0;i<p.tiles.size();++i) {
            const auto& tile=p.tiles[i];
            List pos;
            for (Index a=0;a<3;++a) {
                const auto origin=p.source.geometry.origin[a], spacing=p.source.geometry.spacing[a];
                auto x=origin+spacing*tile.start[2-a];
                require(std::abs((x-origin)/spacing-tile.start[2-a])<=1e-8,"unrepresentable tile origin");
                pos.push_back(real(x));
            }
            items.emplace_back(Object{{"id",word(tile.id)},{"path",word("tiles/"+tile.id+"/tile.npz")},
                {"sha256",records[i].at("files").at("tile.npz")},{"shape_zyx",triple(tile.extent)},
                {"spacing_xyz",request.at("grid").at("spacing_xyz")},{"origin_xyz",Json(std::move(pos))}});
        }
        const auto& s=p.source.geometry.spacing;
        emit("winding_tiles.json",Json(Object{{"schema",word("winding-tiles-v1")},
            {"frame",word(p.source.frame)},{"voxel_um",real((s[0]+s[1]+s[2])/3)},
            {"model",identity.at("model")},{"checkpoint_sha256",identity.at("checkpoint_sha256")},
            {"ct_sha256",identity.at("ct_sha256")},{"spacing_xyz",request.at("grid").at("spacing_xyz")},
            {"tiles",Json(std::move(items))}}));
        prepare["winding_manifest"]=descriptor(data,"winding_tiles.json");
    } else {
        for (const auto& name:maps(p)) {
            if (!sealed) assemble(p,data/"tiles",data,name);
            regular(data/name);
            products[name]=word(file_hash(data/name));
        }
        Object presence{{"probability",descriptor(data,"presence.npy")}};
        if (p.invalid) presence["validity"]=descriptor(data,"validity.npy");
        prepare["presence"]=Json(std::move(presence));
    }
    if (p.qual) {
        if (!p.supports_fibres()) emit("prepare-presence-only.json",Json(prepare));
        // Match the resident recipe's implicit support from the presence
        // observations, including erosion of any invalid CT samples.
        prepare["fibres"]=Json(Object{{"qual",descriptor(data,"qual.npy")},{"layout",word("ZYX2")}});
    }
    emit("prepare.json",Json(prepare));
    if (p.resident) {
        if (request.has("surface")) {
            prepare["surface"]=request.at("surface");
            auto ct=Object{{"path",word(p.source.ct.path.string())},{"sha256",word(p.source.ct.digest)}};
            if (!p.source.ct.lo.empty()) {
                ct["lo"]=triple(p.base);
                ct["hi"]=request.at("ct").at("hi");
            }
            prepare["ct"]=Json(std::move(ct));
        }
        if (request.has("solver")) prepare["solver"]=request.at("solver");
        emit("recipe.json",Json(std::move(prepare)));
    }
    Object receipt{{"schema",word("sprezzatura-tiled-predictions-v1")},
        {"identity",identity},{"tiles",number(records.size())},{"ct_grid",p.original_ct_grid()},
        {"outputs",Json(std::move(products))}};
    if (p.qual) receipt["qual_fibres"]=p.qual_status();
    return Json(std::move(receipt));
}
} // namespace

std::string infer_tiles(const Path& config,const Path& provider,const Path& checkpoint,
                        const std::string& model,const std::string& device,const RunOptions& o) {
    require(o.output.has_filename() && o.output.filename()!="." && o.output.filename()!=".." &&
            !o.iterations && o.until.empty() && !o.keep_sweeps,"expected a batch directory without solver controls");
    require(o.binary_sha256.size()==64 &&
            o.binary_sha256.find_first_not_of("0123456789abcdef")==std::string::npos,
            "invalid caller identity");
    require(provider.is_absolute() && fs::is_regular_file(provider) && !access(provider.c_str(),X_OK),
            "expected an executable absolute provider path");
    if (device!="cpu") {
        require(device.starts_with("cuda:") && device.size()>5,"expected cpu or cuda:N");
        int index;
        auto end=device.data()+device.size();
        auto parsed=std::from_chars(device.data()+5,end,index);
        require(parsed.ec==std::errc{} && parsed.ptr==end && index>=0 &&
                device=="cuda:"+std::to_string(index),"invalid inference device");
    }
    const auto exe=fs::canonical(provider),weights=fs::canonical(checkpoint),file=fs::canonical(config);
    const auto root=fs::canonical(fs::absolute(o.output).parent_path())/o.output.filename();
    const auto sha=file_hash(file);
    const auto request=read_json(file);
    const Plan p(request,file.parent_path(),model);
    for (const auto& path:{exe,weights,file,p.source.ct.path})
        require(!inside(path,root) && !inside(root,path),"inference output overlaps input");
    const Json identity(Object{{"schema",word("sprezzatura-inference-run-v1")},
        {"config",word(file.string())},{"config_sha256",word(sha)},{"model",word(model)},
        {"provider_sha256",word(file_hash(exe))},{"device",word(device)},
        {"binary_sha256",word(o.binary_sha256)},{"checkpoint_sha256",word(file_hash(weights))},
        {"ct_sha256",word(p.source.ct.digest)},{"grid",request.at("grid")},
        {"frame",word(p.source.frame)},{"calibration",word(p.source.calibration)},
        {"sheet_step",request.at("sheet_step")}});
    if (!exists_entry(root)) {
        Stage stage(root.parent_path());
        write_json(stage.dir/"INFERENCE.json",identity);
        fs::create_directories(stage.dir/"partial/tiles");
        sync_path(stage.dir/"partial");
        stage.commit(root);
    }
    Lock lock(root);
    regular(root/"INFERENCE.json");
    require(read_json(root/"INFERENCE.json").dump()==identity.dump(),"inference identity changed");
    const auto identity_hash=file_hash(root/"INFERENCE.json");
    const bool sealed=exists_entry(root/"complete");
    const auto data=root/(sealed?"complete":"partial");
    require((!sealed || !exists_entry(root/"partial")) && fs::is_directory(fs::symlink_status(data)) &&
            fs::is_directory(fs::symlink_status(data/"tiles")),"invalid inference workspace");
    Index retained=0;
    for (const auto& entry:fs::directory_iterator(data/"tiles")) {
        require(fs::is_directory(entry.symlink_status()),"invalid prediction tile");
        ++retained;
    }
    require(retained<=p.tiles.size() && (!sealed || retained==p.tiles.size()),"unexpected tile count");
    auto check=[&] {
        require(file_hash(exe)==identity.at("provider_sha256").str() &&
                file_hash(weights)==identity.at("checkpoint_sha256").str() &&
                file_hash(file)==sha && file_hash(root/"INFERENCE.json")==identity_hash,
                "provider, checkpoint or recipe changed");
        confirm_sources(p.source);
    };
    auto stop=[&] { return !sealed && ((o.stop && o.stop()) || exists_entry(root/"STOP")); };
    auto summary=[&](const std::string& state,Index done) {
        Object doc{{"status",word(state)},{"tiles",number(done)},{"total",number(p.tiles.size())}};
        if (state=="PREDICTED") {
            doc["prepare"]=word((root/"complete/prepare.json").string());
            doc["ct_grid"]=p.original_ct_grid();
            if (p.resident) doc["recipe"]=word((root/"complete/recipe.json").string());
            if (p.winding) doc["manifest"]=word((root/"complete/winding_tiles.json").string());
            if (p.qual) {
                doc["qual_fibres"]=p.qual_status();
                if (!p.supports_fibres())
                    doc["prepare_presence_only"]=word((root/"complete/prepare-presence-only.json").string());
            }
        }
        return Json(std::move(doc)).dump();
    };
    ArrayReader reader(p.source.ct.path);
    Stage work(root.parent_path());
    std::unique_ptr<Provider> child;
    List records,hashes;
    events::Stage watched("infer_tiles");
    events::log_info("infer_tiles", "starting tiled inference",
                     R"({"model":)" + quote_json(model) +
                     R"(,"device":)" + quote_json(device) +
                     R"(,"tiles_total":)" + std::to_string(p.tiles.size()) +
                     R"(,"tiles_retained":)" + std::to_string(retained) +
                     R"(,"sealed":)" + (sealed ? "true" : "false") + "}");
    for (Index i=0;i<p.tiles.size();++i) {
        if (stop()) { watched.done("paused"); return summary("PAUSED",std::max(retained,i)); }
        const auto& t=p.tiles[i];
        const auto dest=data/"tiles"/t.id;
        auto ct=p.crop(reader,t);
        for (auto v:ct.data) require(std::isfinite(v),"nonfinite CT");
        save_array(work.dir/"ct.npy",ct,ct.dtype.ends_with("u1")?"|u1":"<f8");
        const auto digest=file_hash(work.dir/"ct.npy");
        if (i<retained) {
            auto names=p.winding?Names{"tile.npz"}:maps(p);
            names.insert("receipt.json");
            inventory(dest,std::move(names));
            records.push_back(record(p,t,dest,identity_hash,digest));
            require(records.back().dump()==read_json(dest/"receipt.json").dump(),"damaged retained tile");
        } else {
            if (stop()) { watched.done("paused"); return summary("PAUSED",i); }
            if (!child) child=std::make_unique<Provider>(exe,weights,model,device,work.dir);
            if (!child->predict(stop)) { watched.done("paused"); return summary("PAUSED",i); }
            // Do not commit the last tile until normal provider shutdown.
            // A nonzero exit must not turn into a completed batch on retry.
            if (i+1==p.tiles.size()) child->finish();
            require(file_hash(work.dir/"ct.npy")==digest,"provider changed CT");
            Stage stage(root.parent_path());
            store_tile(p,t,work.dir,stage.dir,ct);
            records.push_back(record(p,t,stage.dir,identity_hash,digest));
            for (const auto& item:fs::directory_iterator(stage.dir)) sync_path(item.path());
            write_json(stage.dir/"receipt.json",records.back());
            stage.commit(dest);
        }
        hashes.push_back(word(file_hash(dest/"receipt.json")));
        for (const auto& e:fs::directory_iterator(work.dir)) fs::remove(e.path());
        events::progress("infer_tiles", i + 1, p.tiles.size());
    }
    check();
    if (stop()) { watched.done("paused"); return summary("PAUSED",p.tiles.size()); }
    if (!sealed) {
        // An interruption during final map assembly may leave files here.
        // Only uncommitted products are reproducible from the pinned cores.
        for (const auto& name:{"winding_tiles.json","presence.npy","qual.npy","validity.npy",
                             "prepare.json","prepare-presence-only.json","recipe.json","receipt.json"}) {
            if (exists_entry(data/name)) { regular(data/name); fs::remove(data/name); }
        }
    }
    auto report=finish(p,request,identity,data,records,sealed).object();
    report["tile_sha256"]=Json(std::move(hashes));
    const Json receipt(std::move(report));
    if (sealed) {
        regular(data/"receipt.json");
        require(read_json(data/"receipt.json").dump()==receipt.dump(),"damaged prediction seal");
    } else {
        write_json(data/"receipt.json",receipt);
        check();
        if (stop()) { watched.done("paused"); return summary("PAUSED",p.tiles.size()); }
        publish(data,root/"complete");
    }
    events::log_info("infer_tiles", "tiled inference complete",
                     R"({"tiles":)" + std::to_string(p.tiles.size()) +
                     R"(,"model":)" + quote_json(model) +
                     R"(,"device":)" + quote_json(device) + "}");
    watched.done("ok");
    return summary("PREDICTED",p.tiles.size());
}
} // namespace wf::flow
