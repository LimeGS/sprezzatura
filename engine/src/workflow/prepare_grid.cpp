#include "wf/prepare_grid.hpp"
#include "wf/arrays.hpp"
#include "qual_pages.hpp"
#include "fibre_pair_pages.hpp"
#include "wf/winding_import.hpp"
#include "wf/session.hpp"
#include "arrays_detail.hpp"
#include "prepare_detail.hpp"
#include "cuda_field.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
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

double agreement(const Cached& a,const Cached& b) {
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
                const double w=a.weight(at,u)*b.weight(at,v)*u[3]*v[3];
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
                    const std::vector<Index>& candidates,const Region& box) {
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
    bool presence=false;
    Path source,validity,normal,phase;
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
                "ct","threshold","winding","winding_manifest","presence","fixed","initial","pairs","pair_weight",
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
        check(j.has("ct")+j.has("presence")+j.has("winding")+j.has("winding_manifest")==1 &&
              (!j.has("threshold") || j.has("ct")),"select one preparation route");
        if (j.has("fibres") && j.at("fibres").has("fibre_pairs")) {
            check(!j.has("constraints"),"choose explicit stencils or fibre pairs");
            const auto& f=j.at("fibres");
            Recipe settings;
            parse_fibre_pairs(f,settings);
            const auto pairs=input(f,"fibre_pairs",false);
            check(fs::is_regular_file(pairs),"expected a fibre pair file");
            auto fibres=f.object();
            fibres["fibre_pairs"]=paths.at("fibre_pairs");
            solve["fibres"]=Json(std::move(fibres));
        } else if (j.has("fibres")) {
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
        if (j.has("ct")) {
            source=input(j,"ct");
            cut=j.has("threshold") ? j.at("threshold").number() : otsu();
        } else if (j.has("presence")) {
            const auto& p=j.at("presence");
            keys(p,{"probability","validity"});
            source=input(p,"probability");
            if (p.has("validity")) validity=input(p,"validity");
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
            keys(w,{"probability","normal","phase","sign"});
            source=input(w,"probability");
            normal=input(w,"normal",true,true);
            phase=input(w,"phase");
            const auto direction=w.has("sign")?w.at("sign").integer():1;
            check(direction==1 || direction==-1,"expected winding sign +1 or -1");
            sign=static_cast<int>(direction);
        }
        if (j.has("solver")) {
            const auto& solver=j.at("solver");
            keys(solver,{"method","device","workers","dtype","preconditioner","chunk","halo","rtol",
                         "maxiter","local_rtol","local_maxiter","spill_rows"});
            if (solver.has("spill_rows")) (void)solver.at("spill_rows").boolean();
            check(!solver.has("method") || solver.at("method").str()=="schwarz","expected Schwarz");
            (void)device::sweep_devices(solver);
            solve["solver"]=solver;
        }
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
        if (j.has("pairs")) {
            const auto path=forward("pairs");
            const auto axes=array_shape(path);
            check(axes.size()==2 && axes[1]==2,"expected [pairs,2]");
            if (axes[0]) {
                const auto row=load_crop(path,arrays::Dims{0,0},arrays::Dims{1,2});
                check(row.dtype.find_first_of("iu")!=std::string::npos,"integer pair indices required");
            }
        }
        if (j.has("constraints")) {
            const auto path=forward("constraints");
            auto names=npz_keys(path);
            std::sort(names.begin(),names.end());
            check(names==std::vector<std::string>{"coefficients","groups","nodes","shape_zyx","targets","weights"},
                  "expected six constraint NPZ members");
            // A grid descriptor contains exactly three integer values.
            const auto dims=arrays::bounded_npz(path,"shape_zyx",arrays::max_header+12+3*8);
            check(dims.dtype.find_first_of("iu")!=std::string::npos && dims.shape==arrays::Dims{3} &&
                  std::equal(dims.data.begin(),dims.data.end(),shape.begin()),"constraint grid differs");
        }
        if (j.has("pair_weight")) {
            check(j.has("pairs") && j.at("pair_weight").number()>=0,"invalid pair_weight");
            solve["pair_weight"]=j.at("pair_weight");
        }
        manifest=Json(Object{{"schema",Json(std::string("sprezzatura-prepare-grid-v1"))},
                  {"executable_sha256",Json(binary)},{"config",pin(file,terms.at(file))},
                  {"inputs",Json(std::move(paths))},{"blocks",number(blocks)},{"edge",number(edge)},
                  {"threshold",sign ? Json{} : number(cut)}});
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
        ArrayReader reader(source);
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
                return blend(tiles,signs,it->second,box);
            }
            std::vector<Index> all(tiles.size());
            std::iota(all.begin(),all.end(),0);
            return blend(tiles,signs,all,box);
        }
        const auto values=load_crop(source,box.lo,box.hi);
        if (!sign) {
            const auto mask=validity.empty()?Array{}:load_crop(validity,box.lo,box.hi);
            return prep::material(values,mask,box.local,box.extent,geo,cut,presence);
        }
        arrays::Dims lo(box.lo.begin(),box.lo.end()),hi(box.hi.begin(),box.hi.end());
        lo.push_back(0);
        hi.push_back(3);
        return prep::winding_core(values,load_crop(normal,lo,hi),load_crop(phase,box.lo,box.hi),
                                  box.local,box.extent,geo);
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
    std::string block(const Region& box,const prep::Records& values={}) const {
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
        if (write) check(!fsync(fd),"block sync failed");
        return wf::sha256({reinterpret_cast<const char*>(bytes.data()),bytes.size()});
    }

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
    for (Index i=0;i<plan.blobs.size();++i) {
        if (stop()) return false;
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
            check(!must_exist,"missing aligned tile");
            Stage txn(root);
            const bool reduced=bool(p.gradient);
            Product output(txn.dir,"tile.npy","<f8",shape,reduced ? 9 : 8);
            const auto gradient=reduced ? read_winding_member(p.gradient) : Array{};
            const auto feather=p.feather && !p.feather.key.empty() ? read_winding_member(p.feather) : Array{};
            Index node=0;
            prep::cache_tile({read_winding_member(p.probability),read_winding_member(p.normal),
                              read_winding_member(p.phase),{},reduced ? &gradient : nullptr,
                              reduced ? &feather : nullptr},plan.geo,[&](const prep::Record& r){
                for (double v:r) output.append(v);
                if (reduced) output.append(feather.data.at(node++));
            });
            save(txn.dir/"receipt.json",receipt(output.finish()));
            txn.publish(dir);
        }
        chain=file_hash(dir/"receipt.json");
        Shape hi{};
        for (Index d=0;d<3;++d) hi[d]=p.offset[d]+shape[d];
        plan.tiles.push_back({path,p.offset,hi,shape,bool(p.gradient)});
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
                    const auto w=agreement(first,last);
                    if (w) edges.push_back({i,j,w});
                    check(edges.size()<=262144,"too many winding overlap edges");
                }
            std::sort(edges.begin(),edges.end(),[](const auto& a,const auto& b){
                return a.i==b.i ? a.j<b.j : a.i<b.i;
            });
            plan.signs=prep::sync_tiles(plan.tiles.size(),std::move(edges));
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
} // namespace

std::string scroll_prepare(const Path& config,const RunOptions& options) {
    check(options.output.has_filename() && options.output.filename()!="." &&
          options.output.filename()!=".." && options.until.empty() && !options.iterations,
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
    const auto stop=[&] {return !sealed && ((options.stop && options.stop()) || present(root/"STOP"));};
    auto pause=[&] {
        return Json(Object{{"status",Json(std::string("PAUSED"))},{"blocks",number(plan.blocks)},
                           {"prepared_blocks",number(done)}}).dump();
    };
    if (!align_manifest(plan,root,chain,sealed || existing,stop)) return pause();
    for (Index z=0;z<plan.shape[0];z+=edge)
        for (Index y=0;y<plan.shape[1];y+=edge)
            for (Index x=0;x<plan.shape[2];x+=edge) {
                if (stop()) return pause();
                const auto dir=root/("block-"+std::to_string(done));
                const auto receipt=dir/"receipt.json";
                const bool resume=done<existing;
                check(resume ? fs::is_directory(fs::symlink_status(dir)) : !present(dir),
                      "non-contiguous preparation history");
                const Region region({z,y,x},plan.shape,plan.sign?5:40);
                const auto hash=resume ? raw.block(region) : raw.block(region,plan.compute(region));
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
    if (sealed) {
        check(fs::is_directory(fs::symlink_status(output)),"missing preparation outputs");
        const auto receipt=stored(output/"receipt.json");
        check(stored(output/"COMMITTED").str()==file_hash(output/"receipt.json"),
              "changed preparation receipt");
        plan.solve["observations"]=products(output);
        check(stored(output/"solve.json").dump()==Json(plan.solve).dump() &&
              receipt.dump()==completed(plan,output,chain,receipt.at("observed_nodes").size_value()).dump(),
              "changed output");
        plan.confirm();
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
        const bool valid=summary.project(r,plan.shape,i,plan.geo,plan.step,plan.sign);
        for (Index d=0;d<3;++d) target.append(r[d]);
        weights.append(r[3]);
        mask.append(valid);
        observed+=valid;
    })) return pause();
    plan.solve["observations"]=Json(Object{{"target",target.finish()},{"weights",weights.finish()},
                                          {"observed",mask.finish()}});
    save(stage.dir/"solve.json",Json(plan.solve));
    const auto receipt=completed(plan,stage.dir,chain,observed);
    save(stage.dir/"receipt.json",receipt);
    save(stage.dir/"COMMITTED",Json(file_hash(stage.dir/"receipt.json")));
    plan.confirm();
    if (stop()) return pause();
    stage.publish(output);
    return receipt.dump();
}
} // namespace wf::flow
