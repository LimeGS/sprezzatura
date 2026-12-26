#include "wf/scroll.hpp"
#include "wf/events.hpp"
#include "system_error.hpp"
#include "wf/arrays.hpp"
#include "wf/session.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using Index = std::size_t;
using Object = Json::Object;
using List = Json::List;
constexpr Index max_tiles = 8192;
constexpr Index max_axis = 2147483647;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("scroll: ") + what);
}

void keys(const Json& j, std::initializer_list<std::string_view> allowed) {
    for (const auto& [key, v] : j.object())
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            throw std::invalid_argument("unsupported scroll option: " + key);
}

template<class T> Json number(T value) {
    char buffer[64];
    if constexpr (std::is_floating_point_v<T>)
        require(std::isfinite(value), "invalid grid extent");
    auto [end, ec] = std::to_chars(buffer, buffer + sizeof buffer, value);
    require(ec == std::errc{}, "invalid number");
    return Json(Json::Number{std::string(buffer, end)});
}

template<class T> Json numbers(const T& values) {
    List out;
    for (auto x : values) out.push_back(number(x));
    return Json(std::move(out));
}

struct Region {
    std::string id;
    Shape lo{}, hi{}, key{}, core_lo{}, core_hi{};
    std::array<Index,6> roi{};
    Json describe() const {
        return Json(Object{{"id",Json(id)}, {"key",numbers(key)},
            {"nodes_lo",numbers(lo)}, {"nodes_hi",numbers(hi)},
            {"core_lo",numbers(core_lo)}, {"core_hi",numbers(core_hi)}, {"roi",numbers(roi)}});
    }
};

std::string component(Index key) {
    auto s=std::to_string(key);
    return std::string(s.size()<3 ? 3-s.size() : 0,'0') + s;
}

struct Layout {
    Shape ct{}, start{}, shape{}, count{};
    Vec xyz{}, origin{};
    double voxel, spacing;
    Index ratio, overlap;
    bool refine;
    std::vector<Region> regions;

    explicit Layout(const Json& input) {
        keys(input, {"schema","shape_zyx","bounds","origin_xyz","level_spacing_um",
                     "field_spacing_um","tile_nodes","overlap_nodes","frame","calibration",
                     "sheet_step","solver","observations","ct","surface","threshold","merge","winding",
                     "refine","refinement_solver","pairs","pair_weight","fixed","reference","reference_weight"});
        require(input.at("schema").str()=="sprezzatura-scroll-v1", "unknown schema");
        refine=input.has("refine") && input.at("refine").boolean();
        if (refine) {
            require(input.has("observations") && !input.has("winding") &&
                    (!input.has("merge") || input.at("merge").boolean()),
                    "refine requires merged explicit observations");
            require(input.has("reference")==input.has("reference_weight") &&
                    (!input.has("pair_weight") || input.has("pairs")),"incomplete refinement terms");
        } else for (auto key:{"refinement_solver","pairs","pair_weight","fixed","reference","reference_weight"})
            require(!input.has(key),"global terms require refine=true");
        const auto& dims=input.at("shape_zyx").array();
        const auto& origin_xyz=input.at("origin_xyz").array();
        require(dims.size()==3 && origin_xyz.size()==3, "expected ZYX dimensions and XYZ origin");
        const auto* bounds=input.has("bounds") ? &input.at("bounds").array() : nullptr;
        require(!bounds || bounds->size()==6, "expected six CT bounds");
        voxel=input.at("level_spacing_um").number();
        const double requested=input.at("field_spacing_um").number();
        require(voxel>0 && requested>0, "nonpositive spacing");
        const auto q=requested/voxel, nearest=std::round(q);
        require(nearest>=1 && nearest<=max_axis && std::abs(q-nearest)<=1e-9*q,
                "field spacing must be an integer multiple of CT spacing");
        ratio=static_cast<Index>(nearest);
        spacing=ratio*voxel;
        const auto core=input.at("tile_nodes").size_value();
        overlap=input.at("overlap_nodes").size_value();
        require(core && core<=max_axis && !(core%64), "tile_nodes must be a positive multiple of 64");
        require(overlap<=max_axis && !(overlap%16), "overlap_nodes must be a multiple of 16");

        Index total=1;
        for (Index i=0;i<3;++i) {
            ct[i]=dims[i].size_value();
            start[i]=bounds ? (*bounds)[2*i].size_value() : 0;
            const auto end=bounds ? (*bounds)[2*i+1].size_value() : ct[i];
            require(ct[i]<=max_axis && start[i]<end && end<=ct[i], "bounds outside CT");
            shape[i]=1+(end-1-start[i])/ratio;
            require(shape[i]>=2, "fewer than two field nodes");
            xyz[2-i]=origin_xyz[2-i].number();
            origin[2-i]=xyz[2-i]+voxel*start[i];
            const auto last=origin[2-i]+spacing*(shape[i]-1);
            require(std::isfinite(last) && origin[2-i]+spacing>origin[2-i] && last-spacing<last,
                    "unrepresentable coordinate");
            count[i]=1+(shape[i]-1)/core;
            require(count[i]<=max_tiles/total, "tile count exceeds plan limit");
            total*=count[i];
        }
        for (Index n=0;n<total;++n) {
            Region t;
            t.key={n/(count[2]*count[1]),(n/count[2])%count[1],n%count[2]};
            t.id=component(t.key[0])+"-"+component(t.key[1])+"-"+component(t.key[2]);
            for (Index i=0;i<3;++i) {
                // Distribute 64-node chunks evenly, assigning extras to
                // the last cores. Only the very last chunk can be partial.
                const auto chunks=(shape[i]+63)/64, smaller=count[i]-chunks%count[i];
                auto boundary=[&](Index j) {
                    return 64*((chunks/count[i])*j+(j>smaller ? j-smaller : 0));
                };
                t.core_lo[i]=boundary(t.key[i]);
                t.core_hi[i]=std::min(shape[i],boundary(t.key[i]+1))-1;
                t.lo[i]=t.core_lo[i]-std::min(overlap,t.core_lo[i]);
                t.hi[i]=std::min(shape[i]-1,t.core_hi[i]+overlap);
                require(t.hi[i]>t.lo[i],"tile has fewer than two nodes");
                t.roi[2*i]=start[i]+ratio*t.lo[i];
                t.roi[2*i+1]=start[i]+ratio*t.hi[i]+1;
            }
            regions.push_back(std::move(t));
        }
    }

    Json describe() const {
        List tiles;
        for (const auto& t:regions) tiles.push_back(t.describe());
        Json grid(Object{{"voxel_lo_zyx",numbers(start)}, {"shape_zyx",numbers(shape)},
            {"ratio",number(ratio)}, {"spacing_um",number(spacing)},
            {"origin_zyx_um",numbers(Vec{origin[2],origin[1],origin[0]})}});
        return Json(Object{{"schema",Json(std::string("sprezzatura-scroll-plan-v1"))},
            {"status",Json(std::string("PLANNED"))}, {"grid",grid},
            {"overlap_nodes",number(overlap)}, {"tile_count",number(regions.size())},{"refine",Json(refine)},
            {"tiles",Json(std::move(tiles))}});
    }

    Json grid(const Shape& lo,const Shape& size) const {
        auto o=origin;
        for (Index i=0;i<3;++i) o[2-i]+=lo[i]*spacing;
        return Json(Object{{"shape_zyx",numbers(size)}, {"origin_xyz",numbers(o)},
                           {"spacing_xyz",numbers(Vec{spacing,spacing,spacing})}});
    }
};

bool inside(const Path& a,const Path& b) {
    auto rel=a.lexically_relative(b);
    return !rel.empty() && *rel.begin()!="..";
}
bool exists_entry(const Path& path) {
    return fs::exists(fs::symlink_status(path));
}
struct Lock {
    int fd;
    Lock(const Path& dir,bool shared):fd(open(dir.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW)) {
        wf::sys::require_io(fd>=0,"invalid output directory");
        if (flock(fd,(shared ? LOCK_SH : LOCK_EX)|LOCK_NB)) {
            close(fd);
            throw std::runtime_error("scroll is busy");
        }
    }
    ~Lock(){close(fd);}
    Lock(const Lock&)=delete;
    Lock& operator=(const Lock&)=delete;
};
void sync_entry(const Path& path) {
    int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    wf::sys::require_io(fd>=0,"cannot open for synchronization",path);
    int rc=fsync(fd);
    wf::sys::require_io(!close(fd) && !rc,"cannot synchronize",path);
}

Json record(const Path& path) {
    require(fs::is_regular_file(fs::symlink_status(path)), "invalid receipt");
    return read_json(path);
}

// The private stage directory and the destination share a parent. Publish
// the manifest and any derived data with the no-replace directory operation.
template<class Fill>
void stage_directory(const Path& dir,const std::string& name,Fill fill) {
    auto temp=(dir.parent_path()/".scroll-XXXXXX").string();
    wf::sys::require_io(mkdtemp(temp.data()),"cannot stage scroll manifest");
    Path stage=temp;
    try {
        const auto content=fill(stage);
        std::ofstream out(stage/name);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out<<content.dump()<<'\n';
        out.close();
        require(record(stage/name).dump()==content.dump(),"manifest readback failed");
        sync_entry(stage/name);
        sync_entry(stage);
#ifdef __linux__
        wf::sys::require_io(!renameat2(AT_FDCWD,stage.c_str(),AT_FDCWD,dir.c_str(),RENAME_NOREPLACE),
                "cannot publish scroll directory");
#elif defined(__APPLE__)
        wf::sys::require_io(!renamex_np(stage.c_str(),dir.c_str(),RENAME_EXCL),"cannot publish scroll directory");
#else
        throw std::runtime_error("no atomic directory publication");
#endif
    } catch (...) {
        std::error_code error;
        fs::remove_all(stage,error);
        throw;
    }
    sync_entry(dir.parent_path());
}

void publish(const Path& dir,const std::string& name,const Json& content) {
    stage_directory(dir,name,[&](const Path&){ return content; });
}

Json pin(const Path& path,const std::string& digest) {
    return Json(Object{{"path",Json(path.string())},{"sha256",Json(digest)}});
}

// Visit only chunks that contain samples. Finish each Zarr chunk before
// switching to the next, so a one-chunk cache suffices. NPY uses bounded
// scan lines and skips unselected planes and rows altogether.
Array decimate(const Path& file,const Region& t,Index ratio) {
    ArrayReader reader(file);
    Shape block{1,1,131072}, size{}, low{}, high{};
    if (!reader.chunks().empty()) {
        require(reader.chunks().size()==3,"CT must be a scalar volume");
        std::copy_n(reader.chunks().begin(),3,block.begin());
    }
    for (Index d=0;d<3;++d) size[d]=t.hi[d]-t.lo[d]+1;
    Array out{{size.begin(),size.end()},std::vector<double>(size[0]*size[1]*size[2])};
    auto coord=[&](Index d,Index i) { return t.roi[2*d]+i*ratio; };
    auto visit=[&](auto&& self,Index axis)->void {
        if (axis<3) {
            for (Index k=0;k<size[axis];k=high[axis]) {
                low[axis]=k;
                const auto left=block[axis]-1-coord(axis,k)%block[axis];
                high[axis]=k+1+std::min(left/ratio,size[axis]-1-k);
                self(self,axis+1);
            }
            return;
        }
        for (Index z=low[0];z<high[0];++z)
            for (Index y=low[1];y<high[1];++y) {
                const auto a=coord(0,z),b=coord(1,y);
                const auto row=reader.crop({a,b,coord(2,low[2])},{a+1,b+1,coord(2,high[2]-1)+1});
                auto base=(z*size[1]+y)*size[2];
                for (Index x=low[2];x<high[2];++x)
                    out.data[base+x]=row.data[(x-low[2])*ratio];
            }
    };
    visit(visit,0);
    return out;
}

struct Inputs {
    const Json& config;
    const Layout& layout;
    Object sources;
    bool merge;
    Path base;

    Inputs(const Json& input,const Layout& grid,const Path& dir,const Path& root)
        : config(input), layout(grid), merge(!input.has("merge") || input.at("merge").boolean()), base(dir) {
        require(!config.has("surface") || merge,"a surface needs a merged field");
        if (config.has("surface")) require(config.at("surface").has("level"),"explicit surface level required");
        for (const auto& region:layout.regions) {
            Index values=3;
            for (Index i=0;i<3;++i) {
                const Index n=region.hi[i]-region.lo[i]+1;
                require(n<=(64U<<20)/values,"tile exceeds the resident vector limit");
                values*=n;
            }
        }
        if (merge) {
            require(layout.regions.size()==1 || layout.overlap>0, "joining several tiles requires overlap");
            Index values=1;
            for (auto d:layout.shape) {
                require(d<=(64U<<20)/values, "merged grid exceeds memory profile, use merge=false");
                values*=d;
            }
        }
        auto add=[&](const Json& obj,const std::string& key,Shape dims,bool vector=false) {
            const auto& spec=obj.at(key);
            if (!spec.is_string()) keys(spec,{"path","sha256"});
            auto name=spec.is_string() ? spec.str() : spec.at("path").str();
            require(!name.empty() && name.find('\0')==std::string::npos,"invalid input name");
            const auto path=fs::canonical(base/name);
            require(!inside(root,path) && !inside(path,root),"input and output overlap");
            auto shape=std::vector<Index>(dims.begin(),dims.end());
            if (vector) shape.push_back(3);
            const auto actual=array_shape(path);
            if (key=="pairs") require(actual.size()==2 && actual[1]==2,"expected [N,2] pair indices");
            else require(actual==shape || (key=="reference_weight" && actual.empty()),
                         "source shape does not match grid");
            const auto digest=artifact_hash(path);
            require(spec.is_string() || !spec.has("sha256") || spec.at("sha256").str()==digest,
                    "source checksum mismatch");
            sources[key]=pin(path,digest);
        };
        const bool prepared=config.has("observations"), predicted=config.has("winding");
        require(!(prepared && predicted),"choose one field source");
        if (config.has("ct")) add(config,"ct",layout.ct);
        if (prepared || predicted) {
            require(!config.has("threshold"),"threshold needs the classical CT route");
            require(!config.has("ct") || config.has("surface"),"secondary CT requires a surface");
            if (prepared) {
                const auto& j=input.at("observations");
                keys(j,{"target","weights","observed"});
                add(j,"target",layout.shape,true);
                add(j,"weights",layout.shape);
                add(j,"observed",layout.shape);
                for (auto key:{"pairs","fixed","reference","reference_weight"})
                    if (input.has(key)) add(input,key,layout.shape);
            } else {
                const auto& j=input.at("winding");
                keys(j,{"probability","phase","normal","sign"});
                add(j,"probability",layout.shape);
                add(j,"phase",layout.shape);
                add(j,"normal",layout.shape,true);
            }
        } else require(config.has("ct"),"expected CT, observations or winding input");
    }

    bool strided() const {
        return layout.ratio>1 && !config.has("observations") && !config.has("winding");
    }

    Json sample(const Region& t,const Path& root,bool started) const {
        const auto dir=root/("sample-"+t.id);
        const auto& ct=sources.at("ct");
        auto manifest=[&](const std::string& digest) {
            return Json(Object{{"schema",Json(std::string("sprezzatura-scroll-sample-v1"))},
                        {"source_sha256",ct.at("sha256")},{"roi",numbers(t.roi)},
                        {"stride",number(layout.ratio)},{"sample_sha256",Json(digest)}});
        };
        if (!exists_entry(dir)) {
            require(!started,"lost a sampled tile");
            stage_directory(dir,"receipt.json",[&](const Path& stage) {
                const auto file=stage/"ct.npy";
                save_array(file,decimate(ct.at("path").str(),t,layout.ratio));
                sync_entry(file);
                return manifest(file_hash(file));
            });
        }
        const auto file=dir/"ct.npy";
        require(fs::is_directory(fs::symlink_status(dir)) &&
                fs::is_regular_file(fs::symlink_status(file)),"invalid sample workspace");
        const auto digest=file_hash(file);
        require(record(dir/"receipt.json").dump()==manifest(digest).dump(),"sample identity changed");
        return pin(file,digest);
    }

    Object request() const {
        return {{"schema",Json(std::string("sprezzatura-native-v1"))},
                {"frame",config.at("frame")},{"calibration",config.at("calibration")},
                {"sheet_step",config.at("sheet_step")}};
    }

    Recipe crop(const Region& t,const Json& sampled=Json()) const {
        auto request_doc=request();
        Shape extent{}, high{};
        for (Index i=0;i<3;++i) {
            high[i]=t.hi[i]+1;
            extent[i]=high[i]-t.lo[i];
        }
        request_doc["grid"]=layout.grid(t.lo,extent);
        if (config.has("solver")) request_doc["solver"]=config.at("solver");
        auto source=[&](const std::string& key,bool vector=false) {
            auto desc=sources.at(key).object();
            auto lo=t.lo, hi=high;
            if (key=="ct") {
                for (Index i=0;i<3;++i) {
                    lo[i]=t.roi[2*i];
                    hi[i]=t.roi[2*i+1];
                }
            }
            auto l=numbers(lo).array(), h=numbers(hi).array();
            if (vector) {
                l.push_back(number(0));
                h.push_back(number(3));
            }
            desc["lo"]=Json(std::move(l));
            desc["hi"]=Json(std::move(h));
            return Json(std::move(desc));
        };
        if (config.has("observations")) {
            request_doc["observations"]=Json(Object{{"target",source("target",true)},
                {"weights",source("weights")},{"observed",source("observed")}});
        } else if (config.has("winding")) {
            Object predicted{{"normal",source("normal",true)},{"probability",source("probability")},
                             {"phase",source("phase")}};
            if (config.at("winding").has("sign")) predicted["sign"]=config.at("winding").at("sign");
            request_doc["winding"]=Json(std::move(predicted));
        } else {
            request_doc["ct"]=sampled.is_null() ? source("ct") : sampled;
            if (config.has("threshold")) request_doc["threshold"]=config.at("threshold");
        }
        return read_recipe(Json(std::move(request_doc)),base);
    }

    void surface(Object& doc) const {
        if (config.has("surface")) {
            doc["surface"]=config.at("surface");
            if (config.has("ct")) {
                doc["ct"]=sources.at("ct");
                const auto v=layout.voxel;
                doc["ct_grid"]=Json(Object{{"origin_xyz",numbers(layout.xyz)},
                                           {"spacing_xyz",numbers(Vec{v,v,v})}});
            }
        }
    }

    Recipe joined(List tiles) const {
        auto doc=request();
        doc["grid"]=layout.grid({},layout.shape);
        doc["merge"]=Json(Object{{"overlap",number(layout.overlap)},{"tiles",Json(std::move(tiles))},
                                 {"align_signs",Json(!config.has("observations") && !config.has("winding"))}});
        if (!layout.refine) surface(doc);
        return read_recipe(Json(std::move(doc)),base);
    }

    Recipe refinement() const {
        auto doc=request();
        doc["grid"]=layout.grid({},layout.shape);
        doc["observations"]=Json(Object{{"target",sources.at("target")},{"weights",sources.at("weights")},
                                       {"observed",sources.at("observed")}});
        auto solver=config.has("refinement_solver") ? config.at("refinement_solver").object() : Object{};
        require(!solver.contains("mode") || solver.at("mode").str()=="session",
                "global refinement requires CPU session mode");
        solver["mode"]=Json(std::string("session"));
        doc["solver"]=Json(std::move(solver));
        for (auto key:{"pairs","fixed","reference","reference_weight"})
            if (sources.contains(key)) doc[key]=sources.at(key);
        if (config.has("pair_weight")) doc["pair_weight"]=config.at("pair_weight");
        surface(doc);
        return read_recipe(Json(std::move(doc)),base);
    }
};

Json execute(const Recipe& r,const RunOptions& child,bool verify_only) {
    if (!exists_entry(child.output)) {
        require(!verify_only,"lost completed workspace");
        return parse_json(run(r,child));
    }
    require(fs::is_directory(fs::symlink_status(child.output)) &&
            record(child.output/"RUN.json").at("recipe_sha256").str()==r.digest,
            "tile identity changed");
    return parse_json(verify_only ? verify(child) : resume(child));
}

// Transfer the merged field only. Its independent local recurrences are
// invalid for the shared objective. Match the first exact anchor by a
// constant shift, then impose all anchors from the prepared global problem.
void write_seed(const Path& file,const Path& rows,const Path& merged,const wf::Problem& problem) {
    auto x=load_array(merged);
    require(x.data.size()==problem.nodes(),"seed grid mismatch");
    std::ifstream in(rows);
    in.imbue(std::locale::classic());
    in.exceptions(std::ios::failbit|std::ios::badbit);
    std::string tag;
    Index nz,ny,nx,count,equations;
    in>>tag>>nz>>ny>>nx>>count>>equations;
    require(tag=="WFROWS1" && x.shape==std::vector<Index>{nz,ny,nx} && count<=problem.nodes(),
            "invalid global anchor header");
    for (Index i=0;i<count;++i) {
        Index node;
        double value;
        in>>node>>value;
        require(node<problem.nodes(),"invalid global anchor");
        if (!i) {
            const double shift=value-x.data[node];
            for (double& v:x.data) v+=shift;
        }
        x.data[node]=value;
    }
    std::ofstream out(file,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<"WFSEED1 "<<problem.digest()<<'\n';
    for (const auto value:x.data) {
        require(std::isfinite(value),"nonfinite merged seed");
        const auto bits=std::bit_cast<std::uint64_t>(value);
        char bytes[8];
        for (Index j=0;j<8;++j) bytes[j]=static_cast<char>((bits>>(8*j))&255);
        out.write(bytes,8);
    }
    out.close();
    sync_entry(file);
}

// Publish the seed, initial generation and CURRENT in the same transaction.
// A crash on either side leaves a replayable prepare stage or a real session.
Json seed_session(const Recipe& r,const Path& root,bool sealed) {
    const auto home=root/"refined", state=home/"state", rows=home/"prepare/data/problem.rows";
    Lock lease(home,sealed);
    const auto merged=root/"merged/field/data/field.npy";
    const auto input=file_hash(merged), prepared=file_hash(rows);
    auto receipt=[&](const Path& dir,const std::string& generation) {
        require(generation.size()==64 && generation.find_first_not_of("0123456789abcdef")==std::string::npos &&
                fs::is_regular_file(fs::symlink_status(dir/generation)) && file_hash(dir/generation)==generation &&
                fs::is_regular_file(fs::symlink_status(dir/"field.seed")),"damaged initial generation");
        return Json(Object{{"schema",Json(std::string("sprezzatura-scroll-seed-v1"))},
                    {"recipe_sha256",Json(r.digest)},{"merged_sha256",Json(input)},
                    {"prepared_sha256",Json(prepared)},{"seed_sha256",Json(file_hash(dir/"field.seed"))},
                    {"initial_generation",Json(generation)}});
    };
    if (!exists_entry(state)) {
        require(!sealed && !exists_entry(home/"field"),"lost refinement session");
        require(fs::space(home).available>=r.resources.reserve_bytes,"disk reserve reached");
        stage_directory(state,"seed.json",[&](const Path& dir) {
            auto problem=wf::Problem::load_file(rows.c_str(),r.resources.spill_rows);
            if (r.solver.preconditioner=="amg") problem.use_amg();
            if (r.resources.block_size)
                problem.partition(r.resources.block_size,r.resources.workers,r.resources.coarse_factor);
            const auto field=dir/"field.seed", session=dir/"session";
            write_seed(field,rows,merged,problem);
            std::string generation;
            {
                wf::Session storage(session.c_str(),true,false);
                generation=r.resources.spill_rows ? storage.publish(problem,problem.seed_paged(field.c_str()))
                                                 : storage.publish(problem,problem.seed(field.c_str()));
            }
            fs::rename(session/generation,dir/generation);
            fs::rename(session/"CURRENT",dir/"CURRENT");
            fs::remove(session);
            require(fs::space(home).available>=r.resources.reserve_bytes,"disk reserve reached");
            return receipt(dir,generation);
        });
    }
    require(fs::is_directory(fs::symlink_status(state)),"invalid global session");
    const auto saved=record(state/"seed.json");
    require(saved.dump()==receipt(state,saved.at("initial_generation").str()).dump(),
            "changed global warm start");
    return Json(file_hash(state/"seed.json"));
}
} // namespace

std::string scroll_plan(const Path& config) {
    return Layout(read_json(config)).describe().dump();
}

static std::string scroll_tiles_impl(const Path& config,const RunOptions& options,bool verify_only) {
    require(!options.keep_sweeps,"tile runs have no sweep retention");
    require(options.until.empty() && options.output.has_filename() &&
            options.output.filename()!="." && options.output.filename()!="..",
            "expected a batch output directory with no stage limit");
    require(options.binary_sha256.size()==64 &&
            options.binary_sha256.find_first_not_of("0123456789abcdef")==std::string::npos,
            "invalid executable hash");
    const auto root=fs::canonical(fs::absolute(options.output).parent_path())/options.output.filename();
    const auto file=fs::canonical(config);
    require(!inside(file,root),"configuration inside output");
    const auto digest=file_hash(file);
    const auto input=read_json(file);
    const Layout grid(input);
    const Inputs sources(input,grid,file.parent_path(),root);
    const auto first=sources.crop(grid.regions.front());
    std::optional<Recipe> global;
    if (grid.refine) global=sources.refinement();
    require(!options.iterations || ((first.persistent || global) && *options.iterations<=wf::iteration_limit),
            "absolute iteration limit requires CPU session mode");
    require(file_hash(file)==digest,"configuration changed during planning");

    const Json plan_doc(Object{{"schema",Json(std::string("sprezzatura-scroll-run-v1"))},
        {"plan",grid.describe()},{"executable_sha256",Json(options.binary_sha256)},
        {"config_path",Json(file.string())},{"config_sha256",Json(digest)},{"sources",Json(sources.sources)},
        {"refinement_recipe",global ? Json(global->digest) : Json()},
        {sources.strided() ? "first_template_sha256" : "first_recipe",Json(first.digest)}});
    if (!exists_entry(root)) {
        require(!verify_only,"missing scroll workspace");
        publish(root,"SCROLL.json",plan_doc);
    }
    Lock lock(root,verify_only);
    require(record(root/"SCROLL.json").dump()==plan_doc.dump(),"changed plan, binary or inputs");
    const bool sealed=exists_entry(root/"complete"), merged=exists_entry(root/"merged");
    const bool refined=exists_entry(root/"refined");
    require(!refined || (global && merged),"unexpected refinement workspace");
    require(sealed || !verify_only,"scroll workspace incomplete");
    require(sources.merge || !merged,"unexpected merge workspace");
    if (sealed) require(fs::is_directory(fs::symlink_status(root/"complete")),"invalid completion directory");
    std::set<std::string> known;
    bool gap=false;
    for (const auto& t:grid.regions) {
        auto name="tile-"+t.id;
        known.insert(name);
        if (sources.strided()) {
            known.insert("sample-"+t.id);
            require(!gap || !exists_entry(root/("sample-"+t.id)),"sample without preceding tiles");
        }
        if (!exists_entry(root/name)) gap=true;
        else require(!gap,"tile provided without preceding tiles");
    }
    require(!gap || (!merged && !sealed),"lost a completed tile");
    for (const auto& entry:fs::directory_iterator(root)) {
        auto filename=entry.path().filename().string();
        if (filename.starts_with("tile-") || filename.starts_with("sample-"))
            require(known.contains(filename),"unknown tile");
    }

    RunOptions child=options;
    if (!first.persistent) child.iterations.reset();
    child.stop=[&] { return (options.stop && options.stop()) || exists_entry(root/"STOP"); };
    if (!verify_only) {
        events::log_info("scroll.tiles", "starting scroll tile orchestration",
                         R"({"tiles":)" + std::to_string(grid.regions.size()) +
                         R"(,"merge":)" + (sources.merge ? "true" : "false") +
                         R"(,"refine":)" + (grid.refine ? "true" : "false") +
                         R"(,"sealed":)" + (sealed ? "true" : "false") + "}");
    }
    List rows, receipts;
    auto pause=[&](const Json& state) {
        require(!sealed,"finished batch lost a committed stage");
        if (!verify_only) {
            events::log_warn("scroll.tiles", "scroll tiles paused at " + child.output.filename().string(),
                             state.dump());
        }
        return Json(Object{{"status",Json(std::string("PAUSED"))},{"workspace",Json(child.output.filename().string())},
                           {"progress",state},{"global_converged",Json()}}).dump();
    };
    for (Index i=0;i<grid.regions.size();++i) {
        const auto& t=grid.regions[i];
        child.output=root/("tile-"+t.id);
        const bool successor=merged || (i+1<grid.regions.size() && exists_entry(root/("tile-"+grid.regions[i+1].id)));
        if (sources.strided() && !exists_entry(child.output) && child.stop())
            return pause(Json(Object{{"reason",Json(std::string("stop"))}}));
        auto recipe=sources.strided() ? sources.crop(t,sources.sample(t,root,sealed || exists_entry(child.output)))
                                      : i ? sources.crop(t) : first;
        auto state=execute(recipe,child,sealed || successor);
        if (state.at("status").str()!="COMPLETE") {
            require(!successor,"unfinished tile has successors");
            return pause(state);
        }
        require(state.at("last_stage").str()=="field","tile did not finish its field");
        receipts.emplace_back(state.at("receipt_sha256"));
        if (!verify_only) events::progress("scroll.tiles", i + 1, grid.regions.size());
        if (sources.merge) {
            const auto field=child.output/"field/data";
            auto field_file=field/"field.npy", mask=field/"observed.npy";
            rows.emplace_back(Object{{"field",pin(field_file,file_hash(field_file))},
                                     {"mask",pin(mask,file_hash(mask))},{"lo",numbers(t.lo)}});
        }
    }
    Json merged_receipt;
    if (sources.merge) {
        child.output=root/"merged";
        child.iterations.reset();
        auto state=execute(sources.joined(std::move(rows)),child,sealed || refined);
        require(!refined || state.at("status").str()=="COMPLETE","refinement without completed merge");
        if (state.at("status").str()!="COMPLETE") return pause(state);
        merged_receipt=state.at("receipt_sha256");
    }
    Json refined_receipt,seed_receipt;
    if (global) {
        child.output=root/"refined";
        child.iterations=options.iterations;
        child.until="prepare";
        auto state=execute(*global,child,sealed);
        if (state.at("last_stage").str().empty()) return pause(state);
        seed_receipt=seed_session(*global,root,sealed);
        if (state.at("status").str()!="COMPLETE" && !sealed) {
            child.until.clear();
            state=execute(*global,child,false);
        }
        if (state.at("status").str()!="COMPLETE") return pause(state);
        require(record(child.output/"field/receipt.json").at("result").at("converged").boolean(),
                "refined field failed verification");
        refined_receipt=state.at("receipt_sha256");
    }
    require(file_hash(file)==digest,"configuration changed during execution");
    for (const auto& [key,entry]:sources.sources)
        require(artifact_hash(entry.at("path").str())==entry.at("sha256").str(),"input changed during execution");
    Json receipt(Object{{"schema",Json(std::string("sprezzatura-scroll-receipt-v1"))},
        {"status",Json(std::string("COMPLETE"))},{"plan_sha256",Json(file_hash(root/"SCROLL.json"))},
        {"tile_receipts",Json(std::move(receipts))},{"merged_receipt",merged_receipt},
        {"refined_receipt",refined_receipt},{"seed_receipt",seed_receipt},
        {"global_converged",global ? Json(true) : Json()},{"physical_review",Json(std::string("unassessed"))}});
    if (sealed) require(record(root/"complete/receipt.json").dump()==receipt.dump(),"damaged completion receipt");
    else publish(root/"complete","receipt.json",receipt);
    if (!verify_only) {
        events::log_info("scroll.tiles", "scroll tile run complete",
                         R"({"tiles":)" + std::to_string(grid.regions.size()) +
                         R"(,"merged":)" + (sources.merge ? "true" : "false") +
                         R"(,"refined":)" + (global ? "true" : "false") + "}");
    }
    return receipt.dump();
}

std::string scroll_tiles(const Path& config,const RunOptions& options) {
    return scroll_tiles_impl(config,options,false);
}

std::string verify_scroll_seal(const Path& root,const std::string& binary_sha256) {
    RunOptions options;
    options.output=root;
    options.binary_sha256=binary_sha256;
    return scroll_tiles_impl(record(root/"SCROLL.json").at("config_path").str(),options,true);
}
} // namespace wf::flow
