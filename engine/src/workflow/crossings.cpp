#include "wf/crossings.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"
#include "arrays_detail.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <optional>
#include <cstdint>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using transaction::require;
using Object = Json::Object;
using List = Json::List;
using Index = std::size_t;
using Band = std::array<double,2>;
using Values = std::vector<double>;
enum Cut { length, support, retreat, skip, gap, limit };
constexpr const char* names[] = {"length","support","retreat","skip","gap","max_crossings"};

Json text(const std::string& v) { return Json(v); }
Json count(Index n) { return Json(Json::Number{std::to_string(n)}); }

// Canonical JSON for the v1 reader: sorted ASCII keys and Python's shortest
// round-trip decimal spelling. Hash the source content, never its filename.
Json real(double v) {
    require(std::isfinite(v),"nonfinite crossing parameter");
    char buffer[64];
    const double a=std::abs(v);
    const bool scientific=a>=1e16 || (a>0 && a<1e-4);
    auto end=std::to_chars(buffer,buffer+sizeof(buffer),v,
                           scientific?std::chars_format::scientific:std::chars_format::fixed);
    require(end.ec==std::errc{},"decimal conversion failed");
    std::string s(buffer,end.ptr);
    if (!scientific && s.find('.')==s.npos) s+=".0";
    return Json(Json::Number{std::move(s)});
}
Json point(Vec v) { return Json(List{real(v[0]),real(v[1]),real(v[2])}); }
Json shape_of(const ArrayReader& r) {
    List dims;
    for (auto d:r.shape()) dims.push_back(count(d));
    return Json(dims);
}

void keys(const Json& j,std::initializer_list<std::string_view> allowed) {
    for (const auto& [k,v]:j.object())
        if (std::find(allowed.begin(),allowed.end(),k)==allowed.end())
            throw std::invalid_argument("unknown crossing option: "+k);
}
double number(const Json& j,const char* key,double fallback) {
    return j.has(key)?j.at(key).number():fallback;
}
Index size(const Json& j,const char* key,Index fallback,Index maximum) {
    const Index n=j.has(key)?j.at(key).size_value():fallback;
    require(n<=maximum,"crossing parameter exceeds limit");
    return n;
}
Vec triple(const Json& v) {
    const auto& a=v.array();
    require(a.size()==3,"expected XYZ triple");
    return {a[0].number(),a[1].number(),a[2].number()};
}
Band band(const Json& v) {
    const auto& a=v.array();
    require(a.size()==2 && a[0].number()<a[1].number(),"invalid crossing band");
    return {a[0].number(),a[1].number()};
}

struct GridFile {
    Path path;
    ArrayReader reader;
    std::string hash;
    static Path source_path(const Path& base,const Json& src) {
        const auto& name=(src.is_string()?src:src.at("path")).str();
        require(!name.empty() && name.find('\0')==name.npos,"invalid crossing source name");
        return base/name;
    }
    GridFile(const Path& base,const Json& src)
        : path(source_path(base,src)), reader(path), hash(artifact_hash(path)) {
        if (src.is_object()) {
            keys(src,{"path","sha256"});
            require(src.at("sha256").str()==hash,"crossing source digest mismatch");
        }
        require(reader.shape().size()==3,"expected rank-three crossing source");
        for (auto n:reader.shape()) require(n && n<=(Index{1}<<40),"invalid crossing source size");
    }
    void check_output(const Path& output) const {
        const auto relative=fs::weakly_canonical(output).lexically_relative(fs::canonical(path));
        require(!relative.empty() && *relative.begin()=="..","crossing output inside source");
    }
    void confirm() const { require(artifact_hash(path)==hash,"crossing input changed"); }
};

struct Request {
    GridFile field;
    std::optional<GridFile> mask,scroll;
    Shape shape;
    Vec origin,spacing,fit_origin{};
    double sheet,voxel,seed_spacing,step,ray,gap_tolerance,retreat_tolerance,min_gap,mask_voxels;
    Index max_count,min_count,trim,block,margin,half,halo;
    bool fractional;
    std::optional<Band> z;
    std::vector<Band> bands;
    Json attributes;
    explicit Request(const Json& j,const Path& base) : field(base,j.at("field")) {
        keys(j,{"schema","field","grid","mask","sheet_step","fit_voxel_um","fit_origin_um","seed_spacing",
                "max_ray_um","max_crossings","min_crossings","edge_trim","edge_margin","gap_tolerance",
                "retreat_tolerance","min_gap_um","step_um","block_nodes","z_range","w_range",
                "subnode_seeds","support_mask","support_mask_voxels"});
        if (j.has("schema"))
            require(j.at("schema").str()=="sprezzatura-native-crossings-v1","unknown crossing schema");
        const auto& g=j.at("grid");
        keys(g,{"shape_zyx","origin_xyz","spacing_xyz"});
        const auto& dimensions=g.at("shape_zyx").array();
        require(dimensions.size()==3,"expected ZYX field dimensions");
        origin=triple(g.at("origin_xyz"));
        spacing=triple(g.at("spacing_xyz"));
        if (j.has("fit_origin_um")) fit_origin=triple(j.at("fit_origin_um"));
        for (Index i=0;i<3;++i) {
            shape[i]=dimensions[i].size_value();
            require(shape[i]>=2 && shape[i]==field.reader.shape()[i] && spacing[i]>0,"invalid field geometry");
        }
        Object source{{"field_sha256",text(field.hash)}};
        if (j.has("mask")) {
            mask.emplace(base,j.at("mask"));
            require(mask->reader.shape()==field.reader.shape(),"field mask shape mismatch");
            source.emplace("mask_sha256",text(mask->hash));
        }
        sheet=j.at("sheet_step").number();
        voxel=j.at("fit_voxel_um").number();
        seed_spacing=number(j,"seed_spacing",60);
        const double unit=*std::min_element(spacing.begin(),spacing.end());
        step=number(j,"step_um",0.5*unit);
        ray=number(j,"max_ray_um",4000);
        gap_tolerance=number(j,"gap_tolerance",0.25);
        retreat_tolerance=number(j,"retreat_tolerance",0.05);
        min_gap=number(j,"min_gap_um",0);
        mask_voxels=number(j,"support_mask_voxels",1);
        max_count=size(j,"max_crossings",32,65536);
        min_count=size(j,"min_crossings",3,65536);
        trim=size(j,"edge_trim",2,65536);
        block=size(j,"block_nodes",48,1<<20);
        margin=size(j,"edge_margin",2,1<<20);
        fractional=j.has("subnode_seeds") && j.at("subnode_seeds").boolean();
        require(sheet!=0 && voxel>0 && seed_spacing>0 && step>0 && ray>0 && gap_tolerance>0 &&
                retreat_tolerance>=0 && (!j.has("min_gap_um") || min_gap>0) && mask_voxels>0 &&
                block>0 && min_count>=2 && max_count>=min_count,"invalid crossing settings");
        // The final whole step can extend beyond the nominal ray length.
        // Reserve the interpolation corners and the complete erosion stencil
        // also for a fractional seed against the upper face of the block.
        const double samples=std::ceil(0.5*ray/step), pad=std::ceil(samples*step/unit);
        require(samples>=1 && samples<=(1<<22) && pad<=(1ULL<<40),"crossing ray exceeds sample budget");
        half=static_cast<Index>(samples);
        halo=std::max(static_cast<Index>(pad)+2,margin+1);
        Object settings{{"seed_spacing",real(seed_spacing)},{"max_ray_um",real(ray)},
            {"max_crossings",count(max_count)},{"min_crossings",count(min_count)},
            {"edge_trim",count(trim)},{"edge_margin",count(margin)},{"block_nodes",count(block)},
            {"gap_tolerance",real(gap_tolerance)},{"retreat_tolerance",real(retreat_tolerance)},
            {"fit_origin_um",point(fit_origin)},{"z_range",Json()},{"w_range",Json()}};
        if (j.has("step_um")) settings["step_um"]=real(step);
        if (min_gap) settings["min_gap_um"]=real(min_gap);
        if (fractional) settings["subnode_seeds"]=Json(true);
        if (j.has("z_range")) {
            z=band(j.at("z_range"));
            settings["z_range"]=Json(List{real((*z)[0]),real((*z)[1])});
        }
        if (j.has("w_range")) {
            List entries;
            for (const auto& interval:j.at("w_range").array()) {
                auto b=band(interval);
                bands.push_back(b);
                entries.emplace_back(List{real(b[0]),real(b[1])});
            }
            require(!entries.empty(),"empty winding band selection");
            settings["w_range"]=Json(entries);
        }
        if (j.has("support_mask")) {
            scroll.emplace(base,j.at("support_mask"));
            settings["support_mask"]=Json(Object{{"sha256",text(scroll->hash)},
                {"shape",shape_of(scroll->reader)},{"voxels",real(mask_voxels)}});
        } else require(!j.has("support_mask_voxels"),"missing fit support mask");
        const Object geometry{{"shape_zyx",shape_of(field.reader)},{"origin_xyz",point(origin)},
            {"spacing_xyz",point(spacing)},{"voxel_um",real(1)},{"sheet_step",real(sheet)}};
        Object request{{"settings",Json(settings)},{"geometry",Json(geometry)},
                       {"fit_voxel_um",real(voxel)},{"source",Json(source)}};
        auto identity=request;
        identity["schema"]=text("sprezzatura-native-crossings-v1");
        request["request_sha256"]=text(wf::sha256(Json(identity).dump()));
        attributes=Json(request);
    }

    Vec physical(Vec node) const {
        Vec xyz;
        for (Index i=0;i<3;++i) xyz[i]=origin[i]+node[2-i]*spacing[i];
        return xyz;
    }
    Vec fit(Vec xyz) const {
        Vec zyx;
        for (Index i=0;i<3;++i) zyx[2-i]=(xyz[i]-fit_origin[i])/voxel;
        return zyx;
    }
    bool selected(double level) const {
        return bands.empty() || std::any_of(bands.begin(),bands.end(),[level](Band b){
            return b[0]<=level && level<=b[1];
        });
    }
};

// The fit mask has a different voxel size and origin from the field. Keep a
// small cache even when a coarse field block spans a large fraction of a scan.
struct FitMask {
    const Request& r;
    Shape lo{},hi{};
    Array mask;
    bool contains(Vec xyz) {
        if (!r.scroll) return true;
        const auto& file=r.scroll->reader;
        const Vec fit=r.fit(xyz);
        Shape at{};
        bool reload=false;
        for (Index i=0;i<3;++i) {
            const double voxel=std::floor(fit[i]/r.mask_voxels);
            if (!(voxel>=0 && voxel<file.shape()[i])) return false;
            at[i]=static_cast<Index>(voxel);
            reload |= at[i]<lo[i] || at[i]>=hi[i];
        }
        if (reload) {
            for (Index i=0;i<3;++i) {
                lo[i]=at[i]/32*32;
                hi[i]=std::min(lo[i]+32,file.shape()[i]);
            }
            mask=file.crop(lo,hi);
        }
        Index index=0;
        for (Index i=0;i<3;++i) index=index*mask.shape[i]+at[i]-lo[i];
        return std::isfinite(mask.data[index]) && mask.data[index]!=0;
    }
};

struct Block {
    Shape lo{},shape{};
    Values field;
    std::vector<unsigned> distance;
    Index index(Shape p) const { return (p[0]*shape[1]+p[1])*shape[2]+p[2]; }

    Block(const Request& r,Shape corner) {
        Shape hi{};
        for (Index i=0;i<3;++i) {
            lo[i]=corner[i]>r.halo ? corner[i]-r.halo : 0;
            hi[i]=std::min(corner[i]+r.block+r.halo,r.shape[i]);
            shape[i]=hi[i]-lo[i];
        }
        field=r.field.reader.crop(lo,hi).data;
        Values mask;
        if (r.mask) mask=r.mask->reader.crop(lo,hi).data;
        distance.resize(field.size());
        for (Index i=0;i<field.size();++i) {
            const bool valid=mask.empty() || (std::isfinite(mask[i]) && mask[i]!=0);
            field[i]/=r.sheet;
            distance[i]=valid && std::isfinite(field[i])?static_cast<unsigned>(r.margin+1):0;
        }
        if (!r.margin) return;
        // The taxicab distance to invalid support (including the crop border)
        // is equivalent to repeated six-neighbour binary erosion, in two sweeps.
        const Shape stride{shape[1]*shape[2],shape[2],1};
        for (Index i=0;i<distance.size();++i)
            for (Index d=0;d<3;++d) {
                auto prior=(i/stride[d])%shape[d] ? distance[i-stride[d]]:0;
                distance[i]=std::min(distance[i],prior+1);
            }
        for (Index i=distance.size();i-- >0;)
            for (Index d=0;d<3;++d) {
                auto next=(i/stride[d])%shape[d]+1<shape[d] ? distance[i+stride[d]]:0;
                distance[i]=std::min(distance[i],next+1);
            }
    }

    // Use all eight corners, including corners that have zero interpolation
    // weight. Missing support cannot be bridged by an integer sample.
    std::optional<double> sample(Vec p,bool interpolate,Index margin=0) const {
        Shape base{};
        Vec frac{};
        for (Index i=0;i<3;++i) {
            if (!(p[i]>=0 && p[i]<shape[i]-(interpolate?1:0))) return {};
            base[i]=static_cast<Index>(p[i]);
            frac[i]=p[i]-base[i];
        }
        if (!interpolate) {
            const Index k=index(base);
            if (distance[k]<=margin) return {};
            return field[k];
        }
        double out=0;
        for (Index z:{0,1}) for (Index y:{0,1}) for (Index x:{0,1}) {
            const auto k=index({base[0]+z,base[1]+y,base[2]+x});
            if (distance[k]<=margin) return {};
            out+=(z?frac[0]:1-frac[0])*(y?frac[1]:1-frac[1])*
                 (x?frac[2]:1-frac[2])*field[k];
        }
        return out;
    }

    std::optional<Vec> direction(const Request& r,Vec seed) const {
        for (Index i=0;i<3;++i) seed[i]-=lo[i];
        if (!sample(seed,r.fractional,r.margin)) return {};
        Vec g;
        for (Index i=0;i<3;++i) {
            auto up=seed,down=seed;
            up[i]+=1;
            down[i]-=1;
            const auto hi=sample(up,r.fractional),low=sample(down,r.fractional);
            if (!hi || !low) return {};
            g[2-i]=(*hi-*low)/(2*r.spacing[2-i]);
        }
        const double norm=std::sqrt(g[0]*g[0]+g[1]*g[1]+g[2]*g[2]);
        if (!(norm>0 && std::isfinite(norm))) return {};
        for (auto& v:g) v/=norm;
        return g;
    }
};

double nearest_even(double x) {
    const double low=std::floor(x);
    if (x-low==0.5) return std::fmod(low,2)==0 ? low : low+1;
    return std::round(x);
}
Vec advance(Vec xyz,Vec direction,double t) {
    for (Index i=0;i<3;++i) xyz[i]+=direction[i]*t;
    return xyz;
}
struct Hit { double t,level; };
using Hits=std::vector<Hit>;
using Segment=std::span<const Hit>;

double median_spacing(Segment hits) {
    Values gaps;
    gaps.reserve(hits.size()-1);
    for (Index i=1;i<hits.size();++i) gaps.push_back(hits[i].t-hits[i-1].t);
    std::sort(gaps.begin(),gaps.end());
    Index k=gaps.size()/2;
    return gaps.size()%2?gaps[k]:(gaps[k-1]+gaps[k])/2;
}

struct Ray {
    const Request& r;
    const Block& block;
    FitMask& mask;
    Vec seed,origin,direction;

    std::optional<double> read(double t) {
        Vec xyz=advance(origin,direction,t), node;
        for (Index i=0;i<3;++i)
            node[2-i]=(xyz[i]-r.origin[i])/r.spacing[i]-block.lo[2-i];
        auto w=block.sample(node,true);
        if (!w || !mask.contains(xyz)) return {};
        return w;
    }

    Cut walk(double centre,int sign,Hits& hits) {
        double last=centre;
        for (int i=1;i<=static_cast<int>(r.half);++i) {
            const int step=sign*i;
            auto w=read(step*r.step);
            if (!w) return support;
            const auto left=sign>0?last:*w, right=sign>0?*w:last;
            const auto level=std::floor(right),delta=level-std::floor(left);
            if (delta>1) return skip;
            if (delta<0 || right-left < -r.retreat_tolerance) return retreat;
            if (delta==1)
                hits.push_back({(sign>0?step-1:step)*r.step+(level-left)/(right-left)*r.step,level});
            last=*w;
        }
        return length;
    }

    template<class Output>
    void emit(Output& out,Segment s,double w,Cut low,Cut high) const {
        if (s.size()<r.min_count) return;
        if (s.size()>r.max_count) {
            auto middle=std::min_element(s.begin(),s.end(),[](Hit a,Hit b){
                return std::abs(a.t)<std::abs(b.t);
            });
            const Index mid=middle-s.begin();
            const Index start=mid>r.max_count/2?mid-r.max_count/2:0;
            s=s.subspan(std::min(start,s.size()-r.max_count),r.max_count);
            low=high=limit;
        }
        double med=median_spacing(s);
        if (!(med>0) || med<r.min_gap) return;
        double error=0;
        for (Index i=1;i<s.size();++i)
            error=std::max(error,std::abs((s[i].t-s[i-1].t)/med-1));
        const auto start=s.front().t;
        out.put(s.size());
        for (auto v:r.fit(advance(origin,direction,start))) out.put(v);
        for (Index i=0;i<3;++i) out.put(direction[2-i]);
        out.put(nearest_even(w));
        for (auto v:seed) out.put(v);
        out.put(std::clamp(1-error/r.gap_tolerance,0.0,1.0));
        out.put(low);
        out.put(high);
        out.put(med);
        for (auto hit:s) {
            out.put((hit.t-start)/r.voxel);
            out.put(hit.level);
        }
    }

    template<class Output>
    void trace(Output& out) {
        auto centre=read(0);
        if (!centre) return;
        Hits hits;
        Cut low=walk(*centre,-1,hits);
        std::reverse(hits.begin(),hits.end());
        Cut high=walk(*centre,1,hits);
        if (hits.size()<r.min_count+2*r.trim) return;
        const auto med=median_spacing(hits);
        if (!(med>0)) return;
        auto good=[&](Index i) {
            return std::abs((hits[i+1].t-hits[i].t)/med-1)<=r.gap_tolerance;
        };
        auto midpoint=[&](Index i) { return std::abs(0.5*(hits[i].t+hits[i+1].t)); };
        Index first=0;
        for (Index i=1;i+1<hits.size();++i)
            if (midpoint(i)<midpoint(first)) first=i;
        if (!good(first)) return;
        Index end=first+2;
        while (first && good(first-1)) --first;
        while (end<hits.size() && good(end-1)) ++end;
        if (first) low=gap;
        if (end<hits.size()) high=gap;
        if (end-first<2*r.trim+r.min_count) return;
        first+=r.trim;
        end-=r.trim;
        // Select contiguous in-band intervals only after trimming support edges.
        for (Index a=first;a<end;) {
            if (!r.selected(hits[a].level)) { ++a; continue; }
            Index b=a+1;
            while (b<end && r.selected(hits[b].level)) ++b;
            emit(out,Segment(hits).subspan(a,b-a),*centre,a==first?low:length,b==end?high:length);
            a=b;
        }
    }
};


using Axis=std::map<Index,Values>;
Axis lattice(const Request& r,Index d) {
    Axis axis;
    double stride=r.seed_spacing*r.voxel/r.spacing[2-d];
    if (!r.fractional) stride=std::max(1.,nearest_even(stride));
    const double end=r.shape[d]-(r.fractional?1:0);
    require(stride>0 && std::isfinite(stride) && end/stride<=(1<<24),"invalid seed lattice");
    for (Index i=0;i*stride<end;++i) {
        const double node=i*stride;
        if (!d && r.z) {
            const auto z=(r.origin[2]+node*r.spacing[2]-r.fit_origin[2])/r.voxel;
            if (!(z>=(*r.z)[0] && z<(*r.z)[1])) continue;
        }
        axis[static_cast<Index>(node)/r.block*r.block].push_back(node);
    }
    return axis;
}

const arrays::Type binary("<f8");
struct Journal {
    std::ofstream file;
    explicit Journal(const Path& path) : file(path,std::ios::binary) {
        file.exceptions(std::ios::failbit|std::ios::badbit);
    }
    void put(double v) {
        require(std::isfinite(v),"nonfinite spiral crossing");
        unsigned char buf[8];
        binary.encode(v,buf);
        file.write(reinterpret_cast<const char*>(buf),8);
    }
};

void process(const Request& r,const Path& part,Shape corner,
             const Values& zs,const Values& ys,const Values& xs) {
    if (fs::exists(fs::symlink_status(part))) return;
    transaction::Staging stage(part.parent_path());
    Journal out(stage.path()/"values");
    Index seeded=0;
    Block block(r,corner);
    FitMask mask{r,{},{},{}};
    for (auto z:zs) for (auto y:ys) for (auto x:xs) {
        Vec seed{z,y,x},origin=r.physical(seed);
        if (!mask.contains(origin)) continue;
        if (auto direction=block.direction(r,seed)) {
            ++seeded;
            Ray{r,block,mask,seed,origin,*direction}.trace(out);
        }
    }
    out.file.close();
    Object record{{"request",r.attributes.at("request_sha256")},{"part",text(part.filename().string())},
                  {"sha256",text(file_hash(stage.path()/"values"))},{"seeded",count(seeded)}};
    record.emplace("digest",text(wf::sha256(Json(record).dump())));
    transaction::save_json(stage.path()/"record.json",Json(record).dump());
    stage.publish(part);
}

// Reserve a fixed-size NPY v1 header, then patch the shape once all blocks
// have been read. The shard need not fit in memory.
struct Column {
    Path path;
    arrays::Type type;
    Index width,size=0;
    std::ofstream file;
    Column(const Path& dir,const std::string& name,const char* dtype,Index width=1)
        : path(dir/(name+".npy")),type(dtype),width(width),file(path,std::ios::binary) {
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file.seekp(128);
    }
    void put(double v) {
        unsigned char buf[8];
        type.encode(v,buf);
        file.write(reinterpret_cast<const char*>(buf),type.width);
        ++size;
    }
    Json finish() {
        require(size%width==0,"incomplete crossing array");
        List dims{count(size/width)};
        std::string shape=std::to_string(size/width)+",";
        if (width>1) {
            dims.push_back(count(width));
            shape+=" "+std::to_string(width);
        }
        std::string header="{'descr': '"+type.name+"', 'fortran_order': False, 'shape': ("+shape+"), }";
        require(header.size()<=117,"crossing header too large");
        header.resize(117,' ');
        file.seekp(0);
        file.write("\x93NUMPY\1\0\x76\0",10);
        file<<header<<'\n';
        file.close();
        return Json(Object{{"file",text(path.filename().string())},{"shape",Json(dims)},
            {"dtype",text(type.name)},{"bytes",count(fs::file_size(path))},{"sha256",text(file_hash(path))}});
    }
};

Json finish(std::initializer_list<Column*> columns) {
    Object result;
    for (Column* c:columns) result.emplace(c->path.stem().string(),c->finish());
    return Json(result);
}

struct Store {
    Path root,shard,side;
    Column origins,steps,offsets,times,levels,windings,nodes,confidence,cuts,gaps;
    std::array<Index,6> reasons{};
    Index seeded=0;
    std::vector<Index> lengths;

    explicit Store(const Path& path,const Request& r)
        : root(path),shard(directory("shard_0")),side(directory("confidence")),
          origins(shard,"ray_origin_zyx","<f4",3),steps(shard,"ray_step_zyx","<f4",3),
          offsets(shard,"crossing_offsets","<i8"),times(shard,"crossing_t","<f4"),
          levels(shard,"crossing_level","<i2"),windings(shard,"seed_winding","<i2"),
          nodes(side,"seed_node_zyx",r.fractional?"<f4":"<i8",3),
          confidence(side,"ray_confidence","<f4"),cuts(side,"cut_reason","|u1",2),
          gaps(side,"median_gap_um","<f4"),lengths(r.max_count+1) {
        offsets.put(0);
    }
    Path directory(const char* name) const {
        fs::create_directory(root/name);
        return root/name;
    }
    void append(const Request& r,const Path& part) {
        require(fs::is_directory(fs::symlink_status(part)) &&
                fs::is_regular_file(fs::symlink_status(part/"record.json")) &&
                fs::is_regular_file(fs::symlink_status(part/"values")),"invalid crossing block");
        const Json receipt=read_json(part/"record.json");
        auto identity=receipt.object();
        identity.erase("digest");
        require(receipt.at("digest").str()==wf::sha256(Json(identity).dump()) &&
                receipt.at("request").str()==r.attributes.at("request_sha256").str() &&
                receipt.at("part").str()==part.filename().string() &&
                receipt.at("sha256").str()==file_hash(part/"values"),"crossing block digest mismatch");
        seeded+=receipt.at("seeded").size_value();
        std::ifstream file(part/"values",std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        auto read=[&](){
            unsigned char buf[8];
            file.read(reinterpret_cast<char*>(buf),8);
            const double v=binary.decode(buf);
            require(std::isfinite(v),"invalid crossing record");
            return v;
        };
        while (file.peek()!=std::char_traits<char>::eof()) {
            const auto n=read();
            require(n>=r.min_count && n<=r.max_count && n==std::floor(n),"bad crossing count");
            ++lengths[static_cast<Index>(n)];
            for (int i=0;i<3;++i) origins.put(read());
            for (int i=0;i<3;++i) steps.put(read());
            windings.put(read());
            for (int i=0;i<3;++i) nodes.put(read());
            const double score=read();
            require(score>=0 && score<=1,"bad confidence");
            confidence.put(score);
            for (int i=0;i<2;++i) {
                auto cut=read();
                cuts.put(cut);
                require(cut<reasons.size(),"unknown cut reason");
                ++reasons[static_cast<Index>(cut)];
            }
            const double med=read();
            gaps.put(med);
            require(med>0 && static_cast<float>(med)>0,"invalid median gap");
            float previous=-1;
            double level=0;
            for (Index i=0;i<n;++i) {
                const double t=read(),k=read();
                times.put(t);
                levels.put(k);
                require(i?(static_cast<float>(t)>previous && k==level+1):t==0,"invalid crossing sequence");
                previous=static_cast<float>(t);
                level=k;
            }
            require(times.size<=(1ULL<<53),"crossing offset overflow");
            offsets.put(times.size);
        }
    }


    Index rank(Index i) const {
        for (Index k=0;k<lengths.size();++k) {
            if (i<lengths[k]) return k;
            i-=lengths[k];
        }
        return 0;
    }
    // Nonnegative float32 values sort in unsigned IEEE bit order. Select
    // one order statistic in two passes over a completed sidecar, using
    // only a 16-bit histogram regardless of the number of emitted rays.
    static float select_rank(const Column& column,Index position) {
        std::uint32_t prefix=0;
        for (int shift:{16,0}) {
            std::vector<Index> hist(65536);
            std::ifstream input(column.path,std::ios::binary);
            input.exceptions(std::ios::failbit|std::ios::badbit);
            input.seekg(128);
            unsigned char buf[65536];
            for (Index left=column.size;left;) {
                const auto n=std::min(left,sizeof(buf)/4);
                input.read(reinterpret_cast<char*>(buf),4*n);
                for (Index i=0;i<4*n;i+=4) {
                    const auto high=buf[i+2]+256*buf[i+3];
                    if (shift) ++hist[high];
                    else if (high==int(prefix>>16)) ++hist[buf[i]+256*buf[i+1]];
                }
                left-=n;
            }
            Index digit=0;
            while (digit<hist.size() && position>=hist[digit]) position-=hist[digit++];
            require(digit<hist.size(),"invalid confidence rank");
            prefix|=static_cast<std::uint32_t>(digit)<<shift;
        }
        return std::bit_cast<float>(prefix);
    }
    static Json quantile(const Column& column,double q) {
        const double idx=(column.size-1)*q;
        const auto lo=static_cast<Index>(idx),hi=static_cast<Index>(std::ceil(idx));
        const auto a=select_rank(column,lo);
        if (lo==hi) return real(a);
        const auto b=select_rank(column,hi);
        return real(a+(b-a)*(idx-lo));
    }
    Object complete(const Request& r) {
        const auto arrays=finish({&origins,&steps,&offsets,&times,&levels,&windings});
        const auto sidecar=finish({&nodes,&confidence,&cuts,&gaps});
        const auto n=windings.size;
        Object producer{{"name",text("sprezzatura export-spiral-crossings")},{"version",text("1")},
                   {"reader",text("ScrollPrize/villa spiral-fitting/winding_supervision.py @ fef8429")}};
        Object shard_info{{"name",text("shard_0")},{"arrays",arrays}};
        Object manifest{{"artifact_type",text("winding_inference_crossings")},{"format_version",count(1)},
            {"coordinate_order",text("zyx")},{"coordinate_units",text("spiral fit-volume voxels")},
            {"export_mode",text("winding-field")},{"producer",Json(producer)},{"source_cache",Json()},
            {"source_attributes",r.attributes},{"num_rays",count(n)},{"num_crossings",count(times.size)},
            {"crossings_per_ray",Json(Object{{"min",count(rank(0))},{"max",count(n?rank(n-1):0)}})},
            {"shards",Json(List{Json(shard_info)})}};
        const Json fingerprint=text(wf::sha256(Json(manifest).dump()));
        manifest.emplace("fingerprint",fingerprint);
        transaction::save_json(root/"manifest.json",Json(manifest).dump());
        Object cuts_by_reason,percentiles;
        for (Index i=0;i<reasons.size();++i)
            if (reasons[i]) cuts_by_reason.emplace(names[i],count(reasons[i]));
        if (n) {
            percentiles={{"p05",quantile(confidence,.05)},{"p50",quantile(confidence,.5)},{"p95",quantile(confidence,.95)}};
        }
        Object summary{{"fingerprint",fingerprint},{"seeds_considered",count(seeded)},
                       {"rays",count(n)},{"crossings",count(times.size)}};
        Object report=summary;
        report.emplace("schema",text("winding-field-spiral-crossings-report-v1"));
        report.emplace("crossings_per_ray_median",real(n?.5*(rank((n-1)/2)+rank(n/2)):0));
        report.emplace("median_gap_um",n?quantile(gaps,.5):Json());
        report.emplace("cut_reasons",Json(cuts_by_reason));
        report.emplace("ray_confidence_quantiles",Json(percentiles));
        report.emplace("confidence",sidecar);
        transaction::save_json(root/"REPORT.json",Json(report).dump());
        return summary;
    }
};
} // namespace

std::string export_spiral_crossings(const Path& config,const Path& output) {
    require(output.has_filename() && output.filename()!="." && output.filename()!=".." &&
            output.native().find('\0')==std::string::npos,"invalid crossing output path");
    const auto final_path=fs::canonical(fs::absolute(output).parent_path())/output.filename();
    require(!fs::exists(fs::symlink_status(final_path)),"crossing output already exists");
    const Request r(read_json(config),config.parent_path());
    r.field.check_output(final_path);
    if (r.mask) r.mask->check_output(final_path);
    if (r.scroll) r.scroll->check_output(final_path);
    const auto z=lattice(r,0),y=lattice(r,1),x=lattice(r,2);
    const auto parent=final_path.parent_path();
    const Path partial=final_path.string()+".partial";
    if (!fs::exists(fs::symlink_status(partial))) {
        transaction::Staging init(parent);
        transaction::save_json(init.path()/"REQUEST.json",r.attributes.dump());
        init.publish(partial);
    }
    transaction::Lease lock(partial,false);
    require(!fs::exists(fs::symlink_status(final_path)),"crossing output already exists");
    require(fs::is_regular_file(fs::symlink_status(partial/"REQUEST.json")) &&
            read_json(partial/"REQUEST.json").dump()==r.attributes.dump(),"different crossing request");
    transaction::Staging stage(parent);
    Store store(stage.path(),r);
    Index index=0;
    for (const auto& [bz,zs]:z) for (const auto& [by,ys]:y) for (const auto& [bx,xs]:x) {
        const auto part=partial/std::to_string(index++);
        process(r,part,{bz,by,bx},zs,ys,xs);
        store.append(r,part);
    }
    auto summary=store.complete(r);
    r.field.confirm();
    if (r.mask) r.mask->confirm();
    if (r.scroll) r.scroll->confirm();
    stage.publish(final_path);
    // Clean only the files read above. Never recurse over pre-existing paths.
    std::error_code ec;
    for (Index i=0;i<index;++i) {
        const auto part=partial/std::to_string(i);
        fs::remove(part/"record.json",ec);
        fs::remove(part/"values",ec);
        fs::remove(part,ec);
    }
    fs::remove(partial/"REQUEST.json",ec);
    fs::remove(partial,ec);
    summary.emplace("output",text(output.string()));
    return Json(summary).dump();
}
} // namespace wf::flow
