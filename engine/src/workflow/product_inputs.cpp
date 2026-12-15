#include "wf/product_inputs.hpp"
#include "edge_samples.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "../solvers/gauge.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>

namespace wf::flow {
namespace {
using Id=std::size_t;
using Dims=std::vector<Id>;
namespace fs=std::filesystem;

void require(bool ok,const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
void positive(double x) {
    require(std::isfinite(x) && x>0,"expected a finite positive scale");
}
Id count(Shape dims) {
    Id n=1;
    for (const auto d : dims) {
        require(d && d<=(Id{1}<<53)/n,"invalid product grid dimensions");
        n*=d;
    }
    return n;
}
void frame(const Geometry& g) {
    for (double x : g.spacing) positive(x);
    for (double x : g.origin) require(std::isfinite(x),"invalid grid origin");
}
Vec triple(const Json& value) {
    const auto& array=value.array();
    require(array.size()==3,"expected coordinate triple");
    return {array[0].number(),array[1].number(),array[2].number()};
}
double distance(Vec a,Vec b) {
    double sum=0;
    for (Id k=0;k<3;++k) {
        double diff=a[k]-b[k];
        sum+=diff*diff;
    }
    require(std::isfinite(sum),"invalid polyline length");
    return std::sqrt(sum);
}
} // namespace

LasagnaInputGeometry input_geometry(Shape source,Shape lo,Shape sampled,Id stride,Vec spacing) {
    require(stride>0,"invalid Lasagna stride");
    frame({{},spacing});
    LasagnaInputGeometry result{{},{},{},spacing,stride};
    for (Id k=0;k<3;++k) {
        require(lo[k]<source[k] && sampled[k]>0,"empty Lasagna ROI");
        const Id available=1+(source[k]-1-lo[k])/stride;
        require(sampled[k]<=available,"Lasagna ROI exceeds source");
        const Id before=std::min<Id>(16,lo[k]/stride);
        const Id after=std::min<Id>(16,available-sampled[k]);
        result.shape_zyx[k]=before+sampled[k]+after;
        result.source_start_zyx[k]=lo[k]-before*stride;
        result.roi_offset_zyx[k]=before;
    }
    return result;
}

bool check_ome(const Json& attrs,std::string_view selected,Id scale,const Geometry& base) {
    frame(base);
    require(scale>0 && scale<=(Id{1}<<53) && !selected.empty(),"invalid Lasagna OME selection");
    if (attrs.is_null()) return false;
    require(attrs.is_object(),"invalid OME metadata");
    if (!attrs.has("multiscales") || attrs.at("multiscales").array().empty()) return false;
    const auto& series=attrs.at("multiscales").array();
    require(series.size()==1,"ambiguous Lasagna OME geometry");
    const auto& ms=series.front();
    const auto& axes=ms.at("axes").array();
    require(axes.size()==3,"expected ZYX axes");
    std::string unit;
    for (Id k=0;k<3;++k) {
        const auto& a=axes[k];
        const auto& name=a.is_string()?a.str():a.at("name").str();
        require(name==std::string(1,"zyx"[k]),"expected ZYX axes");
        const bool defined=a.is_object() && a.has("unit") && !a.at("unit").is_null();
        const auto u=defined?a.at("unit").str():std::string{};
        require(!defined || !u.empty(),"empty OME axis unit");
        require(k==0 || u==unit,"inconsistent OME axis units");
        unit=u;
    }
    const bool physical=unit=="micrometer" || unit=="micrometre" || unit=="um";
    require(physical || unit.empty() || unit=="pixel","unsupported Lasagna OME units");
    const Json* dataset=nullptr;
    for (const auto& d : ms.at("datasets").array()) {
        if (d.at("path").str()!=selected) continue;
        require(!dataset,"ambiguous OME dataset");
        dataset=&d;
    }
    require(dataset,"missing OME dataset");
    Vec pitch{1,1,1},origin{};
    auto compose=[&](const Json& owner) {
        if (!owner.has("coordinateTransformations")) return;
        for (const auto& op : owner.at("coordinateTransformations").array()) {
            const auto& kind=op.at("type").str();
            require(kind=="scale" || kind=="translation","unsupported OME transform");
            auto value=triple(op.at(kind));
            for (Id k=0;k<3;++k) {
                if (kind=="scale") {
                    positive(value[k]);
                    pitch[k]*=value[k];
                    origin[k]*=value[k];
                } else origin[k]+=value[k];
            }
        }
    };
    compose(*dataset);
    compose(ms);
    for (Id k=0;k<3;++k) {
        const double expected=physical?base.spacing[2-k]*scale:double(scale);
        positive(expected);
        positive(pitch[k]);
        require(std::abs(pitch[k]-expected)<=1e-7+1e-7*expected &&
                std::abs(origin[k]-(physical?base.origin[2-k]:0.))<=1e-7,
                "Lasagna OME geometry conflicts with base grid or scale");
    }
    return true;
}

std::vector<double> layer_offsets(double thickness,double pitch) {
    positive(pitch);
    require(std::isfinite(thickness) && thickness>=0,"invalid slab thickness");
    const double h=thickness/2/pitch;
    require(h<=512,"slab exceeds native layer limit");
    // Match Python round even if the caller changed the FP rounding mode.
    int half=int(h);
    if (h-half>.5 || (h-half==.5 && half%2)) ++half;
    require(half<512 && std::isfinite(half*pitch),"slab exceeds native layer limit");
    std::vector<double> result;
    for (int i=-half;i<=half;++i) result.push_back(i*pitch);
    return result;
}

LevelSelection select_levels(const Array& field,const Array& support,const Array& phase,
                             std::span<const double> requested) {
    if (!requested.empty()) {
        for (auto v : requested) require(std::isfinite(v),"invalid explicit level");
        return {{requested.begin(),requested.end()},0};
    }
    require(field.shape.size()==3 && support.shape==field.shape && phase.shape==field.shape,
            "invalid level selection shape");
    auto size=count({field.shape[0],field.shape[1],field.shape[2]});
    require(field.data.size()==size && phase.data.size()==size && support.data.size()==size,
            "incomplete level selection volume");
    constexpr double period=2*std::numbers::pi;
    double total=0, low=std::numeric_limits<double>::infinity(), high=-low;
    std::complex<double> circular{};
    for (Id i=0;i<size;++i) {
        if (!support.data[i]) continue;
        const double v=field.data[i], w=phase.data[i];
        require(support.data[i]==1 && std::isfinite(v) && std::abs(v)<0x1p52 &&
                w>=0 && std::isfinite(w),"invalid supported level sample");
        low=std::min(low,v);
        high=std::max(high,v);
        total+=w;
        circular+=std::polar(w,period*v);
    }
    require(high-low>=1e-6 && std::isfinite(total),"need a nonconstant supported field");
    double offset=std::arg(circular)/period;
    if (offset<0) offset+=1;
    const auto first=std::ceil(low-offset+1e-6), last=std::floor(high-offset-1e-6);
    require(last-first<4096,"more than 4096 automatic levels");
    LevelSelection result{{},std::abs(circular)/std::max(total,1e-12)};
    for (auto i=first;i<=last;++i) result.levels.push_back(i+offset);
    if (result.levels.empty()) result.levels.push_back((low+high)/2);
    return result;
}

MeshSummary summarize_mesh(const Mesh& mesh) {
    struct Edge { Id owner=0, count=0, forward=0; };
    std::map<NodePair,Edge> edges;
    std::set<Shape> seen;
    MeshSummary result;
    result.vertices=mesh.vertices.size();
    result.faces=mesh.faces.size();
    result.components=result.faces;
    for (const auto& v : mesh.vertices)
        for (double x : v) require(std::isfinite(x),"invalid mesh vertex");
    std::vector<Id> parent(result.faces);
    std::iota(parent.begin(),parent.end(),0);
    auto root=[&](Id i) {
        while (parent[i]!=i) {
            parent[i]=parent[parent[i]];
            i=parent[i];
        }
        return i;
    };
    for (Id i=0;i<result.faces;++i) {
        const auto& vertices=mesh.faces[i];
        Shape key=vertices;
        std::sort(key.begin(),key.end());
        require(key[0]!=key[1] && key[1]!=key[2] && key[2]<result.vertices,"invalid face indices");
        if (!seen.insert(key).second) ++result.duplicate_faces;
        Vec a{}, b{};
        for (Id k=0;k<3;++k) {
            a[k]=mesh.vertices[vertices[1]][k]-mesh.vertices[vertices[0]][k];
            b[k]=mesh.vertices[vertices[2]][k]-mesh.vertices[vertices[0]][k];
            const Id u=vertices[k],v=vertices[(k+1)%3];
            auto& edge=edges[{std::min(u,v),std::max(u,v)}];
            if (!edge.count) edge.owner=i;
            else {
                auto p=root(edge.owner),q=root(i);
                if (p!=q) {
                    parent[q]=p;
                    --result.components;
                }
            }
            ++edge.count;
            edge.forward+=u<v;
        }
        result.area_world2+=.5*std::hypot(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]);
        require(std::isfinite(result.area_world2),"mesh area overflow");
    }
    for (const auto& entry : edges) {
        const auto& e=entry.second;
        result.boundary_edges+=e.count==1;
        result.nonmanifold_edges+=e.count>2;
        result.inconsistent_edges+=e.count==2 && e.forward!=1;
    }
    return result;
}

Vector curve_arclength(std::span<const Vec> points,double scale) {
    require_constraint_arithmetic();
    positive(scale);
    for (const auto& p:points) for (auto x:p)
        require(std::isfinite(x),"invalid chain point");
    Vector s(std::max<Id>(1,points.size()));
    for (Id i=1;i<points.size();++i) {
        s[i]=s[i-1]+distance(points[i],points[i-1])*scale;
        require(std::isfinite(s[i]),"chain length overflow");
    }
    return s;
}

namespace {
// Preserve the CLI's closed-box clipping order, including evaluation of
// a + 1 * delta at an uncut endpoint. Adjacent input edges stay separate.
template<class Emit>
void sample_edges(std::span<const Vec> points,Vec low,Vec high,double pitch,Id budget,Emit emit) {
    require_constraint_arithmetic();
    positive(pitch);
    require(budget<=(Id{1}<<53) && budget<=std::numeric_limits<std::ptrdiff_t>::max()/sizeof(EndpointPair),
            "invalid pair budget");
    for (Id k=0;k<3;++k)
        require(std::isfinite(low[k]) && std::isfinite(high[k]) && low[k]<=high[k],"invalid spline bounds");
    for (const auto& p:points) for (auto x:p)
        require(std::isfinite(x),"invalid spline point");
    for (Id i=1;i<points.size();++i) {
        const auto start=points[i-1];
        Vec delta;
        double enter=0,leave=1;
        for (Id k=0;k<3;++k) {
            delta[k]=points[i][k]-start[k];
            require(std::isfinite(delta[k]),"spline displacement overflow");
            if (!delta[k]) {
                if (start[k]<low[k] || start[k]>high[k]) leave=0;
            } else {
                const auto a=(low[k]-start[k])/delta[k],b=(high[k]-start[k])/delta[k];
                enter=std::max(enter,std::min(a,b));
                leave=std::min(leave,std::max(a,b));
            }
        }
        if (leave<=enter) continue;
        Vec a,b;
        for (Id k=0;k<3;++k) {
            a[k]=std::clamp(start[k]+enter*delta[k],low[k],high[k]);
            b[k]=std::clamp(start[k]+leave*delta[k],low[k],high[k]);
        }
        const auto length=std::sqrt(spline_detail::squared_norm(a,b));
        if (!length) continue;
        const auto n=std::max(1.,std::ceil(length/pitch));
        require(n<=double(budget),"spline pair budget exceeded");
        budget-=Id(n);
        const spline_detail::EdgeSamples samples(a,b,Id(n));
        auto previous=a;
        for (Id j=1;j<=Id(n);++j) {
            const auto next=samples(j);
            emit(previous,next,j==1);
            previous=next;
        }
    }
}
} // namespace

std::vector<std::vector<Vec>> spline_samples(std::span<const Vec> points,Vec low,Vec high,
                                             double pitch,Id max_pairs) {
    std::vector<std::vector<Vec>> result;
    sample_edges(points,low,high,pitch,max_pairs,[&](Vec a,Vec b,bool first) {
        if (first) result.push_back({a});
        result.back().push_back(b);
    });
    return result;
}

std::vector<EndpointPair> spline_pairs(std::span<const Vec> points,Vec low,Vec high,
                                       double pitch,Id max_pairs) {
    std::vector<EndpointPair> result;
    sample_edges(points,low,high,pitch,max_pairs,[&](Vec a,Vec b,bool) { result.push_back({a,b}); });
    return result;
}

std::vector<NodePair> supported_pieces(std::span<const Vec> points,Shape shape,
                                       std::span<const bool> support,Id max_probes) {
    require_constraint_arithmetic();
    require(count(shape)==support.size(),"invalid spline support grid");
    require(max_probes<0x1p53,"invalid support probe budget");
    for (const auto& p:points) for (auto x:p)
        require(std::isfinite(x),"invalid spline point");
    auto supported=[&](Vec p) {
        Shape lo,hi;
        for (Id d=0;d<3;++d) {
            const double q=p[2-d];
            if (!(q>=0 && q<=shape[d]-1)) return false;
            lo[d]=Id(q);
            hi[d]=Id(std::ceil(q));
        }
        for (auto z=lo[0];z<=hi[0];++z) for (auto y=lo[1];y<=hi[1];++y)
            for (auto x=lo[2];x<=hi[2];++x)
                if (!support[(z*shape[1]+y)*shape[2]+x]) return false;
        return true;
    };
    std::vector<NodePair> out;
    for (Id i=1;i<points.size();++i) {
        const auto a=points[i-1],b=points[i];
        const auto n=std::max(1.,std::ceil(std::sqrt(spline_detail::squared_norm(a,b))/.25));
        require(n<max_probes,"spline support probe budget exceeded");
        max_probes-=Id(n)+1;
        bool valid=true;
        for (Id j=0;j<=Id(n);++j) {
            Vec p;
            for (Id k=0;k<3;++k) p[k]=a[k]+(j/n)*(b[k]-a[k]);
            if (!supported(p)) { valid=false; break; }
        }
        if (!valid) continue;
        if (!out.empty() && out.back()[1]==i) out.back()[1]=i+1;
        else out.push_back({i-1,i+1});
    }
    return out;
}

std::vector<EndpointPair> chain_pairs(std::span<const Vec> p,double lag,double fraction) {
    positive(lag);
    positive(fraction);
    const double step=lag*fraction;
    positive(step);
    const auto s=curve_arclength(p);
    if (s.back()<lag) return {};
    const auto last=std::floor((s.back()-lag)/step);
    require(last<(Id{1}<<24),"lag pair sequence exceeds resident limit");
    auto at=[&](double t) {
        if (t>=s.back()) return p.back();
        const Id j=std::upper_bound(s.begin(),s.end(),t)-s.begin();
        Vec v=p[j-1];
        for (Id k=0;k<3;++k) {
            v[k]+=(p[j][k]-v[k])/(s[j]-s[j-1])*(t-s[j-1]);
            require(std::isfinite(v[k]),"invalid interpolated endpoint");
        }
        return v;
    };
    std::vector<EndpointPair> result;
    for (Id i=0;i<=last;++i) result.push_back({at(i*step),at(i*step+lag)});
    return result;
}

namespace {
void directory(const Path& path) {
    require(!path.empty() && path.native().find('\0')==std::string::npos &&
            fs::is_directory(fs::symlink_status(path)),"expected local product directory");
}
void verify_file(const Path& file,std::string_view hash) {
    require(hash.size()==64 && fs::is_regular_file(fs::symlink_status(file)) && file_hash(file)==hash,
            "missing or modified product file");
}
Json pinned(const Path& path,std::string_view sha) {
    verify_file(path,sha);
    auto value=read_json(path);
    verify_file(path,sha);
    return value;
}
}

LongPairs::LongPairs(const Path& root,const PhysicalGrid& grid,std::string_view digest)
    : shape_(grid.shape) {
    directory(root);
    count(shape_);
    frame({grid.origin,grid.spacing});
    const auto manifest=pinned(root/"PAIRS.json",digest);
    const auto& identity=manifest.at("identity");
    require(identity.at("algorithm").str()=="fibre-long-pairs-v1" &&
            identity.at("rule").str()=="same-fibre-arclength-lag-v1" &&
            triple(identity.at("origin_xyz"))==grid.origin &&
            triple(identity.at("spacing_xyz"))==grid.spacing,"wrong long-pair frame or algorithm");
    width_=identity.at("bucket").size_value();
    const auto& dims=identity.at("shape_zyx").array();
    require(dims.size()==3 && width_>0,"invalid pair catalog geometry");
    for (Id k=0;k<3;++k) {
        require(dims[k].size_value()==shape_[k] && shape_[k]>=2 &&
                std::isfinite(grid.origin[2-k]+grid.spacing[2-k]*(shape_[k]-1)),"wrong pair catalog grid");
        buckets_[k]=1+(shape_[k]-1)/width_;
    }
    auto load=[&](const std::string& name) {
        const auto file=root/(name+".npy");
        const auto& hash=manifest.at("sha256").at(name).str();
        verify_file(file,hash);
        auto a=load_array(file);
        verify_file(file,hash);
        return a;
    };
    auto indices=[&](const std::string& name,std::vector<Id>& out) {
        const auto a=load(name);
        require(a.shape.size()==1 && a.dtype=="<i8","expected flat int64 catalog array");
        for (double v : a.data) {
            require(v>=0 && v<0x1p53,"invalid catalog index");
            out.push_back(Id(v));
        }
    };
    indices("keys",keys_);
    indices("starts",starts_);
    indices("rows",rows_);
    const auto pairs=load("pairs");
    const Id n=manifest.at("count").size_value();
    require(pairs.dtype=="<f8" && pairs.shape==Dims{n,2,3} && starts_.size()==keys_.size()+1 &&
            starts_.front()==0 && starts_.back()==rows_.size(),"invalid catalog shapes");
    pairs_.resize(n);
    // Require each posting exactly once for each distinct endpoint bucket.
    std::vector<NodePair> expected(n);
    for (Id i=0;i<n;++i) {
        for (Id e=0;e<2;++e) {
            Id bucket=0;
            for (Id axis=0;axis<3;++axis) {
                const auto k=2-axis;
                const double x=pairs.data[(2*i+e)*3+k];
                const double o=grid.origin[k], h=grid.spacing[k];
                require(x>=o && x<=o+h*(shape_[axis]-1),"long-pair endpoint outside grid");
                pairs_[i][e][k]=x;
                const double q=(x-o)/h;
                require(std::isfinite(q),"long-pair coordinate overflow");
                bucket=bucket*buckets_[axis]+Id(std::min(q,double(shape_[axis]-1)))/width_;
            }
            expected[i][e]=bucket;
        }
    }
    const Id absent=count(buckets_);
    for (Id i=0;i<keys_.size();++i) {
        require(keys_[i]<absent && (!i || keys_[i-1]<keys_[i]) && starts_[i]<starts_[i+1] &&
                starts_[i+1]<=rows_.size(),"invalid catalog posting ranges");
        for (Id j=starts_[i];j<starts_[i+1];++j) {
            const auto id=rows_[j];
            require(id<n && (j==starts_[i] || rows_[j-1]<id),"invalid long-pair row");
            auto& slots=expected[id];
            require(slots[0]==keys_[i] || slots[1]==keys_[i],"wrong endpoint bucket");
            for (auto& s : slots) if (s==keys_[i]) s=absent;
        }
    }
    for (auto slots : expected) require(slots==NodePair{absent,absent},"incomplete endpoint postings");
}

std::vector<Id> LongPairs::candidates(Shape lo,Shape hi) const {
    for (Id k=0;k<3;++k) {
        require(lo[k]<=hi[k] && hi[k]<=shape_[k],"invalid catalog box");
        lo[k]=(lo[k]>2?lo[k]-2:0)/width_;
        hi[k]=std::min(hi[k]+1,shape_[k]-1)/width_;
    }
    std::set<Id> found;
    for (Id i=0;i<keys_.size();++i) {
        Id value=keys_[i];
        bool overlap=true;
        for (int k=2;k>=0;--k) {
            auto q=value%buckets_[k];
            value/=buckets_[k];
            overlap&=lo[k]<=q && q<=hi[k];
        }
        if (overlap) found.insert(rows_.begin()+starts_[i],rows_.begin()+starts_[i+1]);
    }
    return {found.begin(),found.end()};
}

std::vector<EndpointPair> LongPairs::read(std::span<const Id> ids) const {
    std::vector<EndpointPair> result;
    for (auto id : ids) result.push_back(pairs_.at(id));
    return result;
}

Json open_pieces(const Path& root,std::string_view digest) {
    directory(root);
    auto record=pinned(root/"PIECES.json",digest);
    const auto& status=record.at("status").str();
    require(record.at("schema").str()=="winding-range-pieces-v1" &&
            (status=="PIECES_READY" || status=="EMPTY"),"expected complete range pieces");
    Id total=0,owned=0,index=0;
    for (const auto& piece : record.at("pieces").array()) {
        const auto& name=piece.at("name").str();
        auto suffix=std::to_string(index++);
        if (suffix.size()<4) suffix.insert(0,4-suffix.size(),'0');
        require(name=="piece-"+suffix,"invalid piece name");
        const Id n=piece.at("faces").size_value(), core=piece.at("core_faces").size_value();
        require(core<=n && n%2==0 && core%2==0 && n<=std::numeric_limits<Id>::max()-total,
                "invalid piece face counts");
        total+=n;
        owned+=core;
        if (!n) {
            require(piece.at("bundle").is_null() && piece.at("source").is_null() &&
                    piece.at("vertices").size_value()==0,"invalid empty piece");
            continue;
        }
        require(piece.at("source").str()==name+"/piece.npz" && piece.at("bundle").str()==name+"/mesh",
                "unexpected range product path");
        directory(root/name);
        verify_file(root/name/"piece.npz",piece.at("source_sha256").str());
    }
    require(owned==record.at("faces").at("owned").size_value() &&
            total==record.at("faces").at("with_overlap").size_value() &&
            (owned>0)==(status=="PIECES_READY"),"range piece total mismatch");
    return record;
}

PieceTrace piece_trace(const Path& root,std::string_view name,std::string_view digest) {
    const auto record=open_pieces(root,digest);
    for (const auto& piece : record.at("pieces").array()) {
        if (name!=piece.at("name").str() || piece.at("source").is_null()) continue;
        const auto source=root/piece.at("source").str();
        PieceTrace result{load_npz(source,"nodes_tick_z"),load_npz(source,"cells_tick_z_index")};
        const auto& nodes=result.nodes_tick_z;
        const auto& cells=result.cells_tick_z_index;
        const auto faces=load_npz(source,"faces");
        const auto n=piece.at("vertices").size_value(), f=piece.at("faces").size_value();
        require(nodes.dtype=="<i8" && cells.dtype=="<i8" && faces.dtype=="<i8" &&
                nodes.shape==Dims{n,2} && cells.shape==Dims{f,3} && faces.shape==cells.shape,
                "range trace shape or type mismatch");
        auto bounds=[&](const char* key){
            const auto& pair=piece.at(key).array();
            require(pair.size()==2 && pair[0].integer()<pair[1].integer(),"invalid range trace bounds");
            return std::array<double,2>{pair[0].number(),pair[1].number()};
        };
        const auto ticks=bounds("ticks"), z=bounds("z"), core=bounds("core_ticks");
        require(ticks[0]<=core[0] && core[1]<=ticks[1],"core outside piece");
        Id owned=0;
        for (Id i=0;i<f;++i) {
            const double t=cells.data[3*i], h=cells.data[3*i+1];
            require(t>=ticks[0] && t<ticks[1] && h>=z[0] && h<z[1] && cells.data[3*i+2]==i%2 &&
                    (i%2==0 || (cells.data[3*i-3]==t && cells.data[3*i-2]==h)),"invalid face trace");
            owned+=t>=core[0] && t<core[1];
            for (Id k=0;k<3;++k) {
                const auto vertex=faces.data[3*i+k];
                require(vertex>=0 && vertex<n,"invalid piece vertex");
                const double dt=nodes.data[2*Id(vertex)]-t, dz=nodes.data[2*Id(vertex)+1]-h;
                require((dt==0 || dt==1) && (dz==0 || dz==1),"triangle outside range cell");
            }
        }
        require(owned==piece.at("core_faces").size_value(),"inconsistent face ownership");
        verify_file(source,piece.at("source_sha256").str());
        return result;
    }
    throw std::invalid_argument("unknown range piece or empty geometry");
}
}
