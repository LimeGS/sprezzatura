#include "wf/surface_audit.hpp"

#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"
#include "wf/turn.hpp"
#include "render_detail.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Index=std::size_t;
using Object=Json::Object;

void check(bool valid,const char* reason) {
    if (!valid) throw std::invalid_argument(std::string("surface audit: ")+reason);
}
void keys(const Json& value,std::initializer_list<std::string_view> allowed) {
    for (const auto& [name,v]:value.object())
        check(std::find(allowed.begin(),allowed.end(),name)!=allowed.end(),"unknown option");
}
template<class Number> Json num(Number value) {
    char buf[64];
    auto [end,error]=std::to_chars(buf,buf+sizeof buf,value);
    check(std::isfinite(value) && error==std::errc{},"non-finite result");
    return Json(Json::Number{std::string(buf,end)});
}
Vec vector3(const Json& item) {
    const auto& a=item.array();
    check(a.size()==3,"expected XYZ triple");
    return {a[0].number(),a[1].number(),a[2].number()};
}
Vec vertex(const Array& a,Index i) {
    return {a.data[3*i],a.data[3*i+1],a.data[3*i+2]};
}
Vec minus(Vec a,Vec b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
double dot(Vec a,Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
Vec cross(Vec a,Vec b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
double norm(Vec a) { return std::hypot(a[0],a[1],a[2]); }

// This scalar reader is independent of the production CT interpolation
// and its grouped crop scheduler. Retain a small set of adjacent bricks.
class Volume {
    struct Brick {
        Shape lo{}, hi{};
        Array data;
        Index used=0;
    };
    ArrayReader reader;
    Geometry frame;
    std::array<Brick,8> cache{};
    Index clock=0;
    Array resident;
    std::vector<unsigned char> bytes;

    double at(const Shape& index) {
        if (!resident.data.empty() || !bytes.empty()) {
            const auto i=(index[0]*shape()[1]+index[1])*shape()[2]+index[2];
            return bytes.empty() ? resident.data[i] : double(bytes[i]);
        }
        Brick* slot=&cache[0];
        for (auto& b:cache) {
            bool hit=true;
            for (Index d=0;d<3;++d) hit=hit && index[d]>=b.lo[d] && index[d]<b.hi[d];
            if (hit) { slot=&b; break; }
            if (b.used<slot->used) slot=&b;
        }
        auto& b=*slot;
        for (Index d=0;d<3;++d) if (index[d]<b.lo[d] || index[d]>=b.hi[d]) {
            for (Index k=0;k<3;++k) {
                const auto span=reader.chunks().empty()?32:std::min<Index>(reader.chunks()[k],32);
                const auto start=reader.chunks().empty()?0:index[k]/reader.chunks()[k]*reader.chunks()[k];
                b.lo[k]=start+(index[k]-start)/span*span;
                b.hi[k]=std::min(reader.shape()[k],b.lo[k]+span);
                if (!reader.chunks().empty()) b.hi[k]=std::min(b.hi[k],start+reader.chunks()[k]);
            }
            b.data=reader.crop(b.lo,b.hi);
            break;
        }
        b.used=++clock;
        Index pos=0;
        for (Index k=0;k<3;++k) pos=pos*b.data.shape[k]+index[k]-b.lo[k];
        return b.data.data[pos];
    }

public:
    Volume(const Path& path,Geometry frame):reader(path),frame(frame) {
        check(shape().size()==3,"expected ZYX volume");
        for (Index d=0;d<3;++d)
            check(shape()[d]>=2 && shape()[d]<=(Index{1}<<52) && frame.spacing[d]>0,
                  "invalid volume geometry");
    }
    const std::vector<Index>& shape() const { return reader.shape(); }

    // A continuous atlas revisits many distant field bricks per row. Bound
    // the diagnostic NPY cache per source. Keep the same scalar interpolator.
    void cache_crop() {
        if (!reader.chunks().empty()) return;
        constexpr Index capacity=96*1024*1024;
        Index n=1;
        for (auto d:shape()) {
            if (n>capacity/d) return;
            n*=d;
        }
        const Shape end{shape()[0],shape()[1],shape()[2]};
        if (n<=capacity/sizeof(double)) {
            resident=reader.crop(Shape{},end);
        } else if (reader.crop(Shape{},Shape{1,1,1}).dtype=="|u1") {
            // Decode short slabs, including Fortran-order byte arrays.
            if (end[1]*end[2]>(1<<21)) return;
            bytes.reserve(n);
            const auto step=(1<<21)/(end[1]*end[2]);
            for (Index z=0;z<end[0];z+=step) {
                const auto slab=reader.crop(Shape{z,0,0},Shape{std::min(z+step,end[0]),end[1],end[2]});
                for (double x:slab.data) bytes.push_back(static_cast<unsigned char>(x));
            }
        }
    }
    const Vec& spacing() const { return frame.spacing; }
    double max_clamp_cells=0;
    Index boundary_samples=0;
    std::optional<double> sample(Vec p,const Vec* output_origin=nullptr,
                                 Volume* mask=nullptr,bool* observed=nullptr,double* support=nullptr) {
        double clamp_cells=0;
        Shape low{};
        Vec frac{};
        for (Index d=0;d<3;++d) {
            const auto axis=2-d;
            const double position=(p[axis]-frame.origin[axis])/frame.spacing[axis];
            const double upper=double(shape()[d]-1);
            const double clamped=std::clamp(position,0.,upper);
            const double allowance=output_origin ? std::min(.001,1e-9+
                std::abs(p[axis]-(*output_origin)[axis])/frame.spacing[axis]*
                std::numeric_limits<float>::epsilon()) : 0;
            if (!std::isfinite(position) || std::abs(position-clamped)>allowance) return {};
            clamp_cells=std::max(clamp_cells,std::abs(position-clamped));
            low[d]=static_cast<Index>(clamped);
            frac[d]=clamped-double(low[d]);
        }
        if (clamp_cells>0) ++boundary_samples;
        max_clamp_cells=std::max(max_clamp_cells,clamp_cells);
        double total=0;
        for (Index z:{0,1}) for (Index y:{0,1}) for (Index x:{0,1}) {
            const double w=(z?frac[0]:1-frac[0])*(y?frac[1]:1-frac[1])*(x?frac[2]:1-frac[2]);
            if (!w) continue;
            Shape corner{low[0]+z,low[1]+y,low[2]+x};
            if (mask) {
                const double valid=mask->at(corner);
                check(valid==0 || valid==1,"invalid field support");
                if (!valid) *observed=false;
                else if (support) *support+=w;
            }
            const double value=at(corner);
            if (!std::isfinite(value)) return {};
            total+=w*value;
        }
        if (!std::isfinite(total)) return {};
        return total;
    }
};

struct Projection {
    Volume field;
    std::optional<Volume> mask;
    std::optional<TurnOptions> turn;
    Vec origin;
    double step,level,tolerance;
    std::optional<double> last;
    double first_index=0;
    Index count=0;
    double peak=0,square=0;
    Index unsupported_vertices=0,unsupported_centers=0;
    bool diagnostic=false;
    Index outside=0,excess=0,discontinuities=0,isolated=0,distorted=0;

    void test(bool valid,Index& count_failed,const char* reason) {
        if (valid) return;
        check(diagnostic,reason);
        ++count_failed;
    }

    Projection(const Json& j,const Path& path,const Path& support,Vec output_origin):
        field(path,{vector3(j.at("grid").at("origin_xyz")),vector3(j.at("grid").at("spacing_xyz"))}),
        origin(output_origin),step(j.at("sheet_step").number()),level(j.at("level").number()),
        tolerance(j.at("max_error_sheets").number()) {
        keys(j.at("grid"),{"origin_xyz","spacing_xyz","shape_zyx"});
        if (j.at("grid").has("shape_zyx")) {
            const auto& shape=j.at("grid").at("shape_zyx").array();
            check(shape.size()==3,"expected ZYX shape");
            for (Index d=0;d<3;++d)
                check(field.shape()[d]==shape[d].size_value(),"field shape differs");
        }
        check(step>0 && tolerance>=0 && tolerance<.5,"invalid step or projection tolerance");
        if (!support.empty()) {
            mask.emplace(support,Geometry{});
            check(mask->shape()==field.shape(),"support shape mismatch");
        }
        diagnostic=j.has("diagnostic_maps") && j.at("diagnostic_maps").boolean();
        check(!diagnostic || (mask && j.has("turn_end")),"diagnostic maps require mask and turn interval");
        check(!j.has("turn_end") || j.has("turn"),"turn_end requires turn");
        if (j.has("turn")) {
            turn=parse_turn(j.at("turn"));
            first_index=level;
            if (j.has("turn_end")) {
                last=j.at("turn_end").number();
                (void)turn_level(*last,*turn);
                check(*last>first_index,"expected an increasing turn interval");
            }
            level=turn_level(level,*turn);
        }
    }
    Vec center(double z) const {
        const auto& axis=turn->umbilicus;
        const auto it=std::upper_bound(axis.begin(),axis.end(),z,
            [](double z,const Vec& a){return z<a[2];});
        auto c=it==axis.begin()?axis.front():*(it-1);
        if (it!=axis.begin() && it!=axis.end()) {
            const double t=(z-c[2])/((*it)[2]-c[2]);
            for (int k:{0,1}) c[k]=std::lerp(c[k],(*it)[k],t);
        }
        return c;
    }
    double angle(Vec p) const {
        const auto [dx,dy,dz]=field.spacing();
        const auto a=center(p[2]-dz/2),b=center(p[2]),c=center(p[2]+dz/2);
        const auto q=minus(p,b);
        const auto ymin=std::min({a[1],b[1],c[1]})-1.5*dy;
        const auto ymax=std::max({a[1],b[1],c[1]})+1.5*dy;
        check(std::hypot(q[0],q[1])>=1.5*std::max(dx,dy),"inside excluded turn core");
        check(last || !(p[0]>std::min({a[0],b[0],c[0]}) && p[1]>ymin && p[1]<ymax),
              "inside excluded turn seam");
        check(std::isfinite(q[0]) && std::isfinite(q[1]) && (q[0] || q[1]),"undefined turn angle");
        const auto theta=std::atan2(q[1],q[0])/(2*std::numbers::pi);
        return theta<0 ? theta+1 : theta;
    }
    struct Sample { double index,unwrapped,error,support; };
    Sample verify(Vec p,bool center=false) {
        // Account for rasterization and float32 encoding at a boundary of W.
        // Count incomplete supports separately. Never extend CT support.
        bool observed=true;
        double fraction=0;
        auto w=field.sample(p,&origin,mask?&*mask:nullptr,&observed,&fraction);
        if (!observed) ++(center ? unsupported_centers : unsupported_vertices);
        check(w.has_value(),"uncovered field projection");
        const double phase=turn ? turn->h*angle(p) : 0;
        const double raw=turn ? *w/step-phase-level : (*w-level)/step;
        check(std::isfinite(raw),"nonfinite field projection");
        const double nearest=last ? std::round(raw) : 0;
        // Clamp the display label only. An out-of-range sample always fails the audit.
        const double offset=last ? std::clamp(nearest,0.,*last-first_index) : 0.;
        test(offset==nearest,outside,"turn outside requested interval");
        const double delta=raw-offset;
        test(std::abs(delta)<=tolerance,excess,"projection error exceeds sheet tolerance");
        peak=std::max(peak,std::abs(delta));
        square+=delta*delta;
        ++count;
        // Reserve exactly 1 in the float32 map for fully observed stencils.
        return {first_index+offset,offset+phase,std::abs(delta),
                observed ? 1. : std::min(fraction,double(std::nextafter(1.f,0.f)))};
    }
};

// Compare every pair of triangles with no shared raster vertex. The
// hierarchy prunes only strictly disjoint boxes. Fail if roundoff prevents
// a positive separation certificate, including coplanar tangencies.
class Contacts {
    using Face=std::array<std::uint32_t,3>;
    using Triangle=std::array<Vec,3>;
    struct Box {
        Vec low,high;
        void include(Vec p) {
            for (Index d=0;d<3;++d) {
                low[d]=std::min(low[d],p[d]);
                high[d]=std::max(high[d],p[d]);
            }
        }
        bool disjoint(const Box& other) const {
            for (Index d=0;d<3;++d)
                if (low[d]>other.high[d] || high[d]<other.low[d]) return true;
            return false;
        }
    };
    const Array& xyz;
    std::vector<Face> faces;
    std::vector<Box> boxes;
    static constexpr Index batch=16;
    Index candidates=0;

    Triangle points(const Face& f) const {
        return {vertex(xyz,f[0]),vertex(xyz,f[1]),vertex(xyz,f[2])};
    }
    static Box bounds(const Triangle& t) {
        Box b{t[0],t[0]};
        b.include(t[1]);
        b.include(t[2]);
        return b;
    }
    void build(Index node,Index lo,Index hi) {
        auto& box=boxes[node];
        if (hi-lo<=batch) {
            box=bounds(points(faces[lo]));
            for (Index i=lo+1;i<hi;++i) for (auto p:points(faces[i])) box.include(p);
            return;
        }
        const auto mid=(lo+hi)/2;
        build(node*2,lo,mid);
        build(node*2+1,mid,hi);
        box=boxes[node*2];
        box.include(boxes[node*2+1].low);
        box.include(boxes[node*2+1].high);
    }
    static bool separate(const Triangle& a,const Triangle& b) {
        // Any direction is valid if its projection has a strict gap.
        // Bound subtraction, products and summation for each dot product.
        auto gap=[&](Vec axis) {
            int sign=0;
            for (auto p:a) for (auto q:b) {
                const auto value=dot(axis,minus(p,q));
                double bound=0;
                for (Index d=0;d<3;++d)
                    bound+=std::abs(axis[d])*(std::abs(p[d])+std::abs(q[d]));
                const double error=64*(std::numeric_limits<double>::epsilon()*bound+
                                       std::numeric_limits<double>::min());
                if (!std::isfinite(value) || !(std::abs(value)>error)) return false;
                if (!sign) sign=value>0?1:-1;
                if (sign*value<0) return false;
            }
            return true;
        };
        auto edges=[](const Triangle& t) {
            return Triangle{minus(t[1],t[0]),minus(t[2],t[1]),minus(t[0],t[2])};
        };
        const auto u=edges(a),v=edges(b);
        const auto n=cross(u[0],u[1]),m=cross(v[0],v[1]);
        if (gap(n) || gap(m)) return true;
        // In-plane edge normals handle coplanar triangles.
        for (auto x:u) if (gap(cross(n,x))) return true;
        for (auto y:v) if (gap(cross(m,y))) return true;
        for (auto x:u) for (auto y:v) if (gap(cross(x,y))) return true;
        return false;
    }
    void query(Index node,Index lo,Index hi,Index i,const Triangle& a,const Box& box) {
        if (hi<=i+1 || box.disjoint(boxes[node])) return;
        if (hi-lo>batch) {
            const auto mid=(lo+hi)/2;
            query(node*2,lo,mid,i,a,box);
            query(node*2+1,mid,hi,i,a,box);
            return;
        }
        for (Index j=std::max(i+1,lo);j<hi;++j) {
            const auto& f=faces[j];
            if (std::any_of(f.begin(),f.end(),[&](auto k){
                return std::find(faces[i].begin(),faces[i].end(),k)!=faces[i].end();
            })) continue;
            const auto b=points(f);
            if (box.disjoint(bounds(b))) continue;
            ++candidates;
            check(separate(a,b),"nonlocal triangle contact or uncertain separation");
        }
    }
public:
    explicit Contacts(const Array& xyz):xyz(xyz) {
        check(xyz.data.size()/3<=std::numeric_limits<std::uint32_t>::max(),"too many vertices");
    }
    void add(Index a,Index b,Index c) {
        faces.push_back({std::uint32_t(a),std::uint32_t(b),std::uint32_t(c)});
    }
    Index verify() {
        boxes.resize(2*std::bit_ceil((faces.size()+batch-1)/batch));
        build(1,0,faces.size());
        for (Index i=0;i<faces.size();++i) {
            const auto a=points(faces[i]);
            query(1,0,faces.size(),i,a,bounds(a));
        }
        return candidates;
    }
};

struct Chart {
    Index pixels=0,triangles=0,candidates=0;
    int orientation=0;
    double area=0,max_stretch=1,min_cos=1;
    Array turns,distortion,errors,seams,support;
    double median=0,p95=0;

    void audit(const Grid& grid,Projection& surface,double pitch,double limit) {
        const auto cols=grid.mask.shape[1];
        const auto& mask=grid.mask.data;
        Contacts contacts(grid.xyz);
        std::vector<bool> used(mask.size(),false);
        std::vector<double> winding,stretch_values;
        if (surface.last) {
            turns={grid.mask.shape,std::vector<double>(mask.size(),NAN)};
            distortion=errors=seams=turns;
            if (surface.mask) support=turns;
            winding.resize(mask.size());
            for (Index i=0;i<mask.size();++i) if (mask[i]) {
                const auto s=surface.verify(vertex(grid.xyz,i));
                turns.data[i]=s.index;
                winding[i]=s.unwrapped;
                errors.data[i]=s.error;
                if (surface.mask) support.data[i]=s.support;
                distortion.data[i]=0;
                if (i>=cols && mask[i-cols])
                    surface.test(std::abs(winding[i-cols]-s.unwrapped)<.5,surface.discontinuities,"discontinuous turn across raster edge");
                if (i%cols && mask[i-1]) {
                    const bool continuous=std::abs(winding[i-1]-s.unwrapped)<.5;
                    surface.test(continuous,surface.discontinuities,"discontinuous turn across raster edge");
                    if (continuous && std::abs(turns.data[i-1]-s.index)==1) {
                        const bool above=i>=cols && (mask[i-cols] || mask[i-cols-1]);
                        const bool below=i+cols<mask.size() && (mask[i+cols] || mask[i+cols-1]);
                        surface.test(above || below,surface.discontinuities,"turn boundary outside the triangulation");
                        if (above || below) seams.data[i]=std::abs(norm(minus(vertex(grid.xyz,i),vertex(grid.xyz,i-1)))/pitch-1);
                    }
                }
            }
        }
        auto triangle=[&](Index a,Index b,Index c) {
            // Right angle at b on the regular UV grid. Use both singular
            // values of the UV-to-XYZ Jacobian to catch stretch and shear.
            const auto p=vertex(grid.xyz,a);
            const auto q=vertex(grid.xyz,b),r=vertex(grid.xyz,c);
            const auto u=minus(q,p),v=minus(r,q);
            const auto normal=cross(u,v);
            const auto jac=norm(normal);
            check(jac>0 && std::isfinite(jac),"collapsed surface triangle");
            const double uu=dot(u,u),vv=dot(v,v);
            const double major=std::sqrt(.5*(uu+vv+std::hypot(uu-vv,2*dot(u,v))));
            const double stretch=std::max(major/pitch,pitch*major/jac);
            check(std::isfinite(stretch),"invalid surface stretch");
            surface.test(stretch<=limit,surface.distorted,"surface distortion exceeds limit");
            max_stretch=std::max(max_stretch,stretch);
            area+=.5*jac;
            for (Index i:{a,b,c}) {
                used[i]=true;
                const double alignment=dot(vertex(grid.normals,i),normal)/jac;
                if (!orientation) orientation=alignment>0?1:-1;
                check(std::isfinite(alignment) && orientation*alignment>0,"inconsistent normal or folded UV cell");
                min_cos=std::min(min_cos,std::abs(alignment));
            }
            Vec center{};
            for (Index d=0;d<3;++d) center[d]=p[d]+(u[d]+(r[d]-p[d]))/3;
            const auto sample=surface.verify(center,true);
            if (surface.last) {
                // Adjacent points can change integer label only by wrapping through +X.
                // Checking only a residual modulo one would accept a whole-sheet jump.
                const auto bounds=std::minmax({winding[a],winding[b],winding[c],sample.unwrapped});
                surface.test(bounds.second-bounds.first<.5,surface.discontinuities,"discontinuous turn across raster triangle");
                stretch_values.push_back(stretch-1);
                for (Index i:{a,b,c})
                    distortion.data[i]=std::max(distortion.data[i],stretch-1);
            }
            contacts.add(a,b,c);
            ++triangles;
        };
        for (Index i=0;i<mask.size();++i) {
            if (mask[i]) {
                if (!surface.last) surface.verify(vertex(grid.xyz,i));
                ++pixels;
            }
            if (i<cols || !(i%cols)) continue;
            const Index a=i-cols-1,b=i-cols,c=i,d=i-1;
            if (mask[a] && mask[c]) {
                if (mask[b]) triangle(a,b,c);
                if (mask[d]) triangle(c,d,a);
            } else if (mask[b] && mask[d]) {
                if (mask[a]) triangle(d,a,b);
                if (mask[c]) triangle(b,c,d);
            }
        }
        check(triangles,"no supported surface triangles");
        for (Index i=0;i<mask.size();++i) if (mask[i] && !used[i]) {
            surface.test(false,surface.isolated,"covered pixel outside the triangulation");
            distortion.data[i]=NAN;
        }
        if (surface.last) {
            auto quantile=[&](double q) {
                auto it=stretch_values.begin()+static_cast<std::ptrdiff_t>(
                    std::ceil(q*static_cast<double>(stretch_values.size()))-1);
                std::nth_element(stretch_values.begin(),it,stretch_values.end());
                return *it;
            };
            median=quantile(.5);
            p95=quantile(.95);
        }
        candidates=contacts.verify();
    }
};

Json check_ct(const Path& product,Volume& ct,const Grid& grid,const Json& meta) {
    const auto& offsets=meta.at("depth_offsets_um").array();
    const auto& shape=meta.at("ct_shape_zyx").array();
    for (Index d=0;d<3;++d) check(ct.shape()[d]==shape.at(d).size_value(),"CT shape differs");
    Json::List counts;
    for (Index k=0;k<offsets.size();++k) {
        const auto pixels=render_detail::intensity(product,grid,k);
        const double depth=offsets[k].number();
        Index valid=0;
        for (Index i=0;i<pixels.size();++i) {
            if (!grid.mask.data[i]) continue;
            auto p=vertex(grid.xyz,i);
            const auto normal=vertex(grid.normals,i);
            for (Index d=0;d<3;++d) p[d]+=depth*normal[d];
            const auto value=ct.sample(p);
            if (!value || std::abs(*value)>std::numeric_limits<float>::max()) {
                check(std::isnan(pixels[i]),"unsupported CT sample has a value");
                continue;
            }
            check(pixels[i]==static_cast<float>(*value),"CT intensity or support differs");
            ++valid;
        }
        check(valid==meta.at("ct_pixels").array().at(k).size_value(),"CT coverage differs");
        counts.push_back(num(valid));
    }
    return Json(std::move(counts));
}

} // namespace

std::string audit_surface(const Path& config,const Path& output) {
    check(output.has_filename() && output.filename()!="." && output.filename()!=".." &&
          !fs::exists(fs::symlink_status(output)),"expected new output directory");
    const Path out=fs::canonical(fs::absolute(output).parent_path())/output.filename();
    const auto recipe=fs::canonical(config);
    const auto digest=file_hash(recipe);
    const Json j=read_json(recipe);
    keys(j,{"schema","tifxyz","ct","field","mask","grid","sheet_step","level","turn","turn_end",
            "pitch_um","max_error_sheets","max_stretch","max_unobserved","diagnostic_maps"});
    check(j.at("schema").str()=="sprezzatura-surface-audit-v1","unknown schema");
    const auto max_missing=j.has("max_unobserved")?j.at("max_unobserved").size_value():0;
    check(!j.has("max_unobserved") || j.has("mask"),"support limit requires mask");
    const auto pitch=j.at("pitch_um").number(),limit=j.at("max_stretch").number();
    check(pitch>0 && limit>=1,"invalid pitch or stretch bound");
    Object hashes;
    std::map<Path,std::string> sources;
    auto pin=[&](const char* key) {
        const auto& item=j.at(key);
        if (!item.is_string()) keys(item,{"path","sha256"});
        const auto& name=(item.is_string()?item:item.at("path")).str();
        check(!name.empty() && name.find(char(0))==std::string::npos,"invalid source path");
        auto path=fs::canonical(recipe.parent_path()/name);
        const auto rel=out.lexically_relative(path);
        check(!rel.empty() && *rel.begin()=="..","output overlaps input");
        const auto hash=artifact_hash(path);
        check(item.is_string() || hash==item.at("sha256").str(),"source digest differs");
        sources[path]=hash;
        hashes.emplace(key,Json(hash));
        return path;
    };
    const auto product=pin("tifxyz"),ct_path=pin("ct"),field_path=pin("field");
    const auto mask=j.has("mask")?pin("mask"):Path{};
    const auto grid=read_tifxyz(product);
    const auto meta=read_json(product/"meta.json");
    Projection projection(j,field_path,mask,vector3(meta.at("output_origin_xyz_um")));
    if (projection.diagnostic) {
        projection.field.cache_crop();
        projection.mask->cache_crop();
    }
    Chart chart;
    chart.audit(grid,projection,pitch,limit);
    const auto missing=projection.unsupported_vertices+projection.unsupported_centers;
    const bool supported=!projection.mask || (missing<=max_missing && projection.unsupported_vertices<chart.pixels);
    check(supported || projection.diagnostic,"insufficient observed field support");
    const bool passed=supported && !projection.excess && !projection.outside &&
        !projection.discontinuities && !projection.isolated && !projection.distorted;
    Volume ct(ct_path,{vector3(meta.at("ct_origin_xyz_um")),vector3(meta.at("ct_spacing_xyz_um"))});
    if (projection.diagnostic) ct.cache_crop();
    auto coverage=check_ct(product,ct,grid,meta);
    for (const auto& [path,hash]:sources)
        check(artifact_hash(path)==hash,"source changed during audit");
    check(file_hash(recipe)==digest,"configuration changed during audit");
    Object result{
        {"schema",Json(std::string("sprezzatura-surface-audit-v1"))},
        {"status",Json(std::string(passed ? "NUMERICAL_CHECKS_PASSED" : "REVIEW_REQUIRED"))},
        {"physical_acceptance",Json(false)},{"config_sha256",Json(digest)},
        {"input_sha256",Json(std::move(hashes))},{"geometry_pixels",num(chart.pixels)},
        {"support_checked",Json(bool(projection.mask))},
        {"unobserved_vertices",projection.mask?num(projection.unsupported_vertices):Json{}},
        {"unobserved_centers",projection.mask?num(projection.unsupported_centers):Json{}},
        {"max_unobserved",projection.mask?num(max_missing):Json{}},
        {"nonlocal_box_overlaps",num(chart.candidates)},
        {"triangles",num(chart.triangles)},{"area_um2",num(chart.area)},
        {"max_stretch",num(chart.max_stretch)},{"stretch_limit",num(limit)},
        {"orientation",num(chart.orientation)},{"min_abs_normal_cosine",num(chart.min_cos)},
        {"projection_samples",num(projection.count)},{"max_error_sheets",num(projection.peak)},
        {"field_boundary_samples",num(projection.field.boundary_samples)},
        {"max_field_clamp_cells",num(projection.field.max_clamp_cells)},
        {"rms_error_sheets",num(std::sqrt(projection.square/projection.count))},
        {"error_limit_sheets",num(projection.tolerance)},{"ct_pixels",std::move(coverage)}
    };
    transaction::Staging stage(out.parent_path());
    if (projection.last) {
        result["turn_start"]=num(projection.first_index);
        result["turn_end"]=num(*projection.last);
        result["distortion_median"]=num(chart.median);
        result["distortion_p95"]=num(chart.p95);
        result["diagnostic_maps"]=Json(projection.diagnostic);
        result["projection_violations"]=num(projection.excess);
        result["outside_interval"]=num(projection.outside);
        result["continuity_violations"]=num(projection.discontinuities);
        result["isolated_pixels"]=num(projection.isolated);
        result["distorted_triangles"]=num(projection.distorted);
        if (projection.mask) save_array(stage.path()/"support.npy",chart.support,"<f4");
        save_array(stage.path()/"turn_index.npy",chart.turns);
        save_array(stage.path()/"distortion.npy",chart.distortion,"<f4");
        save_array(stage.path()/"field_error.npy",chart.errors,"<f4");
        save_array(stage.path()/"seam_error_px.npy",chart.seams,"<f4");
    }
    const auto report=Json(std::move(result)).dump();
    transaction::save_json(stage.path()/"AUDIT.json",report);
    stage.publish(out);
    return report;
}
} // namespace wf::flow
