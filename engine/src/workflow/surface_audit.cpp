#include "wf/surface_audit.hpp"

#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"
#include "wf/turn.hpp"
#include "wf/volume_source.hpp"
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
    const VolumeSource* source;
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
                const auto span=source->chunks().empty()?32:std::min<Index>(source->chunks()[k],32);
                const auto start=source->chunks().empty()?0:index[k]/source->chunks()[k]*source->chunks()[k];
                b.lo[k]=start+(index[k]-start)/span*span;
                b.hi[k]=std::min(source->shape()[k],b.lo[k]+span);
                if (!source->chunks().empty()) b.hi[k]=std::min(b.hi[k],start+source->chunks()[k]);
            }
            b.data=source->crop(b.lo,b.hi);
            break;
        }
        b.used=++clock;
        Index pos=0;
        for (Index k=0;k<3;++k) pos=pos*b.data.shape[k]+index[k]-b.lo[k];
        return b.data.data[pos];
    }

public:
    Volume(const VolumeSource& src,Geometry frame):source(&src),frame(frame) {
        check(shape().size()==3,"expected ZYX volume");
        for (Index d=0;d<3;++d)
            check(shape()[d]>=2 && shape()[d]<=(Index{1}<<52) && frame.spacing[d]>0,
                  "invalid volume geometry");
    }
    const std::vector<Index>& shape() const { return source->shape(); }

    void prewarm(const Grid& grid,double margin_um=0) const {
        if (!source->is_remote()) return;
        Vec pmin{std::numeric_limits<double>::infinity(),
                 std::numeric_limits<double>::infinity(),
                 std::numeric_limits<double>::infinity()};
        Vec pmax{-std::numeric_limits<double>::infinity(),
                 -std::numeric_limits<double>::infinity(),
                 -std::numeric_limits<double>::infinity()};
        bool any=false;
        for (Index i=0;i<grid.mask.data.size();++i) {
            if (!grid.mask.data[i]) continue;
            const auto p=vertex(grid.xyz,i);
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
            for (Index d=0;d<3;++d) {
                pmin[d]=std::min(pmin[d],p[d]);
                pmax[d]=std::max(pmax[d],p[d]);
            }
            any=true;
        }
        if (!any) return;
        Shape lo{}, hi{};
        for (Index d=0;d<3;++d) {
            const auto axis=2-d;
            const double lo_f=std::floor((pmin[axis]-margin_um-frame.origin[axis])/frame.spacing[axis])-1.0;
            const double hi_f=std::ceil((pmax[axis]+margin_um-frame.origin[axis])/frame.spacing[axis])+2.0;
            lo[d]=static_cast<Index>(std::clamp(lo_f,0.0,double(shape()[d]-1)));
            hi[d]=static_cast<Index>(std::clamp(hi_f,double(lo[d]+1),double(shape()[d])));
        }
        source->ensure_crop(lo,hi);
    }

    // A continuous atlas revisits many distant field bricks per row. Bound
    // the diagnostic NPY cache per source. Keep the same scalar interpolator.
    void cache_crop() {
        if (!source->chunks().empty()) return;
        constexpr Index capacity=96*1024*1024;
        Index n=1;
        for (auto d:shape()) {
            if (n>capacity/d) return;
            n*=d;
        }
        const Shape end{shape()[0],shape()[1],shape()[2]};
        if (n<=capacity/sizeof(double)) {
            resident=source->crop(Shape{},end);
        } else {
            const auto dt=source->crop(Shape{},Shape{1,1,1}).dtype;
            if (dt=="|u1" || dt=="|b1") {
                // Decode short slabs, including Fortran-order byte/boolean arrays.
                if (end[1]*end[2]>(1<<21)) return;
                bytes.reserve(n);
                const auto step=(1<<21)/(end[1]*end[2]);
                for (Index z=0;z<end[0];z+=step) {
                    const auto slab=source->crop(Shape{z,0,0},Shape{std::min(z+step,end[0]),end[1],end[2]});
                    for (double x:slab.data) bytes.push_back(static_cast<unsigned char>(x));
                }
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
        double total=0, wsum=0;
        bool all_obs=true;
        for (Index z:{0,1}) for (Index y:{0,1}) for (Index x:{0,1}) {
            const double w=(z?frac[0]:1-frac[0])*(y?frac[1]:1-frac[1])*(x?frac[2]:1-frac[2]);
            if (!w) continue;
            Shape corner{low[0]+z,low[1]+y,low[2]+x};
            if (mask) {
                const double valid=mask->at(corner);
                check(valid==0 || valid==1,"invalid field support");
                if (!valid) all_obs=false;
                else wsum+=w;
            }
            const double value=at(corner);
            if (!std::isfinite(value)) return {};
            total+=w*value;
        }
        if (mask) {
            const auto sc=classify_support(wsum,all_obs);
            *observed=(sc==SupportClass::complete);
            if (support) *support=(sc==SupportClass::complete) ? 1.0 : std::min(wsum,double(std::nextafter(1.f,0.f)));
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

    Projection(const Json& j,const VolumeSource& field_src,const VolumeSource* mask_src,Vec output_origin):
        field(field_src,{vector3(j.at("grid").at("origin_xyz")),vector3(j.at("grid").at("spacing_xyz"))}),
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
        if (mask_src && !mask_src->empty()) {
            mask.emplace(*mask_src,Geometry{vector3(j.at("grid").at("origin_xyz")),
                                            vector3(j.at("grid").at("spacing_xyz"))});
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

std::string audit_surface_impl(const Path& config,const Path& output,
                               const detail::StatusBatchTransport* test_transport) {
    check(output.has_filename() && output.filename()!="." && output.filename()!=".." &&
          !fs::exists(fs::symlink_status(output)),"expected new output directory");
    const Path out=fs::canonical(fs::absolute(output).parent_path())/output.filename();
    const auto recipe=fs::canonical(config);
    const auto digest=file_hash(recipe);
    const Json j=read_json(recipe);
    keys(j,{"schema","tifxyz","ct","field","mask","grid","sheet_step","level","turn","turn_end",
            "pitch_um","max_error_sheets","max_stretch","max_unobserved","diagnostic_maps",
            "cache_dir","online","max_cache_bytes"});
    check(j.at("schema").str()=="sprezzatura-surface-audit-v1","unknown schema");
    const auto max_missing=j.has("max_unobserved")?j.at("max_unobserved").size_value():0;
    check(!j.has("max_unobserved") || j.has("mask"),"support limit requires mask");
    const auto pitch=j.at("pitch_um").number(),limit=j.at("max_stretch").number();
    check(pitch>0 && limit>=1,"invalid pitch or stretch bound");
    const VolumeDefaults vol_defaults=parse_volume_defaults(j,recipe.parent_path());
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
    const auto product=pin("tifxyz");
    const VolumeOpenOptions vol_opt{.pin_local=true,.require_sha256_on_object=true,.forbidden_output=out};
    const auto open_vol=[&](const char* key,bool required) {
        VolumeSource vs=required
            ? VolumeSource::open_required(j,key,recipe.parent_path(),vol_defaults,vol_opt,test_transport)
            : VolumeSource::open_optional(j,key,recipe.parent_path(),vol_defaults,vol_opt,test_transport);
        if (!vs.empty()) {
            vs.check_no_output_overlap(out);
            hashes.emplace(key,Json(vs.digest()));
        }
        return vs;
    };
    const VolumeSource ct_vol=open_vol("ct",true);
    const VolumeSource field_vol=open_vol("field",true);
    const VolumeSource mask_vol=open_vol("mask",false);
    const auto grid=read_tifxyz(product);
    const auto meta=read_json(product/"meta.json");
    Projection projection(j,field_vol,mask_vol.empty()?nullptr:&mask_vol,vector3(meta.at("output_origin_xyz_um")));
    projection.field.prewarm(grid);
    if (projection.mask) projection.mask->prewarm(grid);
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
    Volume ct(ct_vol,{vector3(meta.at("ct_origin_xyz_um")),vector3(meta.at("ct_spacing_xyz_um"))});
    double max_depth=0;
    for (const auto& off:meta.at("depth_offsets_um").array()) max_depth=std::max(max_depth,std::abs(off.number()));
    ct.prewarm(grid,max_depth);
    if (projection.diagnostic) ct.cache_crop();
    auto coverage=check_ct(product,ct,grid,meta);
    for (const auto& [path,hash]:sources)
        check(artifact_hash(path)==hash,"source changed during audit");
    ct_vol.verify_pin();
    field_vol.verify_pin();
    mask_vol.verify_pin();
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
    Object remote_sources;
    if (ct_vol.is_remote()) remote_sources.emplace("ct",ct_vol.remote_receipt_json());
    if (field_vol.is_remote()) remote_sources.emplace("field",field_vol.remote_receipt_json());
    if (mask_vol.is_remote()) remote_sources.emplace("mask",mask_vol.remote_receipt_json());
    if (!remote_sources.empty()) result["remote_sources"]=Json(std::move(remote_sources));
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

} // namespace

std::string audit_surface(const Path& config,const Path& output) {
    return audit_surface_impl(config,output,nullptr);
}

namespace detail {
std::string audit_surface_with_transport(const Path& config,const Path& output,
                                         StatusBatchTransport transport) {
    return audit_surface_impl(config,output,&transport);
}
} // namespace detail

std::string audit_atlas_contacts(const Path& manifest_path) {
    const Path abs_manifest = fs::canonical(manifest_path);
    const Json m = read_json(abs_manifest);
    const auto& sheets = m.at("sheets").array();
    const Index height = m.at("grid_shape").array().at(0).size_value();
    const Index width = m.at("grid_shape").array().at(1).size_value();
    check(height > 0 && width > 0, "invalid atlas grid_shape");

    struct GlobalFace {
        std::array<Index, 3> gpix;
        std::array<Vec, 3> pts;
        Vec low, high;
        Index tile_id;
    };
    struct TileSummary {
        Vec low{1e300, 1e300, 1e300}, high{-1e300, -1e300, -1e300};
        Index first_face = 0, last_face = 0;
    };

    std::vector<GlobalFace> faces;
    std::vector<TileSummary> tile_boxes(sheets.size());
    for (Index tid = 0; tid < sheets.size(); ++tid) {
        const auto& s = sheets[tid];
        const Path dir = abs_manifest.parent_path() / s.at("tifxyz").str();
        if (s.has("sha256")) check(artifact_hash(dir) == s.at("sha256").str(), "atlas tile hash mismatch");
        const auto grid = read_tifxyz(dir);
        const Index r0 = s.at("row_range").array().at(0).size_value();
        const Index c0 = s.at("col_range").array().at(0).size_value();
        const Index rows = grid.mask.shape.at(0), cols = grid.mask.shape.at(1);
        check(r0 + rows <= height && c0 + cols <= width, "invalid atlas tile bounds");
        auto& tb = tile_boxes[tid];
        tb.first_face = faces.size();
        const auto& mask = grid.mask.data;
        auto add_tri = [&](Index a, Index b, Index c) {
            auto gp = [&](Index loc) { return (r0 + loc / cols) * width + (c0 + loc % cols); };
            GlobalFace gf{};
            gf.gpix = {gp(a), gp(b), gp(c)};
            gf.pts = {vertex(grid.xyz, a), vertex(grid.xyz, b), vertex(grid.xyz, c)};
            for (const auto& pt : gf.pts)
                for (Index d = 0; d < 3; ++d)
                    check(std::isfinite(pt[d]), "non-finite vertex in atlas contact audit");
            gf.low = gf.high = gf.pts[0];
            for (Index k = 1; k < 3; ++k) {
                for (Index d = 0; d < 3; ++d) {
                    gf.low[d] = std::min(gf.low[d], gf.pts[k][d]);
                    gf.high[d] = std::max(gf.high[d], gf.pts[k][d]);
                }
            }
            for (Index d = 0; d < 3; ++d) {
                tb.low[d] = std::min(tb.low[d], gf.low[d]);
                tb.high[d] = std::max(tb.high[d], gf.high[d]);
            }
            gf.tile_id = tid;
            faces.push_back(gf);
        };
        for (Index i = 0; i < mask.size(); ++i) {
            if (i < cols || !(i % cols)) continue;
            const Index a = i - cols - 1, b = i - cols, c = i, d = i - 1;
            if (mask[a] && mask[c]) {
                if (mask[b]) add_tri(a, b, c);
                if (mask[d]) add_tri(c, d, a);
            } else if (mask[b] && mask[d]) {
                if (mask[a]) add_tri(d, a, b);
                if (mask[c]) add_tri(b, c, d);
            }
        }
        tb.last_face = faces.size();
    }

    auto boxes_disjoint = [](const Vec& lo1, const Vec& hi1, const Vec& lo2, const Vec& hi2) {
        for (Index d = 0; d < 3; ++d)
            if (lo1[d] > hi2[d] || hi1[d] < lo2[d]) return true;
        return false;
    };

    // Exact separating-axis test (matching Contacts::separate) for cross-tile faces.
    auto separate_tri = [](const std::array<Vec, 3>& a, const std::array<Vec, 3>& b) {
        auto gap = [&](Vec axis) {
            int sign = 0;
            for (auto p : a) for (auto q : b) {
                const auto value = dot(axis, minus(p, q));
                double bound = 0;
                for (Index d = 0; d < 3; ++d)
                    bound += std::abs(axis[d]) * (std::abs(p[d]) + std::abs(q[d]));
                const double error = 64.0 * (std::numeric_limits<double>::epsilon() * bound +
                                             std::numeric_limits<double>::min());
                if (!std::isfinite(value) || !(std::abs(value) > error)) return false;
                if (!sign) sign = value > 0 ? 1 : -1;
                if (sign * value < 0) return false;
            }
            return true;
        };
        auto edges = [](const std::array<Vec, 3>& t) {
            return std::array<Vec, 3>{minus(t[1], t[0]), minus(t[2], t[1]), minus(t[0], t[2])};
        };
        const auto u = edges(a), v = edges(b);
        const auto n = cross(u[0], u[1]), m_v = cross(v[0], v[1]);
        if (gap(n) || gap(m_v)) return true;
        for (auto x : u) if (gap(cross(n, x))) return true;
        for (auto y : v) if (gap(cross(m_v, y))) return true;
        for (auto x : u) for (auto y : v) if (gap(cross(x, y))) return true;
        return false;
    };

    // Build per-tile spatial BVH over faces to keep cross-tile contact checks fast.
    struct Node { Vec low, high; Index lo, hi, left, right; };
    std::vector<std::vector<Node>> tile_bvhs(sheets.size());
    std::vector<std::vector<Index>> tile_order(sheets.size());
    constexpr Index kLeaf = 16;
    for (Index tid = 0; tid < sheets.size(); ++tid) {
        const auto& tb = tile_boxes[tid];
        if (tb.first_face == tb.last_face) continue;
        auto& ord = tile_order[tid];
        ord.resize(tb.last_face - tb.first_face);
        for (Index k = 0; k < ord.size(); ++k) ord[k] = tb.first_face + k;
        auto& nodes = tile_bvhs[tid];
        auto build = [&](auto& self, Index lo, Index hi) -> Index {
            const Index id = nodes.size();
            nodes.push_back({{1e300, 1e300, 1e300}, {-1e300, -1e300, -1e300}, lo, hi, 0, 0});
            Vec lo_b{1e300, 1e300, 1e300}, hi_b{-1e300, -1e300, -1e300};
            for (Index k = lo; k < hi; ++k) {
                const auto& f = faces[ord[k]];
                for (Index d = 0; d < 3; ++d) {
                    lo_b[d] = std::min(lo_b[d], f.low[d]);
                    hi_b[d] = std::max(hi_b[d], f.high[d]);
                }
            }
            nodes[id].low = lo_b;
            nodes[id].high = hi_b;
            if (hi - lo <= kLeaf) return id;
            Index axis = 0;
            for (Index d = 1; d < 3; ++d)
                if (hi_b[d] - lo_b[d] > hi_b[axis] - lo_b[axis]) axis = d;
            const Index mid = (lo + hi) / 2;
            std::nth_element(ord.begin() + static_cast<std::ptrdiff_t>(lo),
                             ord.begin() + static_cast<std::ptrdiff_t>(mid),
                             ord.begin() + static_cast<std::ptrdiff_t>(hi),
                             [&](Index a, Index b) {
                                 return (faces[a].low[axis] + faces[a].high[axis]) <
                                        (faces[b].low[axis] + faces[b].high[axis]);
                             });
            const Index lc = self(self, lo, mid);
            const Index rc = self(self, mid, hi);
            nodes[id].left = lc;
            nodes[id].right = rc;
            return id;
        };
        build(build, 0, ord.size());
    }

    Index cross_tile_pairs = 0, cross_tile_overlaps = 0;
    for (Index t1 = 0; t1 < sheets.size(); ++t1) {
        if (tile_bvhs[t1].empty()) continue;
        for (Index t2 = t1 + 1; t2 < sheets.size(); ++t2) {
            if (tile_bvhs[t2].empty()) continue;
            if (boxes_disjoint(tile_boxes[t1].low, tile_boxes[t1].high,
                               tile_boxes[t2].low, tile_boxes[t2].high)) continue;
            ++cross_tile_pairs;
            const auto& bvh2 = tile_bvhs[t2];
            const auto& ord2 = tile_order[t2];
            auto query = [&](auto& self, Index node_id, const GlobalFace& fa) -> void {
                const auto& nd = bvh2[node_id];
                if (boxes_disjoint(fa.low, fa.high, nd.low, nd.high)) return;
                if (nd.left == 0 && nd.right == 0) {
                    for (Index k = nd.lo; k < nd.hi; ++k) {
                        const auto& fb = faces[ord2[k]];
                        if (boxes_disjoint(fa.low, fa.high, fb.low, fb.high)) continue;
                        bool shared_vertex = false;
                        for (Index p1 : fa.gpix)
                            for (Index p2 : fb.gpix)
                                if (p1 == p2) shared_vertex = true;
                        if (shared_vertex) continue;
                        ++cross_tile_overlaps;
                        check(separate_tri(fa.pts, fb.pts),
                              "cross-tile triangle contact or uncertain separation");
                    }
                    return;
                }
                self(self, nd.left, fa);
                self(self, nd.right, fa);
            };
            for (Index fi = tile_boxes[t1].first_face; fi < tile_boxes[t1].last_face; ++fi) {
                const auto& fa = faces[fi];
                if (boxes_disjoint(fa.low, fa.high, tile_boxes[t2].low, tile_boxes[t2].high)) continue;
                query(query, 0, fa);
            }
        }
    }
    return Json(Object{
        {"schema", Json(std::string("sprezzatura-atlas-contacts-v1"))},
        {"status", Json(std::string("NUMERICAL_CHECKS_PASSED"))},
        {"tiles", num(sheets.size())},
        {"faces", num(faces.size())},
        {"overlapping_tile_pairs", num(cross_tile_pairs)},
        {"cross_tile_box_overlaps", num(cross_tile_overlaps)},
        {"physical_acceptance", Json(false)},
    }).dump();
}
} // namespace wf::flow
