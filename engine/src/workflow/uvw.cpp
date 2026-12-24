#include "wf/uvw.hpp"
#include "uvw_batch.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <numeric>
#include <set>
#include <zlib.h>
#include <dlfcn.h>
#include <openssl/evp.h>

struct sqlite3;

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using namespace transaction;
using Byte=unsigned char;
using Bytes=std::vector<Byte>;
using UV=std::array<double,2>;
using Object=Json::Object;
constexpr double missing=std::numeric_limits<double>::quiet_NaN();
constexpr const char* names[]={"valid","reference_domain","reference_ambiguous","invalid_field",
    "zero_gradient","unsupported_path","nonconvergence","roundtrip","sampled_jacobian",
    "invalid_target","coordinate_precision","reference_unresolved"};

template<std::integral T> Json num(T x) {return Json(Json::Number{std::to_string(x)});}
Json num(double x) {
    require(std::isfinite(x),"nonfinite UVW metric");
    char buf[64];
    return Json(Json::Number{std::string(buf,std::to_chars(buf,buf+64,x).ptr)});
}
Json str(const std::string& s) {return Json(s);}
Vec vec(const Json& j) {
    auto& a=j.array();
    require(a.size()==3,"expected XYZ vector");
    return {a[0].number(),a[1].number(),a[2].number()};
}
Geometry grid(const Json& j) {
    Geometry g{vec(j.at("origin_xyz")),vec(j.at("spacing_xyz"))};
    for (auto h:g.spacing) require(h>0,"invalid UVW spacing");
    return g;
}
Vec operator+(Vec a,Vec b) {for(int d=0;d<3;d++) a[d]+=b[d]; return a;}
Vec operator-(Vec a,Vec b) {for(int d=0;d<3;d++) a[d]-=b[d]; return a;}
Vec operator*(double x,Vec a) {for(double& v:a) v*=x; return a;}
double dot(Vec a,Vec b) {return std::inner_product(a.begin(),a.end(),b.begin(),0.0);}
double norm(Vec a) {return std::sqrt(dot(a,a));}
Vec cross(Vec a,Vec b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
struct Sample {
    double w=0;
    Vec g{};
    Vec velocity() const {return (1/dot(g,g))*g;}
};

// Cache a brick with a one-node halo. Every trilinear stencil fits in a
// single brick, including samples exactly on the final node.
class Volume {
    ArrayReader data;
    Path root;
    std::string separator=".";
    // A missing CT chunk invalidates only its own support. Decode errors in
    // present chunks are fatal. Field reads always require complete chunks.
    Array ct_crop(Shape lo,Shape hi) {
        auto& chunks=data.chunks();
        if(chunks.empty()) return data.crop(lo,hi);
        Shape dims;
        for(int d=0;d<3;d++) dims[d]=hi[d]-lo[d];
        Array block{{dims.begin(),dims.end()},std::vector<double>(dims[0]*dims[1]*dims[2],missing)};
        auto next=[&](auto x,int d){return std::min(hi[d],(x/chunks[d]+1)*chunks[d]);};
        for(auto z=lo[0];z<hi[0];z=next(z,0))
        for(auto y=lo[1];y<hi[1];y=next(y,1))
        for(auto x=lo[2];x<hi[2];x=next(x,2)) {
            auto key=std::to_string(z/chunks[0])+separator+std::to_string(y/chunks[1])+
                     separator+std::to_string(x/chunks[2]);
            if(!fs::exists(root/key)) {
                unavailable.insert(key);
                continue;
            }
            Shape end{next(z,0),next(y,1),next(x,2)};
            auto data_in=data.crop({z,y,x},end);
            std::size_t offset=0;
            for(auto iz=z;iz<end[0];iz++) for(auto iy=y;iy<end[1];iy++) {
                auto row=((iz-lo[0])*dims[1]+iy-lo[1])*dims[2]+x-lo[2];
                std::copy_n(data_in.data.data()+offset,end[2]-x,block.data.data()+row);
                offset+=end[2]-x;
            }
        }
        return block;
    }

    std::unique_ptr<ArrayReader> mask;
    Array brick,support;
    Shape start{};
public:
    std::set<std::string> unavailable;
    void reset_ct() {
        brick={};
        unavailable.clear();
    }
    Geometry geom;
    double h;
    Volume(const Path& path,Geometry g,const Path& valid={}):data(path),root(path),geom(g),
            h(*std::min_element(g.spacing.begin(),g.spacing.end())) {
        require(data.shape().size()==3,"expected ZYX volume");
        for(auto n:data.shape()) require(n>=2,"need two nodes per axis");
        if(!data.chunks().empty()) {
            auto meta=read_json(path/".zarray");
            if(meta.has("dimension_separator")) separator=meta.at("dimension_separator").str();
        }
        if(!valid.empty()) {
            mask=std::make_unique<ArrayReader>(valid);
            require(mask->shape()==data.shape(),"wrong UVW mask shape");
        }
    }
    bool sample(Vec point,Sample& out,bool ct=false) {
        Vec t;
        Shape cell;
        for(int d=0;d<3;d++) {
            auto n=data.shape()[2-d];
            double x=(point[d]-geom.origin[d])/geom.spacing[d];
            if(!(x>=0 && x<=n-1)) return false;
            cell[2-d]=std::min(std::size_t(x),n-2);
            t[d]=x-cell[2-d];
        }
        return evaluate(cell,t,out,ct);
    }
    bool evaluate(Shape cell,Vec t,Sample& out,bool ct=false) {
        Shape lo;
        for(int d=0;d<3;d++) lo[d]=cell[d]/32*32;
        if(brick.data.empty() || lo!=start) {
            Shape hi;
            for(int d=0;d<3;d++) hi[d]=std::min(lo[d]+33,data.shape()[d]);
            brick=ct?ct_crop(lo,hi):data.crop(lo,hi);
            if(mask) support=mask->crop(lo,hi);
            start=lo;
        }
        out={};
        for(int bits=0;bits<8;bits++) {
            std::size_t id=0;
            Vec f;
            for(int d=0;d<3;d++) {
                id=id*brick.shape[d]+cell[d]-start[d]+((bits>>(2-d))&1);
                f[d]=(bits>>d&1)?t[d]:1-t[d];
            }
            double weight=f[0]*f[1]*f[2];
            if(ct && weight==0) continue;
            double a=brick.data[id];
            if(!std::isfinite(a) || (mask && support.data[id]!=1)) return false;
            out.w+=weight*a;
            if(!ct) for(int d=0;d<3;d++)
                out.g[d]+=(bits>>d&1?1:-1)*f[(d+1)%3]*f[(d+2)%3]*a;
        }
        for(int d=0;d<3;d++) out.g[d]/=geom.spacing[d];
        return std::isfinite(out.w) && std::isfinite(dot(out.g,out.g));
    }
    // A trilinear function and each of its partial derivatives attain
    // their extrema at corners of the clipped cells, on either side of a seam.
    bool bounds(Vec p,double radius,Sample& low,Sample& high) {
        Vec a,b;
        Shape first,last;
        for(int d=0;d<3;d++) {
            double center=(p[d]-geom.origin[d])/geom.spacing[d],r=radius/geom.spacing[d];
            a[d]=center-r;
            b[d]=center+r;
            auto n=data.shape()[2-d];
            if(!(a[d]>=0 && b[d]<=n-1)) return false;
            first[d]=std::min(std::size_t(a[d]),n-2);
            last[d]=std::min(std::size_t(b[d]),n-2);
        }
        bool initial=true;
        for(auto x=first[0];x<=last[0];x++)
        for(auto y=first[1];y<=last[1];y++)
        for(auto z=first[2];z<=last[2];z++)
        for(unsigned bits=0;bits<8;bits++) {
            Shape index{x,y,z};
            Vec t;
            for(int d=0;d<3;d++) t[d]=std::clamp(((bits>>d&1)?b[d]:a[d])-index[d],0.,1.);
            Sample s;
            if(!evaluate({z,y,x},t,s)) return false;
            if(initial) low=high=s;
            initial=false;
            low.w=std::min(low.w,s.w);
            high.w=std::max(high.w,s.w);
            for(int d=0;d<3;d++) {
                low.g[d]=std::min(low.g[d],s.g[d]);
                high.g[d]=std::max(high.g[d],s.g[d]);
            }
        }
        return true;
    }
    bool swept(Vec a,Vec b) {
        for(int bits=1;bits<7;bits++) {
            Vec p=a;
            for(int d=0;d<3;d++) if(bits>>d&1) p[d]=b[d];
            Sample s;
            if(!sample(p,s)) return false;
        }
        return true;
    }
    // Integrate dx/dw = grad(w)/|grad(w)|² by midpoint step doubling.
    Byte move(Vec& p,double target,double tolerance=1e-12) {
        Sample s;
        if(!sample(p,s)) return 3;
        double scale=1, limit=.25*h;
        auto step=[&](Vec base,Vec at,double dw,Vec& result) {
            Sample t;
            if(!sample(at,t) || norm(t.g)<=1e-12/h) return false;
            result=base+dw*t.velocity();
            return true;
        };
        for(int i=0;i<=4096;i++) {
            double speed=norm(s.g), delta=target-s.w;
            if(speed<=1e-12/h) return 4;
            if(std::abs(delta)<=tolerance*h*speed) return 0;
            if(i==4096) return std::abs(delta)<=.05*h*speed?0:6;
            double dw=std::copysign(std::min(std::abs(delta),limit*speed*scale),delta);
            Vec mid=p+(.5*dw)*s.velocity(), quarter=p+(.25*dw)*s.velocity(),full,half,three,fine;
            Sample next;
            if(!step(p,mid,dw,full) || !step(p,quarter,.5*dw,half) ||
               !step(half,half,.25*dw,three) || !step(half,three,.5*dw,fine) ||
               !sample(fine,next)) return 5;
            double error=norm(fine-full)/3, displacement=0;
            for(auto q:{mid,quarter,half,three,fine}) displacement=std::max(displacement,norm(q-p));
            if(error>tolerance*h || displacement>limit*(1+1e-10)) {
                if((scale*=.5)<1e-8) return 6;
                continue;
            }
            if(!swept(p,fine)) return 5;
            p=fine;
            s=next;
            if(error<tolerance*h/8) scale=std::min(1.,2*scale);
        }
        return 6;
    }
};

struct Frame {Vec origin; double unit;};
struct Canvas {
    double u,v,pitch;
    std::size_t n;
    UV pixel(std::size_t i) const {return {u+pitch*(i%n),v-pitch*(i/n)};}
};

Mesh from_map(const Path& path,Frame frame) {
    const std::set<std::string> expected{"world","faces","display","uv","scientific",
                                          "source_vertex_ids","source_face_ids"};
    auto keys=npz_keys(path);
    require(std::set<std::string>(keys.begin(),keys.end())==expected,"invalid UVW map inventory");
    auto xyz=load_npz(path,"world"), uv=load_npz(path,"uv");
    auto faces=load_npz(path,"faces"), display=load_npz(path,"display");
    require(xyz.shape.size()==2 && xyz.shape[1]==3 && uv.shape.size()==2 &&
            uv.shape[0]==xyz.shape[0] && uv.shape[1]==2 &&
            faces.shape.size()==2 && faces.shape[1]==3 && display.shape.size()==1 &&
            display.shape[0]==faces.shape[0],"invalid UVW map arrays");
    auto integers=[](const Array& a) {
        return a.dtype.find_first_of("iu")!=std::string::npos;
    };
    require(integers(faces),"expected integer UVW face indices");
    for(const auto* key:{"source_vertex_ids","source_face_ids","scientific"}) {
        auto a=load_npz(path,key);
        auto size=std::string_view(key)=="source_vertex_ids"?xyz.shape[0]:faces.shape[0];
        require(a.shape.size()==1 && a.shape[0]==size,"invalid UVW source inventory");
        if(std::string_view(key)!="scientific") {
            require(integers(a),"expected integer source indices");
            for(double x:a.data) require(x>=0,"negative source index");
        }
    }
    Mesh mesh;
    for(std::size_t i=0;i<xyz.shape[0];i++) {
        Vec v;
        for(int d=0;d<3;d++) v[d]=frame.origin[d]+frame.unit*xyz.data[3*i+d];
        mesh.vertices.push_back(v);
        mesh.uv.push_back({frame.unit*uv.data[2*i],frame.unit*uv.data[2*i+1]});
    }
    for(std::size_t i=0;i<faces.shape[0];i++) {
        Shape f;
        for(int j=0;j<3;j++) {
            double x=faces.data[3*i+j];
            require(x>=0 && x<mesh.vertices.size() && std::trunc(x)==x,"invalid UVW face");
            f[j]=std::size_t(x);
        }
        require(display.data[i]==0 || display.data[i]==1,"invalid UVW display mask");
        if(display.data[i]) mesh.faces.push_back(f);
    }
    return mesh;
}
struct Pixel {
    Vec base{},xyz{},encoded{};
    double residual=0,roundtrip=0,rounding=0;
    Byte cause=1;
};
Vec normal(const Mesh& m,Shape f) {
    return cross(m.vertices[f[1]]-m.vertices[f[0]],m.vertices[f[2]]-m.vertices[f[0]]);
}
UV diff(UV a,UV b) {return {a[0]-b[0],a[1]-b[1]};}
double det(UV a,UV b) {return a[0]*b[1]-a[1]*b[0];}
double length(UV a) {return std::hypot(a[0],a[1]);}

bool usable(const Mesh& m,Shape f) {
    auto a=diff(m.uv[f[1]],m.uv[f[0]]),b=diff(m.uv[f[2]],m.uv[f[0]]);
    return norm(normal(m,f))>1e-20 && std::abs(det(a,b))>1e-12*length(a)*length(b);
}

// Median-split AABB tree for the inverse. Distant UV islands can lie next
// to the current point in XYZ. A triangle adjacency walk would miss them.
struct Index {
    struct Node {Vec lo,hi; std::size_t first,last,left=0,right=0;};
    std::vector<Node> tree;
    const Mesh& m;
    std::vector<Shape> faces;

    explicit Index(const Mesh& mesh):m(mesh) {
        require(m.uv.size()==m.vertices.size(),"reference needs per-vertex UV");
        for(auto v:m.vertices) require(std::isfinite(norm(v)),"invalid XYZ");
        for(auto uv:m.uv) require(std::isfinite(length(uv)),"invalid UV");
        for(auto f:m.faces) if(usable(m,f)) faces.push_back(f);
        require(!faces.empty(),"no usable reference faces");
        build(0,faces.size());
    }
    std::size_t build(std::size_t l,std::size_t r) {
        auto id=tree.size();
        Vec lo=m.vertices[faces[l][0]],hi=lo;
        for(auto i=l;i<r;i++) for(auto v:faces[i]) for(int d=0;d<3;d++) {
            lo[d]=std::min(lo[d],m.vertices[v][d]);
            hi[d]=std::max(hi[d],m.vertices[v][d]);
        }
        tree.push_back({lo,hi,l,r});
        if(r-l>8) {
            auto extent=hi-lo;
            auto d=std::max_element(extent.begin(),extent.end())-extent.begin();
            auto center=[&](Shape f){return m.vertices[f[0]][d]+m.vertices[f[1]][d]+m.vertices[f[2]][d];};
            auto mid=(l+r)/2;
            std::nth_element(faces.begin()+l,faces.begin()+mid,faces.begin()+r,
                             [&](Shape a,Shape b){return center(a)<center(b);});
            tree[id].left=build(l,mid);
            tree[id].right=build(mid,r);
        }
        return id;
    }
    void find(Vec p,double r,std::vector<Shape>& hits,std::size_t id=0) const {
        const auto& n=tree[id];
        for(int d=0;d<3;d++) if(n.lo[d]>p[d]+r || n.hi[d]<p[d]-r) return;
        if(n.left) {
            find(p,r,hits,n.left);
            find(p,r,hits,n.right);
        } else for(auto i=n.first;i<n.last && hits.size()<=4096;i++) {
            auto f=faces[i];
            bool near=true;
            for(int d=0;d<3;d++) {
                double a=m.vertices[f[0]][d],b=m.vertices[f[1]][d],c=m.vertices[f[2]][d];
                near &= std::min({a,b,c})<=p[d]+r && std::max({a,b,c})>=p[d]-r;
            }
            if(near) hits.push_back(f);
        }
    }
};

struct Inverse {
    const Index& index;
    Volume& field;
    Vec base;
    UV uv;
    double radius=.25*field.h, epsilon=1e-9*field.h;
    bool found=false;
    unsigned work=0;
    bool discover=false;

    Byte inspect(Shape f,Vec p) {
        if(norm(p-base)>radius+epsilon) return 0;
        const auto& m=index.m;
        auto a=m.vertices[f[0]],b=m.vertices[f[1]]-a,c=m.vertices[f[2]]-a,n=cross(b,c);
        double s=dot(cross(p-a,c),n)/dot(n,n),t=dot(cross(b,p-a),n)/dot(n,n);
        double tol=4*epsilon*std::max({1.,norm(b)/norm(n),norm(c)/norm(n)});
        if(std::min({s,t,1-s-t}) < -tol) return 0;
        UV q;
        for(int d=0;d<2;d++)
            q[d]=(1-s-t)*m.uv[f[0]][d]+s*m.uv[f[1]][d]+t*m.uv[f[2]][d];
        if(discover && !found) uv=q;
        if(!(length(diff(uv,q))<=1e-6)) return 2;
        found=true;
        return 0;
    }

    // Bound displacement by |delta W|/min |grad W|. Only bisect a plane
    // root when its derivative has a strict sign throughout that enclosure.
    Byte interval(Vec p,double a,Vec q,double b,const std::vector<Shape>& faces,int depth) {
        if(depth>24 || ++work>16384) return 11;
        Sample s,lo,hi;
        if(!field.sample(p,s) || norm(s.g)<=1e-12/field.h) return 11;
        double r=1.25*std::abs(a-b)/norm(s.g)+4*epsilon;
        std::vector<Shape> split;
        bool enclosed=r<=radius && field.bounds(p,r,lo,hi);
        Vec minimum{};
        if(enclosed) {
            for(int d=0;d<3;d++) minimum[d]=std::max({0.,lo.g[d],-hi.g[d]});
            enclosed=norm(minimum)>1e-12/field.h &&
                     std::abs(a-b)/norm(minimum)+4*epsilon<=r;
        }
        if(!enclosed) split=faces;
        else for(auto f:faces) {
            auto n=normal(index.m,f);
            n=(1/norm(n))*n;
            auto origin=index.m.vertices[f[0]];
            double left=dot(p-origin,n),right=dot(q-origin,n);
            if(std::abs(left)>r+epsilon) continue;
            double low=0,high=0;
            for(int d=0;d<3;d++) {
                low+=std::min(n[d]*lo.g[d],n[d]*hi.g[d]);
                high+=std::max(n[d]*lo.g[d],n[d]*hi.g[d]);
            }
            double threshold=1e-12+1e-8*norm(hi.g-lo.g);
            if(low<=threshold && high>=-threshold) {split.push_back(f);continue;}
            if(std::min(left,right)>epsilon || std::max(left,right)<-epsilon) continue;
            Vec hit=std::abs(left)<std::abs(right)?p:q;
            if(left*right<0 && std::abs(dot(hit-origin,n))>epsilon*.01) {
                double l=a,u=b;
                for(int i=0;i<50;i++) {
                    double w=std::midpoint(l,u);
                    hit=p;
                    if(field.move(hit,w)) return 11;
                    double distance=dot(hit-origin,n);
                    if(std::abs(distance)<epsilon*.01) break;
                    if(distance*left>0) l=w;
                    else u=w;
                }
                if(std::abs(dot(hit-origin,n))>epsilon) return 11;
            }
            if(auto code=inspect(f,hit)) return code;
        }
        if(!split.empty()) {
            Vec mid=p;
            double w=std::midpoint(a,b);
            if(w==a || w==b || field.move(mid,w)) return 11;
            if(auto code=interval(p,a,mid,w,split,depth+1)) return code;
            return interval(mid,w,q,b,split,depth+1);
        }
        return 0;
    }
    Byte verify() {
        std::vector<Shape> faces;
        index.find(base,radius+epsilon,faces);
        Sample lo,hi,s;
        if(faces.size()>4096 || !field.bounds(base,radius,lo,hi) ||
           !field.sample(base,s)) return 11;
        for(double w:{lo.w,hi.w}) {
            Vec q=base;
            if(field.move(q,w)) return 11;
            if(auto code=interval(base,s.w,q,w,faces,0)) return code;
        }
        return found?0:1;
    }
};

Byte align_reference(Pixel& px,const Index& index,Volume& field,UV uv,double w,Vec n) {
    Sample s;
    auto q=px.base;
    if(!field.sample(q,s) || norm(s.g)<=1e-12/field.h ||
       std::abs(s.w-w)>.25*field.h*norm(s.g) ||
       std::abs(dot(n,s.g))<=1e-8*norm(n)*norm(s.g) ||
       field.move(q,w,1e-10) || norm(q-px.base)>.25*field.h) return 1;
    px.base=q;
    return Inverse{index,field,q,uv}.verify();
}

struct Paused {};
void check_stop(const Path& out) {if(fs::exists(out/"STOP")) throw Paused{};}

std::vector<Pixel> raster(const Index& index,Volume& field,Canvas canvas,double w,const Path& out) {
    const auto& m=index.m;
    auto n=canvas.n;
    std::vector<Pixel> pixels(n*n);
    std::vector<Vec> normals(n*n);
    for(auto f:index.faces) {
        auto o=m.uv[f[0]],a=diff(m.uv[f[1]],o),b=diff(m.uv[f[2]],o);
        auto bounds=[&](int d) {
            auto loc=[&](std::size_t v) {
                double x=d==0?m.uv[v][0]-canvas.u:canvas.v-m.uv[v][1];
                return std::size_t(std::clamp(x/canvas.pitch,0.,double(n-1)));
            };
            auto x=loc(f[0]),y=loc(f[1]),z=loc(f[2]);
            auto first=std::min({x,y,z});
            return std::pair{first?first-1:0,std::min(n,std::max({x,y,z})+2)};
        };
        auto [x0,x1]=bounds(0);
        auto [y0,y1]=bounds(1);
        for(auto y=y0;y<y1;y++) for(auto x=x0;x<x1;x++) {
            auto i=y*n+x;
            UV delta=diff(canvas.pixel(i),o);
            double s=det(delta,b)/det(a,b),t=det(a,delta)/det(a,b);
            if(!(std::min({s,t,1-s-t})>=-1e-9)) continue;
            Vec q=(1-s-t)*m.vertices[f[0]]+s*m.vertices[f[1]]+t*m.vertices[f[2]];
            auto& px=pixels[i];
            if(px.cause==1) {
                px.base=q;
                normals[i]=normal(m,f);
                px.cause=0;
            } else if(norm(q-px.base)>=1e-7) px.cause=2;
        }
    }
    for(std::size_t i=0;i<n*n;i++) {
        if(i%256==0) check_stop(out);
        auto& px=pixels[i];
        if(px.cause) continue;
        px.cause=align_reference(px,index,field,canvas.pixel(i),w,normals[i]);
    }
    return pixels;
}

Byte transport(Pixel& px,const Index& index,Volume& field,UV uv,double reference,double w,Frame frame) {
    auto q=px.base;
    if(auto code=field.move(q,w)) return code;
    for(int d=0;d<3;d++) px.encoded[d]=(q[d]-frame.origin[d])/frame.unit;
    px.xyz=frame.origin+frame.unit*px.encoded;
    px.rounding=norm(px.xyz-q);
    Sample s;
    if(!field.sample(px.xyz,s) || norm(s.g)<=1e-12/field.h) return 10;
    px.residual=std::abs(s.w-w)/norm(s.g);
    if(px.rounding>.01*field.h || px.residual>.05*field.h) return 10;
    auto back=px.xyz;
    if(field.move(back,reference)) return 7;
    px.roundtrip=norm(back-px.base);
    if(px.roundtrip>.25*field.h) return 7;
    if(back!=px.base && Inverse{index,field,back,uv}.verify()) return 10;
    return 0;
}

Json cells(std::vector<Pixel>& pixels,Canvas canvas,Volume& field,Bytes& valid) {
    auto n=canvas.n;
    Bytes bad(n*n);
    double min_jac=INFINITY,min_ratio=INFINITY,max_ratio=0;
    std::size_t count=0,failed=0;
    for(std::size_t y=0;y<n-1;y++) for(std::size_t x=0;x<n-1;x++) {
        auto i=y*n+x;
        auto corners={i,i+1,i+n,i+n+1};
        if(std::any_of(corners.begin(),corners.end(),[&](auto j){return pixels[j].cause;})) continue;
        count++;
        auto areas=[&](Vec Pixel::*member) {
            Vec a=pixels[i].*member,b=pixels[i+1].*member,
                c=pixels[i+n].*member,d=pixels[i+n+1].*member;
            return std::array{cross(b-a,a-c),cross(d-c,b-d)};
        };
        auto ref=areas(&Pixel::base),target=areas(&Pixel::xyz);
        Sample a,b;
        require(field.sample(pixels[i].base,a) && field.sample(pixels[i].xyz,b),
                "UVW support changed");
        double jac[2],ratio[2];
        bool ok=true;
        for(int t=0;t<2;t++) {
            double expected=dot(ref[t],a.velocity());
            jac[t]=dot(target[t],b.velocity());
            ratio[t]=norm(target[t])/std::max(norm(ref[t]),1e-30);
            ok &= std::isfinite(jac[t]) && jac[t]*expected>0 && std::abs(jac[t])>1e-8*std::abs(expected);
        }
        if(!ok) {
            failed++;
            for(auto j:corners) bad[j]=1;
        } else {
            valid[y*(n-1)+x]=255;
            for(int t=0;t<2;t++) {
                min_jac=std::min(min_jac,std::abs(jac[t]));
                min_ratio=std::min(min_ratio,ratio[t]);
                max_ratio=std::max(max_ratio,ratio[t]);
            }
        }
    }
    for(std::size_t i=0;i<n*n;i++) if(bad[i]) pixels[i].cause=8;
    for(std::size_t y=0;y<n-1;y++) for(std::size_t x=0;x<n-1;x++) {
        auto i=y*n+x;
        if(bad[i] || bad[i+1] || bad[i+n] || bad[i+n+1]) valid[y*(n-1)+x]=0;
    }
    return Json(Object{{"sampled_cells",num(count)},{"rejected_cells",num(failed)},
        {"min_abs_jacobian_um_per_w",count>failed?num(min_jac/canvas.pitch/canvas.pitch):Json()},
        {"area_ratio_min",count>failed?num(min_ratio):Json()},
        {"area_ratio_max",count>failed?num(max_ratio):Json()},
        {"scope",str("two triangles per raster cell and sampled ODE W derivative")}});
}

void write_bytes(const Path& p,const Bytes& data) {
    std::ofstream out(p,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<const char*>(data.data()),data.size());
    out.close();
    std::ifstream in(p,std::ios::binary);
    Bytes copy(data.size());
    in.read(reinterpret_cast<char*>(copy.data()),copy.size());
    require(in && copy==data && in.peek()==EOF,"UVW product readback differs");
}

// Use one uncompressed IEEE binary64 strip. The float32 tiled renderer
// would round the coordinates after inverse validation.
void tiff(const Path& path,std::size_t n,const std::vector<Pixel>& pixels,int axis) {
    static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
    Bytes bytes{'I','I',42,0,8,0,0,0,10,0};
    auto put=[&](uint64_t x,int len=4){for(int i=0;i<len;i++) bytes.push_back(Byte(x>>(8*i)));};
    auto tag=[&](unsigned id,unsigned type,unsigned val) {
        put(id,2); put(type,2); put(1); put(val);
    };
    tag(256,4,n); tag(257,4,n); tag(258,3,64); tag(259,3,1); tag(262,3,1);
    tag(273,4,136); tag(277,3,1); tag(278,4,n); tag(279,4,n*n*8); tag(339,3,3);
    put(0); put(0,2);
    for(const auto& px:pixels) put(std::bit_cast<uint64_t>(px.cause?missing:px.encoded[axis]),8);
    write_bytes(path,bytes);
}

// Fixed profile: one 8-bit grayscale channel, no filters, one IDAT chunk.
void png(const Path& path,std::size_t n,const Bytes& data) {
    Bytes bytes{137,80,78,71,13,10,26,10};
    auto be=[](Bytes& b,unsigned x){for(int i=3;i>=0;i--) b.push_back(Byte(x>>(8*i)));};
    auto chunk=[&](const char* name,const Bytes& payload) {
        be(bytes,payload.size());
        auto start=bytes.size();
        bytes.insert(bytes.end(),name,name+4);
        bytes.insert(bytes.end(),payload.begin(),payload.end());
        be(bytes,crc32(0,bytes.data()+start,bytes.size()-start));
    };
    Bytes header;
    be(header,n); be(header,n);
    header.push_back(8);
    header.resize(13);
    chunk("IHDR",header);
    Bytes raw(n*(n+1));
    for(std::size_t y=0;y<n;y++) std::copy_n(data.data()+y*n,n,raw.data()+y*(n+1)+1);
    uLongf size=compressBound(raw.size());
    Bytes payload(size);
    require(compress2(payload.data(),&size,raw.data(),raw.size(),6)==Z_OK,"UVW PNG compression failed");
    payload.resize(size);
    chunk("IDAT",payload);
    chunk("IEND",{});
    write_bytes(path,bytes);
}
void intersect(const Path& path,std::size_t n,Bytes& common) {
    uLongf size=n*(n+1);
    auto length=fs::file_size(path);
    require(length>57 && length<=57+compressBound(size),"invalid UVW mask length");
    Bytes raw(size),encoded(length-57);
    std::ifstream in(path,std::ios::binary);
    in.seekg(41);
    in.read(reinterpret_cast<char*>(encoded.data()),encoded.size());
    require(in && uncompress(raw.data(),&size,encoded.data(),encoded.size())==Z_OK &&
            size==raw.size(),"invalid UVW mask");
    for(std::size_t i=0;i<common.size();i++) common[i]&=raw[i+i/n+1];
}

const std::set<std::string> products={"quality.json","geometry-mask.png","ct-mask.png",
    "image.png","cell-mask.png","cause-mask.png","tifxyz/x.tif","tifxyz/y.tif",
    "tifxyz/z.tif","tifxyz/meta.json","tifxyz/valid-mask.png"};

Json inventory(const Path& dir) {
    Object files;
    require(fs::is_directory(fs::symlink_status(dir)),"invalid UVW level directory");
    for(auto& entry:fs::recursive_directory_iterator(dir)) {
        auto name=entry.path().lexically_relative(dir).generic_string();
        require(!entry.is_symlink(),"symlink in UVW level");
        if(name=="tifxyz" && entry.is_directory()) continue;
        require(entry.is_regular_file(),"non-file UVW product");
        if(name=="LEVEL.json") continue;
        require(products.contains(name),"unexpected UVW product");
        files[name]=str(file_hash(entry.path()));
    }
    require(files.size()==products.size(),"incomplete UVW level");
    return Json(files);
}

Json render(const Path& dir,const Index& index,Canvas canvas,Volume& field,Volume& ct,Frame frame,
            double reference,double w,const std::vector<Pixel>& base,const Json& metadata,
            const std::string& identity) {
    ct.reset_ct();
    auto pixels=base;
    auto n=canvas.n,total=n*n;
    std::size_t supported=0;
    for(std::size_t i=0;i<total;i++) {
        if(i%256==0) check_stop(dir.parent_path());
        auto& px=pixels[i];
        if(px.cause) continue;
        supported++;
        px.cause=transport(px,index,field,canvas.pixel(i),reference,w,frame);
    }
    Bytes geom(total),ctmask(total),image(total),cause(total),cell((n-1)*(n-1));
    auto jac=cells(pixels,canvas,field,cell);
    double residual=0,roundtrip=0,rounding=0;
    std::size_t g=0,c=0;
    for(std::size_t i=0;i<total;i++) {
        const auto& px=pixels[i];
        cause[i]=px.cause;
        if(px.cause) continue;
        geom[i]=255;
        g++;
        residual=std::max(residual,px.residual);
        roundtrip=std::max(roundtrip,px.roundtrip);
        rounding=std::max(rounding,px.rounding);
        Sample s;
        if(ct.sample(px.xyz,s,true) && std::abs(s.w)<=std::numeric_limits<float>::max()) {
            // The Original CT sampler returns binary32 intensities. Preserve
            // its ties-to-even result when mapping these values to bytes.
            double intensity=static_cast<float>(s.w);
            ctmask[i]=255;
            image[i]=Byte(std::clamp(std::nearbyint(intensity*255/180),0.,255.));
            c++;
        }
    }
    auto tif=dir/"tifxyz";
    fs::create_directory(tif);
    for(int d=0;d<3;d++) tiff(tif/(std::string(1,"xyz"[d])+".tif"),n,pixels,d);
    png(dir/"image.png",n,image);
    png(dir/"geometry-mask.png",n,geom);
    png(dir/"ct-mask.png",n,ctmask);
    png(dir/"cause-mask.png",n,cause);
    png(dir/"cell-mask.png",n-1,cell);
    png(tif/"valid-mask.png",n,geom);
    Object counts,codes;
    for(std::size_t i=0;i<std::size(names);i++) {
        counts[names[i]]=num(std::count(cause.begin(),cause.end(),i));
        codes[names[i]]=num(i);
    }
    Json meta(Object{{"schema",str("aligned-uvw-tifxyz-v2")},{"coordinate_dtype",str("float64")},
        {"w",num(w)},{"coordinate_units",str("output-frame voxels")},
        {"output_frame",metadata.at("output_frame")},{"canvas",metadata.at("canvas")},
        {"row_direction",str("decreasing V")},{"invalid_coordinates",str("NaN")},
        {"validity_mask",str("valid-mask.png")},{"mask_values",Json(Object{{"invalid",num(0)},{"valid",num(255)}})},
        {"ct_validity",str("../ct-mask.png")},{"cell_validity",str("../cell-mask.png")},
        {"causes",Json(codes)},{"reference",metadata.at("map_sha256")},{"identity_sha256",str(identity)},
        {"geometry_includes_ct_missing",Json(true)},{"physical_acceptance",Json(false)},
        {"global_invertibility_proven",Json(false)}});
    save_json(tif/"meta.json",meta.dump());
    Json quality(Object{{"w",num(w)},{"canvas_pixels",num(total)},{"geometry_pixels",num(g)},
        {"ct_pixels",num(c)},{"reference_valid_pixels",num(supported)},
        {"reference_excluded_pixels",num(total-supported)},
        {"geometry_fraction_canvas",num(double(g)/total)},{"ct_fraction_canvas",num(double(c)/total)},
        {"geometry_fraction_reference",num(supported?double(g)/supported:0)},
        {"causes",Json(counts)},{"sampled_jacobian",jac},
        {"normal_residual_max_um",g?num(residual):Json()},{"roundtrip_max_um",g?num(roundtrip):Json()},
        {"coordinate_rounding_max_um",g?num(rounding):Json()},{"physical_acceptance",Json(false)},
        {"global_invertibility_proven",Json(false)}});
    save_json(dir/"quality.json",quality.dump());
    Json::List missing_ct;
    for(const auto& key:ct.unavailable) missing_ct.push_back(str(key));
    return Json(Object{{"w",num(w)},{"identity_sha256",str(identity)},{"files",inventory(dir)},
                       {"quality",quality},{"unavailable_ct_chunks",Json(missing_ct)}});
}

void keys(const Json& j,const std::set<std::string>& allowed) {
    for(const auto& [name,value]:j.object()) require(allowed.contains(name),"unknown UVW option");
}
// Read the Original ledger without a Python or SQLite build dependency.
// Accept checkpointed databases only. A WAL could hide a later receipt.
void validate_ledger(const Path& db,const Json& hashes) {
    for(const auto* suffix:{"-wal","-shm","-journal"})
        require(!fs::exists(db.string()+suffix),"checkpoint the Original ledger first");
#ifdef __APPLE__
    constexpr auto name="/usr/lib/libsqlite3.dylib";
#else
    constexpr auto name="libsqlite3.so.0";
#endif
    auto close_library=[](void* p){::dlclose(p);};
    std::unique_ptr<void,decltype(close_library)> library(::dlopen(name,RTLD_LOCAL|RTLD_NOW),close_library);
    require(library!=nullptr,"SQLite 3 required for Original import");
    using Callback=int(*)(void*,int,char**,char**);
    auto open=reinterpret_cast<int(*)(const char*,sqlite3**,int,const char*)>(
        ::dlsym(library.get(),"sqlite3_open_v2"));
    auto close=reinterpret_cast<int(*)(sqlite3*)>(::dlsym(library.get(),"sqlite3_close_v2"));
    auto exec=reinterpret_cast<int(*)(sqlite3*,const char*,Callback,void*,char**)>(
        ::dlsym(library.get(),"sqlite3_exec"));
    require(open && close && exec,"missing SQLite 3 ABI");
    sqlite3* raw=nullptr;
    auto status=open(db.c_str(),&raw,1,nullptr); // SQLITE_OPEN_READONLY
    std::unique_ptr<sqlite3,decltype(close)> owner(raw,close);
    require(status==0 && raw,"cannot read Original ledger");
    Object rows;
    auto collect=[](void* context,int n,char** data,char**) noexcept {
        if(n!=2 || !data[0] || !data[1]) return 1;
        try {
            auto& map=*static_cast<Object*>(context);
            return map.size()<100000 && map.emplace(data[0],str(data[1])).second?0:1;
        } catch(...) {return 1;}
    };
    require(exec(raw,"PRAGMA trusted_schema=OFF; SELECT name,receipt_sha FROM levels",
                 collect,&rows,nullptr)==0 && Json(rows).dump()==hashes.dump(),
            "Original ledger differs from receipt");
}

std::string digest(const Json& value) {
    auto text=value.dump();
    unsigned char hash[32];
    require(EVP_Digest(text.data(),text.size(),hash,nullptr,EVP_sha256(),nullptr)==1,
            "cannot hash CT metadata");
    std::string hex;
    for(auto b:hash) {
        constexpr auto chars="0123456789abcdef";
        hex+=chars[b>>4];
        hex+=chars[b&15];
    }
    return hex;
}

Json import_original(const Json& request,const Path& base,std::map<Path,std::string>& inputs) {
    const auto& ref=request.at("reference");
    keys(ref,{"original"});
    const auto& name=ref.at("original").str();
    require(!name.empty() && name.find('\0')==std::string::npos,"invalid Original path");
    Path path=base/name;
    require(!fs::is_symlink(path),"symlink Original reference");
    auto dir=fs::canonical(path);
    auto original=dir.parent_path()/"ORIGINAL.json",db=dir.parent_path()/"publications.sqlite";
    inputs[db]=file_hash(db);
    inputs[original]=file_hash(original);
    inputs[dir]=artifact_hash(dir);
    auto ledger=read_json(original).at("level_receipt_sha256");
    validate_ledger(db,ledger);
    auto receipt=dir/"LEVEL.json";
    require(ledger.at(dir.filename().string()).str()==file_hash(receipt),"Original level changed");
    auto record=read_json(receipt);
    Object products;
    for(auto& entry:fs::recursive_directory_iterator(dir)) {
        if(entry.is_directory() || entry.path()==receipt) continue;
        products[entry.path().lexically_relative(dir).generic_string()]=str(file_hash(entry.path()));
    }
    require(Json(products).dump()==record.at("files").dump(),"Original inventory changed");
    const auto& id=record.at("identity");
    auto frame=id.at("settings").at("output_frame");
    auto unit=frame.at("voxel_um").number();
    const auto& canvas=record.at("rendering").at("canvas");
    auto w=canvas.at("width").size_value(),h=canvas.at("height").size_value();
    require(w>=2 && w<=4096 && h>=2 && h<=4096,"invalid Original canvas");
    auto normalized=request.object();
    require(!request.has("output_frame") || request.at("output_frame").dump()==frame.dump(),
            "Original output frame mismatch");
    normalized["output_frame"]=frame;
    normalized["reference"]=Json(Object{{"map",str((dir/"map.npz").string())},
        {"map_sha256",record.at("files").at("map.npz")},{"w",id.at("level")},
        {"u0_um",num(canvas.at("u0").number()*unit)},{"v_top_um",num(canvas.at("v_top").number()*unit)},
        {"span_um",num((std::max(w,h)-1)*canvas.at("pitch").number()*unit)}});
    return Json(normalized);
}

std::string ct_metadata(const Path& source,const Path& path) {
    const auto attrs=source/".zattrs";
    return digest(Json(Json::List{fs::exists(attrs)?read_json(attrs):Json{},read_json(path/".zarray")}));
}

void validate_ct(const Json& identity,const Path& source,const Path& path,Geometry geom,std::map<Path,std::string>& inputs) {
    auto level=identity.at("level").size_value();
    auto expected=source/std::to_string(level);
    if(level==0 && !fs::exists(expected/".zarray")) expected=source;
    require(path==expected && vec(identity.at("origin_xyz"))==geom.origin &&
            vec(identity.at("spacing_xyz"))==geom.spacing,"CT differs from Original reference");
    auto shape=array_shape(path);
    auto& dims=identity.at("shape").array();
    require(shape.size()==dims.size(),"invalid Original CT dimensions");
    for(std::size_t d=0;d<shape.size();d++)
        require(shape[d]==dims[d].size_value(),"Original CT dimensions changed");
    auto attrs=source/".zattrs";
    if(fs::exists(attrs)) inputs[attrs]=file_hash(attrs);
    require(ct_metadata(source,path)==identity.at("metadata_sha256").str(),
            "Original CT metadata changed");
}

void commit(const Path& path,const Json& j,bool existing=false) {
    Staging tmp(path.parent_path());
    auto p=tmp.path()/"record";
    save_json(p,j.dump());
    if(fs::exists(path)) {
        require(file_hash(p)==file_hash(path),"UVW receipt changed");
        return;
    }
    require(!existing,"missing UVW receipt");
    fs::create_hard_link(p,path);
    sync_path(path.parent_path());
}

bool inside(Path path,const Path& parent) {
    for(;;) {
        if(path==parent) return true;
        if(path==path.root_path()) return false;
        path=path.parent_path();
    }
}

std::string level_name(std::size_t i) {
    return "level-"+std::to_string(10000+i).substr(1);
}
} // namespace

// The inverse uses the same enclosed trajectory as export_uvw. Recover its
// first UV hit, then reject any independent branch before forward replay.
std::vector<uvw_detail::Result> uvw_detail::resolve(
        const Path& source,const Path& mask,Geometry geometry,const Mesh& mesh,
        double reference,UV band,bool inverse,std::span<const Vec> points) {
    Volume field(source,geometry,mask);
    Index index(mesh);
    std::vector<Result> results(points.size());
    std::vector<Vec> uvw(points.begin(),points.end());
    std::vector<std::size_t> active;
    std::vector<Pixel> pixels(points.size());
    for(std::size_t i=0;i<points.size();++i) {
        auto& row=results[i];
        if(inverse) {
            Sample s;
            if(!field.sample(points[i],s)) {row.cause=names[3];continue;}
            uvw[i][2]=s.w;
        }
        if(uvw[i][2]<band[0] || uvw[i][2]>band[1]) {row.cause=names[9];continue;}
        if(inverse) {
            Vec base=points[i];
            if(auto code=field.move(base,reference)) {row.cause=names[code];continue;}
            Inverse search{index,field,base,{}};
            search.discover=true;
            if(auto code=search.verify()) {row.cause=names[code];continue;}
            uvw[i]={search.uv[0],search.uv[1],uvw[i][2]};
        }
        active.push_back(i);
    }

    // Visit faces in source order. A point on a shared edge keeps the
    // lowest face ID. Overlapping UV with different XYZ is ambiguous.
    auto u=[&](std::size_t i){return uvw[i][0];};
    std::ranges::sort(active,{},u);
    for(std::size_t id=0;id<mesh.faces.size() && !active.empty();++id) {
        auto f=mesh.faces[id];
        if(!usable(mesh,f)) continue;
        auto o=mesh.uv[f[0]],a=diff(mesh.uv[f[1]],o),b=diff(mesh.uv[f[2]],o);
        double lo=std::min({o[0],mesh.uv[f[1]][0],mesh.uv[f[2]][0]});
        double hi=std::max({o[0],mesh.uv[f[1]][0],mesh.uv[f[2]][0]});
        double pad=2e-9*(hi-lo);
        auto it=std::ranges::lower_bound(active,lo-pad,{},u);
        for(;it!=active.end() && u(*it)<=hi+pad;++it) {
            auto i=*it;
            auto& px=pixels[i];
            auto delta=diff({uvw[i][0],uvw[i][1]},o);
            double s=det(delta,b)/det(a,b),t=det(a,delta)/det(a,b);
            if(!(std::min({s,t,1-s-t})>=-1e-9)) continue;
            Vec q=(1-s-t)*mesh.vertices[f[0]]+s*mesh.vertices[f[1]]+t*mesh.vertices[f[2]];
            if(px.cause==1) {
                px.cause=0;
                px.base=q;
                results[i].face=id;
                results[i].barycentric={1-s-t,s,t};
            } else if(norm(q-px.base)>=1e-7) px.cause=2;
        }
    }
    for(auto i:active) {
        auto& row=results[i];
        auto& px=pixels[i];
        UV uv{uvw[i][0],uvw[i][1]};
        if(!px.cause) px.cause=align_reference(px,index,field,uv,reference,normal(mesh,mesh.faces[row.face]));
        if(!px.cause) px.cause=transport(px,index,field,uv,reference,uvw[i][2],Frame{{},1});
        if(!px.cause && inverse && norm(px.xyz-points[i])>.25*field.h) px.cause=7;
        row.cause=names[px.cause];
        if(!px.cause) row.coordinates=inverse?uvw[i]:px.xyz;
    }
    return results;
}

static std::string export_stack(const Path& config,const Path& output,bool project) {
    std::map<Path,std::string> inputs;
    auto request=read_json(config);
    bool original=request.at("reference").has("original");
    auto cfg=original?import_original(request,config.parent_path(),inputs):request;
    if (project && original) {
        auto normalized=cfg.object();
        auto ref=cfg.at("reference").object();
        ref["map"]=str(request.at("reference").at("original").str()+"/map.npz");
        normalized["reference"]=Json(std::move(ref));
        cfg=Json(std::move(normalized));
    }
    keys(cfg,{"field","mask","ct","grid","ct_grid","levels","reference","output_frame","canvas_samples"});
    const auto& r=cfg.at("reference");
    keys(r,{"mesh","map","map_sha256","w","span_um","u0_um","v_top_um"});
    require(r.has("mesh")!=r.has("map") && r.has("map")==r.has("map_sha256"),
            "expected mesh or SHA-256 pinned Original map");
    const auto& f=cfg.at("output_frame");
    keys(f,{"id","origin_xyz_um","voxel_um"});
    Frame frame{vec(f.at("origin_xyz_um")),f.at("voxel_um").number()};
    require(!f.at("id").str().empty() && frame.unit>0,"invalid UVW output frame");
    auto n=cfg.has("canvas_samples")?cfg.at("canvas_samples").size_value():512;
    require(n>=2 && n<=1024,"UVW canvas_samples must be 2..1024");
    Canvas canvas{r.at("u0_um").number(),r.at("v_top_um").number(),r.at("span_um").number()/(n-1),n};
    require(canvas.pitch>0,"invalid UVW pitch");
    const auto& levels=cfg.at("levels").array();
    require(!levels.empty() && levels.size()<=16,"expected 1..16 UVW levels");
    std::set<double> distinct;
    for(const auto& level:levels) require(distinct.insert(level.number()).second,"duplicate UVW level");
    auto reference=r.at("w").number();
    require(*distinct.begin()<=reference && reference<=*distinct.rbegin(),"reference outside W interval");
    require(!output.empty() && !fs::is_symlink(output),"invalid UVW workspace");
    auto root=fs::weakly_canonical(fs::absolute(output));
    require(!inside(fs::canonical(config),root),"UVW output contains config");
    Object digests;
    for(const auto& [path,hash]:inputs) {
        require(!inside(root,path) && !inside(path,root),"UVW reference/output overlap");
        digests[project ? path.lexically_relative(fs::canonical(config).parent_path()).string() : path.string()]=str(hash);
    }
    auto source=[&](const Json& object,const std::string& key) {
        auto& spec=object.at(key);
        if(spec.is_object()) keys(spec,{"path","sha256"});
        auto name=spec.is_object()?spec.at("path").str():spec.str();
        require(!name.empty() && name.find('\0')==std::string::npos,"invalid UVW path");
        auto path=config.parent_path()/name;
        require(!fs::is_symlink(path),"symlink UVW input");
        path=fs::canonical(path);
        require(!inside(root,path) && !inside(path,root),"UVW input/output overlap");
        inputs[path]=artifact_hash(path);
        if(spec.is_object()) require(spec.at("sha256").str()==inputs[path],"UVW source hash mismatch");
        digests[key]=str(inputs[path]);
        return path;
    };
    auto sheet=source(r,r.has("mesh")?"mesh":"map");
    if(r.has("map")) require(r.at("map_sha256").str()==inputs.at(sheet),"UVW map hash mismatch");
    auto field_path=source(cfg,"field"),ct_path=source(cfg,"ct");
    if(fs::is_directory(ct_path) && fs::exists(ct_path.parent_path()/".zattrs"))
        require(!inside(root,ct_path.parent_path()),"UVW output inside CT pyramid");
    auto mask_path=cfg.has("mask")?source(cfg,"mask"):Path{};
    for(auto key:{"grid","ct_grid"}) if(cfg.has(key)) keys(cfg.at(key),{"origin_xyz","spacing_xyz"});
    auto geometry=grid(cfg.at("grid"));
    Volume field(field_path,geometry,mask_path);
    Volume ct(ct_path,cfg.has("ct_grid")?grid(cfg.at("ct_grid")):geometry);
    if(original) {
        auto id=read_json(sheet.parent_path()/"LEVEL.json").at("identity").at("ct");
        // Never resolve an Original writer's host path in a worker.
        const Path recorded=id.at("source").str();
        Path source_root;
        if (project) {
            source_root=ct_path;
            const auto parent=ct_path.parent_path();
            const auto level=id.at("level").size_value();
            // For 0/0 the receipt identifies which directory supplies the attributes.
            if (recorded.filename()==parent.filename() && ct_path.filename()==std::to_string(level) &&
                parent!=fs::canonical(config).parent_path() &&
                (level!=0 || recorded.filename()!=ct_path.filename() ||
                 ct_metadata(ct_path,ct_path)!=id.at("metadata_sha256").str()))
                source_root=parent;
            require(recorded.filename()==source_root.filename(),"Original CT source name mismatch");
        } else source_root=fs::canonical(recorded);
        for(const auto& parent:{sheet.parent_path().parent_path(),source_root})
            require(!inside(root,parent) && !inside(parent,root),"UVW publication root overlap");
        validate_ct(id,source_root,ct_path,ct.geom,inputs);
    }
    auto mesh=r.has("mesh")?read_obj(sheet):from_map(sheet,frame);
    Index index(mesh);
    Json metadata(Object{{"map_sha256",str(inputs.at(sheet))},{"output_frame",f},
        {"reference_w",num(reference)},{"reference_faces",num(mesh.faces.size())},
        {"canvas",Json(Object{{"width",num(n)},{"height",num(n)},{"pitch_um",num(canvas.pitch)},
                              {"u0_um",num(canvas.u)},{"v_top_um",num(canvas.v)}})}});
    Json identity(Object{{"schema",str("native-uvw-v1")},{"coordinate_dtype",str("float64")},{"config",cfg},{"inputs",Json(digests)},
                         {"base",str(fs::canonical(config).parent_path().string())},{"reference",metadata}});
    auto confirm=[&] {
        require(read_json(config).dump()==request.dump(),"UVW config changed");
        for(const auto& [path,sha]:inputs) require(artifact_hash(path)==sha,"UVW source changed");
    };
    fs::create_directories(root);
    Lease lease(root,false);
    auto existing=fs::exists(root/"IDENTITY.json");
    bool finalized=fs::exists(root/"UVW.json");
    std::set<std::string> allowed{"STOP","IDENTITY.json","reference.json","quality.json","UVW.json"};
    for(std::size_t i=0;i<levels.size();i++) allowed.insert(level_name(i));
    for(auto& it:fs::directory_iterator(root)) {
        auto name=it.path().filename().string();
        require(!it.is_symlink(),"symlink in UVW workspace");
        if(name.starts_with(".flow-") && it.is_directory()) continue;
        require((existing || name=="STOP") && allowed.contains(name),"foreign UVW workspace entry");
    }
    commit(root/"IDENTITY.json",identity);
    auto hash=file_hash(root/"IDENTITY.json");
    commit(root/"reference.json",metadata,finalized);
    std::vector<Pixel> base;
    Object hashes;
    Json::List summaries;
    Bytes common(n*n,255),common_ct(n*n,255);
    bool any=false;
    try {
        for(std::size_t i=0;i<levels.size();i++) {
            auto name=level_name(i);
            auto dir=root/name;
            double w=levels[i].number();
            if(!fs::exists(dir)) {
                require(!finalized,"missing published UVW level");
                check_stop(root);
                if(base.empty()) base=raster(index,field,canvas,reference,root);
                Staging tmp(root);
                auto record=render(tmp.path(),index,canvas,field,ct,frame,reference,w,base,metadata,hash);
                save_json(tmp.path()/"LEVEL.json",record.dump());
                check_stop(root);
                confirm();
                tmp.publish(dir);
            }
            auto files=inventory(dir);
            auto receipt=dir/"LEVEL.json";
            auto record=read_json(receipt);
            auto quality=read_json(dir/"quality.json");
            require(record.at("w").number()==w && record.at("identity_sha256").str()==hash &&
                    record.at("files").dump()==files.dump() && record.at("quality").dump()==quality.dump(),
                    "UVW level differs from receipt");
            hashes[name]=str(file_hash(receipt));
            summaries.push_back(quality);
            any |= quality.at("geometry_pixels").number()>0;
            intersect(dir/"geometry-mask.png",n,common);
            intersect(dir/"ct-mask.png",n,common_ct);
        }
    } catch(const Paused&) {
        return Json(Object{{"status",str("PAUSED")},{"completed_levels",num(summaries.size())},
                            {"physical_acceptance",Json(false)}}).dump();
    }
    confirm();
    Json quality(Object{{"common_geometry_pixels",num(std::count(common.begin(),common.end(),255))},
        {"common_ct_pixels",num(std::count(common_ct.begin(),common_ct.end(),255))},
        {"canvas_pixels",num(n*n)},{"reference_excluded_pixels",summaries[0].at("reference_excluded_pixels")},
        {"levels",Json(summaries)}});
    commit(root/"quality.json",quality,finalized);
    Json result(Object{{"status",str(any?"UVW_READY_DIAGNOSTIC":"UVW_EMPTY_DIAGNOSTIC")},
        {"identity",identity},{"level_receipt_sha256",Json(hashes)},{"quality",quality},
        {"quality_sha256",str(file_hash(root/"quality.json"))},{"physical_acceptance",Json(false)},
        {"global_invertibility_proven",Json(false)}});
    commit(root/"UVW.json",result,finalized);
    return result.dump();
}

std::string export_uvw(const Path& config,const Path& output) {
    return export_stack(config,output,false);
}

std::string export_project_uvw(const Path& config,const Path& output) {
    return export_stack(config,output,true);
}
} // namespace wf::flow
