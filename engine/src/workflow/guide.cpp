#include "wf/guide.hpp"
#include "wf/query_checks.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/render.hpp"
#include "transactions.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iomanip>
#include <memory>
#include <numeric>
#include <numbers>
#include <queue>
#include <set>
#include <sstream>
#include <openssl/bn.h>

namespace wf::flow {
namespace {
using transaction::require;
using Index=std::size_t;
namespace fs=std::filesystem;
using UV=std::array<double,2>;
constexpr Index none=std::numeric_limits<Index>::max();

double length(Vec a) { return std::hypot(a[0],a[1],a[2]); }
Vec subtract(Vec a,Vec b) {
    for (Index k=0;k<3;++k) a[k]-=b[k];
    return a;
}
Vec cross(Vec a,Vec b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}

void check(int result) { require(result,"guide integer arithmetic failed"); }
BN_CTX* context() {
    thread_local std::unique_ptr<BN_CTX,decltype(&BN_CTX_free)> ctx(BN_CTX_new(),BN_CTX_free);
    if (!ctx) throw std::bad_alloc();
    return ctx.get();
}
struct Big {
    std::unique_ptr<BIGNUM,decltype(&BN_free)> data{BN_new(),BN_free};
    Big() { if (!data) throw std::bad_alloc(); }
    Big(const Big& b):Big() { if (!BN_copy(get(),b.get())) throw std::bad_alloc(); }
    Big(Big&&) noexcept=default;
    Big& operator=(Big b) { data.swap(b.data); return *this; }
    BIGNUM* get() const { return data.get(); }
};
Big product(const Big& a,const Big& b) {
    Big out;
    check(BN_mul(out.get(),a.get(),b.get(),context()));
    return out;
}

// Grid crossings and root counts must use the supplied binary64 coordinates.
// In particular two nearby roots may lie inside a single tolerance interval.
struct Rational {
    Big n,d;
    Rational(double x=0) {
        static_assert(std::numeric_limits<BN_ULONG>::digits>=53);
        require(std::isfinite(x),"nonfinite ray input");
        int exp=0;
        auto word=static_cast<BN_ULONG>(std::ldexp(std::frexp(std::abs(x),&exp),53));
        if (word) {
            auto zeros=std::countr_zero(word);
            word>>=zeros;
            exp+=zeros;
        }
        check(BN_set_word(n.get(),word));
        check(BN_one(d.get()));
        if (word) {
            check(BN_lshift(n.get(),n.get(),std::max(0,exp-53)));
            check(BN_lshift(d.get(),d.get(),std::max(0,53-exp)));
            BN_set_negative(n.get(),x<0);
        }
    }
    Rational(Big numerator,Big denominator):n(std::move(numerator)),d(std::move(denominator)) {
        require(!BN_is_zero(d.get()),"zero rational divisor");
        if (BN_is_negative(d.get())) {
            BN_set_negative(d.get(),0);
            BN_set_negative(n.get(),!BN_is_negative(n.get()));
        }
        reduce();
    }
    void reduce() {
        if (BN_is_one(d.get())) return;
        Big divisor;
        check(BN_gcd(divisor.get(),n.get(),d.get(),context()));
        if (!BN_is_one(divisor.get())) {
            check(BN_div(n.get(),nullptr,n.get(),divisor.get(),context()));
            check(BN_div(d.get(),nullptr,d.get(),divisor.get(),context()));
        }
    }
    int sign() const { return BN_is_zero(n.get()) ? 0 : BN_is_negative(n.get()) ? -1 : 1; }
    Index floor_index() const {
        require(sign()>=0,"ray outside field");
        Big result;
        check(BN_div(result.get(),nullptr,n.get(),d.get(),context()));
        return BN_get_word(result.get());
    }
    double value() const {
        auto mantissa=[](const Big& x) {
            Big y;
            int shift=std::max(BN_num_bits(x.get())-60,0);
            check(BN_rshift(y.get(),x.get(),shift));
            return std::pair{double(BN_get_word(y.get())),shift};
        };
        auto [a,s]=mantissa(n);
        auto [b,t]=mantissa(d);
        return sign()*std::ldexp(a/b,s-t);
    }
};
using Q=Rational;
Q operator+(const Q& a,const Q& b) {
    Big n=product(a.n,b.d);
    check(BN_add(n.get(),n.get(),product(b.n,a.d).get()));
    return {std::move(n),product(a.d,b.d)};
}
Q operator-(const Q& a,Q b) {
    BN_set_negative(b.n.get(),b.sign()>0);
    return a+b;
}
Q operator*(const Q& a,const Q& b) { return {product(a.n,b.n),product(a.d,b.d)}; }
Q operator/(const Q& a,const Q& b) { return {product(a.n,b.d),product(a.d,b.n)}; }
bool operator<(const Q& a,const Q& b) {
    return BN_cmp(product(a.n,b.d).get(),product(b.n,a.d).get())<0;
}
bool operator==(const Q& a,const Q& b) {
    return BN_cmp(a.n.get(),b.n.get())==0 && BN_cmp(a.d.get(),b.d.get())==0;
}

struct Bracket { Q low,high; int slope; };
using Cubic=std::array<Q,4>;
// Descartes' rule in Bernstein form bounds the number of interior roots.
// A sign variation of one proves uniqueness. Repeated or unresolved roots
// are never accepted. Endpoints are handled by the caller exactly once.
bool isolate(const Cubic& p,const Q& lo,const Q& hi,const Q& tolerance,
             std::vector<Bracket>& roots,int depth=0) {
    int last=0,changes=0;
    for (auto& c:p) if (c.sign()) {
        if (last && c.sign()!=last) ++changes;
        last=c.sign();
    }
    if (!last || depth>100) return false;
    if (!changes) return true;
    if (changes==1 && depth==0 && p[1]-p[0]==p[2]-p[1] && p[2]-p[1]==p[3]-p[2]) {
        Q t=lo+(hi-lo)*p[0]/(p[0]-p[3]);
        roots.push_back({t,t,last});
        return true;
    }
    if (changes==1 && hi-lo<tolerance) {
        roots.push_back({lo,hi,last});
        return true;
    }
    Q a=(p[0]+p[1])/2,b=(p[1]+p[2])/2,c=(p[2]+p[3])/2;
    Q left=(a+b)/2,right=(b+c)/2,mid=(left+right)/2,t=(lo+hi)/2;
    if (!isolate({p[0],a,left,mid},lo,t,tolerance,roots,depth+1)) return false;
    if (!mid.sign()) {
        if (!right.sign()) return false;
        roots.push_back({t,t,right.sign()});
    }
    return isolate({mid,right,c,p[3]},t,hi,tolerance,roots,depth+1);
}

using Point=std::array<Q,3>;
Cubic coefficients(const std::array<double,8>& data,const Point& a,const Point& b,double level) {
    Cubic result{};
    for (Index corner=0;corner<8;++corner) {
        Cubic term{Q(data[corner])-level,0,0,0};
        for (Index axis=0;axis<3;++axis) {
            bool high=(corner>>axis)&1;
            Q start=high ? a[axis] : 1-a[axis];
            Q end=high ? b[axis] : 1-b[axis];
            for (Index j=axis+1;j>0;--j) term[j]=term[j]*start+term[j-1]*end;
            term[0]=term[0]*start;
        }
        for (Index j=0;j<4;++j) result[j]=result[j]+term[j];
    }
    result[1]=result[1]/3;
    result[2]=result[2]/3;
    return result;
}

Shape validate(const Array& field,const Array& mask,const Geometry& g) {
    require(field.shape.size()==3,"expected ZYX field");
    Index total=1;
    Shape shape{};
    for (Index k=0;k<3;++k) {
        auto n=shape[k]=field.shape[k];
        require(n>=2 && n<=field.data.size()/total && g.spacing[k]>0 &&
                std::isfinite(g.spacing[k]) && std::isfinite(g.origin[k]),"invalid field geometry");
        total*=n;
    }
    require(total==field.data.size() && ((mask.shape.empty() && mask.data.empty()) ||
            (mask.shape==field.shape && mask.data.size()==total)),"invalid support or field length");
    return shape;
}
Index index(Shape s,Index x,Index y,Index z) { return (z*s[1]+y)*s[2]+x; }
bool supported(const Array& field,const Array& mask,Index i) {
    if (!mask.data.empty()) {
        require(mask.data[i]==0 || mask.data[i]==1,"expected binary support");
        if (!mask.data[i]) return false;
    }
    return std::isfinite(field.data[i]);
}
} // namespace

GuideRay guide_ray_roots(const Array& field,const Array& mask,const Geometry& g,
                         Vec origin,Vec direction,double lower,double upper,double tolerance,double level) {
    auto shape=validate(field,mask,g);
    double norm=length(direction);
    require(norm>0 && std::isfinite(norm) && lower<upper && std::isfinite(level) &&
            tolerance>0 && std::isfinite(tolerance),"invalid guide ray");
    Point base,delta;
    Q lo(lower),hi(upper);
    std::set<Q> roi,faces;
    GuideRay result{"ABSENT","NO_ROOT",{}};
    for (Index k=0;k<3;++k) {
        direction[k]/=norm;
        base[k]=(Q(origin[k])-g.origin[k])/g.spacing[k];
        delta[k]=Q(direction[k])/g.spacing[k];
        Q end(shape[2-k]-1);
        if (!delta[k].sign()) {
            if (base[k]<0 || end<base[k]) return result;
            continue;
        }
        Q a=(0-base[k])/delta[k],b=(end-base[k])/delta[k];
        if (b<a) std::swap(a,b);
        roi.insert(a);
        roi.insert(b);
        lo=std::max(lo,a);
        hi=std::min(hi,b);
    }
    if (!(lo<hi)) return result;
    std::set<Q> events{lo,hi};
    for (Index k=0;k<3;++k) if (delta[k].sign()) {
        auto a=base[k]+lo*delta[k],b=base[k]+hi*delta[k];
        if (b<a) std::swap(a,b);
        Index first=a.floor_index(),last=b.floor_index();
        require(last-first<=4097,"RAY_WORK_LIMIT");
        for (Index j=first;j<=last;++j) {
            Q t=(Q(j)-base[k])/delta[k];
            if (!(t<lo) && !(hi<t)) {
                events.insert(t);
                faces.insert(t);
            }
        }
    }
    require(events.size()<=4097,"RAY_WORK_LIMIT");
    std::vector<Q> cuts(events.begin(),events.end());
    std::map<Q,int> seen;
    std::string ambiguous;
    for (Index i=1;i<cuts.size();++i) {
        auto& t0=cuts[i-1];
        auto& t1=cuts[i];
        Point a,b;
        Shape cell;
        for (Index k=0;k<3;++k) {
            Q start=base[k]+delta[k]*t0,end=base[k]+delta[k]*t1;
            cell[k]=std::min(((start+end)/2).floor_index(),shape[2-k]-2);
            a[k]=start-cell[k];
            b[k]=end-cell[k];
        }
        std::array<double,8> data;
        for (Index j=0;j<8;++j) {
            auto p=index(shape,cell[0]+(j&1),cell[1]+((j>>1)&1),cell[2]+(j>>2));
            if (!supported(field,mask,p)) return {"UNSUPPORTED","UNSUPPORTED_STENCIL",{}};
            data[j]=field.data[p];
        }
        auto [minimum,maximum]=std::minmax_element(data.begin(),data.end());
        if (level<*minimum || level>*maximum) continue;
        auto c=coefficients(data,a,b,level);
        std::vector<Bracket> roots;
        auto endpoint=[&](const Q& t,int slope) {
            if (!slope) { ambiguous="TANGENT_OR_PLATEAU"; return; }
            if (faces.contains(t) && (t==lo || t==hi) && !roi.contains(t))
                ambiguous="UNCHECKED_INTERNAL_SEARCH_BOUNDARY";
            auto [it,added]=seen.emplace(t,slope);
            if (added) roots.push_back({t,t,slope});
            else if (it->second!=slope) ambiguous="NONTRANSVERSE_BOUNDARY";
        };
        if (!c[0].sign()) endpoint(t0,c[1].sign());
        if (!isolate(c,t0,t1,tolerance,roots)) ambiguous="TANGENT_OR_PLATEAU";
        if (!c[3].sign()) endpoint(t1,-c[2].sign());
        for (auto& root:roots) {
            Q t=(root.low+root.high)/2;
            GuideRoot r{{},(root.high-root.low).value(),roi.contains(t)};
            for (Index k=0;k<3;++k) {
                Q exact=Q(origin[k])+t*direction[k];
                r.xyz_um[k]=exact.value();
                r.error_um+=std::abs((exact-r.xyz_um[k]).value());
            }
            r.error_um=std::nextafter(r.error_um,std::numeric_limits<double>::infinity());
            if (result.roots.size()<4) result.roots.push_back(r);
        }
    }
    if (!ambiguous.empty()) return {"AMBIGUOUS",ambiguous,result.roots};
    if (result.roots.size()>1) return {"AMBIGUOUS","MULTIPLE_ROOTS",result.roots};
    if (result.roots.size()==1) return {"UNIQUE","ONE_SIMPLE_ROOT",result.roots};
    return result;
}

Shape guide_stride_schedule(Shape shape) {
    auto [small,large]=std::minmax_element(shape.begin(),shape.end());
    require(*small>=2 && *large>=3,"COARSE_GRID_UNREPRESENTABLE");
    Index stride=2;
    for (;;) {
        Index remaining=4'000'000;
        for (auto n:shape) remaining/=2+(n-2)/stride;
        if (remaining) return {4*stride,2*stride,stride};
        require(stride<=none/8,"COARSE_VOXEL_LIMIT");
        stride*=2;
    }
}

namespace {
using Edge=std::pair<Index,Index>;
struct Groups {
    std::vector<Index> parent;
    explicit Groups(Index n):parent(n) { std::iota(parent.begin(),parent.end(),0); }
    Index root(Index i) {
        while (i!=parent[i]) i=parent[i]=parent[parent[i]];
        return i;
    }
    bool join(Index a,Index b) {
        a=root(a);
        b=root(b);
        parent[b]=a;
        return a!=b;
    }
};

// Join a spanning tree of face adjacencies. Remove dangling seam branches
// away from the original boundary. Keep a slit on a closed genus-zero mesh.
void cut_disk(Mesh& mesh) {
    auto vertex=[&](Index i){return mesh.faces[i/3][i%3];};
    auto next=[](Index i){return 3*(i/3)+(i+1)%3;};
    std::map<Edge,std::array<Index,2>> edges;
    for (Index i=0;i<mesh.faces.size()*3;++i) {
        auto [it,fresh]=edges.emplace(std::minmax(vertex(i),vertex(next(i))),std::array{i,none});
        if (!fresh) {
            require(it->second[1]==none && vertex(it->second[0])==vertex(next(i)),"GUIDE_NONMANIFOLD");
            it->second[1]=i;
        }
    }
    Groups faces(mesh.faces.size()),corners(3*mesh.faces.size());
    auto glue=[&](Index a,Index b) {
        corners.join(a,next(b));
        corners.join(next(a),b);
    };
    std::vector<std::set<Index>> cuts(mesh.vertices.size());
    std::vector<bool> fixed(mesh.vertices.size());
    Index joined=0,remaining=0;
    for (auto& [edge,ids]:edges) {
        auto [a,b]=edge;
        auto [i,j]=ids;
        if (j==none) fixed[a]=fixed[b]=true;
        else if (faces.join(i/3,j/3)) {
            glue(i,j);
            ++joined;
        } else {
            ++remaining;
            cuts[a].insert(b);
            cuts[b].insert(a);
        }
    }
    require(joined+1==mesh.faces.size(),"GUIDE_MULTIPLE_COMPONENTS");
    bool closed=std::none_of(fixed.begin(),fixed.end(),[](bool b){return b;});
    std::queue<Index> leaves;
    for (Index i=0;i<cuts.size();++i) if (!fixed[i] && cuts[i].size()==1) leaves.push(i);
    while (!leaves.empty() && (!closed || remaining>2)) {
        Index a=leaves.front();
        leaves.pop();
        if (cuts[a].empty()) continue;
        Index b=*cuts[a].begin();
        auto [i,j]=edges.at(std::minmax(a,b));
        glue(i,j);
        --remaining;
        cuts[a].clear();
        cuts[b].erase(a);
        if (!fixed[b] && cuts[b].size()==1) leaves.push(b);
    }
    Mesh result;
    result.faces=mesh.faces;
    std::vector<Index> ids(corners.parent.size(),none);
    for (Index i=0;i<ids.size();++i) {
        auto& id=ids[corners.root(i)];
        if (id==none) {
            id=result.vertices.size();
            result.vertices.push_back(mesh.vertices[vertex(i)]);
        }
        result.faces[i/3][i%3]=id;
    }
    mesh=std::move(result);
}

double distance(UV a,UV b) { return std::hypot(a[0]-b[0],a[1]-b[1]); }

// A convex, length-weighted circular boundary and a uniform graph Laplacian
// give a positive initial chart. Solve only the free rows of each coordinate.
void harmonic(Mesh& mesh) {
    const auto n=mesh.vertices.size();
    std::vector<std::set<Index>> neighbors(n);
    std::set<Edge> edges,boundary;
    for (auto f:mesh.faces) for (Index j=0;j<3;++j) {
        auto a=f[j],b=f[(j+1)%3];
        edges.emplace(std::minmax(a,b));
        if (!boundary.erase({b,a})) boundary.emplace(a,b);
        neighbors[a].insert(b);
        neighbors[b].insert(a);
    }
    require(boundary.size()>=3 && n+mesh.faces.size()==edges.size()+1,"GUIDE_NOT_DISK");
    std::vector<Index> next(n,none),free;
    double perimeter=0;
    for (auto [a,b]:boundary) {
        require(next[a]==none,"GUIDE_NONMANIFOLD");
        next[a]=b;
        perimeter+=length(subtract(mesh.vertices[a],mesh.vertices[b]));
    }
    mesh.uv.resize(n);
    Index start=boundary.begin()->first,current=start;
    double along=0;
    for (Index i=0;i<boundary.size();++i) {
        require((!i || current!=start) && next[current]!=none,"GUIDE_NOT_DISK");
        double angle=along*2*std::numbers::pi/perimeter;
        mesh.uv[current]={std::cos(angle),std::sin(angle)};
        along+=length(subtract(mesh.vertices[current],mesh.vertices[next[current]]));
        current=next[current];
    }
    require(current==start,"GUIDE_NOT_DISK");
    for (Index i=0;i<n;++i) if (next[i]==none) free.push_back(i);
    for (Index axis=0;axis<2;++axis) {
        std::vector<double> r(n),p(n),ap(n);
        double residual=0;
        for (auto i:free) {
            for (auto j:neighbors[i]) if (next[j]!=none) r[i]+=mesh.uv[j][axis];
            p[i]=r[i];
            residual+=r[i]*r[i];
        }
        const double tolerance=1e-25*std::max(1.0,residual);
        for (Index step=0;residual>tolerance;++step) {
            require(step<10000,"guide Laplacian failed to converge");
            double dot=0;
            for (auto i:free) {
                ap[i]=neighbors[i].size()*p[i];
                for (auto j:neighbors[i]) ap[i]-=p[j];
                dot+=p[i]*ap[i];
            }
            require(dot>0,"singular guide Laplacian");
            double alpha=residual/dot,updated=0;
            for (auto i:free) {
                mesh.uv[i][axis]+=alpha*p[i];
                r[i]-=alpha*ap[i];
                updated+=r[i]*r[i];
            }
            for (auto i:free) p[i]=r[i]+updated/residual*p[i];
            residual=updated;
        }
    }
    double world=0,mapped=0;
    for (auto [a,b]:edges) {
        world+=length(subtract(mesh.vertices[a],mesh.vertices[b]));
        mapped+=distance(mesh.uv[a],mesh.uv[b]);
    }
    UV low=mesh.uv.front();
    for (auto uv:mesh.uv) for (Index k=0;k<2;++k) low[k]=std::min(low[k],uv[k]);
    for (auto& uv:mesh.uv) for (Index k=0;k<2;++k) uv[k]=(uv[k]-low[k])*world/mapped;
    check_chart(mesh,false);
}
} // namespace

Mesh build_guide(const Array& field,const Array& mask,const Geometry& g,double level,Index stride) {
    auto shape=validate(field,mask,g);
    require(stride>=2 && stride<=none/2 && std::isfinite(level),"invalid guide stride or level");
    Shape coarse{};
    Index count=1;
    for (Index k=0;k<3;++k) {
        coarse[k]=2+(shape[k]-2)/stride;
        require(coarse[k]<=4'000'000/count,"COARSE_VOXEL_LIMIT");
        count*=coarse[k];
    }
    auto node=[&](Index k,Index i){ return std::min(i*stride,shape[k]-1); };
    Array values{{coarse[0],coarse[1],coarse[2]},std::vector<double>(count)};
    Array support{values.shape,std::vector<double>(count,1)};
    for (Index z=0;z<coarse[0];++z) for (Index y=0;y<coarse[1];++y)
        for (Index x=0;x<coarse[2];++x) {
            Index p=index(shape,node(2,x),node(1,y),node(0,z));
            values.data[index(coarse,x,y,z)]=supported(field,mask,p) ? field.data[p] : 0;
        }
    // A node mask cannot represent a hole inside a coarse cell. Exclude
    // both the affected cell and neighbors that share an invalid corner.
    for (Index z=0;z<shape[0];++z) for (Index y=0;y<shape[1];++y)
        for (Index x=0;x<shape[2];++x) if (!supported(field,mask,index(shape,x,y,z))) {
            auto first=[&](Index i){return i ? (i-1)/stride : 0;};
            for (Index a=first(z);a<=std::min(coarse[0]-1,z/stride+1);++a)
                for (Index b=first(y);b<=std::min(coarse[1]-1,y/stride+1);++b)
                    for (Index c=first(x);c<=std::min(coarse[2]-1,x/stride+1);++c)
                        support.data[index(coarse,c,b,a)]=0;
        }
    Mesh mesh=extract_mesh(values,support,{},level);
    require(mesh.faces.size()<=250000,"GUIDE_FACE_LIMIT");
    for (auto& p:mesh.vertices) for (Index k=0;k<3;++k) {
        Index i=std::min(Index(p[k]),coarse[2-k]-2);
        double coordinate=std::lerp(double(node(2-k,i)),double(node(2-k,i+1)),p[k]-i);
        p[k]=g.origin[k]+coordinate*g.spacing[k];
    }
    cut_disk(mesh);
    harmonic(mesh);
    return mesh;
}

namespace {
Grid sample_guide(const Mesh& mesh,double pitch,Index budget) {
    require(pitch>0 && std::isfinite(pitch),"invalid guide pitch");
    std::map<Vec,Vec> normals;
    for (auto f:mesh.faces) {
        auto a=mesh.vertices[f[0]],b=mesh.vertices[f[1]],c=mesh.vertices[f[2]];
        Vec n=cross(subtract(b,a),subtract(c,a));
        for (auto v:f) for (Index k=0;k<3;++k) normals[mesh.vertices[v]][k]+=n[k];
    }
    for (auto& [v,n]:normals) {
        double norm=length(n);
        require(norm>0,"DEGENERATE_NORMAL");
        for (auto& x:n) x/=norm;
    }
    UV upper{};
    for (auto uv:mesh.uv) for (Index k=0;k<2;++k) upper[k]=std::max(upper[k],uv[k]);
    require(upper[0]/pitch<=65535 && upper[1]/pitch<=65535,"PIXEL_LIMIT");
    Index w=1+Index(std::ceil(upper[0]/pitch)),h=1+Index(std::ceil(upper[1]/pitch));
    require(w>=2 && h>=2 && w<=budget/h && budget<=16'777'216,"PIXEL_LIMIT");
    Grid grid{{{h,w,3},std::vector<double>(3*h*w)},{{h,w,3},std::vector<double>(3*h*w)},
              {{h,w},std::vector<double>(h*w),"|b1"}};
    std::vector<bool> inside(w*h);
    auto det=[](UV a,UV b,UV c) {
        return (static_cast<long double>(b[0])-a[0])*(static_cast<long double>(c[1])-a[1])-
               (static_cast<long double>(b[1])-a[1])*(static_cast<long double>(c[0])-a[0]);
    };
    for (auto f:mesh.faces) {
        auto a=mesh.uv[f[0]],b=mesh.uv[f[1]],c=mesh.uv[f[2]];
        auto area=det(a,b,c);
        require(area>0,"inverted guide triangle");
        auto bounds=[&](Index k) {
            return Edge{Index(std::floor(std::min({a[k],b[k],c[k]})/pitch)),
                        Index(std::ceil(std::max({a[k],b[k],c[k]})/pitch))};
        };
        auto [x0,x1]=bounds(0);
        auto [y0,y1]=bounds(1);
        for (Index y=y0;y<=y1;++y) for (Index x=x0;x<=x1;++x) {
            Index p=y*w+x;
            if (inside[p]) continue;
            UV q{x*pitch,y*pitch};
            std::array<long double,3> bary{det(q,b,c)/area,det(q,c,a)/area,det(q,a,b)/area};
            if (*std::min_element(bary.begin(),bary.end())<0) continue;
            inside[p]=true;
            for (Index j=0;j<3;++j) for (Index k=0;k<3;++k) {
                Vec v=mesh.vertices[f[j]];
                grid.xyz.data[3*p+k]+=bary[j]*v[k];
                grid.normals.data[3*p+k]+=bary[j]*normals.at(v)[k];
            }
        }
    }
    for (Index y=1;y<h;++y) for (Index x=1;x<w;++x) {
        Index i=y*w+x;
        if (inside[i] && inside[i-1] && inside[i-w] && inside[i-1-w])
            for (Index j:{i,i-1,i-w,i-1-w}) grid.mask.data[j]=1;
    }
    return grid;
}
Vec triple(const Json& v) {
    auto& a=v.array();
    require(a.size()==3,"expected XYZ triple");
    return {a[0].number(),a[1].number(),a[2].number()};
}
} // namespace

std::string project_guide(const Path& config,const Path& output) {
    auto j=read_json(config);
    const std::set<std::string> keys{"schema","field","mask","ct","origin_xyz_um","spacing_xyz_um",
        "level","pitch_um","stride","max_pixels","ct_origin_xyz_um","ct_spacing_xyz_um"};
    for (auto& [key,value]:j.object()) require(keys.contains(key),"unknown guide option");
    require(j.at("schema").str()=="sprezzatura-guide-v1","unknown guide schema");
    auto input=[&](const char* key){return config.parent_path()/j.at(key).str();};
    Geometry g{triple(j.at("origin_xyz_um")),triple(j.at("spacing_xyz_um"))};
    double level=j.at("level").number();
    require(j.has("ct") || (!j.has("ct_origin_xyz_um") && !j.has("ct_spacing_xyz_um")),
            "CT geometry needs a CT input");
    auto target=fs::absolute(output);
    require(!fs::exists(fs::symlink_status(target)),"new guide output directory required");
    auto field=load_array(input("field"));
    auto mask=j.has("mask") ? load_array(input("mask")) : Array{};
    auto schedule=guide_stride_schedule(validate(field,mask,g));
    auto stride=j.has("stride") ? j.at("stride").size_value() : schedule.back();
    auto mesh=build_guide(field,mask,g,level,stride);
    auto grid=sample_guide(mesh,j.at("pitch_um").number(),j.has("max_pixels") ?
                           j.at("max_pixels").size_value() : 16'777'216);
    Array error{grid.mask.shape,std::vector<double>(grid.mask.data.size())};
    const auto precheck=precheck_projection(field,mask,g,grid,stride,level);
    const auto width=grid.mask.shape[1];
    auto pixel=[&](const ProjectionSample& s){return s.row*width+s.column;};
    if (precheck.failure) {
        const auto& witness=precheck.samples[*precheck.failure];
        throw std::runtime_error("PROJECTION_"+witness.result.status+" "+witness.result.reason+
                                 " pixel "+std::to_string(pixel(witness)));
    }
    // Reuse the selected roots, then check every remaining visible node.
    std::map<Index,GuideRoot> checked;
    for (const auto& s:precheck.samples) checked.emplace(pixel(s),s.result.roots.at(0));
    const double radius=precheck.radius_um,tolerance=precheck.tolerance_um;
    Index valid=0;
    double maximum=0;
    for (Index i=0;i<grid.mask.data.size();++i) {
        if (!grid.mask.data[i]) {
            for (Index k=0;k<3;++k) grid.xyz.data[3*i+k]=grid.normals.data[3*i+k]=NAN;
            continue;
        }
        Vec p{},n{};
        for (Index k=0;k<3;++k) {
            p[k]=grid.xyz.data[3*i+k];
            n[k]=grid.normals.data[3*i+k];
        }
        GuideRoot r{};
        if (auto it=checked.find(i);it!=checked.end()) r=it->second;
        else {
            auto roots=guide_ray_roots(field,mask,g,p,n,-radius,radius,tolerance,level);
            if (roots.status!="UNIQUE")
                throw std::runtime_error("PROJECTION_"+roots.status+" "+roots.reason+" pixel "+std::to_string(i));
            r=roots.roots.at(0);
        }
        for (Index k=0;k<3;++k) {
            grid.xyz.data[3*i+k]=r.xyz_um[k];
            grid.normals.data[3*i+k]=n[k]/length(n);
        }
        error.data[i]=r.error_um;
        maximum=std::max(maximum,r.error_um);
        ++valid;
    }
    require(valid,"GUIDE_EMPTY_RASTER");
    fs::create_directories(target.parent_path());
    transaction::Staging stage(target.parent_path());
    auto dir=stage.path();
    write_obj(dir/"guide.obj",mesh);
    save_array(dir/"xyz.npy",grid.xyz);
    save_array(dir/"normals.npy",grid.normals);
    save_array(dir/"mask.npy",grid.mask,"|b1");
    if (j.has("ct")) {
        Geometry ct=g;
        if (j.has("ct_origin_xyz_um")) ct.origin=triple(j.at("ct_origin_xyz_um"));
        if (j.has("ct_spacing_xyz_um")) ct.spacing=triple(j.at("ct_spacing_xyz_um"));
        fs::create_directory(dir/"tifxyz");
        export_tifxyz(dir/"tifxyz",grid,ct,input("ct"),{0});
        auto decoded=read_tifxyz(dir/"tifxyz");
        require(decoded.mask.shape==grid.mask.shape && decoded.mask.data==grid.mask.data,
                "guide mask changed in TIFXYZ");
        for (Index i=0;i<error.data.size();++i) if (grid.mask.data[i]) {
            Vec delta{};
            double scale=1;
            for (Index k=0;k<3;++k) {
                const auto a=grid.xyz.data[3*i+k],b=decoded.xyz.data[3*i+k];
                delta[k]=a-b;
                scale=std::max({scale,std::abs(a),std::abs(b)});
            }
            error.data[i]+=length(delta)+32*std::numeric_limits<double>::epsilon()*scale;
            maximum=std::max(maximum,error.data[i]);
        }
    }
    save_array(dir/"root_error_um.npy",error);
    std::ostringstream receipt;
    receipt.imbue(std::locale::classic());
    receipt<<std::setprecision(17)<<R"({"schema":"sprezzatura-guide-v1","stride":)"<<stride
           <<R"(,"shape_yx":[)"<<grid.mask.shape[0]<<','<<grid.mask.shape[1]<<']'
           <<R"(,"pitch_um":)"<<j.at("pitch_um").number()
           <<R"(,"level":)"<<level<<R"(,"faces":)"<<mesh.faces.size()<<R"(,"valid_pixels":)"<<valid
           <<R"(,"precheck_samples":)"<<precheck.samples.size()
           <<R"(,"max_root_error_um":)"<<maximum<<R"(,"geometry_audit":"PENDING_FULL_AUDIT"})";
    transaction::save_json(dir/"GUIDE.json",receipt.str());
    stage.publish(target);
    return receipt.str();
}
} // namespace wf::flow
