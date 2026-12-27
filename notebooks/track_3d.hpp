#pragma once
// Two independent continuations through the registered CT. Never edit the
// audited TIFXYZ or use a cut, a patch label or an inferred mask as evidence.
#include "turn_maps.hpp"
#include <optional>
#include "wf/grid.hpp"
#include "wf/pipeline.hpp"
#include "wf/sheet_extract.hpp"

namespace track_3d {
using namespace wf::flow;
using turn_maps::Index;
using turn_maps::number;
using turn_cut::difference;
using turn_cut::length;

constexpr int radius = 48, states = 2 * radius + 1;
constexpr double anchor_radius = 4, max_link = 1.85;
constexpr Index max_pixels = 4'000'000, max_voxels = 128'000'000;

inline void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
inline Vec vec(const Json& a) {
    return {a.array().at(0).number(), a.array().at(1).number(), a.array().at(2).number()};
}
inline Vec midpoint(Vec a, Vec b) {
    return {(a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2};
}
inline double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }

struct Volume {
    wf::PhysicalGrid grid;
    Array values;
    Volume(const Json& src, const Json& geometry) {
        const Path path = src.at("path").str();
        const auto s = array_shape(path);
        check(s.size()==3 && s[0]>=2 && s[1]>=2 && s[2]>=2 && s[0]<=max_voxels/s[1]/s[2],
              "TRACK_3D needs a rank-three crop of at most 128 million voxels");
        grid = {{s[0],s[1],s[2]},vec(geometry.at("origin_xyz")),vec(geometry.at("spacing_xyz"))};
        values = load_array(path);
    }
    double operator()(Vec p) const { return grid.interpolate(values.data,p).value_or(NAN); }
    // On a line inside one grid cell the trilinear interpolant is a cubic.
    // Split at grid planes. Its four Bernstein coefficients bound the whole
    // subsegment. Reject uncertain bounds, even when the midpoint is bright.
    bool material(Vec p, Vec q, double floor) const {
        std::array<double,16> stops{0,1};
        Index count=2;
        for (Index d=0;d<3;++d) {
            const double a=(p[d]-grid.origin[d])/grid.spacing[d];
            const double b=(q[d]-grid.origin[d])/grid.spacing[d];
            for (double i=std::floor(std::min(a,b))+1;i<std::max(a,b);++i) {
                if (count==stops.size()) return false;
                stops[count++]=(i-a)/(b-a);
            }
        }
        std::sort(stops.begin(),stops.begin()+count);
        const auto sample=[&](double t) {
            return (*this)({std::lerp(p[0],q[0],t),std::lerp(p[1],q[1],t),std::lerp(p[2],q[2],t)})-floor;
        };
        double a=sample(0);
        if (!(a>=0)) return false;
        for (Index i=1;i<count;++i) {
            const double lo=stops[i-1],hi=stops[i];
            const double b=sample(hi);
            if (!(b>=0)) return false;
            const double x=sample(std::lerp(lo,hi,1./3)),y=sample(std::lerp(lo,hi,2./3));
            if (!(18*x-9*y-5*a+2*b>=0 && 18*y-9*x-5*b+2*a>=0)) return false;
            a=b;
        }
        return true;
    }
};

// A profile stays at the measured Z. Inter-row transitions explore nearby
// heights. This keeps the physical section comparable after displacement.
struct Ray {
    Vec p{}, n{};
    int anchors = 0;
    bool valid = false;
    bool covered = false;
    Vec point(double offset) const {
        return {p[0]+n[0]*offset,p[1]+n[1]*offset,p[2]};
    }
};

struct Fibres {
    struct Sample { Vec p,t; int family; Index line,vertex; };
    using Key = std::array<long,3>;
    std::map<Key,std::vector<Sample>> bins;
    double scale, floor, strong, median;
    Index h = 0, v = 0;
    Key key(Vec p) const {
        return {std::lround(p[0]/scale),std::lround(p[1]/scale),std::lround(p[2]/scale)};
    }
    Fibres(const Volume& ct, const Path& path,double minimum=0):scale(ct.grid.spacing[0]*anchor_radius) {
        std::vector<double> density;
        const auto lines = read_spzfibr1(path,{ct.grid.origin,ct.grid.spacing},"HV",200001);
        check(lines.size()<=200000,"Crop the H/V stream to at most 200000 polylines");
        Index id=0;
        for (const auto& line:lines) {
            ++id;
            const auto& pts=line.points_um;
            for (Index i=0;i<pts.size();++i) {
                const auto p=pts[i];
                const double x=ct(p);
                if (!std::isfinite(x)) continue;
                auto t=difference(pts[std::min(i+1,pts.size()-1)],pts[i?i-1:0]);
                const double norm=length(t);
                if (!(norm>0)) continue;
                for (auto& u:t) u/=norm;
                ++(line.family?h:v);
                density.push_back(x);
                bins[key(p)].push_back({p,t,line.family,id,i});
            }
        }
        check(h && v && density.size()>=100,"Insufficient registered H/V samples");
        std::sort(density.begin(),density.end());
        floor=density[density.size()/100];
        strong=density[density.size()/20];
        median=density[density.size()/2];
        if (minimum>floor) {
            // Masked CT can place the lower quantile in zero fill. A
            // reviewed lower bound may tighten, never relax, that floor.
            floor=minimum;
            const auto first=std::lower_bound(density.begin(),density.end(),floor);
            const auto size=density.end()-first;
            check(size>=100,"Insufficient H/V samples above the CT floor");
            strong=first[size/20];
            median=first[size/2];
        }
        check(floor>0,"Nonpositive material threshold. Set TRACK_CT_FLOOR from calibrated CT");
        check(median>floor,"No CT contrast at H/V samples");
    }
    int anchor(const Volume& ct, Vec p, Vec normal) const {
        if (!(ct(p)>=strong)) return 0;
        const auto [x,y,z]=key(p);
        int bits=0;
        for (long i=x-1;i<=x+1;++i) for (long j=y-1;j<=y+1;++j) for (long k=z-1;k<=z+1;++k) {
            const auto it=bins.find({i,j,k});
            if (it==bins.end()) continue;
            for (const auto& s:it->second) {
                const int bit=1<<s.family;
                if (!(bits&bit) && std::abs(dot(normal,s.t))<=.5 && length(difference(p,s.p))<=scale &&
                    ct.material(p,s.p,floor)) bits|=bit;
                if (bits==3) return bits;
            }
        }
        return bits;
    }
};

// Keep the best arrival in each distinct offset basin. The full frontier
// still propagates, including paths outside the shortlist.
struct Choice {
    double cost=INFINITY;
    int offset=0;
};
using Branches=std::array<Choice,3>;

inline Branches shortlist(const double* costs) {
    Branches result{};
    for (auto& slot:result) {
        for (int d=0;d<states;++d) {
            if (!(costs[d]<slot.cost)) continue;
            bool near=false;
            for (const auto& other:result) {
                if (&other==&slot) break;
                if (std::abs(d-radius-other.offset)<=2) near=true;
            }
            if (!near) slot={costs[d],d-radius};
        }
    }
    return result;
}

struct Match {
    Choice left,right;
    double cost=INFINITY;
    bool ambiguous=false;
};

// A second meeting on another CT band is a competing identity, even if
// both cheapest single-direction estimates happen to agree.
inline Match reconcile(const Branches& l,const Branches& r,const Volume& ct,const Ray& ray,double floor) {
    Match best;
    double second=INFINITY;
    for (auto a:l) for (auto b:r) {
        const double total=a.cost+b.cost+.5*std::abs(a.offset-b.offset);
        if (!std::isfinite(total) || std::abs(a.offset-b.offset)>2 ||
            !ct.material(ray.point(a.offset),ray.point(b.offset),floor)) continue;
        if (total<best.cost) best={a,b,total,false};
    }
    if (!std::isfinite(best.cost)) return best;
    // A lower-ranked match must never override direct evidence of a gap
    // between the two leading material paths.
    if (!ct.material(ray.point(l[0].offset),ray.point(r[0].offset),floor) ||
        !ct.material(ray.point(l[0].offset),ray.point(best.left.offset),floor) ||
        !ct.material(ray.point(r[0].offset),ray.point(best.right.offset),floor)) {
        best.ambiguous=true;
        return best;
    }
    for (auto a:l) for (auto b:r) {
        const double total=a.cost+b.cost+.5*std::abs(a.offset-b.offset);
        if (!(total<second) || std::abs(a.offset-b.offset)>2 ||
            std::abs(a.offset+b.offset-best.left.offset-best.right.offset)<=4) continue;
        if (ct.material(ray.point(a.offset),ray.point(b.offset),floor) &&
            !ct.material(ray.point(best.left.offset),ray.point(a.offset),floor)) second=total;
    }
    best.ambiguous=second<=best.cost+1.;
    return best;
}

enum Evidence : unsigned {
    no_path=1, diverged=2, between_bands=4, competing=8, weak=16, unobserved=32,
    alternative=64, rejected=128
};

inline bool bracketed(const Volume& ct,const Ray& ray,double floor) {
    for (int side:{-1,1}) {
        int count=0;
        for (int k=2;k<=radius && count<3;++k)
            count=ct(ray.point(side*k))>=floor ? count+1 : 0;
        if (count<3) return false;
    }
    return true;
}

// Each column retains every reachable offset. An anchor restarts its own
// profile at zero. There is no transition across a non-material sample.
inline Array sweep(const std::vector<Ray>& rays, Index rows, Index cols, double pitch,
                   const Volume& ct, double floor, double median, bool reverse,
                   std::vector<Branches>* options=nullptr) {
    Array result{{rows,cols},std::vector<double>(rows*cols,NAN)};
    std::vector<double> prev(rows*states,INFINITY),next(prev);
    for (Index step=0;step<cols;++step) {
        const Index c=reverse?cols-1-step:step;
        std::fill(next.begin(),next.end(),INFINITY);
        for (Index r=0;r<rows;++r) {
            const Index i=r*cols+c;
            const Ray& ray=rays[i];
            if (!ray.valid) continue;
            if (ray.anchors) {
                next[r*states+radius]=0;
                result.data[i]=0;
                if (options) (*options)[i][0]={0,0};
                continue;
            }
            if (!step) continue;
            double winner=INFINITY;
            for (int d=0;d<states;++d) {
                const Vec p=ray.point(d-radius);
                const double x=ct(p);
                if (!(x>=floor)) continue;
                double best=INFINITY;
                for (Index y=r?r-1:r;y<=std::min(rows-1,r+1);++y) {
                    const Ray& other=rays[y*cols+(reverse?c+1:c-1)];
                    for (int k=std::max(0,d-1);k<=std::min(states-1,d+1);++k) {
                        const double cost=prev[y*states+k]+(r!=y?.75:0)+(k!=d?.5:0);
                        if (!(cost<best)) continue;
                        const Vec q=other.point(k-radius);
                        const double span=length(difference(p,q))/pitch;
                        if (span<.5 || span>max_link || !(ct(midpoint(p,q))>=floor)) continue;
                        if (options && !ct.material(p,q,floor)) continue;
                        best=cost;
                    }
                }
                // Penalize weak CT, lateral drift and long unsupported runs.
                double cost=best+.05+std::max(0.,(median-x)/(median-floor))+.01*std::abs(d-radius);
                next[r*states+d]=cost;
                if (cost<winner) {
                    winner=cost;
                    result.data[i]=d-radius;
                }
            }
            if (options) (*options)[i]=shortlist(next.data()+r*states);
        }
        prev.swap(next);
    }
    return result;
}


// Preserve the original sheet label across the angular cut. W only vetoes
// motions outside the original half-turn. It never supplies a missing path.
inline bool same_turn(const Volume& field, const Ray& ray, Vec q, const turn_cut::Axis& axis,
                      double step, double phase) {
    const double w=field(ray.p)/step;
    if (!std::isfinite(w)) return false;
    const double t=axis.angle_turns(ray.p);
    const double k=std::round(w-phase-axis.h*t);
    if (k<axis.first || k>axis.last) return false;
    const double target=k+phase+axis.h*(t+std::remainder(axis.angle_turns(q)-t,1.));
    return std::abs(field(q)/step-target)<.5;
}

inline void neighbors(Index i, Index cols, Index n, auto visit) {
    if (i%cols) visit(i-1);
    if (i%cols+1<cols) visit(i+1);
    if (i>=cols) visit(i-cols);
    if (i+cols<n) visit(i+cols);
}

// A separate connected component cannot borrow fibre support across a hole.
inline void retain_supported(Array& code, const std::vector<Ray>& rays) {
    const Index n=rays.size();
    std::vector<bool> seen(n);
    std::vector<Index> component;
    for (Index i=0;i<n;++i) {
        if (seen[i] || code.data[i]!=1) continue;
        int families=0;
        component.assign(1,i);
        seen[i]=true;
        for (Index k=0;k<component.size();++k) {
            families|=rays[component[k]].anchors;
            neighbors(component[k],code.shape[1],n,[&](Index j) {
                if (seen[j] || code.data[j]!=1) return;
                component.push_back(j);
                seen[j]=true;
            });
        }
        if (families!=3 || component.size()<3) for (auto j:component) code.data[j]=7;
    }
}

// A best predecessor may have failed a subsequent check. Recompute both
// reachability sets over surviving edges only. A diagonal needs a triangle
// with an intact third vertex, so corner contact cannot bridge a gap.
inline bool has_triangle(const Array& live,Index i) {
    const Index cols=live.shape[1],n=live.data.size();
    for (int dy:{-1,1}) for (int dx:{-1,1}) {
        if ((dy<0 ? i<cols : i+cols>=n) || (dx<0 ? !(i%cols) : i%cols+1==cols)) continue;
        const Index a=dx<0 ? i-1 : i+1,b=dy<0 ? i-cols : i+cols,d=dx<0 ? b-1 : b+1;
        if ((live.data[a]==1)+(live.data[b]==1)+(live.data[d]==1)>=2) return true;
    }
    return false;
}

inline void prune(Array& code, const std::vector<Ray>& rays,const Array* fixed=nullptr) {
    const Index n=rays.size(),cols=code.shape[1];
    std::vector<unsigned char> reached(n),landed(fixed ? code.shape[0] : 0);
    bool removed;
    do {
        retain_supported(code,rays);
        std::fill(reached.begin(),reached.end(),0);
        for (const int direction:{1,2}) for (Index step=0;step<cols;++step) {
            const Index c=direction==1?step:cols-1-step;
            std::fill(landed.begin(),landed.end(),0);
            for (Index i=c;i<n;i+=cols) {
                if (code.data[i]!=1) continue;
                bool path=false;
                if (step) {
                    const Index j=direction==1?i-1:i+1;
                    path=(reached[j]&direction) ||
                        (i>=cols && (reached[j-cols]&direction) && (code.data[j]==1 || code.data[i-cols]==1)) ||
                        (i+cols<n && (reached[j+cols]&direction) && (code.data[j]==1 || code.data[i+cols]==1));
                }
                if (path || rays[i].anchors) reached[i]|=direction;
                if (fixed && path) landed[i/cols]=1;
            }
            // One transverse detour of up to three rows per column.
            // Seed from an incoming path, never from a same-column anchor
            // alone. All intermediate vertices need verified CT edges.
            if (fixed) for (Index row=0;row<landed.size();++row) if (landed[row]) {
                for (int sign:{-1,1}) {
                    Index j=row*cols+c;
                    for (int k=0;k<3;++k) {
                        if (sign<0 ? j<cols : j+cols>=n) break;
                        j=sign<0 ? j-cols : j+cols;
                        if (code.data[j]!=1) break;
                        reached[j]|=direction;
                    }
                }
            }
        }
        removed=false;
        for (Index i=0;i<n;++i) if (code.data[i]==1 &&
            (reached[i]!=3 || (fixed && fixed->data[i]!=1 && !has_triangle(code,i)))) {
            code.data[i]=8;
            removed=true;
        }
    } while (removed);
}

// Suppress half-voxel quantization on each continuous patch. Keep anchors
// fixed and stay within two voxels of BOTH estimates. Never fill a hole.
inline void regularize(Array& offset, const Array& left, const Array& right,
                       const std::vector<Ray>& rays, const Volume& ct, double floor) {
    std::vector<Index> active;
    for (Index i=0;i<rays.size();++i) {
        if (!std::isfinite(offset.data[i]) || rays[i].anchors) continue;
        active.push_back(i);
    }
    const auto initial=offset.data;
    auto next=initial;
    for (int pass=0;pass<48;++pass) {
        for (Index i:active) {
            const double d=offset.data[i];
            // Minimize motion relative to the already flattened atlas.
            double sum=0, weight=.12;
            neighbors(i,offset.shape[1],rays.size(),[&](Index j) {
                if (std::abs(initial[i]-initial[j])<=1.5) {
                    sum+=offset.data[j];
                    ++weight;
                }
            });
            const auto [lo,hi]=std::minmax(left.data[i],right.data[i]);
            const double x=std::clamp(sum/weight,hi-2,lo+2);
            const double trial=std::clamp(x,d-.5,d+.5);
            next[i]=ct(rays[i].point(trial))>=floor ? trial : d;
        }
        next.swap(offset.data);
    }
}

// Bound both singular values, including shear. Test all four right
// triangles because a missing corner changes the delivered diagonal.
inline bool safe_face(Vec a, Vec b, Vec ref_a, Vec ref_b, double pitch,double limit=1.10) {
    const double aa=dot(a,a), bb=dot(b,b), ab=dot(a,b);
    const double gap=std::hypot(aa-bb,2*ab);
    return aa+bb+gap < 2*pitch*pitch*limit*limit &&
           aa+bb-gap > 2*pitch*pitch/(limit*limit) &&
           dot(a,ref_a)*dot(b,ref_b)>dot(a,ref_b)*dot(b,ref_a);
}

// Unwrap the second endpoint locally. The integer layer label must agree
// even when the edge crosses the angular origin.
inline bool same_layer(Vec p,Vec q,double w,double v,const turn_cut::Axis& axis,double phase) {
    const double t=axis.angle_turns(p);
    const double dt=std::remainder(axis.angle_turns(q)-t,1.);
    return std::abs(v-w-axis.h*dt)<.25 &&
           std::round(w-phase-axis.h*t)==std::round(v-phase-axis.h*(t+dt));
}

// Test the new incident links only. An existing vertex always wins a
// conflict. A new diagonal must belong to a triangle with all three
// vertices present. Check all three possible right angles at a new vertex
// and its two orthogonal neighbors, including the alternate raster split.
inline bool compatible_at(Index i,const Array& live,const auto& point,const std::vector<Ray>& rays,
                       const std::vector<double>& winding,const turn_cut::Axis& axis,double phase,
                       const Volume& ct,double floor,double pitch,double limit) {
    const Index cols=live.shape[1],n=rays.size();
    const Vec p=point(i);
    auto link=[&](Index a,Index b) {
        return same_layer(point(a),point(b),winding[a],winding[b],axis,phase) &&
               std::abs(dot(rays[a].n,rays[b].n))>=.94*pitch*pitch &&
               ct.material(point(a),point(b),floor);
    };
    bool ok=true;
    neighbors(i,cols,n,[&](Index j) {
        if (!ok || live.data[j]!=1) return;
        const auto delta=difference(point(j),p);
        const double span=length(delta)/pitch;
        ok=span>1/limit && span<limit && dot(delta,difference(rays[j].p,rays[i].p))>0 && link(i,j);
    });
    if (!ok) return false;
    auto face=[&](Index a,Index b,Index c) {
        return safe_face(difference(point(b),point(a)),difference(point(c),point(a)),
                         difference(rays[b].p,rays[a].p),difference(rays[c].p,rays[a].p),pitch,limit);
    };
    for (int dy:{-1,1}) for (int dx:{-1,1}) {
        if ((dy<0 ? i<cols : i+cols>=n) || (dx<0 ? !(i%cols) : i%cols+1==cols)) continue;
        const Index a=dx<0 ? i-1 : i+1,b=dy<0 ? i-cols : i+cols,d=dx<0 ? b-1 : b+1;
        const bool x=live.data[a]==1,y=live.data[b]==1;
        if (x && y && (!face(i,a,b) || !link(a,b))) return false;
        if (live.data[d]==1 && (x || y)) {
            if (!link(i,d) || (x && !face(a,i,d)) || (y && !face(b,i,d))) return false;
        }
    }
    return true;
}

inline bool compatible(Index i,const Array& live,const Array& offset,const std::vector<Ray>& rays,
                       const std::vector<double>& winding,const turn_cut::Axis& axis,double phase,
                       const Volume& ct,double floor,double pitch,double limit) {
    auto point=[&](Index j){return rays[j].point(offset.data[j]);};
    return compatible_at(i,live,point,rays,winding,axis,phase,ct,floor,pitch,limit);
}

// Revisit only the measured, zero-offset guide. No extrapolation into a
// dark gap. Keep the original offset hypotheses and all original vetoes.
inline Array recover(Array& code,Array& offset,Array& risk,const Array& flags,
                     const Array& left,const Array& right,const std::vector<Ray>& rays,
                     const Volume& ct,const Fibres& fibres,const Volume& field,
                     const turn_cut::Axis& axis,double step,double phase,double limit) {
    const Index n=rays.size();
    Array live=code,provenance{code.shape,std::vector<double>(n,0)};
    std::vector<double> winding(n,NAN);
    std::array<std::vector<Index>,3> order;
    for (Index i=0;i<n;++i) {
        const auto& ray=rays[i];
        const double reason=code.data[i];
        if (reason!=1 && reason!=2 && reason!=6 && reason!=7 && reason!=8) continue;
        if (reason!=1) {
            const auto bits=static_cast<unsigned>(flags.data[i]);
            if ((bits&(competing|between_bands|diverged|alternative)) ||
                (!ray.anchors && (bits&unobserved))) continue;
            if (!(ct(ray.p)>=fibres.floor) || !same_turn(field,ray,ray.p,axis,step,phase)) continue;
            auto compatible_arrival=[&](double d) {
                return !std::isfinite(d) || (std::abs(d)<=2 && ct.material(ray.p,ray.point(d),fibres.floor));
            };
            if (!compatible_arrival(left.data[i]) || !compatible_arrival(right.data[i])) continue;
            offset.data[i]=0;
            order[ray.anchors ? 0 : (bits&weak) ? 2 : 1].push_back(i);
        }
        const auto p=ray.point(offset.data[i]);
        winding[i]=field(p)/step;
    }
    for (const auto& group:order) for (Index i:group) {
        if (compatible(i,live,offset,rays,winding,axis,phase,ct,fibres.floor,axis.pitch,limit)) live.data[i]=1;
    }
    prune(live,rays,&code);
    for (Index i=0;i<n;++i) {
        if (code.data[i]==1) {
            check(live.data[i]==1,"Recovery lost an accepted sample");
        } else if (live.data[i]==1) {
            provenance.data[i]=code.data[i];
            code.data[i]=1;
            risk.data[i]=rays[i].anchors ? 0. :
                (static_cast<unsigned>(flags.data[i])&(weak|no_path)) ? .75 : .5;
        }
    }
    return provenance;
}

#include "paired_bands.hpp"

inline void save_distortion(const Array& flat,const Array& image,double pitch) {
    const auto cols=image.shape[1],n=image.data.size();
    auto at=[](const Array& a,Index i)->Vec {
        return {a.data[i*3],a.data[i*3+1],a.data[i*3+2]};
    };
    // Worst incident singular-value distortion on the delivered triangles.
    Array distortion=image;
    std::fill(distortion.data.begin(),distortion.data.end(),NAN);
    auto triangle=[&](Index i,Index j,Index k) {
        if (!std::isfinite(image.data[i]) || !std::isfinite(image.data[j]) || !std::isfinite(image.data[k])) return;
        const auto a=difference(at(flat,j),at(flat,i)),b=difference(at(flat,k),at(flat,i));
        const double aa=dot(a,a),bb=dot(b,b),delta=std::hypot(aa-bb,2*dot(a,b));
        const double worst=std::max(std::sqrt((aa+bb+delta)/2)/pitch,pitch/std::sqrt((aa+bb-delta)/2))-1;
        check(std::isfinite(worst) && worst<.10,"Invalid flattened triangle");
        for (Index id:{i,j,k}) distortion.data[id]=std::fmax(distortion.data[id],worst);
    };
    for (Index i=0;i+cols+1<n;++i) if (i%cols+1<cols) {
        const Index b=i+1,c=i+cols+1,d=i+cols;
        if (std::isfinite(image.data[i]) && std::isfinite(image.data[c])) {
            triangle(b,i,c);
            triangle(d,i,c);
        } else {
            triangle(i,b,d);
            triangle(c,b,d);
        }
    }
    save_array("track_flat_distortion.npy",distortion,"<f4");
    turn_maps::heat("track_flat_distortion.png",distortion,.02,.1);
}

// Inverse flattening on the retained triangles. The output lattice stays
// fixed. Move its source UV within the original one-ring, sample XYZ by
// barycentric interpolation, then read CT at the new physical position.
inline Index flatten(const Array& xyz,const Array& raster,const Array& risk,
                     const std::vector<Ray>& rays,const Volume& ct,double floor,
                     const Volume& field,const turn_cut::Axis& axis,double step,double phase,
                     const Array* recovered,double limit) {
    const auto rows=raster.shape[0],cols=raster.shape[1],n=rows*cols;
    const double pitch=axis.pitch;
    Array flat=xyz,image=raster;
    Array uv{{rows,cols,2},std::vector<double>(2*n,NAN)};
    auto at=[](const Array& a,Index i)->Vec {
        return {a.data[i*3],a.data[i*3+1],a.data[i*3+2]};
    };
    std::vector<Index> interior;
    for (Index i=0;i<n;++i) if (std::isfinite(image.data[i])) {
        uv.data[2*i]=i%cols;
        uv.data[2*i+1]=i/cols;
        if (i<cols || i+cols>=n || !(i%cols) || i%cols+1==cols ||
            rays[i].anchors || risk.data[i]>=.75) continue;
        bool intact=true;
        for (Index j:{i-cols,i,i+cols}) for (Index k=j-1;k<=j+1;++k)
            if (!std::isfinite(image.data[k]) || risk.data[k]>=.75) intact=false;
        if (intact) interior.push_back(i);
    }
    for (int pass=0;pass<12;++pass) {
        for (Index pos=0;pos<interior.size();++pos) {
            const Index i=interior[pass%2 ? interior.size()-1-pos : pos];
            const Index ring[]={i+1,i+cols+1,i+cols,i+cols-1,i-1,i-cols-1,i-cols,i-cols+1};
            const Vec here=at(flat,i);
            // Confidence weights limit the influence of unsupported edges.
            const auto energy=[&](Vec p,Vec* grad) {
                double loss=0;
                for (int k=0;k<8;++k) {
                    const Index j=ring[k];
                    const double w=(1-risk.data[i])*(1-risk.data[j]);
                    const Vec delta=difference(p,at(flat,j));
                    const double len=length(delta),goal=pitch*(k%2 ? std::numbers::sqrt2 : 1.);
                    const double err=(len-goal)/goal;
                    loss+=w*err*err;
                    if (grad && len>0) for (Index d=0;d<3;++d)
                        (*grad)[d]+=w*err*delta[d]/(goal*len);
                }
                return loss;
            };
            Vec g{};
            const double start=energy(here,&g);
            const double du=dot(g,difference(at(xyz,i+1),at(xyz,i-1)))/2;
            const double dv=dot(g,difference(at(xyz,i+cols),at(xyz,i-cols)))/2;
            if (std::hypot(du,dv)<1.e-6) continue;
            for (double alpha:{.4,.15,.05}) {
                const double bound=.2*(1-risk.data[i]);
                const auto u=std::clamp(uv.data[2*i]-(i%cols)-alpha*du,-bound,bound);
                const auto v=std::clamp(uv.data[2*i+1]-(i/cols)-alpha*dv,-bound,bound);
                // Use the same NW-SE diagonal as the atlas raster.
                const auto base=at(xyz,i);
                const Index a=u<0 ? i-1 : i+1, b=v<0 ? i-cols : i+cols;
                const double w=u*v>0 ? std::min(std::abs(u),std::abs(v)) : 0.;
                const auto x=at(xyz,a),y=at(xyz,b),z=at(xyz,u<0 ? i-cols-1 : i+cols+1);
                Vec p=base;
                for (Index d=0;d<3;++d)
                    p[d]+=(std::abs(u)-w)*(x[d]-base[d])+(std::abs(v)-w)*(y[d]-base[d])+w*(z[d]-base[d]);
                if (!(energy(p,nullptr)<start) || !ct.material(base,p,floor) ||
                    (ct(rays[i].p)>=floor && !ct.material(rays[i].p,p,floor)) ||
                    !same_turn(field,rays[i],p,axis,step,phase)) continue;
                auto added=[&](Index j){return recovered && recovered->data[j]!=0;};
                auto link=[&](Index j) {
                    const auto q=at(flat,j);
                    return ct.material(p,q,floor) && (!(added(i) || added(j)) ||
                        same_layer(p,q,field(p)/step,field(q)/step,axis,phase));
                };
                auto face=[&](Index j,Index k,Index l) {
                    auto vertex=[&](Index id){return id==i ? p : at(flat,id);};
                    return safe_face(difference(vertex(k),vertex(j)),difference(vertex(l),vertex(j)),
                                     difference(rays[k].p,rays[j].p),difference(rays[l].p,rays[j].p),pitch,
                                     added(j) || added(k) || added(l) ? limit : 1.10);
                };
                bool safe=true;
                for (int k=0;safe && k<8;k+=2) {
                    const Index j=ring[k],l=ring[(k+2)%8],diag=ring[k+1];
                    safe=link(j) && link(diag) &&
                        face(i,j,l) && face(j,i,diag) && face(l,i,diag);
                }
                if (!safe) continue;
                uv.data[2*i]=(i%cols)+u;
                uv.data[2*i+1]=(i/cols)+v;
                std::copy(p.begin(),p.end(),flat.data.begin()+3*i);
                image.data[i]=ct(p);
                break;
            }
        }
    }
    Index moved=0;
    for (Index i:interior)
        moved+=uv.data[2*i]!=i%cols || uv.data[2*i+1]!=i/cols;
    save_distortion(flat,image,pitch);
    save_array("track_source_uv.npy",uv);
    save_array("track_flat_xyz_um.npy",flat);
    save_array("track_flat_ct.npy",image,"<f4");
    return moved;
}

inline auto read_guide(const Json& m,const Path& manifest,Index rows,Index cols,double pitch,
                       const Volume& ct,const Fibres& fibres,std::vector<Vec>* normals=nullptr) {
    const Index n=rows*cols;
    std::vector<Ray> rays(n);
    Index covered=0, h=0, v=0;
    for (const auto& tile:m.at("sheets").array()) {
        const auto dir=manifest.parent_path()/tile.at("tifxyz").str();
        check(artifact_hash(dir)==tile.at("sha256").str(),"Tracking tile hash mismatch");
        const auto grid=read_tifxyz(dir);
        const auto y=tile.at("row_range").array().at(0).size_value();
        const auto x=tile.at("col_range").array().at(0).size_value();
        const auto w=grid.mask.shape.at(1);
        check(x<cols && y<rows && w<=cols-x && grid.mask.shape.at(0)<=rows-y,"Invalid tracking tile");
        for (Index j=0;j<grid.mask.data.size();++j) {
            if (!grid.mask.data[j] || (x && j%w==0) || (y && j/w==0)) continue;
            auto& ray=rays[(y+j/w)*cols+x+j%w];
            Vec normal;
            for (Index d=0;d<3;++d) {
                ray.p[d]=grid.xyz.data[3*j+d];
                normal[d]=grid.normals.data[3*j+d];
            }
            if (normals) normals->at((y+j/w)*cols+x+j%w)=normal;
            ++covered;
            ray.covered=true;
            const double norm=std::hypot(normal[0],normal[1]);
            if (norm<.5) continue;
            ray.valid=true;
            ray.n={normal[0]*pitch/norm,normal[1]*pitch/norm,0};
            ray.anchors=fibres.anchor(ct,ray.p,normal);
            h+=bool(ray.anchors&2);
            v+=bool(ray.anchors&1);
        }
    }
    check(covered==m.at("covered_pixels").size_value(),"Incomplete tracking grid");
    check(h && v,"No local tracking anchors for one or both fibre families");
    return std::make_tuple(std::move(rays),covered,h,v);
}

inline void track(const Path& manifest,bool guard=false,double minimum=0,bool recovery=false,
                  double recovery_limit=.02,bool pairs=false) {
    check(!pairs || recovery,"Paired tracking requires recovery");
    check(recovery_limit==.02 || recovery_limit==.06,"Expected a recovery limit of 0.02 or 0.06");
    check(!recovery || guard,"Recovery requires guarded tracking");
    const auto m=read_json(manifest);
    const Index rows=m.at("grid_shape").array().at(0).size_value();
    const Index cols=m.at("grid_shape").array().at(1).size_value();
    check(rows && cols && rows<=max_pixels/cols && rows<=16384,"TRACK_3D needs a small atlas crop");
    for (const auto* name:{"ct","fibres","field"}) {
        const auto& src=m.at(name);
        check(artifact_hash(src.at("path").str())==src.at("sha256").str(),"Tracking source hash mismatch");
    }
    std::optional<Volume> mask;
    if (guard) {
        const auto& src=m.at("mask");
        check(artifact_hash(src.at("path").str())==src.at("sha256").str(),"Tracking mask hash mismatch");
        mask.emplace(src,m.at("grid"));
    }
    const turn_cut::Axis axis(m);
    const auto turn=parse_turn(m.at("turn"));
    const double phase=turn_level(0,turn), step=m.at("sheet_step").number();
    const Volume ct(m.at("ct"),m.at("ct_grid")), field(m.at("field"),m.at("grid"));
    check(!mask || mask->values.shape==field.values.shape,"Tracking mask shape mismatch");
    const auto pitch=axis.pitch;
    for (double s:ct.grid.spacing)
        check(std::abs(pitch/s-1)<1e-6,"TRACK_3D needs one isotropic CT voxel per atlas pixel");
    check(std::isfinite(minimum) && minimum>=0,"Invalid tracking threshold");
    const Fibres fibres(ct,m.at("fibres").at("path").str(),minimum);
    const Index n=rows*cols;
    auto [rays,covered,h,v]=read_guide(m,manifest,rows,cols,pitch,ct,fibres);
    std::vector<Branches> forward(guard?n:0),backward(guard?n:0);
    auto left=sweep(rays,rows,cols,pitch,ct,fibres.floor,fibres.median,false,guard?&forward:nullptr);
    auto right=sweep(rays,rows,cols,pitch,ct,fibres.floor,fibres.median,true,guard?&backward:nullptr);
    Array offset{{rows,cols},std::vector<double>(n,NAN)}, raster=offset;
    Array code{{rows,cols},std::vector<double>(n,0)}, anchors=code;
    Array flags=code,risk=raster;
    Index alternatives=0,ambiguous=0,bracket=0;
    Array xyz{{rows,cols,3},std::vector<double>(3*n,NAN)};
    for (Index i=0;i<n;++i) {
        const auto& ray=rays[i];
        if (!ray.valid) {
            if (guard && ray.covered) { flags.data[i]=no_path|rejected; risk.data[i]=1; }
            continue;
        }
        anchors.data[i]=ray.anchors;
        if (guard) {
            unsigned bits=0;
            const double x=ct(ray.p);
            const auto& l=forward[i];
            const auto& r=backward[i];
            if (!std::isfinite(l[0].cost+r[0].cost)) bits|=no_path;
            else if (std::abs(l[0].offset-r[0].offset)>2) bits|=diverged;
            if (!(x>=fibres.strong)) bits|=weak;
            if (!((*mask)(ray.p)>0)) bits|=unobserved;
            if (std::isfinite(x) && x<fibres.floor && ct(ray.point(1))<fibres.floor &&
                ct(ray.point(-1))<fibres.floor && bracketed(ct,ray,fibres.floor)) {
                bits|=between_bands;
                ++bracket;
            }
            const auto best=reconcile(l,r,ct,ray,fibres.floor);
            if (std::isfinite(best.cost)) {
                if (best.ambiguous || (x>=fibres.floor &&
                    !ct.material(ray.p,ray.point(best.left.offset),fibres.floor))) {
                    bits|=competing;
                    ++ambiguous;
                }
                if (best.left.offset!=l[0].offset || best.right.offset!=r[0].offset) {
                    bits|=alternative;
                    ++alternatives;
                }
                left.data[i]=best.left.offset;
                right.data[i]=best.right.offset;
            }
            flags.data[i]=bits;
            // Ordinal diagnostic, not a calibrated probability. Do not
            // reconnect an unsupported guide between two material bands.
            const bool blocked=(bits&competing) || ((bits&between_bands) && (bits&unobserved));
            risk.data[i]=blocked || (bits&no_path) ? 1. :
                (bits&(diverged|alternative|between_bands)) ? .75 :
                ray.anchors ? 0. : (bits&(weak|unobserved)) ? .5 : .25;
            if (blocked) { code.data[i]=9; continue; }
        }
        const double a=left.data[i], b=right.data[i], d=(a+b)/2;
        const Vec p=ray.point(d);
        if (!std::isfinite(d)) code.data[i]=2;
        else if (std::abs(a-b)>2) code.data[i]=3;
        else if (!ct.material(ray.point(a),ray.point(b),fibres.floor)) code.data[i]=4;
        else if (!same_turn(field,ray,p,axis,step,phase)) code.data[i]=5;
        else {
            code.data[i]=1;
            offset.data[i]=d;
        }
    }
    forward.clear(); backward.clear();
    regularize(offset,left,right,rays,ct,fibres.floor);
    for (Index i=0;i<n;++i) {
        if (code.data[i]!=1) continue;
        const auto p=rays[i].point(offset.data[i]);
        if ((guard && ct(rays[i].p)>=fibres.floor && !ct.material(rays[i].p,p,fibres.floor)) ||
            !ct.material(p,rays[i].point(left.data[i]),fibres.floor) ||
            !ct.material(p,rays[i].point(right.data[i]),fibres.floor)) {
            offset.data[i]=NAN;
            code.data[i]=4;
        } else if (!same_turn(field,rays[i],p,axis,step,phase)) {
            offset.data[i]=NAN;
            code.data[i]=5;
        }
    }
    // Independent minima need not be mutually connected. Reject both ends
    // of a discontinuity, including jumps across rows and tile boundaries.
    for (Index i=0;i<n;++i) {
        if (!std::isfinite(offset.data[i])) continue;
        const auto p=rays[i].point(offset.data[i]);
        auto edge=[&](Index j) {
            if (!std::isfinite(offset.data[j])) return;
            const auto q=rays[j].point(offset.data[j]);
            const auto delta=difference(p,q);
            const auto span=length(delta)/pitch;
            if (span<1/1.10 || span>1.10 || dot(delta,difference(rays[i].p,rays[j].p))<=0 ||
                !ct.material(p,q,fibres.floor)) code.data[i]=code.data[j]=6;
        };
        if (i%cols) edge(i-1);
        if (i>=cols) edge(i-cols);
        auto face=[&](Index j,Index k) {
            if (!std::isfinite(offset.data[j]) || !std::isfinite(offset.data[k])) return;
            const auto a=rays[j].point(offset.data[j]),b=rays[k].point(offset.data[k]);
            if (!safe_face(difference(a,p),difference(b,p),difference(rays[j].p,rays[i].p),
                           difference(rays[k].p,rays[i].p),pitch) || !ct.material(a,b,fibres.floor))
                code.data[i]=code.data[j]=code.data[k]=6;
        };
        if (i%cols && i>=cols) face(i-1,i-cols);
        if (i%cols && i+cols<n) face(i-1,i+cols);
        if (i%cols+1<cols && i>=cols) face(i+1,i-cols);
        if (i%cols+1<cols && i+cols<n) face(i+1,i+cols);
    }
    prune(code,rays);
    Index recovered=0;
    Array prior;
    paired::Stats pair_stats;
    if (recovery) {
        prior=recover(code,offset,risk,flags,left,right,rays,ct,fibres,field,axis,step,phase,1+recovery_limit);
        if (pairs) pair_stats=paired::extend(code,offset,risk,prior,flags,left,right,rays,ct,fibres,
                                             field,axis,step,phase,1+recovery_limit);
        save_array("track_recovered.npy",prior,"|u1");
        for (double previous:prior.data) recovered+=previous!=0;
    }
    std::array<Index,10> counts{};
    for (Index i=0;i<n;++i) {
        ++counts.at(static_cast<Index>(code.data[i]));
        if (code.data[i]!=1) {
            if (guard && rays[i].valid) {
                flags.data[i]+=static_cast<unsigned>(rejected);
                risk.data[i]=1;
            }
            offset.data[i]=NAN;
            continue;
        }
        const auto p=rays[i].point(offset.data[i]);
        raster.data[i]=ct(p);
        std::copy(p.begin(),p.end(),xyz.data.begin()+3*i);
    }
    save_array("track_xyz_um.npy",xyz);
    save_array("track_ct.npy",raster,"<f4");
    save_array("track_offset.npy",offset,"<f4");
    save_array("track_left.npy",left,"<f4");
    save_array("track_right.npy",right,"<f4");
    save_array("track_code.npy",code,"|u1");
    save_array("track_anchors.npy",anchors,"|u1");
    Index moved=0;
    if (guard) {
        save_array("track_flags.npy",flags,"|u1");
        save_array("track_risk.npy",risk,"<f4");
        turn_maps::heat("track_risk.png",risk,.5,1.);
        moved=flatten(xyz,raster,risk,rays,ct,fibres.floor,field,axis,step,phase,recovery ? &prior : nullptr,1+recovery_limit);
    }
    const Json report(Json::Object{
        {"paired",Json(pairs)},{"pair_links",number(pair_stats.links)},
        {"pair_supported",number(pair_stats.supported)},{"pair_assigned",number(pair_stats.assigned)},
        {"pair_added",number(pair_stats.added)},
        {"recovery_limit",number(recovery_limit)},{"recovery",Json(recovery)},{"recovered",number(recovered)},
        {"ct_minimum",number(minimum)},{"guard",Json(guard)},{"withheld",number(counts[9])},{"alternatives",number(alternatives)},
        {"competing",number(ambiguous)},{"between_bands",number(bracket)},{"flat_moved",number(moved)},
        {"schema",Json(std::string("sprezzatura-ct-hv-tracking-v1"))},{"physical_acceptance",Json(false)},
        {"manifest_sha256",Json(artifact_hash(manifest))},{"pitch_um",number(pitch)},{"radius_px",number(radius)},
        {"max_link_px",number(max_link)},{"ct_floor",number(fibres.floor)},{"ct_anchor",number(fibres.strong)},
        {"h_samples",number(fibres.h)},{"v_samples",number(fibres.v)},{"h_anchors",number(h)},{"v_anchors",number(v)},
        {"covered",number(covered)},{"tracked",number(counts[1])},{"unusable_normal",number(covered-(n-counts[0]))},
        {"missing_path",number(counts[2])},{"disagree",number(counts[3])},{"low_ct",number(counts[4])},
        {"turn_conflict",number(counts[5])},{"broken_edge",number(counts[6])},
        {"missing_family",number(counts[7])},{"lost_path",number(counts[8])},
        {"edge_stretch_limit",number(1.10)}});
    std::cout<<report.dump()<<'\n';
}
} // namespace track_3d
