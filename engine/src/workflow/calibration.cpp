#include "wf/calibration.hpp"
#include "wf/sampling.hpp"
#include "wf/turn.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/volume_source.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <complex>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>

namespace wf::flow {
namespace {
using Object = Json::Object;
using List = Json::List;
using Values = std::vector<double>;
using Axis = std::vector<Vec>;
using Count = std::size_t;
using Estimate = std::optional<double>;
using Complex = std::complex<double>;
constexpr auto tau = 2 * std::numbers::pi;
constexpr Count sample_cap = 1 << 23;

void check(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(std::string("spiral calibration: ") + why);
}
void keys(const Json& j, std::initializer_list<std::string_view> allowed) {
    for (const auto& [k,v]: j.object())
        if (std::find(allowed.begin(), allowed.end(), k)==allowed.end())
            throw std::invalid_argument("unknown calibration key: " + k);
}
Json word(const std::string& v) { return Json(v); }
Json num(double v) {
    check(std::isfinite(v),"non-finite result");
    char b[64];
    auto r=std::to_chars(b,b+64,v);
    check(r.ec==std::errc{},"number encoding");
    return Json(Json::Number{std::string(b,r.ptr)});
}
double rounded(double v, double scale=1e4) { return std::nearbyint(v*scale)/scale; }
Json candidate(Estimate v) { return v ? num(rounded(*v)) : Json{}; }
double number(const Json& j, const char* k, double fallback) {
    return j.has(k) ? j.at(k).number() : fallback;
}
Count count(const Json& j,const char* k,Count d,Count limit) {
    auto n=j.has(k)?j.at(k).size_value():d;
    check(n && n<=limit,"count outside valid range");
    return n;
}
Vec vector3(const Json& j) {
    const auto& a=j.array();
    check(a.size()==3,"expected an XYZ triple");
    return {a[0].number(),a[1].number(),a[2].number()};
}
Json xyz(Vec p) { return Json(List{num(p[0]),num(p[1]),num(p[2])}); }
double quantile(const Values& sorted,double fraction) {
    check(!sorted.empty(),"no data for percentile");
    double p=(sorted.size()-1)*fraction;
    auto i=static_cast<Count>(p);
    return std::lerp(sorted[i],sorted[std::min(i+1,sorted.size()-1)],p-i);
}
double median(Values v) {
    std::sort(v.begin(),v.end());
    return quantile(v,0.5);
}
Json percentiles(Values v, std::initializer_list<double> qs) {
    std::sort(v.begin(),v.end());
    List list;
    for (auto q:qs) list.push_back(num(rounded(quantile(v,q))));
    return Json(std::move(list));
}
double mean(const Values& v) {
    return std::accumulate(v.begin(),v.end(),0.)/v.size();
}
double slope(const Values& x, const Values& y) {
    double a=mean(x),b=mean(y),xx=0,xy=0;
    for (Count i=0;i<x.size();++i) {
        xx+=(x[i]-a)*(x[i]-a);
        xy+=(x[i]-a)*(y[i]-b);
    }
    return xx?xy/xx:0;
}
Vec centre(const Axis& points,double z) {
    auto it=std::lower_bound(points.begin(),points.end(),z,
        [](const Vec& p,double u){return p[2]<u;});
    if (it==points.begin()) return points.front();
    if (it==points.end()) return points.back();
    const auto& a=it[-1];
    double u=(z-a[2])/((*it)[2]-a[2]);
    return {std::lerp(a[0],(*it)[0],u),std::lerp(a[1],(*it)[1],u),z};
}

struct Settings {
    double slab,smooth,inner,jump,step,rmin,turn,window,pmin,pmax,hv_radius;
    Count stride,min_core,max_fibres,bootstrap,planes,min_pairs;
    std::uint64_t seed;
    Settings(const Json& j,double geometry_step) {
        keys(j,{"slab_um","smooth_um","inner_w","max_jump_um","fibre_step_um","fibre_r_min_um",
            "min_turn","ct_window_um","min_pitch_um","max_pitch_um","plane_stride","min_core_nodes",
            "max_fibres","bootstrap","ct_planes","seed","hv_pair_radius_um","min_hv_pairs"});
        slab=number(j,"slab_um",2000);
        smooth=number(j,"smooth_um",10000);
        inner=(!j.has("inner_w")||j.at("inner_w").is_null())?3*geometry_step:j.at("inner_w").number();
        jump=number(j,"max_jump_um",3000);
        step=number(j,"fibre_step_um",100);
        rmin=number(j,"fibre_r_min_um",1000);
        turn=number(j,"min_turn",.25);
        window=number(j,"ct_window_um",2000);
        pmin=number(j,"min_pitch_um",60);
        pmax=number(j,"max_pitch_um",400);
        hv_radius=number(j,"hv_pair_radius_um",200);
        for (double x:{slab,smooth,inner,jump,step,rmin,turn,window,pmin,pmax,hv_radius})
            check(x>0 && std::isfinite(x),"expected positive scales");
        check(pmin<pmax,"invalid pitch interval");
        check(smooth/2.3548>0,"smooth_um too small");
        stride=count(j,"plane_stride",2,sample_cap);
        min_core=count(j,"min_core_nodes",50,sample_cap);
        max_fibres=count(j,"max_fibres",60000,sample_cap);
        bootstrap=count(j,"bootstrap",200,100000);
        planes=count(j,"ct_planes",8,65536);
        min_pairs=count(j,"min_hv_pairs",12,sample_cap);
        seed=j.has("seed")?j.at("seed").size_value():0;
    }
};

// Each reader keeps a single block for ray and fibre samples. Axis detection
// reads one complete plane at a time and retains only centroid statistics.
struct Volume {
    const VolumeSource* source;
    Geometry grid;
    Shape shape;
    Vec high;
    Shape lo{}, hi{};
    Array block;
    Volume(const VolumeSource& src,const Geometry& g,Count minimum=2):source(&src),grid(g) {
        check(source->shape().size()==3,"expected ZYX volume");
        for (int a=0;a<3;++a) {
            shape[2-a]=source->shape()[2-a];
            check(shape[2-a]>=minimum && grid.spacing[a]>0,"invalid volume geometry");
            high[a]=g.origin[a]+(shape[2-a]-1)*g.spacing[a];
            check(std::isfinite(high[a]) && high[a]>g.origin[a],"unrepresentable grid");
        }
    }
    double get(Count z,Count y,Count x) {
        Shape at{z,y,x};
        if (x<lo[2] || y<lo[1] || z<lo[0] || x>=hi[2] || y>=hi[1] || z>=hi[0]) {
            for (int i=0;i<3;++i) {
                lo[i]=at[i]>16?at[i]-16:0;
                hi[i]=std::min(shape[i],lo[i]+32);
            }
            block=source->crop(lo,hi);
        }
        return block.data[((z-lo[0])*block.shape[1]+(y-lo[1]))*block.shape[2]+(x-lo[2])];
    }
    double ct_mean(Vec p) {
        Shape index;
        for (int i=0;i<3;++i) index[2-i]=static_cast<Count>(std::clamp(
            std::nearbyint((p[i]-grid.origin[i])/grid.spacing[i]),1.,double(shape[2-i]-2)));
        double value=0;
        for (int z=-1;z<=1;++z) for (int y=-1;y<=1;++y) for (int x=-1;x<=1;++x)
            value+=get(index[0]+z,index[1]+y,index[2]+x);
        check(std::isfinite(value),"invalid CT samples");
        return value/27;
    }
};
struct Sample { Vec point,gradient{}; double w=0,turns=0; };

struct Field {
    Volume& data;
    Volume* support;

    Array plane(Count z) {
        auto [nz,ny,nx]=data.shape;
        auto f=data.source->crop({z,0,0},{z+1,ny,nx});
        if (support) {
            auto m=support->source->crop({z,0,0},{z+1,ny,nx});
            for (Count i=0;i<m.data.size();++i) {
                check(m.data[i]==0 || m.data[i]==1,"mask must be binary");
                if (!m.data[i]) f.data[i]=std::numeric_limits<double>::quiet_NaN();
            }
        }
        return f;
    }
    std::optional<Sample> sample(Vec p) {
        Shape b;
        Vec f;
        for (int a=0;a<3;++a) {
            double u=(p[a]-data.grid.origin[a])/data.grid.spacing[a];
            if (!(u>=0 && u<=data.shape[2-a]-1)) return {};
            b[a]=std::min(Count(u),data.shape[2-a]-2);
            f[a]=u-b[a];
        }
        Sample s{p};
        for (int i=0;i<8;++i) {
            Count x=b[0]+(i&1),y=b[1]+((i>>1)&1),z=b[2]+(i>>2);
            double v=data.get(z,y,x);
            if (support) {
                double m=support->get(z,y,x);
                check(m==0||m==1,"mask must be binary");
                if (!m) return {};
            }
            if (!std::isfinite(v)) return {};
            Vec w;
            for (int a=0;a<3;++a) w[a]=i&(1<<a)?f[a]:1-f[a];
            s.w+=w[0]*w[1]*w[2]*v;
            for (int a=0;a<3;++a)
                s.gradient[a]+=(i&(1<<a)?v:-v)*w[(a+1)%3]*w[(a+2)%3]/data.grid.spacing[a];
        }
        return s;
    }
};


struct Core {
    Vec point{};
    Count n=0;
    double spread=std::numeric_limits<double>::infinity();
};

// Flood outside voids separately, so that an enclosed cavity does not
// invalidate an annular core. All components use eight-connectivity.
class Plane {
    Count nx,ny;
    Values v,sorted;
    std::vector<bool> edge,seen;
    std::vector<Count> queue;

    template<class F> void neighbours(Count i,F visit) const {
        auto x=i%nx,y=i/nx;
        for (Count b=y-(y>0); b<=std::min(y+1,ny-1); ++b)
            for (Count a=x-(x>0); a<=std::min(x+1,nx-1); ++a)
                visit(b*nx+a);
    }
    bool component(Count seed,int sign,double limit) {
        queue.assign(1,seed);
        seen[seed]=true;
        bool open=false;
        for (Count i=0;i<queue.size();++i) {
            auto p=queue[i];
            open|=edge[p];
            neighbours(p,[&](Count j){
                if (!seen[j] && std::isfinite(v[j]) && sign*v[j]<=limit) {
                    seen[j]=true;
                    queue.push_back(j);
                }
            });
        }
        return !open;
    }
public:
    Plane(const Array& plane,Count stride) {
        for (Count y=0;y<plane.shape[1];y+=stride)
            for (Count x=0;x<plane.shape[2];x+=stride) {
                auto w=plane.data[y*plane.shape[2]+x];
                v.push_back(w);
                if (std::isfinite(w)) sorted.push_back(w);
            }
        std::sort(sorted.begin(),sorted.end());
        nx=1+(plane.shape[2]-1)/stride;
        ny=v.size()/nx;
        edge.resize(v.size());
        for (Count i=0;i<v.size();++i) {
            if (i%nx==nx-1 || i/nx==0 || i/nx==ny-1 || i%nx==0) {
                edge[i]=true;
                if (!std::isfinite(v[i])) queue.push_back(i);
            }
        }
        for (Count i=0;i<queue.size();++i) neighbours(queue[i],[&](Count j){
            if (!edge[j] && !std::isfinite(v[j])) queue.push_back(j);
            edge[j]=true;
        });
    }

    Core find(int sign,const Settings& s,const Geometry& g,Count z) {
        if (sorted.size()<16) return {};
        auto deeper=[&](Count i,Count j) {return sign*v[i]<sign*v[j];};
        std::vector<Count> seeds;
        for (auto q:{.20,.10,.05,.02,.01}) {
            auto limit=sign*quantile(sorted,sign==1?q:1-q);
            seen.assign(v.size(),false);
            for (Count i=0;i<v.size();++i)
                if (!seen[i] && std::isfinite(v[i]) && sign*v[i]<=limit && component(i,sign,limit)) {
                    Count best=i;
                    for (auto j:queue)
                        if (deeper(j,best) || (v[j]==v[best] && j<best)) best=j;
                    seeds.push_back(best);
                }
            if (!seeds.empty()) break;
        }
        std::stable_sort(seeds.begin(),seeds.end(),deeper);
        double sx=s.stride*g.spacing[0],sy=s.stride*g.spacing[1];
        for (Count k=0;k<std::min<Count>(seeds.size(),8);++k) {
            seen.assign(v.size(),false);
            if (!component(seeds[k],sign,sign*v[seeds[k]]+s.inner)) continue;
            double x=0,y=0,r2=0;
            for (auto i:queue) {x+=i%nx; y+=i/nx;}
            x/=queue.size();
            y/=queue.size();
            for (auto i:queue) {
                double dx=(i%nx-x)*sx,dy=(i/nx-y)*sy;
                r2+=dx*dx+dy*dy;
            }
            Core core{{g.origin[0]+x*sx,g.origin[1]+y*sy,g.origin[2]+z*g.spacing[2]},queue.size()};
            if (core.n>1) core.spread=std::sqrt(r2/core.n);
            return core;
        }
        return {};
    }
};

Axis detect(Field& field,const Settings& s,Object& report) {
    auto& g=field.data.grid;
    double step=std::max(1.,std::nearbyint(s.slab/g.spacing[2]));
    check(step<field.data.shape[0],"slab_um too large for two planes");
    Count every=Count(step),low=0;
    std::vector<std::array<Core,2>> planes;
    for (Count z=every/2;z<field.data.shape[0];z+=every) {
        Plane p(field.plane(z),s.stride);
        auto a=p.find(1,s,g,z),b=p.find(-1,s,g,z);
        if (!a.n && !b.n) continue;
        low+=a.spread<b.spread;
        planes.push_back({a,b});
    }
    bool high=2*low<planes.size();
    std::vector<Core> cores;
    for (auto& pair:planes) if (pair[high].n>=s.min_core) cores.push_back(pair[high]);
    check(cores.size()>=2,"need two planes with an enclosed core of min_core_nodes nodes");
    std::vector<bool> keep(cores.size(),true);
    if (cores.size()>=5) {
        for (Count i=0;i<cores.size();++i) {
            Values x,y;
            for (Count j=i>3?i-3:0;j<std::min(i+4,cores.size());++j)
                if (i!=j) {x.push_back(cores[j].point[0]); y.push_back(cores[j].point[1]);}
            keep[i]=std::hypot(cores[i].point[0]-median(x),cores[i].point[1]-median(y))<=s.jump;
        }
        if (std::count(keep.begin(),keep.end(),true)<2) keep.assign(cores.size(),true);
    }
    List rows;
    Values z,counts,errors,x,y;
    Axis axis;
    double sigma=s.smooth/2.3548;
    for (Count i=0;i<cores.size();++i) {
        const auto& c=cores[i];
        rows.emplace_back(Object{{"z_um",num(c.point[2])},{"core_nodes",num(c.n)},{"kept",Json(bool(keep[i]))}});
        if (!keep[i]) continue;
        counts.push_back(c.n);
        z.push_back(c.point[2]);
        double sum=0,wx=0,wy=0;
        for (Count j=0;j<cores.size();++j) if (keep[j]) {
            const auto& d=cores[j];
            double dz=(d.point[2]-z.back())/sigma;
            double w=d.n*std::exp(-.5*dz*dz);
            sum+=w; wx+=d.point[0]*w; wy+=d.point[1]*w;
        }
        axis.push_back({wx/sum,wy/sum,z.back()});
        x.push_back(c.point[0]); y.push_back(c.point[1]);
        errors.push_back(std::hypot(c.point[0]-wx/sum,c.point[1]-wy/sum));
    }
    auto dropped=cores.size()-axis.size();
    report={{"method",word("enclosed-core-centroid-per-plane-v2")},{"core",word(high?"high W":"low W")},
        {"core_votes",Json(Object{{"low",num(low)},{"planes",num(planes.size())}})},
        {"planes_used",num(axis.size())},{"planes_dropped_jump",num(dropped)},
        {"measured_z_um",Json(List{num(z.front()),num(z.back())})},
        {"field_z_um",Json(List{num(g.origin[2]),num(field.data.high[2])})},
        {"inner_w",num(s.inner)},{"plane_every_nodes",num(every)},
        {"planes",Json(std::move(rows))},{"core_nodes_p50",num(std::floor(median(counts)))},
        {"centroid_to_polyline_um",Json(Object{{"p50",num(rounded(median(errors)))},
            {"max",num(rounded(*std::max_element(errors.begin(),errors.end()),10))}})}};
    if (z.back()-z.front()<.9*(field.data.high[2]-g.origin[2]) || dropped>.2*cores.size())
        report["note"]=word("Check the measured Z range on CT. Extraction holds the end points outside this range.");
    Values px,py;
    for (const auto& point:axis) {px.push_back(point[0]); py.push_back(point[1]);}
    double mx=slope(z,px),my=slope(z,py),ox=mean(px),oy=mean(py),oz=mean(z),max_error=0;
    for (const auto& point:axis) {
        double dz=point[2]-oz;
        max_error=std::max(max_error,std::hypot(point[0]-ox-mx*dz,point[1]-oy-my*dz));
    }
    report["polyline_to_straight_line_um_max"]=num(rounded(max_error,10));
    // Exact pairwise slopes are a diagnostic only. Bound their storage.
    if (z.size()<=4096) {
        List slopes;
        for (auto p:{&x,&y}) {
            Values values;
            for (Count i=0;i<z.size();++i) for (Count j=0;j<i;++j)
                values.push_back(((*p)[i]-(*p)[j])/(z[i]-z[j]));
            slopes.push_back(num(rounded(median(std::move(values)),1e6)));
        }
        report["theil_sen_slope_xy"]=Json(std::move(slopes));
    }
    return axis;
}

int radial_sign(Field& field,const Axis& axis) {
    auto& grid=field.data.grid;
    auto [nz,ny,nx]=field.data.shape;
    auto stride=std::min(ny,nx)>=32?2:1;
    Values slopes;
    auto n=std::min<Count>(nz,8);
    for (Count i=0;i<n;++i) {
        auto k=(nz-1)*i/(n-1);
        auto c=centre(axis,grid.origin[2]+k*grid.spacing[2]);
        auto plane=field.plane(k);
        Values radius,w;
        for (Count y=0;y<ny;y+=stride) for (Count x=0;x<nx;x+=stride) {
            double r=std::hypot(grid.origin[0]+x*grid.spacing[0]-c[0],grid.origin[1]+y*grid.spacing[1]-c[1]);
            if (std::isfinite(plane.data[y*nx+x]) && r>0) {
                radius.push_back(r);
                w.push_back(plane.data[y*nx+x]);
            }
        }
        if (w.size()>=16) {
            double m=slope(radius,w);
            if (std::isfinite(m) && m) slopes.push_back(m);
        }
    }
    check(!slopes.empty(),"radial W sign is undetermined");
    return median(slopes)>=0?1:-1;
}

} // namespace

std::vector<FibreChain> read_chain_array(const Path& p,const std::string& family,
    std::size_t max_fibres,std::uint64_t seed) {
    check(family=="H" || family=="V" || family=="HV" || family=="all","unknown family");
    check(max_fibres>0,"invalid max_fibres");
    ArrayReader reader(p);
    auto& dims=reader.shape();
    check(dims.size()==2 && (dims[1]==4 || dims[1]==5) && dims[0]<=sample_cap,
        "expected chain rows [id,x,y,z] or [id,x,y,z,family]");
    auto data=load_array(p);
    std::vector<FibreChain> result;
    std::map<std::int64_t,Count> positions;
    for (Count i=0;i<data.data.size();i+=dims[1]) {
        auto row=data.data.data()+i;
        check(std::abs(row[0])<0x1p53 && row[0]==std::trunc(row[0]),"invalid chain ID");
        auto id=static_cast<std::int64_t>(row[0]);
        double tag=dims[1]==5?row[4]:0;
        check(tag==0 || tag==1 || tag==2,"chain family must be 0, 1 or 2");
        std::string label=tag==1?"H":tag==2?"V":"";
        auto [pos,fresh]=positions.emplace(id,result.size());
        if (fresh) result.push_back({id,label,{}});
        auto& f=result.at(pos->second);
        check(f.family==label,"inconsistent family label");
        for (int a=1;a<=3;++a) check(std::isfinite(row[a]),"invalid chain point");
        f.points.push_back({row[1],row[2],row[3]});
    }
    std::erase_if(result,[&](auto& f){
        if (family=="all") return false;
        if (family=="HV") return f.family.empty();
        return !f.family.empty() && family!=f.family;
    });
    if (result.size()>max_fibres) {
        std::sort(result.begin(),result.end(),[](auto& a,auto& b){return a.id<b.id;});
        const auto ranks=sample_ranks(result.size(),max_fibres,seed);
        for (Count i=0;i<max_fibres;++i)
            if (i!=ranks[i]) result[i]=std::move(result[ranks[i]]);
        result.resize(max_fibres);
    }
    return result;
}

namespace {
double distance(const Vec& a,const Vec& b) {
    return std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
}
struct SampleCounts {
    Count resampled=0,invalid=0,no_centre=0,near_axis=0,eligible=0;
};

template<class F> void pieces(const FibreChain& chain,Field& field,const Axis& axis,
                              const Settings& s,Count& total,SampleCounts& counts,F consume) {
    std::vector<Sample> piece;
    auto finish=[&] {
        if (piece.size()>1) consume(piece);
        piece.clear();
    };
    auto& v=chain.points;
    double length=0;
    Count idx=0;
    for (Count i=1;i<v.size();++i) {
        double d=distance(v[i],v[i-1]);
        if (!d) continue;
        check(std::isfinite(d) && (length+d)/s.step<sample_cap,"fibre sampling exceeds limit");
        while (idx*s.step<=length+d) {
            check(++total<=sample_cap,"fibre sampling exceeds limit");
            Vec p;
            double t=(idx++*s.step-length)/d;
            for (int j=0;j<3;++j) p[j]=std::lerp(v[i-1][j],v[i][j],t);
            auto c=centre(axis,p[2]);
            double dx=p[0]-c[0],dy=p[1]-c[1];
            bool centred=p[2]>=axis.front()[2] && p[2]<=axis.back()[2];
            for (int j=0;j<2;++j)
                centred=centred && c[j]>=field.data.grid.origin[j] && c[j]<=field.data.high[j];
            auto value=field.sample(p);
            ++counts.resampled;
            if (!value) {++counts.invalid; finish(); continue;}
            if (!centred) {++counts.no_centre; finish(); continue;}
            if (std::hypot(dx,dy)<s.rmin) {++counts.near_axis; finish(); continue;}
            ++counts.eligible;
            value->turns=std::atan2(dy,dx)/tau;
            if (!piece.empty()) {
                auto prev=piece.back().turns;
                auto delta=std::remainder(value->turns-prev,1.);
                if (std::abs(delta)>.25) finish();
                else value->turns=prev+delta;
            }
            piece.push_back(*value);
        }
        length+=d;
    }
    finish();
}

using Weighted=std::vector<std::pair<double,double>>;
double weighted_median(Weighted values) {
    std::sort(values.begin(),values.end());
    double sum=0,cumulative=0;
    for (auto& item:values) sum+=item.second;
    for (auto [x,w]:values) {
        cumulative+=w;
        if (2*cumulative>=sum) return x;
    }
    return values.back().first;
}
template<class T,class F> Values bootstrap(const Settings& s,const std::vector<T>& v,F evaluate) {
    Pcg64 rng(s.seed);
    Values samples;
    std::vector<T> pick(v.size());
    for (Count b=0;b<s.bootstrap;++b) {
        for (auto& item:pick) item=v[rng.below(v.size())];
        auto value=evaluate(pick);
        if (std::isfinite(value)) samples.push_back(value);
    }
    return samples;
}

struct Fibres {
    std::vector<Sample> horizontal;
    std::vector<std::pair<std::int64_t,Sample>> vertical;
    Count h_chains=0,v_chains=0;
    Estimate h,step;

    Object gather(const std::vector<FibreChain>& chains,Field& field,const Axis& axis,const Settings& s) {
        bool h_only=std::any_of(chains.begin(),chains.end(),[](auto& f){return f.family!="V";});
        Weighted weights;
        Values slopes;
        Count total=0,used=0,n=0,selected=0;
        SampleCounts counts,excluded;
        for (auto& f:chains) {
            double sum=0,span=0;
            h_chains+=f.family=="H";
            v_chains+=f.family=="V";
            bool use=!h_only || f.family!="V";
            selected+=use;
            pieces(f,field,axis,s,total,use?counts:excluded,[&](auto& piece){
                if (f.family=="H") horizontal.insert(horizontal.end(),piece.begin(),piece.end());
                if (f.family=="V") for (auto& pt:piece) vertical.emplace_back(f.id,pt);
                if (!use) return;
                used+=piece.size();
                ++n;
                Values turns,w;
                for (auto& pt:piece) {turns.push_back(pt.turns); w.push_back(pt.w);}
                auto [a,b]=std::minmax_element(turns.begin(),turns.end());
                if (*b-*a<s.turn) return;
                sum+=slope(turns,w)*(*b-*a);
                span+=*b-*a;
            });
            if (span>0) {
                slopes.push_back(sum/span);
                weights.emplace_back(sum/span,span);
            }
        }
        Object report{{"method",word("fibre-w-per-turn-v1")},{"chains_used",num(weights.size())},
            {"counts",Json(Object{{"chains",num(selected)},{"resampled",num(counts.resampled)},
                {"invalid_w",num(counts.invalid)},{"no_centre",num(counts.no_centre)},
                {"near_axis",num(counts.near_axis)},{"dropped_by_cuts",num(counts.eligible-used)},
                {"samples",num(used)},{"pieces",num(n)}})}};
        if (slopes.empty()) {
            report["reason"]=word("No fibre piece spans min_turn.");
            return report;
        }
        auto ci=percentiles(bootstrap(s,weights,weighted_median),{.025,.975});
        bool usable=ci.array()[0].number()*ci.array()[1].number()>0;
        double m=weighted_median(weights),sign=m>0?1:-1;
        double sum=0,support=0;
        for (auto [x,w]:weights) {
            sum+=w;
            if (x*sign>0) support+=w;
        }
        support/=sum;
        if (usable && std::abs(m)>0) {
            step=std::abs(m);
            if (support>=.6) h=sign;
        }
        report.insert({{"w_per_turn",num(rounded(m))},{"w_per_turn_ci95",ci},
            {"w_per_turn_chain_p25_p75",percentiles(slopes,{.25,.75})},{"h",candidate(h)},
            {"h_majority",num(sign)},{"h_support",num(rounded(support))},{"usable",Json(usable)},
            {"turns_covered",num(rounded(sum,10))}});
        if (!h) report["note"]=word("h undetermined. The confidence interval crosses zero or fewer than 60% of the turns agree.");
        return report;
    }

    Estimate offset(Field& field,const Axis& axis,const Settings& s,double handed,double chosen,Object& rep) {
        rep={{"method",word("hv-spatial-offset-v1")},{"h_samples",num(horizontal.size())},
            {"v_samples",num(vertical.size())},{"h_chains",num(h_chains)},{"v_chains",num(v_chains)},
            {"usable",Json(false)}};
        // Index horizontal samples by cubes of side equal to the search radius.
        using Cell=std::array<std::int64_t,3>;
        auto cell=[&](Vec p) {
            Cell result;
            for (int i=0;i<3;++i) {
                double x=(p[i]-field.data.grid.origin[i])/s.hv_radius;
                check(x>=0 && x<0x1p62,"invalid H/V search radius");
                result[i]=static_cast<std::int64_t>(x);
            }
            return result;
        };
        std::map<Cell,std::vector<const Sample*>> index;
        for (auto& q:horizontal) if (distance(q.gradient,{})>0) index[cell(q.point)].push_back(&q);
        std::map<std::int64_t,std::pair<Values,Values>> grouped;
        Count pairs=0;
        for (auto& [id,v]:vertical) {
            if (!distance(v.gradient,{})) continue;
            auto [a,b,c]=cell(v.point);
            double closest=s.hv_radius;
            const Sample* best=nullptr;
            for (auto z=c-1;z<=c+1;++z) for (auto y=b-1;y<=b+1;++y) for (auto x=a-1;x<=a+1;++x) {
                auto it=index.find({x,y,z});
                if (it==index.end()) continue;
                for (auto p:it->second) {
                    auto d=distance(p->point,v.point);
                    if (d<closest) {closest=d; best=p;}
                }
            }
            if (!best) continue;
            auto& g=best->gradient;
            double ds=(v.w-best->w)/chosen-handed*(v.turns-best->turns);
            if (std::abs(ds)>=.45 || std::inner_product(g.begin(),g.end(),v.gradient.begin(),0.)<=0) continue;
            grouped[id].first.push_back(ds);
            grouped[id].second.push_back(ds*2*chosen/(distance(g,{})+distance(v.gradient,{})));
            ++pairs;
        }
        rep["pairs"]=num(pairs);
        rep["v_chains_paired"]=num(grouped.size());
        if (!pairs) {
            rep["reason"]=word("No aligned H/V pairs within the search radius and 0.45 sheets.");
            return {};
        }
        Values sheets,um;
        for (auto& [id,pair]:grouped) {
            sheets.push_back(median(pair.first));
            um.push_back(median(pair.second));
        }
        auto sign=radial_sign(field,axis);
        auto result=median(sheets);
        rep["offset_um_raw"]=num(median(um));
        rep.insert({{"offset_um",num(rounded(median(um),100))},{"offset_outward_um",num(rounded(sign*median(um),100))},
            {"offset_sheets",num(rounded(result,1e6))},{"radial_w_sign",num(sign)},
            {"offset_um_ci95",percentiles(bootstrap(s,um,median),{.025,.975})}});
        if (pairs<s.min_pairs || grouped.size()<4) {
            rep["reason"]=word("Need at least min_hv_pairs pairs on four V chains.");
            return {};
        }
        rep["usable"]=Json(true);
        return result;
    }
};

Values detrend(const Values& v,Count width) {
    Values result(v.size());
    double sum=0;
    auto get=[&](Count i){return v[std::clamp(i,width/2,v.size()-1+width/2)-width/2];};
    for (Count i=0;i<width;++i) sum+=get(i);
    for (Count i=0;i<v.size();++i) {
        result[i]=v[i]-sum/width;
        sum+=get(i+width)-get(i);
    }
    auto avg=mean(result);
    for (auto& x:result) x-=avg;
    return result;
}
Estimate pitch(const Values& v,double step,Count width,const Settings& s) {
    Count lo=std::max<Count>(1,std::ceil(s.pmin/step)),hi=std::min(v.size()/2,Count(s.pmax/step)+1);
    if (hi<=lo+1) return {};
    auto x=detrend(v,width);
    Values corr(hi+1);
    for (Count lag=0;lag<=hi;++lag)
        corr[lag]=std::inner_product(x.begin()+lag,x.end(),x.begin(),0.);
    if (!(corr[0]>0)) return {};
    for (Count i=hi;i>0;--i) corr[i]/=corr[0];
    corr[0]=1;
    std::vector<Count> peaks;
    double floor=corr[1],best=-1;
    for (Count k=2;k<hi;++k) {
        if (k>=lo && corr[k]>corr[k-1] && corr[k]>=corr[k+1] && corr[k]-floor>=.1) {
            peaks.push_back(k);
            best=std::max(best,corr[k]);
        }
        floor=std::min(floor,corr[k]);
    }
    for (auto k:peaks) if (best<=0 || corr[k]>=.75*best) {
        double a=corr[k-1],b=corr[k],c=corr[k+1];
        return step*(k+.5*(a-c)/(a-2*b+c));
    }
    return {};
}

struct Window {
    Values ct,w;
    double m,radius,angle;
};
struct Ct {
    double step;
    Count width;
    std::vector<Window> windows;
    Ct(Volume& scan,Field& field,const Axis& axis,const Settings& s) {
        auto& spacing=scan.grid.spacing;
        step=*std::min_element(spacing.begin(),spacing.end());
        check(s.window/step<sample_cap && s.pmax/step<sample_cap,"CT sampling exceeds limit");
        width=std::max<Count>(3,std::nearbyint(s.pmax/step));
        Count window=std::max<Count>(8,std::nearbyint(s.window/step));
        auto& lo=field.data.grid.origin;
        auto& hi=field.data.high;
        auto a=std::max(lo[2],axis.front()[2]),b=std::min(hi[2],axis.back()[2]);
        if (a>b) {a=lo[2]; b=hi[2];}
        for (Count i=0;i<s.planes;++i) {
            double z=std::lerp(a,b,(i+.5)/s.planes);
            auto c=centre(axis,z);
            c[2]=z;
            for (int d:{0,2,1,3}) {
                int dim=d%2,sign=d>=2?-1:1;
                double reach=sign>0?hi[dim]-c[dim]:c[dim]-lo[dim];
                check((reach-s.rmin)/step<sample_cap,"CT ray exceeds limit");
                Values r,w,y;
                for (Count k=0;s.rmin+k*step<reach;++k) {
                    Vec p=c;
                    r.push_back(s.rmin+k*step);
                    p[dim]+=sign*r.back();
                    auto q=field.sample(p);
                    w.push_back(q?q->w:NAN);
                    y.push_back(q?scan.ct_mean(p):0);
                }
                for (Count k=0;k+window<=r.size();k+=window/2) {
                    if (r[k]<2*s.rmin || std::count(y.begin()+k,y.begin()+k+window,0.)>.05*window ||
                        std::any_of(w.begin()+k,w.begin()+k+window,[](double v){return !std::isfinite(v);})) continue;
                    check(windows.size()<sample_cap/window,"CT windows exceed limit");
                    Values radius(r.begin()+k,r.begin()+k+window),signal(w.begin()+k,w.begin()+k+window);
                    double m=std::abs(slope(radius,signal));
                    windows.push_back({Values(y.begin()+k,y.begin()+k+window),std::move(signal),m,mean(radius),d*.25});
                }
            }
        }
    }

    Estimate sheet_step(const Settings& s,Object& rep) {
        Values slopes,radii,pitches;
        for (auto& win:windows) if (auto p=pitch(win.ct,step,width,s)) {
            slopes.push_back(win.m);
            radii.push_back(win.radius);
            pitches.push_back(*p);
        }
        rep={{"method",word("ct-pitch-times-field-slope-v2")},{"windows",num(slopes.size())}};
        if (slopes.empty()) {
            rep["reason"]=word("No valid CT pitch window.");
            return {};
        }
        auto threshold=.25*median(slopes);
        Values estimates,valid,r;
        for (Count i=0;i<slopes.size();++i) if (slopes[i]>=threshold) {
            estimates.push_back(slopes[i]*pitches[i]);
            valid.push_back(pitches[i]);
            r.push_back(radii[i]);
        }
        rep["flat_windows_dropped"]=num(slopes.size()-valid.size());
        rep["w_per_sheet_p25_p50_p75"]=percentiles(estimates,{.25,.5,.75});
        rep["pitch_um_p25_p50_p75"]=percentiles(valid,{.25,.5,.75});
        auto ordered=r;
        std::sort(ordered.begin(),ordered.end());
        List bins;
        for (int i=0;i<4;++i) {
            auto a=quantile(ordered,.25*i),b=quantile(ordered,.25*(i+1));
            Values v;
            for (Count k=0;k<r.size();++k) if (r[k]>=a && r[k]<=b) v.push_back(estimates[k]);
            if (!v.empty()) bins.emplace_back(Object{{"radius_um",Json(List{num(rounded(a,1)),num(rounded(b,1))})},
                {"w_per_sheet_p50",num(rounded(median(v)))}});
        }
        rep["by_radius"]=Json(std::move(bins));
        auto value=median(estimates);
        if (value>0) return value;
        rep["reason"]=word("No positive sheet step.");
        return {};
    }

    static double wrap(double x) {
        auto y=rounded(x-std::floor(x),1e6);
        return y>=1?0:y;
    }
    Estimate phase(const Settings& s,double h,double sheet,Object& rep) {
        Values slopes,ratios;
        auto spans=[&](const Window& win) {
            auto [a,b]=std::minmax_element(win.w.begin(),win.w.end());
            return (*b-*a)/sheet>=2;
        };
        for (auto& win:windows) if (spans(win)) slopes.push_back(win.m);
        auto threshold=slopes.empty()?0:.25*median(slopes);
        std::vector<Complex> phasors;
        Complex sum{},unit{};
        double amplitude=0;
        for (auto& win:windows) {
            if (!spans(win) || win.m<threshold) continue;
            auto cycles=std::floor(std::abs(win.w.back()-win.w.front())/sheet);
            if (cycles<2) continue;
            Values w,ct;
            for (Count i=0;i<win.w.size();++i)
                if (std::abs(win.w[i]-win.w.front())/sheet<=cycles) {
                    w.push_back(win.w[i]/sheet-h*win.angle);
                    ct.push_back(win.ct[i]);
                }
            if (w.size()<8) continue;
            auto x=detrend(ct,width);
            double sd=std::sqrt(std::inner_product(x.begin(),x.end(),x.begin(),0.)/x.size());
            if (sd<=1e-12) continue;
            double norm=0;
            Complex first{},second{};
            for (Count i=0;i<w.size();++i) {
                Count a=i-(i>0),b=std::min(i+1,w.size()-1);
                double weight=std::abs(w[b]-w[a])/(b-a);
                auto q=std::polar(1.,tau*w[i]);
                first+=weight*x[i]*q;
                second+=weight*x[i]*q*q;
                norm+=weight;
            }
            if (norm<=0) continue;
            first/=sd*norm;
            second/=sd*norm;
            if (std::abs(first)<=1e-12) continue;
            sum+=first;
            unit+=first/std::abs(first);
            amplitude+=std::abs(first);
            phasors.push_back(first);
            ratios.push_back(std::abs(second)/std::abs(first));
        }
        rep={{"method",word("ct-phasor-v1")},{"windows_total",num(slopes.size())},
            {"windows_used",num(phasors.size())},{"usable",Json(false)}};
        if (phasors.empty() || std::abs(sum)<=1e-12*amplitude) {
            rep["reason"]=word("No stable CT phasor.");
            return {};
        }
        auto coherence=std::abs(unit)/phasors.size();
        double value=wrap(std::arg(sum)/tau);
        auto angles=bootstrap(s,phasors,[&](auto& pick){
            auto v=std::accumulate(pick.begin(),pick.end(),Complex{});
            return std::abs(v)>1e-12?std::arg(v*std::conj(sum))/tau:NAN;
        });
        std::sort(angles.begin(),angles.end());
        double lo=angles.empty()?-.5:quantile(angles,.025),hi=angles.empty()?.5:quantile(angles,.975);
        rep.insert({{"phase",num(value)},{"coherence",num(rounded(coherence))},
            {"ci_width",num(rounded(hi-lo))},{"phase_ci95",Json(List{num(wrap(value+lo)),num(wrap(value+hi))})},
            {"second_harmonic_ratio_p50",num(rounded(median(ratios)))}});
        if (phasors.size()<4 || coherence<.35 || hi-lo>.25) {
            rep["reason"]=word("Need four windows, coherence >= 0.35 and CI width <= 0.25.");
            return {};
        }
        rep["usable"]=Json(true);
        return value;
    }
};

void validate_axis(const Axis& axis) {
    check(axis.size()>=2,"need two or more points on the umbilicus");
    for (Count i=0;i<axis.size();++i) {
        for (auto x:axis[i]) check(std::isfinite(x),"non-finite umbilicus");
        if (i) check(axis[i][2]>axis[i-1][2],"umbilicus Z must increase");
    }
}

void check_scale(double h,double step) {
    check(h==1 || h==-1,"h must be +1 or -1");
    check(step>0 && std::isfinite(step),"sheet_step must be positive");
}

} // namespace

Json estimate_hv_offset(const Path& field,const Path& mask,const Geometry& grid,
    const std::vector<FibreChain>& chains,const std::vector<Vec>& axis,
    double h,double sheet_step,const Json& settings) {
    validate_axis(axis);
    check_scale(h,sheet_step);
    const VolumeSource field_src=VolumeSource::open_local(field,false);
    const VolumeSource mask_src=mask.empty()?VolumeSource{}:VolumeSource::open_local(mask,false);
    Volume data(field_src,grid);
    std::optional<Volume> support;
    if (!mask_src.empty()) {
        support.emplace(mask_src,grid);
        check(support->shape==data.shape,"mask shape differs");
    }
    Field input{data,support?&*support:nullptr};
    Settings s(settings,sheet_step);
    Fibres fibres;
    fibres.gather(chains,input,axis,s);
    Object report;
    fibres.offset(input,axis,s,h,sheet_step,report);
    return Json(std::move(report));
}

namespace {
std::string calibrate_spiral_impl(const Path& config,const Path& output,
                                  const detail::StatusBatchTransport* test_transport) {
    namespace fs=std::filesystem;
    auto out=fs::absolute(output).lexically_normal();
    check(!fs::exists(out),"output exists");
    auto digest=artifact_hash(config);
    auto j=read_json(config);
    keys(j,{"field","mask","origin_xyz_um","spacing_xyz_um","geometry_sheet_step","corrected_field",
        "umbilicus","settings","apply_estimates","chains","fibres_afv","fibres_geometry","family",
        "ct","ct_origin_xyz_um","ct_spacing_xyz_um","orientation","sheet_step","h","phase","hv_offset_sheets",
        "cache_dir","online","max_cache_bytes"});
    const auto base_dir=fs::absolute(config).parent_path();
    const VolumeDefaults vol_defaults=parse_volume_defaults(j,base_dir);
    auto src=[&](const char* key) {
        auto value=j.at(key).str();
        check(!value.empty() && value.find('\0')==std::string::npos,"invalid source path");
        return fs::absolute(base_dir/value).lexically_normal();
    };
    Object hashes;
    const VolumeOpenOptions vol_opt{.pin_local=true,.forbidden_output=out};
    auto open_vol=[&](const char* key,bool required) {
        VolumeSource vs=required
            ? VolumeSource::open_required(j,key,base_dir,vol_defaults,vol_opt,test_transport)
            : VolumeSource::open_optional(j,key,base_dir,vol_defaults,vol_opt,test_transport);
        if (!vs.empty()) {
            vs.check_no_output_overlap(out);
            hashes[key]=word(vs.digest());
        }
        return vs;
    };
    const VolumeSource field_vol=open_vol("field",true);
    const VolumeSource mask_vol=open_vol("mask",false);
    const VolumeSource corrected_vol=open_vol("corrected_field",false);
    const VolumeSource ct_vol=open_vol("ct",false);
    for (auto key:{"chains","fibres_afv","fibres_geometry"})
        if (j.has(key)) {
            auto path=src(key);
            if (fs::is_directory(path)) {
                auto rel=fs::weakly_canonical(out).lexically_relative(fs::canonical(path));
                check(!rel.empty() && *rel.begin()=="..","output inside source");
            }
            hashes[key]=word(artifact_hash(path));
        }
    auto geometry=number(j,"geometry_sheet_step",1.);
    check_scale(number(j,"h",1),geometry);
    auto settings=j.has("settings")?j.at("settings"):Json(Object{});
    Settings s(settings,geometry);
    bool apply=j.has("apply_estimates") && j.at("apply_estimates").boolean();
    Geometry grid;
    if (j.has("origin_xyz_um")) grid.origin=vector3(j.at("origin_xyz_um"));
    if (j.has("spacing_xyz_um")) grid.spacing=vector3(j.at("spacing_xyz_um"));
    Volume data(field_vol,grid);
    std::optional<Volume> support,corrected,scan;
    if (!mask_vol.empty()) {
        support.emplace(mask_vol,grid);
        check(support->shape==data.shape,"mask shape differs");
    }
    Field raw{data,support?&*support:nullptr};
    Object info;
    Axis axis;
    if (j.has("umbilicus")) {
        for (auto& p:j.at("umbilicus").array()) axis.push_back(vector3(p));
        info={{"method",word("given")},{"points",num(axis.size())}};
    } else axis=detect(raw,s,info);
    validate_axis(axis);
    if (!corrected_vol.empty()) {
        corrected.emplace(corrected_vol,grid);
        check(corrected->shape==data.shape,"corrected field shape differs");
    }
    Field field{corrected?*corrected:data,raw.support};
    List points;
    for (auto p:axis) points.push_back(xyz(p));
    Object recipe{{"umbilicus",Json(std::move(points))}};
    Object report{{"schema",word("winding-native-spiral-calibration-v1")},{"settings",settings},
        {"config_sha256",word(digest)},{"source_sha256",Json(hashes)},{"apply_estimates",Json(apply)},
        {"umbilicus",Json(std::move(info))},{"recipe",word("recipe.json")}};
    Fibres fibres;
    check(!(j.has("chains") && j.has("fibres_afv")),"choose either chains or fibres_afv");
    check(j.has("fibres_afv") || !j.has("fibres_geometry"),"fibres_geometry needs fibres_afv");
    if (j.has("chains") || j.has("fibres_afv")) {
        auto family=j.has("family")?j.at("family").str():"H";
        check(family=="H" || family=="V" || family=="HV" || family=="all","unknown family");
        auto chains=j.has("chains")?read_chain_array(src("chains"),family,s.max_fibres,s.seed):
            read_fibre_chains(src("fibres_afv"),j.has("fibres_geometry")?src("fibres_geometry"):Path{},
                              family,s.max_fibres,s.seed);
        report["fibres"]=Json(fibres.gather(chains,field,axis,s));
    } else check(!j.has("family"),"family needs fibres");
    Estimate ct_step;
    std::optional<Ct> ct;
    if (!ct_vol.empty()) {
        auto frame=grid;
        if (j.has("ct_origin_xyz_um")) frame.origin=vector3(j.at("ct_origin_xyz_um"));
        if (j.has("ct_spacing_xyz_um")) frame.spacing=vector3(j.at("ct_spacing_xyz_um"));
        scan.emplace(ct_vol,frame,3);
        ct.emplace(*scan,field,axis,s);
        Object rep;
        ct_step=ct->sheet_step(s,rep);
        rep["source"]=ct_vol.is_remote()?word(ct_vol.cache()->stats().canonical_url)
            :(j.at("ct").is_string()?j.at("ct"):j.at("ct").at("path"));
        report["ct"]=Json(std::move(rep));
    } else check(!j.has("ct_origin_xyz_um") && !j.has("ct_spacing_xyz_um"),"CT geometry needs ct");
    double chosen=geometry;
    std::string origin="geometry";
    if (j.has("sheet_step")) {chosen=j.at("sheet_step").number(); origin="request";}
    else if (apply && ct_step) {chosen=*ct_step; origin="ct_estimate";}
    else if (apply && fibres.step) {chosen=*fibres.step; origin="fibres_estimate";}
    check_scale(1,chosen);
    recipe["sheet_step"]=num(chosen);
    report["sheet_step"]=Json(Object{{"chosen",num(rounded(chosen))},{"source",word(origin)},
        {"ct_estimate",candidate(ct_step)},{"fibres_estimate",candidate(fibres.step)}});
    Estimate h,catalog;
    Json h_source;
    if (j.has("h")) {h=j.at("h").number(); h_source=word("request");}
    if (j.has("orientation")) {
        auto& o=j.at("orientation");
        const char *top="z_direction_is_top_to_bottom",*left="left_handed_coordinates",*sense="spiral_outward_sense";
        keys(o,{top,left,sense});
        int sign=radial_sign(field,axis);
        Object orient=o.object();
        orient["radial_w_sign"]=num(sign);
        for (auto k:{top,left}) if (o.has(k)) o.at(k).boolean();
        if (o.has(top) && o.has(left)) {
            catalog=sign*(o.at(top).boolean()==o.at(left).boolean()?1:-1);
            orient["catalog_spiral_outward_sense"]=word(*catalog*sign>0?"CW":"ACW");
        }
        if (o.has(sense)) {
            auto dir=o.at(sense).str();
            check(dir=="CW" || dir=="ACW","invalid spiral_outward_sense");
            double inferred=sign*(dir=="CW"?1:-1);
            check(!h || *h==inferred,"h contradicts spiral_outward_sense");
            if (!h) {h=inferred; h_source=word(sense);}
            if (!catalog) catalog=inferred;
        } else if (!h && apply && catalog) {h=catalog; h_source=word("catalog");}
        orient["catalog_h"]=candidate(catalog);
        if (h || catalog) {
            auto effective=h?*h:*catalog;
            orient[sense]=word(effective*sign>0?"CW":"ACW");
            if (catalog && *catalog!=effective) orient["sense_override"]=Json(true);
        }
        report["orientation"]=Json(std::move(orient));
    }
    if (!h && apply && fibres.h) {h=fibres.h; h_source=word("fibres_estimate");}
    if (h) recipe["h"]=num(*h);
    report["h"]=Json(Object{{"value",candidate(h)},{"source",h_source},
        {"catalog_estimate",candidate(catalog)},{"fibres_estimate",candidate(fibres.h)}});
    Object phase;
    Estimate value;
    if (ct && h) value=ct->phase(s,*h,chosen,phase);
    if (j.has("phase")) {
        value=j.at("phase").number();
        check(*value>=0 && *value<1,"phase outside [0,1)");
        phase["source"]=word("request");
    } else if (value) phase["source"]=word("ct_phasor");
    phase["value"]=value?num(*value):Json{};
    report["phase"]=Json(std::move(phase));
    if (value && (apply || j.has("phase"))) recipe["phase"]=num(*value);
    if (h && fibres.h_chains && fibres.v_chains) {
        Object hv;
        auto offset=fibres.offset(field,axis,s,*h,chosen,hv);
        if (offset) {
            if (apply) recipe["hv_offset_sheets"]=num(rounded(*offset,1e6));
            if (value) {
                hv["recto_phase_estimate"]=num(Ct::wrap(*value-.5 * *offset));
                hv["verso_phase_estimate"]=num(Ct::wrap(*value+.5 * *offset));
            }
        }
        report["hv_offset"]=Json(std::move(hv));
    }
    if (j.has("hv_offset_sheets")) {
        double offset=j.at("hv_offset_sheets").number();
        check(std::abs(offset)<1,"absolute HV offset must be less than one sheet");
        recipe["hv_offset_sheets"]=num(offset);
    }
    check(artifact_hash(config)==digest,"config changed");
    field_vol.verify_pin();
    mask_vol.verify_pin();
    corrected_vol.verify_pin();
    ct_vol.verify_pin();
    for (auto key:{"chains","fibres_afv","fibres_geometry"})
        if (j.has(key)) check(artifact_hash(src(key))==hashes.at(key).str(),"source changed");
    Object remote_sources;
    if (field_vol.is_remote()) remote_sources.emplace("field",field_vol.remote_receipt_json());
    if (mask_vol.is_remote()) remote_sources.emplace("mask",mask_vol.remote_receipt_json());
    if (corrected_vol.is_remote()) remote_sources.emplace("corrected_field",corrected_vol.remote_receipt_json());
    if (ct_vol.is_remote()) remote_sources.emplace("ct",ct_vol.remote_receipt_json());
    if (!remote_sources.empty()) report["remote_sources"]=Json(std::move(remote_sources));
    if (h) report["turn"]=word("turn.json");
    auto result=Json(std::move(report)).dump();
    fs::create_directories(out.parent_path());
    transaction::Staging stage(out.parent_path());
    transaction::save_json(stage.path()/"recipe.json",Json(recipe).dump());
    if (h) {
        recipe.erase("sheet_step");
        Json turn(std::move(recipe));
        parse_turn(turn);
        transaction::save_json(stage.path()/"turn.json",turn.dump());
    }
    transaction::save_json(stage.path()/"SPIRAL-CALIBRATION.json",result);
    stage.publish(out);
    return result;
}
} // namespace

std::string calibrate_spiral(const Path& config,const Path& output) {
    return calibrate_spiral_impl(config,output,nullptr);
}

namespace detail {
std::string calibrate_spiral_with_transport(const Path& config,const Path& output,
                                            StatusBatchTransport transport) {
    return calibrate_spiral_impl(config,output,&transport);
}
} // namespace detail
} // namespace wf::flow
