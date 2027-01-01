#include "wf/correction.hpp"
#include "wf/afv.hpp"
#include "wf/calibration.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"
#include "wf/sampling.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <openssl/evp.h>

namespace wf::flow {
namespace {
using I = std::size_t;
using ID = std::int64_t;
using Values = std::vector<double>;
using Object = Json::Object;
using List = Json::List;
constexpr double pi = std::numbers::pi;
constexpr I sample_limit = 8u << 20;
constexpr double ridge = 1e-9, tolerance = 1e-5;
constexpr I iterations = 300;

void check(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}

Json word(const std::string& v) { return Json(v); }
Json num(I v) { return Json(Json::Number{std::to_string(v)}); }
// Round-trip JSON numbers in the sidecar like json.dumps(float).
Json real(double v) {
    check(std::isfinite(v),"nonfinite correction value");
    char bytes[64];
    auto form = std::abs(v)>=1e16 || (v && std::abs(v)<1e-4)
        ? std::chars_format::scientific : std::chars_format::fixed;
    const auto result = std::to_chars(bytes,bytes+sizeof(bytes),v,form);
    check(result.ec==std::errc(),"invalid correction number");
    std::string s(bytes,result.ptr);
    if (s.find_first_of(".e")==std::string::npos) s+=".0";
    return Json(Json::Number{s});
}
Json vector_json(Vec v) { return Json(List{real(v[0]),real(v[1]),real(v[2])}); }
Json shape_json(Shape v) { return Json(List{num(v[0]),num(v[1]),num(v[2])}); }
Vec vector_of(const Json& j) {
    const auto& a=j.array();
    check(a.size()==3,"expected XYZ vector");
    return {a[0].number(),a[1].number(),a[2].number()};
}
std::string hash_text(const std::string& value) {
    std::array<unsigned char, 32> bytes{};
    unsigned count = 0;
    if (EVP_Digest(value.data(), value.size(), bytes.data(), &count, EVP_sha256(), nullptr) != 1 ||
        count != bytes.size()) {
        throw std::runtime_error("SHA-256 failed");
    }
    std::string result;
    result.reserve(64);
    for (auto b:bytes) {
        constexpr char hex[]="0123456789abcdef";
        result+=hex[b/16]; result+=hex[b%16];
    }
    return result;
}

double positive(const Json& j,const char* key,double fallback) {
    const double v=j.has(key)?j.at(key).number():fallback;
    check(v>0,"correction settings must be positive");
    return v;
}
I count(const Json& j,const char* key,I fallback,I hi) {
    I v=j.has(key)?j.at(key).size_value():fallback;
    check(v>0 && v<=hi,"correction budget outside limits");
    return v;
}
I nearest(double ratio) {
    check(ratio>=0 && std::isfinite(ratio),"invalid correction stride");
    return std::max<I>(1,I(std::nearbyint(std::min(ratio,double(sample_limit)))));
}
double distance(Vec a,Vec b) {
    const auto d=std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
    check(std::isfinite(d),"nonfinite distance");
    return d;
}
double wrap(double t) {
    return t>=pi?t-2*pi:(t< -pi?t+2*pi:t);
}
double median(Values v) {
    check(!v.empty(),"empty correction sample");
    const auto mid=v.begin()+v.size()/2;
    std::nth_element(v.begin(),mid,v.end());
    return v.size()%2?*mid:std::midpoint(*mid,*std::max_element(v.begin(),mid));
}
struct Settings {
    Geometry grid;
    std::vector<Vec> axis;
    double step, h, r_min, fibre_step, delta, cap, smooth, support, spacing;
    I max_nodes;
    bool lattice;
    explicit Settings(const Json& j) :
        grid{vector_of(j.at("origin_xyz_um")),vector_of(j.at("spacing_xyz_um"))},
        step(positive(j,"sheet_step",0)), h(j.at("h").integer()),
        r_min(positive(j,"fibre_r_min_um",1000)), fibre_step(positive(j,"fibre_step_um",100)),
        delta(positive(j,"delta",.3)), cap(positive(j,"gradient_cap",.2)),
        smooth(positive(j,"smoothness",1)), support(positive(j,"support_weight",18)),
        spacing(positive(j,"lattice_spacing_um",2000)),
        max_nodes(count(j,"max_lattice_nodes",20000,20000)),
        lattice(!j.has("model") || j.at("model").str()=="lattice") {
        for(double s:grid.spacing) check(s>0,"invalid field spacing");
        check(h==1 || h==-1,"invalid handedness");
        check(lattice || j.at("model").str()=="affine","unknown correction model");
        for (auto& p:j.at("umbilicus").array()) {
            auto xyz=vector_of(p);
            check(axis.empty() || xyz[2]>axis.back()[2],"unordered umbilicus");
            axis.push_back(xyz);
        }
        check(axis.size()>=2,"incomplete umbilicus");
    }
};
struct Sample {
    Vec point;
    double s=0, slope=0, angle=0, prior=1;
    ID id=0;
    I piece=0;
};
using Samples = std::vector<Sample>;

// One cache line is a 64-cell cube with one additional corner plane.
struct Sampler {
    const Settings& opt;
    ArrayReader reader;
    std::optional<ArrayReader> valid;
    Shape shape{}, lo{}, hi{};
    Array w, mask;
    Sampler(const Settings& o,const Path& f,const Path& m):opt(o),reader(f) {
        const auto& dims=reader.shape();
        check(dims.size()==3,"expected ZYX field");
        std::copy(dims.begin(),dims.end(),shape.begin());
        for(I d:shape) check(d>=2,"trilinear sampling needs at least two nodes");
        for(I i=0;i<3;++i)
            check(std::isfinite(o.grid.origin[i]+(shape[2-i]-1)*o.grid.spacing[i]),"unbounded field grid");
        if(!m.empty()) {
            valid.emplace(m);
            check(valid->shape()==dims,"field mask mismatch");
        }
    }
    bool sample(Sample& a) {
        const Vec& p=a.point;
        const auto& g=opt.grid;
        const auto& axis=opt.axis;
        if(p[2]<axis.front()[2] || p[2]>axis.back()[2]) return false;
        const auto b=std::lower_bound(axis.begin()+1,axis.end(),p[2],
            [](Vec v,double z){return v[2]<z;});
        const auto& l=*(b-1);
        double t=(p[2]-l[2])/((*b)[2]-l[2]);
        Vec c{}, frac{};
        Shape base{};
        bool miss=false;
        for(I i=0;i<3;++i) {
            I k=2-i;
            c[i]=std::lerp(l[i],(*b)[i],t);
            if(i<2 && (c[i]<g.origin[i] || c[i]>g.origin[i]+g.spacing[i]*(shape[k]-1))) return false;
            double u=(p[i]-g.origin[i])/g.spacing[i];
            if(!(u>=0 && u<=shape[k]-1)) return false;
            base[k]=std::min(I(u),shape[k]-2); frac[i]=u-base[k];
            miss|=base[k]<lo[k] || base[k]+1>=hi[k];
        }
        if(std::hypot(p[0]-c[0],p[1]-c[1])<opt.r_min) return false;
        if(miss) {
            for(I i=0;i<3;++i) {
                lo[i]=base[i]/64*64;
                hi[i]=std::min(shape[i],lo[i]+65);
            }
            w=reader.crop(lo,hi);
            if(valid) mask=valid->crop(lo,hi);
        }
        double val=0;
        Vec gradient{};
        for(I n=0;n<8;++n) {
            Vec weight{},sign{};
            I idx=0;
            for(I i=0;i<3;++i) {
                I corner=(n>>(2-i))&1;
                idx=idx*w.shape[i]+base[i]-lo[i]+corner;
                weight[2-i]=corner?frac[2-i]:1-frac[2-i];
                sign[2-i]=corner?1:-1;
            }
            if(valid) {
                check(mask.data[idx]==0 || mask.data[idx]==1,"expected binary mask");
                if(!mask.data[idx]) return false;
            }
            double v=w.data[idx];
            if(!std::isfinite(v)) return false;
            val+=v*weight[0]*weight[1]*weight[2];
            for(I i=0;i<3;++i) gradient[i]+=v*sign[i]*weight[(i+1)%3]*weight[(i+2)%3];
        }
        for(I i=0;i<3;++i) gradient[i]/=g.spacing[i];
        a.angle=std::atan2(p[1]-c[1],p[0]-c[0]);
        a.slope=distance(gradient,{});
        a.s=val/opt.step;
        check(std::isfinite(a.s),"nonfinite field statistic");
        return true;
    }
};
struct Gather {
    Samples train, test;
    I next=0, sampled=0, dropped=0, invalid=0;
    void chain(Sampler& reader, const FibreChain& chain, double offset) {
        const auto& opt=reader.opt;
        const auto& p=chain.points;
        if(p.size()<2) return;
        auto& out=chain.id%2?test:train;
        I start=out.size(), index=0;
        double length=0, angle=0, last=0;
        auto cut=[&]{
            if(out.size()==start+1) out.pop_back();
            if(out.size()>start) ++next;
            start=out.size();
        };
        for(I i=1;i<p.size();++i) {
            const auto d=distance(p[i],p[i-1]);
            if(!d) continue;
            check(std::isfinite(length+d),"unbounded fibre");
            for(;index*opt.fibre_step<=length+d;++index) {
                check(++sampled<=sample_limit,"too many correction samples");
                const double t=(index*opt.fibre_step-length)/d;
                Sample a{};
                for(I k=0;k<3;++k) a.point[k]=std::lerp(p[i-1][k],p[i][k],t);
                if(!reader.sample(a)) {++invalid; cut(); continue;}
                const double increment=wrap(a.angle-last);
                if(std::abs(increment)>pi/2) cut();
                angle=out.size()==start?a.angle:angle+increment;
                last=a.angle;
                a.s-=opt.h*angle/(2*pi);
                if(chain.family=="V") a.s-=offset*a.slope/opt.step;
                check(std::isfinite(a.s),"nonfinite chain statistic");
                a.id=chain.id; a.piece=next;
                out.push_back(a);
            }
            length+=d;
        }
        cut();
    }
};

// Each nonempty row has either three affine terms or eight cell corners.
struct Row {
    std::array<std::uint16_t,8> node{};
    std::array<double,8> value{};
    I count=0;
    void put(I i,double v) { node[count]=std::uint16_t(i); value[count++]=v; }
    double dot(const Values& x) const {
        double v=0;
        for(I j=0;j<count;++j) v+=x[node[j]]*value[j];
        return v;
    }
    void add(Values& x,double y) const {
        for(I j=0;j<count;++j) x[node[j]]+=y*value[j];
    }
};

struct Model {
    Vec low, high, origin{};
    double scale=0;
    Shape shape{}, stride{};
    Values c, support;
    explicit Model(const Samples& samples,const Settings& opt)
        :low(samples.front().point),high(low) {
        for(auto& a:samples) for(I d=0;d<3;++d) {
            low[d]=std::min(low[d],a.point[d]); high[d]=std::max(high[d],a.point[d]);
            origin[d]+=a.point[d];
        }
        if(!opt.lattice) {
            c.resize(3);
            for(I d=0;d<3;++d) {
                origin[d]/=samples.size();
                scale=std::max(scale,(high[d]-low[d])/2);
            }
            check(std::isfinite(scale) && scale>0,"zero training extent");
            return;
        }
        scale=opt.spacing;
        I nodes=1;
        for(int d=2;d>=0;--d) {
            double first=std::floor(low[d]/scale);
            origin[d]=first*scale;
            double n=std::max(std::ceil(high[d]/scale)-first+1,2.);
            check(n<=opt.max_nodes/nodes,"correction lattice exceeds max_lattice_nodes");
            shape[d]=I(n); stride[d]=nodes; nodes*=shape[d];
        }
        c.resize(nodes); support.resize(nodes);
    }
    Row row(Vec point) const {
        Row r;
        if(support.empty()) {
            for(I d=0;d<3;++d) r.put(d,(std::clamp(point[d],low[d],high[d])-origin[d])/scale);
            return r;
        }
        I base=0;
        Vec t{};
        for(I d=0;d<3;++d) {
            double u=std::clamp((point[d]-origin[d])/scale,0.,double(shape[d]-1));
            check(std::isfinite(u),"invalid lattice coordinate");
            I first=std::min(I(u),shape[d]-2);
            t[d]=u-first;
            base+=stride[d]*first;
        }
        for(I n=0;n<8;++n) {
            I index=base;
            double v=1;
            for(I d=0;d<3;++d) {
                if(n&(1u<<d)) {index+=stride[d]; v*=t[d];}
                else v*=1-t[d];
            }
            r.put(index,v);
        }
        return r;
    }
    I coord(I i,I d) const {return i/stride[d]%shape[d];}
    double finish(Object& report) {
        if(support.empty()) return distance({c[0],c[1],c[2]},{})/scale;
        std::vector<I> known;
        double mean=0;
        for(I i=0;i<c.size();++i) if(support[i]) {known.push_back(i); mean+=c[i];}
        check(!known.empty(),"no supported correction node");
        mean/=known.size();
        for(I i:known) c[i]-=mean;
        // The nearest node wins. Break ties by Z, then Y, then X.
        std::sort(known.begin(),known.end(),[&](I a,I b) {
            for(int d=2;d>=0;--d) if(coord(a,d)!=coord(b,d)) return coord(a,d)<coord(b,d);
            return false;
        });
        for(I i=0;i<c.size();++i) if(!support[i]) {
            double best=std::numeric_limits<double>::infinity();
            for(I k:known) {
                double sum=0;
                for(I d=0;d<3;++d) {
                    double diff=double(coord(k,d))-coord(i,d);
                    sum+=diff*diff;
                }
                if(sum<best) {c[i]=c[k]; best=sum;}
            }
        }
        I cells=0;
        double slope=0;
        for(I i=0;i<c.size();++i) {
            if(coord(i,0)+1==shape[0] || coord(i,1)+1==shape[1] || coord(i,2)+1==shape[2]) continue;
            Vec bound{};
            bool full=true;
            for(I j=0;j<8;++j) {
                I a=i+(j&1)*stride[0]+((j>>1)&1)*stride[1]+(j>>2);
                full&=support[a]!=0;
                for(I d=0;d<3;++d) if(!(j&(1u<<d)))
                    bound[d]=std::max(bound[d],std::abs(c[a]-c[a+stride[d]]));
            }
            if(full) {slope=std::max(slope,distance(bound,{})/scale); ++cells;}
        }
        check(cells,"no lattice cell with eight supported corners");
        report["nodes"]=num(c.size());
        report["supported_nodes"]=num(known.size());
        report["supported_cells"]=num(cells);
        return slope;
    }
    Json write(const Path& path) const {
        if(support.empty()) return Json(Object{{"kind",word("affine")},
            {"gradient",vector_json({c[0]/scale,c[1]/scale,c[2]/scale})},
            {"reference",vector_json(origin)},{"support_box",Json(List{vector_json(low),vector_json(high)})}});
        auto payload=[&](const std::string& name,const Values& v,const std::string& dtype) {
            auto file=path/name;
            save_array(file,Array{{shape[0],shape[1],shape[2]},v},dtype);
            return Json(Object{{"file",word(name)},{"dtype",word(dtype)},{"shape",shape_json(shape)},
                {"sha256",word(file_hash(file))},{"bytes",num(std::filesystem::file_size(file))}});
        };
        return Json(Object{{"kind",word("lattice")},{"origin",vector_json(origin)},{"spacing",real(scale)},
            {"shape_xyz",shape_json(shape)},{"arrays",Json(Object{
                {"c",payload("c.npy",c,"<f8")},{"support",payload("support.npy",support,"|b1")}})}});
    }
};

double inner(const Values& a,const Values& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}

// Three gradient columns and the right hand side. Givens rotations retain
// only the upper triangular factor. Do not square the condition number
// when parallel fibres constrain fewer than three directions.
struct AffineQR {
    using Line=std::array<long double,4>;
    std::array<Line,3> r{};

    void add(Line a) {
        for(I d=0;d<3;++d) if(a[d]!=0) {
            auto& top=r[d];
            const auto norm=std::hypot(top[d],a[d]);
            const auto c=top[d]/norm, s=a[d]/norm;
            top[d]=norm;
            for(I k=d+1;k<4;++k) {
                const auto v=top[k];
                top[k]=c*v+s*a[k];
                a[k]=c*a[k]-s*v;
            }
        }
    }
    // Diagnostic only. Pivot both rows and columns of the 3x3 design
    // factor before the ridge rows make it nonsingular.
    I rank() const {
        auto t=r;
        long double cutoff=0;
        for(I d=0;d<3;++d) {
            I row=d,col=d;
            for(I i=d;i<3;++i) for(I j=d;j<3;++j)
                if(std::abs(t[i][j])>std::abs(t[row][col])) {row=i;col=j;}
            const auto pivot=std::abs(t[row][col]);
            if(!d) cutoff=64*std::numeric_limits<double>::epsilon()*pivot;
            if(pivot<=cutoff) return d;
            std::swap(t[row],t[d]);
            for(auto& a:t) std::swap(a[col],a[d]);
            for(I i=d+1;i<3;++i) for(I j=d+1;j<3;++j)
                t[i][j]-=(t[i][d]/t[d][d])*t[d][j];
        }
        return 3;
    }
    void solve(Values& x,long double load) {
        check(load>0 && std::isfinite(load),"invalid affine ridge");
        for(I d=0;d<3;++d) {
            Line a{};
            a[d]=std::sqrt(load);
            add(a);
        }
        for(I d=3;d-->0;) {
            for(I j=d+1;j<3;++j) r[d][3]-=r[d][j]*r[j][3];
            r[d][3]/=r[d][d];
            x[d]=static_cast<double>(r[d][3]);
        }
    }
};

// Eliminate the free offset per piece by subtracting its weighted mean.
// This is the Schur complement of the reference fit. Use matrix-free PCG
// so that the lattice normal matrix never needs a dense allocation.
struct Fit {
    Model& model;
    const Settings& opt;
    std::vector<Row> rows;
    std::vector<I> ends;
    std::vector<std::pair<I,I>> edges;
    Values weights, signal, residual, values;
    I active=0, affine_rank=0;
    Fit(Model& m,const Settings& settings,const Samples& samples)
        :model(m),opt(settings),residual(samples.size()),values(samples.size()) {
        Values mass(m.c.size());
        rows.reserve(samples.size());
        for(I i=0;i<samples.size();++i) {
            const auto& a=samples[i];
            if(i && a.piece!=samples[i-1].piece) ends.push_back(i);
            rows.push_back(m.row(a.point));
            rows.back().add(mass,a.prior);
            weights.push_back(a.prior);
            signal.push_back(a.s);
        }
        ends.push_back(samples.size());
        center(signal,false);
        if(!opt.lattice) {active=3; return;}
        for(I i=0;i<mass.size();++i) if(mass[i]>0) {
            ++active;
            m.support[i]=mass[i]>=opt.support;
            for(I d=0;d<3;++d) if(m.coord(i,d) && mass[i-m.stride[d]]>0)
                edges.emplace_back(i,i-m.stride[d]);
        }
    }
    void center(Values& x,bool weighted=true) const {
        I begin=0;
        for(I end:ends) {
            double w=0,sum=0;
            for(I j=begin;j<end;++j) {
                double a=weighted?weights[j]:1;
                sum+=a*x[j]; w+=a;
            }
            for(I j=begin;j<end;++j) x[j]-=sum/w;
            begin=end;
        }
    }
    void solve_affine() {
        AffineQR qr;
        long double trace=0;
        I begin=0;
        for(I end:ends) {
            AffineQR::Line mean{};
            long double mass=0;
            for(I i=begin;i<end;++i) {
                const long double w=weights[i];
                if(!w) continue;
                AffineQR::Line a{};
                for(I d=0;d<3;++d) {
                    a[d]=rows[i].value[d];
                    trace+=w*a[d]*a[d];
                }
                a[3]=-signal[i];
                // Adding a sample to a weighted piece increases its centered
                // sum of squares by M*w/(M+w) times the squared deviation
                // from its previous mean. Apply that identity to the whole
                // augmented row to remove the offset without cancellation.
                const auto next=mass+w;
                const auto scale=std::sqrt((mass/next)*w);
                for(I d=0;d<4;++d) {
                    const auto diff=a[d]-mean[d];
                    mean[d]+=(w/next)*diff;
                    a[d]=scale*diff;
                }
                if(mass) qr.add(a);
                mass=next;
            }
            check(mass>0,"empty affine piece");
            begin=end;
        }
        affine_rank=qr.rank();
        // The reference uses the mean uncentered gradient diagonal.
        qr.solve(model.c,ridge*(trace>0?trace/3:1));
    }
    void solve() {
        if(!opt.lattice) return solve_affine();
        const I n=model.c.size();
        Values diag(n),r(n),z(n),p(n),ap(n);
        for(auto [i,j]:edges) {diag[i]+=opt.smooth; diag[j]+=opt.smooth;}
        residual=signal;
        center(residual);
        for(I i=0;i<rows.size();++i) {
            const auto& a=rows[i];
            a.add(r,-weights[i]*residual[i]);
            for(I k=0;k<a.count;++k) diag[a.node[k]]+=weights[i]*a.value[k]*a.value[k];
        }
        double scale=std::accumulate(diag.begin(),diag.end(),0.)/active;
        double load=ridge*(scale>0?scale:1);
        for(double& v:diag) v+=load;
        auto& x=model.c;
        std::fill(x.begin(),x.end(),0);
        double limit=inner(r,r)*1e-24,last=0;
        for(I it=0;inner(r,r)>limit;++it) {
            check(it<4*n+64,"correction inner solver did not converge");
            for(I i=0;i<n;++i) z[i]=r[i]/diag[i];
            double rz=inner(r,z);
            for(I i=0;i<n;++i) {
                p[i]=z[i]+(it?rz/last:0.)*p[i];
                ap[i]=load*p[i];
            }
            for(I i=0;i<rows.size();++i) residual[i]=rows[i].dot(p);
            center(residual);
            for(I i=0;i<rows.size();++i) rows[i].add(ap,weights[i]*residual[i]);
            for(auto [i,j]:edges) {
                double d=opt.smooth*(p[i]-p[j]);
                ap[i]+=d; ap[j]-=d;
            }
            double alpha=rz/inner(p,ap);
            check(std::isfinite(alpha) && alpha>0,"singular correction fit");
            for(I i=0;i<n;++i) {x[i]+=alpha*p[i]; r[i]-=alpha*ap[i];}
            last=rz;
        }
    }
    Json run(const Samples& samples) {
        Values slopes;
        std::set<ID> ids;
        for(auto& s:samples) {slopes.push_back(s.slope); ids.insert(s.id);}
        double density=median(std::move(slopes))/opt.step;
        check(density>0,"zero field sheet density");
        I it=0;
        while(++it<=iterations) {
            solve();
            double change=0;
            for(I i=0;i<rows.size();++i) {
                double v=rows[i].dot(model.c);
                check(std::isfinite(v),"singular correction fit");
                change=std::max(change,std::abs(v-values[i]));
                values[i]=v; residual[i]=signal[i]+v;
            }
            center(residual);
            if(it>=2 && change<=tolerance) break;
            for(I i=0;i<rows.size();++i)
                weights[i]=samples[i].prior*(opt.delta/std::max(opt.delta,std::abs(residual[i])));
        }
        check(it<=iterations,"correction fit did not converge");
        I outside=0;
        for(auto& r:residual) {r=std::abs(r); outside+=r>opt.delta;}
        double limit=opt.cap*density;
        Object diagnostics{{"samples",num(samples.size())},{"pieces",num(ends.size())},{"chains",num(ids.size())},
            {"iterations",num(it)},{"residual_rms",real(std::sqrt(inner(residual,residual)/residual.size()))},
            {"residual_median_abs",real(median(std::move(residual)))},{"outside_delta",num(outside)},
            {"gradient_limit",real(limit)},{"solved_nodes",num(active)}};
        if(!opt.lattice) diagnostics["affine_rank"]=num(affine_rank);
        double slope=model.finish(diagnostics);
        check(slope<=limit,"correction gradient exceeds cap");
        diagnostics["max_gradient"]=real(slope);
        Object settings{{"sheets_per_unit",real(density)},{"gradient_cap",real(opt.cap)},
            {"delta",real(opt.delta)},{"ridge",real(ridge)},{"irls_tolerance",real(tolerance)},
            {"irls_iterations",num(iterations)},{"model",word(opt.lattice?"lattice":"affine")}};
        if(opt.lattice) {
            settings["smoothness"]=real(opt.smooth); settings["support_weight"]=real(opt.support);
            settings["spacing"]=real(opt.spacing);
        }
        return Json(Object{{"settings",Json(settings)},{"diagnostics",Json(diagnostics)}});
    }
};

double quantile(const Values& sorted,double q) {
    double x=q*(sorted.size()-1);
    return std::lerp(sorted[I(x)],sorted[I(std::ceil(x))],x-I(x));
}

struct Distribution {
    using Pair=std::pair<double,I>;
    std::vector<Pair> pairs;
    double weighted(const std::vector<I>& counts,I threshold) const {
        I sum=0;
        for(auto [value,i]:pairs) if((sum+=counts[i])>=threshold) return value;
        throw std::logic_error("empty weighted sample");
    }
    Json stats(Object stats) {
        std::sort(pairs.begin(),pairs.end());
        if(!pairs.empty()) {
            Values sorted;
            I small=0;
            for(auto [v,i]:pairs) {sorted.push_back(v); small+=v<=.25;}
            stats["median"]=real(quantile(sorted,.5));
            stats["p90"]=real(quantile(sorted,.90));
            stats["share_below_quarter_sheet"]=real(double(small)/pairs.size());
        }
        return Json(stats);
    }
};

// A multinomial draw is a sequence of binomials conditioned on the remaining
// population. At uniform probabilities the expected count per chain is one.
I binomial(Pcg64& rng,I n,double p) {
    if(p>.5) return n-binomial(rng,n,1-p);
    if(!p || !n) return 0;
    if(n*p>30) {
        I hits=0;
        for(I i=0;i<n;++i) hits+=rng.uniform()<p;
        return hits;
    }
    const double q=1-p, first=std::exp(n*std::log(q));
    const I bound=std::min(n,I(n*p+10*std::sqrt(n*p*q+1)));
    for(;;) {
        double mass=first,draw=rng.uniform();
        for(I k=0;k<=bound;++k) {
            if(draw<=mass) return k;
            draw-=mass;
            mass*=double(n-k)*p/((k+1)*q);
        }
    }
}

Json spans(const Samples& test,const Values& v,List lags) {
    Values span;
    I small=0;
    for(I i=0,j;i<test.size();i=j) {
        j=i+1;
        while(j<test.size() && test[j].piece==test[i].piece) ++j;
        auto [lo,hi]=std::minmax_element(v.begin()+i,v.begin()+j);
        span.push_back(*hi-*lo);
        small+=span.back()<=.5;
    }
    Object out{{"pieces",num(span.size())},{"lags",Json(lags)}};
    if(!span.empty()) {
        std::sort(span.begin(),span.end());
        out["span_median"]=real(quantile(span,.5));
        out["span_p90"]=real(quantile(span,.90));
        out["consistent_piece_share"]=real(double(small)/span.size());
    }
    return Json(out);
}

// Held-out fibre pieces whose corrected sheet statistic spans at least
// `threshold` sheets. Such a piece crosses a sheet dislocation of the field
// along a fibre that should stay on one sheet. At most 64 pieces are listed,
// largest span first, with chain id, piece index, span and bounding box.
Json dislocations(const Samples& test,const Model& model,double threshold) {
    struct Hit { double span; ID id; I piece; Vec low,high; };
    std::vector<Hit> hits;
    double largest=0;
    for(I i=0,j;i<test.size();i=j) {
        j=i+1;
        while(j<test.size() && test[j].piece==test[i].piece) ++j;
        double lo=0,hi=0;
        Hit hit{0,test[i].id,test[i].piece,test[i].point,test[i].point};
        for(I k=i;k<j;++k) {
            const double v=test[k].s+model.row(test[k].point).dot(model.c);
            check(std::isfinite(v),"nonfinite corrected statistic");
            lo=k==i?v:std::min(lo,v);
            hi=k==i?v:std::max(hi,v);
            for(I d=0;d<3;++d) {
                hit.low[d]=std::min(hit.low[d],test[k].point[d]);
                hit.high[d]=std::max(hit.high[d],test[k].point[d]);
            }
        }
        hit.span=hi-lo;
        largest=std::max(largest,hit.span);
        if(hit.span>=threshold) hits.push_back(hit);
    }
    std::stable_sort(hits.begin(),hits.end(),[](const Hit& a,const Hit& b){return a.span>b.span;});
    List listed;
    for(I k=0;k<std::min<I>(hits.size(),64);++k) {
        const auto& h=hits[k];
        listed.push_back(Json(Object{{"chain_id",Json(Json::Number{std::to_string(h.id)})},{"piece",num(h.piece)},{"span_sheets",real(h.span)},
            {"bbox_low_xyz",Json(List{real(h.low[0]),real(h.low[1]),real(h.low[2])})},
            {"bbox_high_xyz",Json(List{real(h.high[0]),real(h.high[1]),real(h.high[2])})}}));
    }
    return Json(Object{{"threshold_sheets",real(threshold)},{"count",num(hits.size())},
        {"max_span_sheets",real(largest)},{"pieces",Json(listed)}});
}

struct Score {
    Json scores,held_out,decision;
    std::string status="NO_GAIN";
    Score(const Samples& test,const Model& model,const Settings& opt,const Json& settings,I seed,bool stats_only=false) {
        I replicates=count(settings,"bootstrap",1000,100000);
        double decisive=positive(settings,"decision_lag_um",2000);
        std::set<double> lags{1000,2000,4000};
        if(settings.has("lags_um")) {
            lags.clear();
            for(auto& lag:settings.at("lags_um").array()) {
                check(lag.number()>0,"expected positive lag");
                lags.insert(lag.number());
            }
        }
        lags.insert(decisive);
        check(lags.size()<=256,"too many lags");
        Values raw,corrected;
        std::set<ID> ids;
        for(const auto& a:test) {
            raw.push_back(a.s);
            corrected.push_back(a.s+model.row(a.point).dot(model.c));
            ids.insert(a.id);
        }
        Pcg64 rng(seed);
        List entries,left,right;
        for(double lag:lags) {
            const I k=nearest(lag/opt.fibre_step);
            std::map<ID,I> groups;
            for(I i=k;i<test.size();++i)
                if(test[i].piece==test[i-k].piece) groups.emplace(test[i].id,0);
            I n=0;
            for(auto& pair:groups) pair.second=n++;
            std::vector<I> sizes(n),counts(n,1);
            Distribution before,after;
            for(I i=k;i<test.size();++i) if(test[i].piece==test[i-k].piece) {
                I group=groups.at(test[i].id);
                ++sizes[group];
                before.pairs.emplace_back(std::abs(raw[i]-raw[i-k]),group);
                after.pairs.emplace_back(std::abs(corrected[i]-corrected[i-k]),group);
            }
            I total=before.pairs.size();
            Object entry{{"lag_um",real(lag)},{"lag_samples",num(k)},{"pairs",num(total)},{"chains",num(n)}};
            left.push_back(before.stats(entry));
            right.push_back(after.stats(entry));
            entry["replicates"]=num(replicates);
            entry["lag"]=real(lag);
            if(total && !stats_only) {
                const double a=before.weighted(counts,(total+1)/2),b=after.weighted(counts,(total+1)/2);
                Values draws;
                for(I rep=0;rep<replicates;++rep) {
                    I remain=n;
                    double prob=1;
                    for(I i=0;i+1<n;++i) {
                        counts[i]=binomial(rng,remain,std::clamp((1./n)/prob,0.,1.));
                        remain-=counts[i];
                        prob-=1./n;
                    }
                    counts.back()=remain;
                    I target=(std::inner_product(sizes.begin(),sizes.end(),counts.begin(),I(0))+1)/2;
                    draws.push_back(after.weighted(counts,target)-before.weighted(counts,target));
                }
                std::sort(draws.begin(),draws.end());
                double high=quantile(draws,.975);
                entry["median_before"]=real(a); entry["median_after"]=real(b);
                entry["difference"]=real(b-a);
                entry["ci95"]=Json(List{real(quantile(draws,.025)),real(high)});
                if(lag==decisive && n>=30 && b<a && high<0) status="GAIN";
            }
            if(lag==decisive) decision=Json(entry);
            entries.emplace_back(entry);
        }
        scores=Json(Object{{"decision_lag",real(decisive)},{"lags",Json(entries)}});
        held_out=Json(Object{{"samples",num(test.size())},{"chains",num(ids.size())},{"min_chains_for_gain",num(30)},
            {"before",spans(test,raw,left)},{"after",spans(test,corrected,right)}});
    }
};

// Read a bounded row block. Use global grid coordinates even across Zarr chunks.
void apply_model(const Path& path,Sampler& src,const Model& model) {
    check(std::endian::native==std::endian::little,"corrected NPY requires little endian");
    const auto [nz,ny,nx]=src.shape;
    std::string header="{'descr': '<f8', 'fortran_order': False, 'shape': ("+
        std::to_string(nz)+", "+std::to_string(ny)+", "+std::to_string(nx)+"), }";
    header.append(64-(11+header.size())%64,' ');
    header+='\n';
    std::ofstream file(path,std::ios::binary);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file.write("\x93NUMPY\x01\x00",8);
    file.put(char(header.size()&255)); file.put(char(header.size()>>8));
    file.write(header.data(),header.size());
    const auto& g=src.opt.grid;
    constexpr I block=1<<18;
    I rows=std::max<I>(1,block/nx);
    for(I z=0;z<nz;++z) for(I y=0;y<ny;y+=rows) for(I x=0;x<nx;x+=block) {
        I stop=std::min(y+rows,ny),end=std::min(x+block,nx);
        auto data=src.reader.crop({z,y,x},{z+1,stop,end});
        I i=0;
        for(I b=y;b<stop;++b) for(I a=x;a<end;++a) {
            Vec xyz{g.origin[0]+a*g.spacing[0],g.origin[1]+b*g.spacing[1],g.origin[2]+z*g.spacing[2]};
            auto& value=data.data[i++];
            if(std::isfinite(value)) {
                value+=src.opt.step*model.row(xyz).dot(model.c);
                check(std::isfinite(value),"corrected field overflow");
            }
        }
        file.write(reinterpret_cast<const char*>(data.data.data()),data.data.size()*sizeof(double));
    }
    file.close();
}


// Erode in the original patch topology. Unwrap connected components before
// subsampling so a hole cannot introduce a discontinuity into a fitted piece.
void patch(Gather& data,Sampler& reader,const Path& source,I erosion,double step,double weight) {
    auto grid=read_tifxyz(source);
    const I size=grid.mask.data.size(),cols=grid.mask.shape[1];
    check(size<=sample_limit,"verified patch exceeds correction sample limit");
    auto valid=std::move(grid.mask.data);
    for(I k=0;k<erosion;++k) {
        Values next(size);
        bool any=false;
        for(I i=cols;i+cols<size;++i) {
            if(i%cols && i%cols+1<cols && valid[i] && valid[i-cols] && valid[i+cols] && valid[i-1] && valid[i+1]) {
                next[i]=1;
                any=true;
            }
        }
        if(!any) return;
        valid.swap(next);
    }
    Samples nodes(size);
    Values steps;
    for(I i=0;i<size;++i) if(valid[i]) {
        auto& a=nodes[i];
        std::copy_n(&grid.xyz.data[3*i],3,a.point.begin());
        if(!reader.sample(a)) {valid[i]=0; continue;}
        auto edge=[&](I j) {
            if(valid[j]) {
                double d=distance(a.point,nodes[j].point);
                if(d>0) steps.push_back(d);
            }
        };
        if(i%cols) edge(i-1);
        if(i>=cols) edge(i-cols);
    }
    double spacing=steps.empty()?0:median(std::move(steps));
    I stride=nearest(step/std::max(spacing,1e-9));
    Values angle(size);
    std::vector<bool> seen(size);
    for(I root=0;root<size;++root) if(valid[root] && !seen[root]) {
        std::vector<I> order{root},subset;
        bool consistent=true;
        angle[root]=nodes[root].angle;
        seen[root]=true;
        for(I head=0;head<order.size();++head) {
            I i=order[head];
            auto visit=[&](I j) {
                if(!valid[j] || (spacing && distance(nodes[i].point,nodes[j].point)>8*spacing)) return;
                double t=angle[i]+wrap(nodes[j].angle-nodes[i].angle);
                if(seen[j]) {
                    if(std::abs(t-angle[j])>1e-6) consistent=false;
                } else {
                    seen[j]=true; order.push_back(j); angle[j]=t;
                }
            };
            if(i%cols) visit(i-1);
            if(i%cols+1<cols) visit(i+1);
            if(i>=cols) visit(i-cols);
            if(i+cols<size) visit(i+cols);
            if(i/cols%stride==0 && i%cols%stride==0) subset.push_back(i);
        }
        if(!consistent) {++data.dropped; continue;}
        if(order.size()<2) continue;
        if(subset.size()<2) subset=std::move(order);
        std::sort(subset.begin(),subset.end());
        for(I i:subset) {
            check(data.train.size()+data.test.size()<sample_limit,"too many correction samples");
            Sample a=nodes[i];
            a.s-=reader.opt.h*angle[i]/(2*pi);
            a.id=-1-ID(data.next); a.piece=data.next; a.prior=weight;
            data.train.push_back(a);
        }
        ++data.next;
    }
}

Json patch_stats(const Samples& samples,I first,const Model* model) {
    Values range,rms;
    I consistent=0;
    for(I i=first,j;i<samples.size();i=j) {
        Values v;
        for(j=i;j<samples.size() && samples[j].piece==samples[i].piece;++j)
            v.push_back(samples[j].s+(model?model->row(samples[j].point).dot(model->c):0.));
        auto [lo,hi]=std::minmax_element(v.begin(),v.end());
        range.push_back(*hi-*lo);
        consistent+=range.back()<=.5;
        double mean=std::accumulate(v.begin(),v.end(),0.)/v.size();
        for(auto& x:v) x-=mean;
        rms.push_back(std::sqrt(inner(v,v)/v.size()));
    }
    Object out{{"pieces",num(range.size())},{"samples",num(samples.size()-first)}};
    if(!range.empty()) {
        std::sort(range.begin(),range.end());
        out["span_median"]=real(quantile(range,.5));
        out["span_p90"]=real(quantile(range,.90));
        out["consistent_piece_share"]=real(double(consistent)/range.size());
        out["rms_median"]=real(median(std::move(rms)));
    }
    return Json(out);
}

struct Inputs {
    Path base,dest;
    std::map<Path,std::string> hashes;
    Path add(const std::string& path) {
        check(!path.empty() && path.find('\0')==std::string::npos,"invalid correction input path");
        Path p=base/path;
        if(std::filesystem::is_directory(p)) {
            auto relative=dest.lexically_relative(std::filesystem::canonical(p));
            check(!relative.empty() && *relative.begin()=="..","correction output inside source");
        }
        hashes.emplace(p,artifact_hash(p));
        return p;
    }
    Path add(const Json& spec) {
        if(spec.is_string()) return add(spec.str());
        check(spec.object().size()==2,"expected path and sha256");
        auto p=add(spec.at("path").str());
        check(spec.at("sha256").str()==hashes.at(p),"correction input SHA-256 mismatch");
        return p;
    }
    Json sha(const Path& path) const {return word(hashes.at(path));}
    void verify() const {
        for(auto& [file,hash]:hashes) check(hash==artifact_hash(file),"input changed during correction");
    }
};
} // namespace

std::string correct_field(const Path& config,const Path& output) {
    namespace fs=std::filesystem;
    check(!output.empty() && !fs::exists(fs::symlink_status(output)),"expected fresh correction output");
    const Path dest=fs::absolute(output);
    Inputs inputs{fs::absolute(config).parent_path(),fs::weakly_canonical(dest),{}};
    const Path request=inputs.add(config.filename().string());
    const auto doc=read_json(request);
    const std::set<std::string> top{"field","mask","origin_xyz_um","spacing_xyz_um","sheet_step","h","umbilicus",
        "chains","fibres_afv","fibres_geometry","family","verified_patches","apply","allow_no_gain","settings"};
    const std::set<std::string> tunable{"model","lattice_spacing_um","smoothness","support_weight","gradient_cap",
        "delta","fibre_step_um","fibre_r_min_um","max_fibres","seed","lags_um","decision_lag_um","max_lattice_nodes",
        "bootstrap","patch_step_um","patch_erosion_cells","patch_weight","hv_offset_um","hv_pair_radius_um","min_hv_pairs",
        "dislocation_span_sheets"};
    auto keys=doc.object();
    for(auto& [k,v]:keys) check(top.contains(k) || tunable.contains(k),"unknown correction key");
    if(doc.has("settings")) for(auto& [k,v]:doc.at("settings").object())
        check(tunable.contains(k) && keys.emplace(k,v).second,"unknown or repeated correction setting");
    const Json j(keys);
    const Settings opt(j);
    const bool apply=j.has("apply") && j.at("apply").boolean();
    const bool diagnostic=j.has("allow_no_gain") && j.at("allow_no_gain").boolean();
    const I seed=j.has("seed")?j.at("seed").size_value():0;
    const I max_fibres=count(j,"max_fibres",60000,sample_limit);
    const std::string family=j.has("family")?j.at("family").str():"all";
    check(family=="H" || family=="V" || family=="HV" || family=="all","invalid fibre family");
    check(!(j.has("chains") && j.has("fibres_afv")),"choose chains or fibres_afv");
    check(j.has("fibres_afv") || !j.has("fibres_geometry"),"fibres_geometry requires fibres_afv");
    check(j.has("chains") || j.has("fibres_afv") || !j.has("family"),"family requires fibres");

    auto input=[&](const std::string& name){return inputs.add(j.at(name));};
    const Path field=input("field"),mask=j.has("mask")?input("mask"):Path{};
    Sampler sampler(opt,field,mask);
    Object source{{"kind",word(fs::is_directory(field)?"zarr":"npy")},{"sha256",inputs.sha(field)}};
    if(!mask.empty()) source["mask"]=Json(Object{{"sha256",inputs.sha(mask)}});
    Object identity{{"family",word(family)},{"max_fibres",num(max_fibres)},{"seed",num(seed)}};
    Gather data;
    I chains_seen=0;
    Object hv;
    std::map<ID,std::string> families;
    double offset=0;
    if(j.has("fibres_afv") || j.has("chains")) {
        bool afv=j.has("fibres_afv");
        auto path=input(afv?"fibres_afv":"chains");
        auto geometry=j.has("fibres_geometry")?input("fibres_geometry"):Path{};
        if(!geometry.empty()) identity["geometry_sha256"]=inputs.sha(geometry);
        identity["sha256"]=inputs.sha(path);
        identity["kind"]=word(afv?"fibres_afv":"chain-array");
        auto chains=afv?read_fibre_chains(path,geometry,family,max_fibres,seed):
                        read_chain_array(path,family,max_fibres,seed);
        chains_seen=chains.size();

        if(j.has("hv_offset_um") && !j.at("hv_offset_um").is_null()) {
            check(std::any_of(chains.begin(),chains.end(),[](auto& c){return c.family=="V";}),
                "H/V offset requires V-labelled chains");
            auto& value=j.at("hv_offset_um");
            if(value.is_string()) {
                check(value.str()=="auto","invalid H/V offset setting");
                std::vector<FibreChain> training;
                for(auto& c:chains) if(c.id%2==0) training.push_back(c);
                Object params{{"seed",num(seed)},{"fibre_step_um",real(opt.fibre_step)},
                    {"fibre_r_min_um",real(opt.r_min)},{"hv_pair_radius_um",real(positive(j,"hv_pair_radius_um",200))},
                    {"min_hv_pairs",num(count(j,"min_hv_pairs",12,sample_limit))}};
                auto estimate=estimate_hv_offset(field,mask,opt.grid,training,opt.axis,opt.h,opt.step,Json(params));
                check(estimate.at("usable").boolean(),"unusable H/V offset on training chains");
                offset=estimate.at("offset_um_raw").number();
                hv["estimate"]=estimate;
                identity["hv_offset_mode"]=word("auto");
            } else {
                offset=value.number();
                identity["hv_offset_mode"]=word("explicit");
            }
            identity["hv_offset_um"]=real(offset);
            hv["offset_um"]=real(offset);
            hv["mode"]=identity.at("hv_offset_mode");
            for(auto& c:chains) if(!c.family.empty()) families[c.id]=c.family;
        }
        for(auto& c:chains) data.chain(sampler,c,offset);
    } else check(!j.has("hv_offset_um") || j.at("hv_offset_um").is_null(),"H/V offset requires fibres");

    const I first_patch=data.train.size();
    if(j.has("verified_patches")) {
        I erosion=j.has("patch_erosion_cells")?j.at("patch_erosion_cells").size_value():2;
        double step=positive(j,"patch_step_um",200),weight=positive(j,"patch_weight",4);
        check(erosion<=4096,"too many patch erosion passes");
        List patches;
        std::set<std::string> seen;
        for(auto& entry:j.at("verified_patches").array()) {
            auto path=inputs.add(entry);
            auto id=inputs.sha(path);
            check(seen.insert(id.str()).second,"repeated verified patch");
            patches.push_back(id);
            patch(data,sampler,path,erosion,step,weight);
        }
        identity["verified_patches"]=Json(patches);
        identity["patch_erosion_cells"]=num(erosion);
        identity["patch_step_um"]=real(step);
        identity["patch_weight"]=real(weight);
    }
    check(!data.train.empty(),"no supported samples on even chains or verified patches");
    Model model(data.train,opt);
    const Json fit=Fit(model,opt,data.train).run(data.train);
    const Score score(data.test,model,opt,j,seed);
    check(!apply || diagnostic || score.status=="GAIN","NO_GAIN cannot be applied without allow_no_gain");

    fs::create_directories(dest.parent_path());
    transaction::Staging stage(dest.parent_path());
    List axis;
    for(auto& point:opt.axis) axis.push_back(vector_json(point));
    Object geometry{{"frame",word("um")},{"voxel_um",real(1)},{"origin_xyz",vector_json(opt.grid.origin)},
        {"spacing_xyz",vector_json(opt.grid.spacing)},{"sheet_step",real(opt.step)},{"shape_zyx",shape_json(sampler.shape)}};
    Object binding{{"field",Json(source)},{"geometry",Json(geometry)},{"umbilicus",Json(axis)},{"h",j.at("h")},
        {"sheet_step",real(opt.step)},{"chains",Json(identity)},{"chain_rule",word("explicit-chain-arrays-v1")},
        {"split_rule",word("chain-id-parity-v1")}};
    Object manifest{{"schema",word("winding-field-correction-v1")},{"status",word(score.status)},
        {"binding",Json(binding)},{"model",model.write(stage.path())},{"fit",fit},{"score",score.scores},
        {"config_sha256",inputs.sha(request)},{"environment",Json(Object{{"engine",word("sprezzatura-cpp20")}})}};
    if(apply) {
        auto corrected=stage.path()/"corrected.npy";
        apply_model(corrected,sampler,model);
        manifest["corrected_sha256"]=word(file_hash(corrected));
    }
    Json sha=word(hash_text(Json(manifest).dump()));
    manifest["sha256"]=sha;
    transaction::save_json(stage.path()/"CORRECTION.json",Json(manifest).dump());
    std::set<ID> train_ids;
    for(I i=0;i<first_patch;++i) train_ids.insert(data.train[i].id);
    Object recorded=fit.at("settings").object();
    recorded["fibre_step_um"]=real(opt.fibre_step);
    recorded["fibre_r_min_um"]=real(opt.r_min);
    recorded["max_fibres"]=num(max_fibres);
    recorded["max_lattice_nodes"]=num(opt.max_nodes);
    recorded["seed"]=num(seed);
    recorded["bootstrap"]=score.decision.at("replicates");
    recorded["decision_lag_um"]=score.decision.at("lag_um");
    List lags;
    for(auto& entry:score.scores.at("lags").array()) lags.push_back(entry.at("lag_um"));
    recorded["lags_um"]=Json(lags);
    Object report{{"schema",word("winding-field-correction-satisfaction-v1")},{"correction_sha256",sha},
        {"status",word(score.status)},{"physical_acceptance",Json(false)},{"consistent_span_sheets",real(.5)},
        {"voxel_um",real(1)},{"sheets_per_mm",real(fit.at("settings").at("sheets_per_unit").number()*1000)},
        {"gather",Json(Object{{"chains",num(chains_seen)},{"resampled",num(data.sampled)},
            {"samples",num(first_patch+data.test.size())},{"invalid",num(data.invalid)},
            {"dropped_by_cuts",num(data.sampled-data.invalid-first_patch-data.test.size())}})},
        {"settings",Json(recorded)},
        {"train",Json(Object{{"samples",num(first_patch)},{"chains",num(train_ids.size())}})},{"held_out",score.held_out},
        {"decision",score.decision},{"fit",fit.at("diagnostics")}};
    if(!hv.empty()) {
        Object by_family;
        for(std::string label:{"H","V"}) {
            Samples subset;
            for(auto& sample:data.test) {
                const auto pos=families.find(sample.id);
                if(pos!=families.end() && pos->second==label) subset.push_back(sample);
            }
            if(subset.empty()) continue;
            auto stats=Score(subset,model,opt,j,seed,true).held_out.object();
            stats.erase("min_chains_for_gain");
            if(label=="V") {
                for(auto& a:subset) a.s+=offset*a.slope/opt.step;
                stats["raw_before"]=Score(subset,model,opt,j,seed,true).held_out.at("before");
            }
            by_family[label]=Json(stats);
        }
        hv["held_out_by_family"]=Json(by_family);
        report["hv_offset"]=Json(hv);
    }
    if(j.has("verified_patches")) report["verified_patches"]=Json(Object{{"dropped_holonomy",num(data.dropped)},
        {"before",patch_stats(data.train,first_patch,nullptr)},{"after",patch_stats(data.train,first_patch,&model)}});
    if(j.has("dislocation_span_sheets"))
        report["dislocations"]=dislocations(data.test,model,positive(j,"dislocation_span_sheets",.45));
    transaction::save_json(stage.path()/"SATISFACTION.json",Json(report).dump());
    inputs.verify();
    stage.publish(dest);
    return Json(Object{{"status",word(score.status)},{"correction_sha256",sha},{"applied",Json(apply)},
        {"decision",score.decision},{"physical_acceptance",Json(false)}}).dump();
}
} // namespace wf::flow
