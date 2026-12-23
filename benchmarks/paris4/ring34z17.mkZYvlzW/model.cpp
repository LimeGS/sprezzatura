// Synthetic development experiment. No CT, prior field or known cross-fibre links.
#include "wf/coherence.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <stdexcept>

namespace {
using namespace wf;
using namespace wf::flow;
using Trace = std::vector<Vec>;
constexpr double tau = 2 * std::numbers::pi;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

double distance_mm(Vec a, Vec b) {
    return .001 * std::hypot(a[0]-b[0], a[1]-b[1], a[2]-b[2]);
}

Vec center(const Trace& axis, double z) {
    auto b = std::lower_bound(axis.begin()+1, axis.end(), z, [](Vec p, double v){ return p[2]<v; });
    check(z>=axis.front()[2] && b!=axis.end(), "outside axis");
    const auto a = b-1;
    const double f = (z-(*a)[2])/((*b)[2]-(*a)[2]);
    return {std::lerp((*a)[0],(*b)[0],f), std::lerp((*a)[1],(*b)[1],f), z};
}

// Quadratic cardinal B-splines in XY, linear in Z. The unknowns are coefficients.
std::vector<Term> basis(const PhysicalGrid& grid, Vec p) {
    const auto [nz,ny,nx]=grid.shape;
    Vec u;
    for (size_t k=0; k<3; ++k) {
        u[k]=(p[k]-grid.origin[k])/grid.spacing[k];
        check(u[k]>=0 && u[k]<=grid.shape[2-k]-1, "outside grid");
    }
    const size_t x=std::floor(u[0]+.5), y=std::floor(u[1]+.5);
    check(x && x+1<nx && y && y+1<ny, "incomplete spline support");
    const auto z=std::min(size_t(u[2]),nz-2);
    auto weights=[](double t) {
        return Vec{.5*(.5-t)*(.5-t),.75-t*t,.5*(.5+t)*(.5+t)};
    };
    const auto wx=weights(u[0]-x), wy=weights(u[1]-y);
    std::vector<Term> terms;
    double remaining=1;
    for (size_t k=0; k<2; ++k) for (size_t j=0; j<3; ++j) for (size_t i=0; i<3; ++i) {
        const double weight=wx[i]*wy[j]*(k ? u[2]-z : 1-(u[2]-z));
        // Exact partition of unity keeps the constant gauge free.
        const double w=std::round(weight*0x1p53)*0x1p-53;
        if (w) terms.push_back({((z+k)*ny+y-1+j)*nx+x-1+i,w});
        remaining-=w;
    }
    std::max_element(terms.begin(),terms.end(),[](auto a,auto b){
        return a.coefficient<b.coefficient;
    })->coefficient+=remaining;
    return terms;
}

// Input traces are pre-split. Reject an invalid fragment instead of bridging a gap.
CoherenceRows angular(const PhysicalGrid& grid, const Trace& axis, const std::vector<Trace>& traces,
                      int h, double step) {
    check((h==1 || h==-1) && step>0 && std::isfinite(step), "invalid scale");
    check(axis.size()>=2 && !traces.empty(), "missing input");
    for (size_t i=0; i<axis.size(); ++i) {
        for (auto x : axis[i]) check(std::isfinite(x), "invalid axis");
        if (i) check(axis[i][2]>axis[i-1][2], "axis order");
    }
    CoherenceRows out{grid.shape[0]*grid.shape[1]*grid.shape[2], {}, {}};
    auto pair=static_cast<int64_t>(traces.size());
    const double scale=.5/step;
    for (size_t g=0; g<traces.size(); ++g) {
        const auto& trace = traces[g];
        check(trace.size()>=2, "short trace");
        double last=0, turns=0;
        std::map<Vec,double> seen;
        for (size_t i=0; i<trace.size(); ++i) {
            const auto p=trace[i];
            auto stencil=basis(grid,p);
            const auto c=center(axis,p[2]);
            const double x=p[0]-c[0], y=p[1]-c[1];
            check(std::hypot(x,y)>0, "axis vertex");
            const double angle=std::atan2(y,x)/tau;
            if (i) {
                const auto prev=trace[i-1];
                for (auto knot : axis)
                    check((knot[2]-p[2])*(knot[2]-prev[2])>=0, "split at axis knot");
                const double delta=std::remainder(angle-last,1.);
                check(std::abs(delta)<=.25, "angular gap");
                turns+=delta;
            }
            last=angle;
            const auto [it,inserted]=seen.emplace(p,turns);
            check(inserted || std::abs(it->second-turns)<1e-12, "inconsistent closed trace");
            const double mass=((i ? distance_mm(p,trace[i-1]) : 0)
                            + (i+1<trace.size() ? distance_mm(p,trace[i+1]) : 0))/2;
            Row row{mass/(step*step),step*h*turns,std::move(stencil)};
            check(row.weight>0 && std::isfinite(row.weight), "invalid vertex mass");
            if (i) {
                // Two equal weights 2w give w times the squared increment error after centering.
                auto left=out.rows.back(), right=row;
                left.weight=right.weight=2*scale*scale/distance_mm(p,trace[i-1]);
                check(std::isfinite(left.weight), "degenerate edge");
                out.rows.push_back(std::move(left));
                out.rows.push_back(std::move(right));
                out.groups.insert(out.groups.end(),2,pair++);
            }
            out.rows.push_back(std::move(row));
            out.groups.push_back(static_cast<int64_t>(g));
        }
    }
    return out;
}

// Penalize curvature in grid units without supplying a preferred pitch.
void regularize(CoherenceRows& rows, ShapeZYX shape) {
    size_t stride=1;
    for (auto width : {shape[2],shape[1],shape[0]}) {
        for (size_t i=0; i<rows.nodes; ++i) {
            const size_t k=(i/stride)%width;
            if (!k || k+1==width) continue;
            rows.rows.push_back({1e-4,0,{{i-stride,1},{i,-2},{i+stride,1}}});
            rows.groups.push_back(-1);
        }
        stride*=width;
    }
}

// Positive weights regularize grid edges. No gradient observations are present.
Array fit(const PhysicalGrid& grid, const CoherenceRows& rows, double lambda, bool zero) {
    auto c=coherence_constraints(rows);
    if (zero) std::fill(c.targets.data.begin(),c.targets.data.end(),0.);
    const auto [nz,ny,nx]=grid.shape;
    Observations o{{{nz,ny,nx,3},Vector(3*rows.nodes)}, {{nz,ny,nx},Vector(rows.nodes,lambda)},
                   {{nz,ny,nx},Vector(rows.nodes)}};
    const Geometry geometry{grid.origin,grid.spacing};
    SolveOptions options;
    options.rtol=5e-11;
    options.maxiter=60000;
    const auto field=solve(o,geometry,options,c);
    const auto v=verify_field(o,geometry,field.field,1e-10,c);
    std::cout<<" iterations="<<field.iterations<<" relative="<<v.residual/v.scale;
    check(field.converged && v.converged, "unverified solve");
    return field.field;
}

constexpr int samples=128;
const PhysicalGrid grid{{5,33,33},{-8000,-8000,0},{500,500,1200}};
const Trace axis{{0,0,0},{120,-100,2400},{-80,60,4800}};

Vec sheet(double u, double z, int h, bool staggered=false) {
    const double r=staggered ? 2450+1300*u+125*std::cos(tau*u+.4)+65*std::sin(5*u+z/3100)
                             : 2600+1250*u+100*std::sin(tau*u)+70*std::sin(3*u);
    const auto c=center(axis,z);
    return {c[0]+r*std::cos(h*tau*u),c[1]+r*std::sin(h*tau*u),z};
}

bool complete_azimuth(const std::vector<Trace>& horizontal) {
    std::bitset<8> sectors;
    for (const auto& t : horizontal) for (auto p : t) {
        const auto c=center(axis,p[2]);
        const double a=std::atan2(p[1]-c[1],p[0]-c[0])/tau;
        sectors.set(static_cast<size_t>(8+std::floor(8*a))%8);
    }
    return sectors.all();
}

// Generator-only check. No turn labels or ranges enter the estimator.
using Ranges=std::vector<std::pair<double,double>>;
bool covered(const Ranges& ranges) {
    double end=0;
    size_t i=0;
    for (int sector=1; sector<=24; ++sector) {
        while (end<sector/8.) {
            if (i==ranges.size() || ranges[i].first>end) return false;
            end=std::max(end,ranges[i++].second);
        }
    }
    return true;
}

std::vector<Trace> fragments(int h, bool staggered) {
    std::vector<Trace> traces;
    for (int k=0; k<=4; ++k) {
        Ranges ranges;
        for (int start=0; start<=3*samples-32; start+=16) {
            Trace t;
            const double shift=staggered ? Vec{-.17,.33,.17}[(start/16)%3] : 0;
            for (int j=start; j<=start+32; ++j) {
                const double u=(j+(j==0 || j==3*samples ? 0 : shift))/samples;
                if (t.empty()) ranges.emplace_back(u,u);
                ranges.back().second=u;
                t.push_back(sheet(u,1200*k,h,staggered));
            }
            traces.push_back(std::move(t));
        }
        check(covered(ranges), "inconclusive: incomplete three-turn H coverage");
    }
    check(complete_azimuth(traces), "missing H sector");
    for (int j=0; j<=3*samples-(staggered ? 1 : 0); j+=4) {
        Trace t;
        const double u=(j+(staggered ? .23 : 0))/samples;
        for (int k=0; k<=4; ++k) t.push_back(sheet(u,1200*k,h,staggered));
        traces.push_back(std::move(t));
    }
    if (staggered) {
        std::map<Vec,int> unique;
        for (auto& t : traces) for (auto p : t) check(++unique[p]==1,"shared training vertex");
        for (size_t i=2; i<traces.size(); i+=3) std::reverse(traces[i].begin(),traces[i].end());
    } else if (h<0) for (auto& t : traces) std::reverse(t.begin(),t.end());
    return traces;
}

struct Drift {
    std::array<Vector,3> errors;
    double range=0;

    void measure(const Trace& path, const Vector& q) {
        for (double x : q) check(std::isfinite(x), "invalid drift sample");
        const auto [lo,hi]=std::minmax_element(q.begin(),q.end());
        range=std::max(range,*hi-*lo);
        Vector s(q.size());
        for (size_t i=1; i<q.size(); ++i) s[i]=s[i-1]+distance_mm(path[i-1],path[i]);
        for (size_t k=0; k<3; ++k) for (size_t i=0; i<q.size(); ++i) {
            const double end=s[i]+(1<<k);
            if (end>s.back()) break;
            const size_t j=std::lower_bound(s.begin(),s.end(),end)-s.begin();
            const double value=std::lerp(q[j-1],q[j],(end-s[j-1])/(s[j]-s[j-1]));
            errors[k].push_back(std::abs(value-q[i]));
        }
    }
    bool report(const char* family) {
        std::cout<<" "<<family<<"_range="<<range<<" med_p95=";
        bool ok=range<=.1;
        for (auto& e : errors) {
            check(!e.empty(),"missing interval");
            std::sort(e.begin(),e.end());
            const double median=(e[(e.size()-1)/2]+e[e.size()/2])/2;
            const double p95=e[e.size()-1-e.size()/20];
            std::cout<<median<<":"<<p95<<",";
            ok &= median<=.02 && p95<=.05;
        }
        return ok;
    }
};

// Evaluate signed, unwrapped contrasts against the generator parameter.
template<class Sample> bool score(int h, bool staggered, Sample sample) {
    Drift horizontal,vertical;
    Trace path;
    Vector q;
    double separation=0;
    int reversals=0;
    double previous=0;
    double minimum=std::numeric_limits<double>::infinity();
    for (int j=0; j<=6*samples; ++j) {
        const double u=double(j)/(2*samples);
        path.push_back(sheet(u,1800,h,staggered));
        const double value=sample(path.back(),u);
        if (j && value<=previous) ++reversals;
        if (j) minimum=std::min(minimum,value-previous);
        previous=value;
        q.push_back(value-u);
        for (int i=j-2*samples; i>=0; i-=2*samples)
            separation=std::max(separation,std::abs(q.back()-q[i]));
    }
    horizontal.measure(path,q);
    for (int j=1; j<6*samples; j+=8) {
        const double u=double(j)/(2*samples);
        Trace t;
        Vector v;
        for (int k=0; k<=16; ++k) {
            t.push_back(sheet(u,300*k,h,staggered));
            v.push_back(sample(t.back(),u)-u);
        }
        vertical.measure(t,v);
    }
    std::cout<<" separation_error="<<separation<<" nonpositive="<<reversals<<" min_step="<<minimum;
    bool ok=horizontal.report("H");
    ok &= vertical.report("V");
    ok &= separation<=.1 && !reversals;
    std::cout<<" pass="<<ok<<std::endl;
    return ok;
}

void controls(bool staggered) {
    for (Vec p : {Vec{-125,750,300},Vec{233.3,100,4800},Vec{-301,-1,0}}) {
        Vec result{};
        double sum=0;
        for (auto [i,w] : basis(grid,p)) {
            sum+=w;
            for (size_t k=0; k<3; ++k) {
                const auto n=grid.shape[2-k];
                result[k]+=w*(grid.origin[k]+grid.spacing[k]*(i%n));
                i/=n;
            }
        }
        check(sum==1 && distance_mm(p,result)<1e-12,"affine reproduction");
    }
    const Trace straight{{0,0,0},{0,0,4800}};
    const Vec x{1000,0,0}, y{0,1000,0}, a{-1000,0,0}, b{0,-1000,0};
    const auto test=angular(grid,straight,{{a,b},{b,a}},1,2);
    check(test.groups==std::vector<int64_t>{0,2,2,0,1,3,3,1} && test.rows[3].target==.5 &&
          test.rows[7].target==-.5 && std::abs(test.rows[0].weight-std::sqrt(2.)/8)<1e-14 &&
          std::abs(test.rows[1].weight-1/(8*std::sqrt(2.)))<1e-14,
          "angular sign, grouping or units");
    for (const Trace& invalid : std::vector<Trace>{{x,y,a,b,x},{x,a},{x,{9000,0,0}},{x,{0,0,0}}}) {
        try { angular(grid,straight,{invalid},1,1); }
        catch (const std::runtime_error&) { continue; }
        throw std::runtime_error("invalid fragment accepted");
    }
    Trace gap;
    for (int j=0; j<3*samples; ++j)
        if (j%samples<48 || j%samples>80) gap.push_back(sheet(double(j)/samples,0,1));
    check(!complete_azimuth({gap}),"missing sector accepted");
    for (int k=0; k<24; ++k)
        check(!covered({{0,k/8.},{(k+1)/8.,3}}),"missing sector on one turn accepted");
    std::cout<<"gauge=7";
    check(score(1,staggered,[](Vec,double u){return u+7;}),"global offset rejected");
    std::cout<<"oscillating";
    check(!score(1,staggered,[](Vec,double u){return u+.009*std::cos(128*tau*u);}),"local reversal accepted");
    for (double scale : {0.,-1.,.5,1.}) {
        std::cout<<"negative_scale="<<scale;
        check(!score(1,staggered,[&](Vec,double u){ return scale*u+(scale==1 && u>.25 && u<.5); }),
              "false acceptance");
    }
    try { score(1,staggered,[](Vec,double){return std::numeric_limits<double>::quiet_NaN();}); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("nonfinite drift accepted");
}
}

bool experiment(bool staggered) {
    std::cout<<"staggered="<<staggered<<'\n';
    controls(staggered);
    bool success=true;
    for (int h : {1,-1}) {
        auto rows=angular(grid,axis,fragments(h,staggered),h,1.);
        regularize(rows,grid.shape);
        for (double lambda : {0.,1e-4,1e-6,1e-8}) {
            std::cout<<"h="<<h<<" zero="<<(!lambda)<<" lambda="<<(lambda?lambda:1e-6);
            try {
                const auto coefficients=fit(grid,rows,lambda?lambda:1e-6,!lambda);
                const bool passed=score(h,staggered,[&](Vec p,double){
                    double value=0;
                    for (auto [i,w] : basis(grid,p)) value+=coefficients.data[i]*w;
                    return value;
                });
                success &= passed==(lambda!=0);
            } catch (const std::exception& e) {
                std::cout<<" failed="<<e.what()<<std::endl;
                success=false;
            }
        }
    }
    return success;
}

struct Support {
    std::vector<bool> used;
    explicit Support(const CoherenceRows& data):used(data.nodes) {
        used.at(0)=true;
        for(size_t j=0;j<data.rows.size();++j) {
            check(data.groups.at(j)>=0,"prior");
            for (auto t:data.rows[j].terms) used.at(t.index)=true;
        }
    }
    double unseen(Vec first,Vec p) const {
        std::map<size_t,double> diff;
        for (auto [i,w]:basis(grid,first)) if (!used.at(i)) diff[i]-=w;
        for (auto [i,w]:basis(grid,p)) if (!used.at(i)) diff[i]+=w;
        double max=0;
        for (auto [i,d]:diff) max=std::max(max,std::abs(d));
        return max;
    }
};

std::vector<Trace> design(int h,bool staggered,bool partial,bool extra) {
    constexpr int n=1024;
    auto traces=fragments(h,staggered);
    if (partial) {
        std::vector<Trace> keep;
        size_t i=0;
        for (int k=0;k<=4;++k) for (int j=0;j<=352;j+=16,++i) {
            const double shift=staggered?Vec{-.17,.33,.17}[(j/16)%3]:0;
            if(k!=2 || j+shift>192 || j+32+shift<176) keep.push_back(traces.at(i));
        }
        for (int j=0;j<=(staggered?383:384);j+=4,++i) {
            const double u=j+(staggered?.23:0);
            if(u<176 || u>192) keep.push_back(traces.at(i));
        }
        check(i==traces.size() && i-keep.size()==(staggered?7:9),"split");
        traces=std::move(keep);
    }
    if (n) for (int k=0;k<=4;++k) for (int j=0;j<=22;++j) {
        const double a=j/8.+.41/n;
        if(partial && k==2 && a<=1.5 && a+.25>=1.375) continue;
        Trace t;
        for(int i=0;i<=n/4;++i) t.push_back(sheet(std::min(3.,a+double(i)/n),k*1200,h,staggered));
        traces.push_back(std::move(t));
    }
    if(extra) for(int k=1;k<16;k+=2) for(int j=0;j<=22;++j) {
        const double a=j/8.+.41/n;
        if(partial && a<=1.5 && a+.25>=1.375) continue;
        Trace t;
        for(int i=0;i<=n/4 && a+double(i)/n<3;++i) {
            const double u=a+double(i)/n;
            check(300*k!=1800 && std::floor(256*u)!=256*u,"evaluation sample");
            t.push_back(sheet(u,300*k,h,staggered));
        }
        traces.push_back(std::move(t));
    }
    return traces;
}

void test(int h,bool staggered,bool partial,bool extra, const Support& support) {
    for (int z:{1800,2400,0}) {
        int gaps=0,count=0;
        double max=0,block=0;
        auto probe=[&](Vec a,Vec p){
            double v=support.unseen(a,p);
            ++count;
            gaps+=v>0;
            max=std::max(max,v);
            return v;
        };
        if (z) {
            for(int j=1;j<=768;++j) {
                double v=probe(sheet(0,z,h,staggered),sheet(j/256.,z,h,staggered));
                if(j>=352 && j<=384) block=std::max(block,v);
            }
            if(z==2400) check((block>0)==partial,"control");
        } else for(int j=1;j<768;j+=8)
            for(int k=1;k<=16;++k)
                probe(sheet(j/256.,0,h,staggered),sheet(j/256.,300*k,h,staggered));
        check(count==(z?768:1536),"contrast count");
        if(extra && !partial) check(gaps==0,"unobserved contrast on complete input");
        std::cout<<"g="<<staggered<<" h="<<h<<" partial="<<partial<<" z="<<z
                 <<" count="<<count<<" gaps="<<gaps<<" max="<<max<<" block="<<block
                 <<" support="<<(gaps?"ABSTAIN":"UNRESOLVED")<<'\n';
    }
}

void prior_control() {
    std::cout<<std::setprecision(12);
    CoherenceRows prior{27,{},{}};
    regularize(prior,{3,3,3});
    bool rejected=false;
    try {Support check_prior(prior);}
    catch(const std::runtime_error& e) {rejected=std::string(e.what())=="prior";}
    check(rejected,"accepted prior");
}
