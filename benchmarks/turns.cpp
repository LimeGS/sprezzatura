// Synthetic development experiment. No CT, prior field or known cross-fibre links.
#include "wf/coherence.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string_view>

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
    const double scale=.001*grid.spacing[0]/step;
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

std::vector<Trace> fragments(int h, bool staggered, std::vector<size_t>& reserved) {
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
            if (k==2 && ranges.back().first<=1.5 && ranges.back().second>=1.375)
                reserved.push_back(traces.size());
            traces.push_back(std::move(t));
        }
        check(covered(ranges), "inconclusive: incomplete three-turn H coverage");
    }
    check(complete_azimuth(traces), "missing H sector");
    for (int j=0; j<=3*samples-(staggered ? 1 : 0); j+=4) {
        Trace t;
        const double u=(j+(staggered ? .23 : 0))/samples;
        if (u>=1.375 && u<=1.5) reserved.push_back(traces.size());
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

// An unused coefficient can change a contrast without changing any observation.
// Finding none leaves uniqueness unresolved. Never include regularization rows.
void check_support(const CoherenceRows& data, int h, bool staggered, bool partial, bool filtered) {
    std::vector<bool> used(data.nodes);
    used.at(0)=true; // fixed gauge
    for (size_t r=0; r<data.rows.size(); ++r) {
        check(data.groups.at(r)>=0,"unexpected prior in support check");
        for (auto t : data.rows[r].terms) used.at(t.index)=true;
    }
    auto unseen=[&](Vec a, Vec b) {
        std::map<size_t,double> diff;
        for (auto [i,w] : basis(grid,a)) if (!used.at(i)) diff[i]-=w;
        for (auto [i,w] : basis(grid,b)) if (!used.at(i)) diff[i]+=w;
        double weight=0;
        for (auto [i,d] : diff) weight=std::max(weight,std::abs(d));
        return weight;
    };
    int horizontal=0, central=0, vertical=0;
    double block=0;
    const auto p=[&](int j,int z){return sheet(double(j)/(2*samples),z,h,staggered);};
    for (int j=1; j<=6*samples; ++j) {
        horizontal+=unseen(p(0,1800),p(j,1800))>0;
        const double w=unseen(p(0,2400),p(j,2400));
        central+=w>0;
        if (j>=352 && j<=384) block=std::max(block,w);
    }
    for (int j=1; j<6*samples; j+=8)
        for (int k=1; k<=16; ++k) vertical+=unseen(p(j,0),p(j,300*k))>0;
    if (!filtered || partial) check((block>0)==partial,"missing crossing witness regression");
    std::cout<<"support="<<((horizontal || central || vertical)?"ABSTAIN":"UNRESOLVED")
             <<" h="<<h<<" partial="<<partial<<" H="<<horizontal<<" central="<<central
             <<" V="<<vertical<<" block_weight="<<block<<'\n';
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
    double first=0,last=0;
    int at=-1;
    for (int j=0; j<=6*samples; ++j) {
        const double u=double(j)/(2*samples);
        path.push_back(sheet(u,1800,h,staggered));
        const double value=sample(path.back(),u);
        if (j && value<=previous) ++reversals;
        if (j==1) first=value-previous;
        if (j==6*samples) last=value-previous;
        if (j && value-previous<minimum) {minimum=value-previous; at=j;}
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
    std::cout<<" first="<<first<<" last="<<last<<" at="<<at
             <<" separation_error="<<separation<<" nonpositive="<<reversals<<" min_step="<<minimum;
    bool ok=horizontal.report("H");
    ok &= vertical.report("V");
    ok &= separation<=.1 && !reversals;
    std::cout<<" pass="<<ok<<std::endl;
    return ok;
}

// Seven-point least-squares projection onto 1, i and i²−4.
double quadratic_weight(int x,int i) {
    return 1./7+x*i/28.+(x*x-4)*(i*i-4)/84.;
}

void filtered_fixture(std::vector<Trace>& traces, int h, bool staggered, bool context, unsigned seed) {
    // Append so paired trials keep identical draws on all original fragments.
    if (context) for (int k=0; k<=4; ++k) for (int turn : {0,3}) {
        Trace t;
        for (int j=-16; j<=16; ++j)
            t.push_back(sheet(turn+(j+.41)/samples,1200*k,h,staggered));
        traces.push_back(std::move(t));
    }
    std::mt19937_64 gen(seed);
    double displacement=0;
    for (auto& t : traces) {
        if (seed) for (auto& p : t) for (int k=0; k<2; ++k)
            p[k]+=9.6*(2*double(gen()>>11)*0x1p-53-1);
        const auto middle=t[t.size()/2];
        auto raw=t;
        for (auto& p : raw) for (int k=0; k<2; ++k) p[k]-=center(axis,p[2])[k];
        if (t.size()>=7) {
            for (int j=0; j<int(t.size()); ++j) for (int k=0; k<2; ++k) {
                const int c=std::clamp(j,3,int(t.size())-4);
                double sum=0;
                for (int i=-3; i<=3; ++i) sum+=quadratic_weight(j-c,i)*raw[c+i][k];
                t[j][k]=center(axis,t[j][2])[k]+sum;
            }
        } else {
            check(t.size()==5 && t[2][2]==2400,"V center");
            for (size_t j=1; j+1<t.size(); ++j) for (int k=0; k<2; ++k)
                t[j][k]=center(axis,t[j][2])[k]+(raw[j-1][k]+2*raw[j][k]+raw[j+1][k])/4;
            displacement=std::max(displacement,1000*distance_mm(middle,t[2]));
        }
    }
    std::cout<<"h="<<h<<" max_center_shift_um="<<displacement<<'\n';
    if (!staggered && !seed) check(displacement<1e-8,"aligned V moved");
}

void controls(bool staggered) {
    for (int x=-3; x<=3; ++x) for (int d=0; d<3; ++d) {
        double sum=0;
        for (int i=-3; i<=3; ++i) sum+=quadratic_weight(x,i)*std::pow(i,d);
        check(std::abs(sum-std::pow(x,d))<1e-12,"polynomial");
    }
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

bool experiment(bool staggered, bool context=false, int seed=-1) {
    const bool filtered=seed>=0;
    std::cout<<"staggered="<<staggered;
    if (filtered) std::cout<<" context="<<context<<" smooth=1 seed="<<seed;
    std::cout<<'\n';
    controls(staggered);
    bool success=true;
    for (int h : {1,-1}) {
        std::vector<size_t> reserved;
        auto traces=fragments(h,staggered,reserved);
        if (filtered) filtered_fixture(traces,h,staggered,context,seed);
        auto rows=angular(grid,axis,traces,h,1.);
        check_support(rows,h,staggered,false,filtered);
        check(reserved.size()==(staggered?7:9),"unexpected crossing inventory");
        for (auto i=reserved.rbegin(); i!=reserved.rend(); ++i) traces.erase(traces.begin()+*i);
        check_support(angular(grid,axis,traces,h,1.),h,staggered,true,filtered);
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

int main(int argc,char** argv) try {
    std::cout<<std::setprecision(12);
    if (argc!=1) {
        check(argc==4,"expected: geometry context seed");
        for (int i=1; i<=2; ++i)
            check(std::string_view(argv[i])=="0" || std::string_view(argv[i])=="1","invalid flag");
        const std::string_view seed=argv[3];
        check(seed=="0" || seed=="20261221" || seed=="20261222" ||
              seed=="20261225" || seed=="20261226","unexpected trial seed");
        check(experiment(argv[1][0]=='1',argv[2][0]=='1',std::stoi(argv[3])),"synthetic controls failed");
        return 0;
    }
    bool success=experiment(false);
    success &= experiment(true);
    check(success,"synthetic controls failed");
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
