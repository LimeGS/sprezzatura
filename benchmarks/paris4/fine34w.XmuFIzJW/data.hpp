#include "system.hpp"
#include "wf/json.hpp"
#include <fstream>
#include <set>
namespace paris {
constexpr double lo=8064*9.6,high=9088*9.6;
constexpr double lambda=1e-6;
using Paths=std::vector<Trace>;
uint64_t mix(uint64_t n) {
    n+=0x9e3779b97f4a7c15ULL;
    n=(n^(n>>30))*0xbf58476d1ce4e5b9ULL;
    n=(n^(n>>27))*0x94d049bb133111ebULL;
    return n^(n>>31);
}
template<class Fn> void each(const char* name,Fn fn) {
    std::ifstream file(name,std::ios::binary);
    check(file.good(),"file");
    while(file.peek()!=EOF) {
        int64_t header[3];
        file.read(reinterpret_cast<char*>(header),sizeof(header));
        auto [id,kind,n]=header;
        check(file && n>=2 && n<5000000 && (kind==0 || kind==1),"record");
        Trace t(n);
        file.read(reinterpret_cast<char*>(t.data()),sizeof(Vec)*n);
        check(file.good(),"data");
        fn(id,kind,t);
    }
    check(file.eof(),"eof");
}
Trace umbilicus(const char* path) {
    Trace line;
    const auto json=read_json(path);
    for(const auto& p:json.at("control_points").array()) {
        Vec v{9.6*p.at("x").number(),9.6*p.at("y").number(),9.6*p.at("z").number()};
        check(line.empty() || v[2]>line.back()[2],"order");
        line.push_back(v);
    }
    check(line.size()==146 && line.front()[2]<=lo && line.back()[2]>=high,"axis");
    return line;
}
double angle(const Trace& line,Vec p) {
    const auto a=center(line,p[2]);
    check(std::hypot(p[1]-a[1],p[0]-a[0])>9.6,"core");
    return std::atan2(p[1]-a[1],p[0]-a[0])/tau;
}
bool convert(Vec& p,int mode) {
    for(double& x:p) x=(x-(mode?0:1.5))/4.;
    if(p[0]<0 || p[0]>=8174 || p[1]<0 || p[1]>=8174 || p[2]<8064 || p[2]>=9088) return false;
    for(double& x:p) x*=9.6;
    return true;
}
Vec blend(Vec a,Vec b,double f) {
    for(int k=0;k<3;++k) a[k]=std::lerp(a[k],b[k],f);
    return a;
}
PhysicalGrid domain(int mm) {
    check(mm==1 || mm==2,"spacing");
    const size_t w=mm==1?82:43;
    const double dx=1000*mm;
    return {{9,w,w},{-dx,-dx,lo},{dx,dx,1228.8}};
}
bool exceeds_limit(Vec a,Vec b) {
    long double squared=0;
    for(int i=0;i<3;++i) {
        const long double d=static_cast<long double>(a[i])-b[i];
        squared+=d*d;
    }
    return squared>1600; // Ten L2 voxels in source L0 units.
}
struct Source {int64_t id; std::vector<int64_t> indices;};
Paths train(const Trace& line,int mode,int divisor,std::vector<int>& family,std::vector<Source>& origins) {
    Paths paths;
    std::set<int64_t> ids;
    size_t h=0,v=0,rejected=0,knots=0,vertices=0,changed=0;
    each("train.bin",[&](int64_t id,int kind,const Trace& t){
        if(mix(id)%divisor) return;
        check(ids.insert(id).second,"repeated input");
        Trace r;
        std::vector<int64_t> indices;
        auto finish=[&]{
            check(r.size()==indices.size(),"index alignment");
            if(r.size()>1) {
                origins.push_back({id,indices});
                vertices+=r.size();
                paths.push_back(std::move(r));
                family.push_back(kind);
                if(kind) ++v; else ++h;
            }
            r.clear();
            indices.clear();
        };
        for(size_t j=0;j<t.size();++j) {
            auto p=t[j];
            if(!convert(p,mode)) {finish();continue;}
            const double a=angle(line,p);
            if(!r.empty()) {
                const auto last=r.back();
                const bool too_long=exceeds_limit(t[j-1],t[j]);
                changed+=too_long!=(distance_mm(last,p)>.096);
                if(p==last || too_long || std::abs(std::remainder(a-angle(line,last),1.))>.25) {
                    ++rejected;
                    finish();
                } else {
                    const auto before=r.size();
                    for(auto mid:line) if((mid[2]-last[2])*(mid[2]-p[2])<0) {
                        auto q=blend(last,p,(mid[2]-last[2])/(p[2]-last[2]));
                        q[2]=mid[2];
                        r.push_back(q);
                        indices.push_back(-1);
                        ++knots;
                    }
                    if(last[2]>p[2]) std::reverse(r.begin()+before,r.end());
                }
            }
            r.push_back(p);
            indices.push_back(j);
        }
        finish();
    });
    check(h && v,"families");
    std::cout<<"H="<<h<<" V="<<v<<" vertices="<<vertices<<" knots="<<knots
             <<" split_edges="<<rejected<<" changed_decisions="<<changed<<std::endl;
    check(changed==0,"requires new field");
    return paths;
}
struct Probe {
    Trace path,uniform;
    Vector u;
    int sign;
};
std::vector<Probe> probes(const Trace& line,int mode) {
    std::vector<Probe> result;
    std::set<int64_t> ids;
    each("held.bin",[&](int64_t id,int which,const Trace& t) {
        if(mode!=which) return;
        check(ids.insert(id).second,"held id");
        Probe p;
        double last=0,total=0;
        for(auto v:t) {
            check(convert(v,mode),"held band");
            const auto a=angle(line,v);
            if(!p.path.empty()) {
                const double step=std::remainder(a-last,1.);
                check(std::abs(step)<=.25,"held edge");
                total+=step;
            }
            p.path.push_back(v);
            p.u.push_back(total);
            last=a;
        }
        check(std::abs(total)>=3,"held turns");
        p.sign=total>0?1:-1;
        for(auto& u:p.u) u*=p.sign;
        p.uniform.push_back(p.path.front());
        size_t k=1;
        for(int j=1;j<=768;++j) {
            const double u=j/256.;
            while(p.u.at(k)<u) ++k;
            check(p.u[k-1]<u,"bracket");
            p.uniform.push_back(blend(p.path[k-1],p.path[k],(u-p.u[k-1])/(p.u[k]-p.u[k-1])));
        }
        p.path.resize(k);
        p.path.push_back(p.uniform.back());
        p.u.resize(k);
        p.u.push_back(3.);
        result.push_back(std::move(p));
    });
    check(result.size()==9,"held count");
    return result;
}
}
