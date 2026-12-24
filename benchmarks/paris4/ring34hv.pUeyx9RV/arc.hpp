#include "residual.hpp"
Vector angles(const Trace& line,const Trace& t) {
    Vector u{0};
    double a=paris::angle(line,t.front());
    for(size_t i=1;i<t.size();++i) {
        const double b=paris::angle(line,t[i]);
        u.push_back(u.back()+std::remainder(b-a,1.));
        a=b;
    }
    return u;
}
#include <Eigen/LU>
using namespace paris;
using Mat=Eigen::MatrixXd;
struct ReturnArc {
    Trace t;
    Vector u;
    int h;
    ReturnArc(const Trace& axis,const Trace& p):t(p),u(angles(axis,p)),h(u.back()>0?1:-1) {
        check(h*u.back()>=1+5./32,"insufficient span");
    }
    Vec at(double s) const {
        if(s==0) return t[0];
        size_t j=1;
        while(h*u.at(j)<s) ++j;
        check(h*u[j-1]<s,"bracket");
        return blend(t[j-1],t[j],(h*s-u[j-1])/(u[j]-u[j-1]));
    }
    template<class F> bool score(F value) const {
        Vector q;
        for(size_t i=0;i<t.size();++i) q.push_back(value(t[i])-u[i]);
        const double end=std::abs(q.back()-q.front());
        double maximum=0;
        std::cout<<" sign="<<h<<" endpoint="<<end<<" additional=";
        for(int k:{1,3,5}) {
            const double s=k/32.;
            double e=std::abs(value(at(s+1))-value(at(s))-h);
            check(std::isfinite(e),"return");
            std::cout<<e<<",";
            maximum=std::max(maximum,e);
        }
        int bad=0;
        double prev=value(t[0]);
        for(int i=1;i<=256;++i) {
            const double next=value(at(i/256.));
            check(std::isfinite(next),"increment");
            bad+=h*(next-prev)<=0;
            prev=next;
        }
        Drift drift;
        drift.measure(t,q);
        std::cout<<" nonpositive="<<bad;
        bool ok=drift.report("arc") && maximum<=.1 && end<=.1 && bad==0;
        std::cout<<" within="<<ok<<std::endl;
        return ok;
    }
};
