#include "data.hpp"
#include <Eigen/CholmodSupport>

namespace paris {
using Real=long double;
using Values=std::vector<Real>;
struct Residual {
    Values rhs,r;
    explicit Residual(size_t n):rhs(n),r(n) {}
    void add(const CoherenceRows& rows,const Dense& x) {
        struct Group { Real mass=0, target=0, error=0; };
        std::vector<Group> groups(rows.rows.size());
        Values errors;
        for(size_t j=0;j<rows.rows.size();++j) {
            const auto& a=rows.rows[j];
            Real error=a.target;
            for(auto [i,w]:a.terms) error-=Real(w)*x[i];
            errors.push_back(error);
            if(rows.groups[j]<0) continue;
            auto& g=groups.at(rows.groups[j]);
            g.mass+=a.weight;
            g.target+=Real(a.weight)*a.target;
            g.error+=Real(a.weight)*error;
        }
        for(size_t j=0;j<rows.rows.size();++j) {
            const auto& a=rows.rows[j];
            Real b=a.target,e=errors[j];
            if(rows.groups[j]>=0) {
                const auto& g=groups.at(rows.groups[j]);
                check(g.mass>0,"mass");
                b-=g.target/g.mass;
                e-=g.error/g.mass;
            }
            for(auto [i,w]:a.terms) if(i) {
                rhs[i]+=Real(w)*a.weight*b;
                r[i]+=Real(w)*a.weight*e;
            }
        }
    }
    Real ratio() const {
        Real num=0,den=0;
        for(size_t i=1;i<r.size();++i) {
            num+=r[i]*r[i];
            den+=rhs[i]*rhs[i];
        }
        check(den>0 && std::isfinite(den) && std::isfinite(num),"norm");
        return std::sqrt(num/den);
    }
};
}
