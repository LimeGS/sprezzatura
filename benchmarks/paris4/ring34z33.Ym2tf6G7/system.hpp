#include "model.cpp"
#include <Eigen/SparseCholesky>

using Matrix=Eigen::SparseMatrix<double>;
using Dense=Eigen::VectorXd;
struct System {
    std::vector<std::map<size_t,double>> columns;
    Dense rhs;
    explicit System(size_t n):columns(n),rhs(Dense::Zero(n)) {}
    void add(const std::vector<Term>& terms,double target,double weight) {
        for(auto [i,x]:terms) if(i) {
            rhs[i]+=weight*x*target;
            for(auto [j,y]:terms) if(j && j<=i) columns.at(j)[i]+=weight*x*y;
        }
    }
    Matrix matrix() const {
        Matrix a(columns.size(),columns.size());
        for(size_t j=0;j<columns.size();++j) {
            a.startVec(j);
            if(!j) a.insertBack(0,0)=1;
            for(auto [i,x]:columns[j]) a.insertBack(i,j)=x;
        }
        a.finalize();
        return a;
    }
};

void append(System& s,const CoherenceRows& d,size_t traces,size_t offset) {
    for(size_t j=0;j<d.rows.size();++j) {
        const auto& a=d.rows[j];
        const auto group=d.groups.at(j);
        if(group<0) s.add(a.terms,a.target,a.weight);
        else if(size_t(group)<traces) {
            auto t=a.terms;
            t.push_back({d.nodes+offset+size_t(group),-1.});
            s.add(t,a.target,a.weight);
        } else {
            const auto& b=d.rows.at(++j);
            check(d.groups.at(j)==group && a.weight==b.weight,"edge group");
            std::map<size_t,double> diff;
            for(auto [i,w]:a.terms) diff[i]-=w;
            for(auto [i,w]:b.terms) diff[i]+=w;
            std::vector<Term> t;
            for(auto [i,w]:diff) if(w) t.push_back({i,w});
            s.add(t,b.target-a.target,a.weight/2);
        }
    }
}
