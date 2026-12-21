// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../solvers/field_replay.hpp"
#include "../solvers/gauge.hpp"
#include "sweep_scratch.hpp"
#include "wf/workflow.hpp"
#include <algorithm>
#include <limits>
#include <unordered_map>

namespace wf::flow::disk {
struct RowPage {
    std::vector<std::size_t> starts{0},columns;
    Vector coefficients,weights,current,rhs;
    std::vector<std::int64_t> groups;
};

// Store local CSR pages in the same order as the resident operator. A
// partial vector per page would round the adjoint sums at page boundaries.
// Instead every row updates the same crop-sized accumulator directly.
class RowReplay final : public wf::detail::FieldReplay {
    using Index=std::size_t;
    mutable Scratch file;
    Index nodes;
    off_t end=0;
    // Restriction assigns compact labels in increasing source label order.
    // Keep one mass and a support bound per group, never member lists.
    struct Group {
        double mass=0;
        Index width=0;
    };
    std::vector<Group> groups;

    template<class T>
    void transfer(bool write,off_t& pos,T* p,Index n) const {
        arithmetic::require(n<=Index(std::numeric_limits<off_t>::max()-pos)/sizeof(T),
                            "row scratch offset overflow");
        const auto bytes=n*sizeof(T);
        file.transfer(write,pos,p,bytes);
        pos+=off_t(bytes);
    }

    void page(bool write,off_t& pos,RowPage& block) const {
        Index dims[2]{block.weights.size(),block.columns.size()};
        transfer(write,pos,dims,2);
        auto [n,m]=dims;
        arithmetic::require(n && n<=4096 && m<=65536+nodes,"invalid row scratch dimensions");
        auto data=[&](auto& v,Index size) {
            if (!write) v.resize(size);
            arithmetic::require(v.size()==size,"invalid row scratch shape");
            transfer(write,pos,v.data(),size);
        };
        data(block.starts,n+1);
        data(block.columns,m);
        data(block.coefficients,m);
        data(block.weights,n);
        data(block.current,n);
        data(block.rhs,n);
        data(block.groups,n);
    }

    template<class F> void scan(F visit) const {
        RowPage p;
        off_t pos=0;
        while (pos<end) {
            page(false,pos,p);
            arithmetic::require(!p.starts.front() && p.starts.back()==p.columns.size(),
                                "invalid row scratch endpoints");
            for (Index i=0;i<p.weights.size();++i) {
                const auto a=p.starts[i],b=p.starts[i+1];
                arithmetic::require(a<=b && b<=p.columns.size(),"invalid row scratch offsets");
                for (Index j=a;j<b;++j)
                    arithmetic::require(p.columns[j]<nodes && (j==a || p.columns[j]>p.columns[j-1]),
                                        "invalid row scratch column");
                arithmetic::require(p.groups[i]==-1 || Index(p.groups[i])<groups.size(),
                                    "invalid row scratch group");
                visit(p,i,a,b);
            }
        }
    }

    Vector product(std::span<const double> x,bool fixed_only) const {
        using namespace arithmetic;
        const auto weighted=[&](const RowPage& p,Index i,Index a,Index b) {
            double sum=0;
            if (x.empty()) sum=checked(fixed_only ? p.rhs[i] : p.current[i]);
            else for (Index j=a;j<b;++j)
                sum=checked(sum+multiply(p.coefficients[j],x[p.columns[j]]));
            return multiply(p.weights[i],sum);
        };
        // Compute the same weighted means as ConsensusOperator::center.
        // An exterior-only group member has no columns but changes the RHS.
        Vector means(groups.size());
        if (!groups.empty()) {
            scan([&](const RowPage& p,Index i,Index a,Index b) {
                if (p.groups[i]<0) return;
                auto& total=means[p.groups[i]];
                total=checked(total+weighted(p,i,a,b));
            });
            for (Index i=0;i<groups.size();++i)
                if (groups[i].mass) means[i]=divide(means[i],groups[i].mass);
        }
        Vector out(nodes), correction(nodes);
        scan([&](const RowPage& p,Index i,Index a,Index b) {
            double value=weighted(p,i,a,b);
            if (p.groups[i]>=0 && groups[p.groups[i]].mass)
                value=checked(value-multiply(p.weights[i],means[p.groups[i]]));
            for (Index j=a;j<b;++j) {
                const auto node=p.columns[j];
                accumulate(out[node],correction[node],multiply(p.coefficients[j],value));
            }
        });
        for (Index i=0;i<nodes;++i) out[i]=checked(out[i]+correction[i]);
        return out;
    }
public:
    RowReplay(const Path& dir,Index size):file(dir),nodes(size) {}

    void append(RowPage& p) {
        if (p.weights.empty()) return;
        for (auto w:p.weights) arithmetic::require(arithmetic::checked(w)>=0,"negative row weight");
        for (auto c:p.coefficients) arithmetic::checked(c);
        arithmetic::require(p.groups.size()==p.weights.size() && p.starts.size()==p.weights.size()+1,
                            "invalid row replay shape");
        for (Index i=0;i<p.groups.size();++i) {
            if (p.groups[i]==-1) continue;
            const auto label=Index(p.groups[i]);
            arithmetic::require(label<groups.max_size(),"invalid replay group label");
            if (label>=groups.size()) groups.resize(label+1);
            auto& g=groups[label];
            g.mass=arithmetic::checked(g.mass+p.weights[i]);
            g.width+=std::min(nodes-g.width,p.starts[i+1]-p.starts[i]);
        }
        page(true,end,p);
        p=RowPage{};
    }

    void visit_rows(const wf::detail::VisitRow& visit) const {
        scan([&](const RowPage& p,Index i,Index a,Index b) {
            visit(p.weights[i],p.groups[i],std::span(p.columns).subspan(a,b-a),
                  std::span(p.coefficients).subspan(a,b-a));
        });
    }
    Vector rhs(bool fixed_only) const override { return product({},fixed_only); }
    Vector matvec(std::span<const double> x) const override {
        arithmetic::require(x.size()==nodes,"wrong replay vector size");
        return product(x,false);
    }
    Vector diagonal() const override {
        using namespace arithmetic;
        Vector out(nodes);
        scan([&](const RowPage& p,Index i,Index a,Index b) {
            if (!p.weights[i]) return;
            for (Index j=a;j<b;++j) {
                auto& total=out[p.columns[j]];
                const double c=p.coefficients[j];
                total=checked(total+multiply(p.weights[i],multiply(c,c)));
            }
        });
        if (groups.empty()) return out;
        // Accumulate shared columns before squaring. Batch consecutive
        // labels so correction order matches the resident std::map and
        // the sum of sparse supports never exceeds one crop or 65536.
        Vector correction(nodes);
        for (Index first=0;first<groups.size();) {
            Index last=first,room=std::max<Index>(nodes,65536);
            while (last<groups.size() && last-first<4096 && groups[last].width<=room)
                room-=groups[last++].width;
            std::vector<std::unordered_map<Index,double>> sums(last-first);
            scan([&](const RowPage& p,Index i,Index a,Index b) {
                const Index label=Index(p.groups[i]);
                if (label<first || label>=last || !groups[label].mass) return;
                for (Index j=a;j<b;++j) {
                    auto& total=sums[label-first][p.columns[j]];
                    total=checked(total+multiply(p.weights[i],p.coefficients[j]));
                }
            });
            for (Index label=first;label<last;++label)
                for (const auto& [node,value]:sums[label-first]) {
                    auto& total=correction[node];
                    total=checked(total+multiply(value,divide(value,groups[label].mass)));
                }
            first=last;
        }
        for (Index i=0;i<nodes;++i) {
            const double d=checked(out[i]-correction[i]);
            require(d>=-1e-8,"negative quadratic diagonal");
            out[i]=std::max(0.,d);
        }
        return out;
    }
    bool anchor() const override {
        AbsoluteWitness<> witness;
        bool anchored=false;
        scan([&](const RowPage& p,Index i,Index a,Index b) {
            if (!anchored) anchored=witness.observe(p.weights[i],p.groups[i],
                std::span(p.coefficients).subspan(a,b-a),false);
        });
        return anchored || witness.group_anchor();
    }
};
} // namespace wf::flow::disk
