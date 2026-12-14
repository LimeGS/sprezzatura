// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../solvers/field_replay.hpp"
#include "../solvers/gauge.hpp"
#include "sweep_scratch.hpp"
#include "wf/workflow.hpp"
#include <limits>

namespace wf::flow::disk {
struct RowPage {
    std::vector<std::size_t> starts{0},columns;
    Vector coefficients,weights,current,rhs;
};

// Store local CSR pages in the same order as the resident operator. A
// partial vector per page would round the adjoint sums at page boundaries.
// Instead every row updates the same crop-sized accumulator directly.
class RowReplay final : public wf::detail::FieldReplay {
    using Index=std::size_t;
    mutable Scratch file;
    Index nodes;
    off_t end=0;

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
                visit(p,i,a,b);
            }
        }
    }

    Vector product(std::span<const double> x,bool fixed_only) const {
        using namespace arithmetic;
        Vector out(nodes);
        scan([&](const RowPage& p,Index i,Index a,Index b) {
            double sum=0;
            if (x.empty()) sum=checked(fixed_only ? p.rhs[i] : p.current[i]);
            else for (Index j=a;j<b;++j)
                sum=checked(sum+multiply(p.coefficients[j],x[p.columns[j]]));
            const double value=multiply(p.weights[i],sum);
            for (Index j=a;j<b;++j) {
                auto& total=out[p.columns[j]];
                total=checked(total+multiply(p.coefficients[j],value));
            }
        });
        return out;
    }
public:
    RowReplay(const Path& dir,Index size):file(dir),nodes(size) {}

    void append(RowPage& p) {
        if (p.weights.empty()) return;
        for (auto w:p.weights) arithmetic::require(arithmetic::checked(w)>=0,"negative row weight");
        for (auto c:p.coefficients) arithmetic::checked(c);
        page(true,end,p);
        p=RowPage{};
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
        return out;
    }
    bool anchor() const override {
        AbsoluteWitness<> witness;
        bool anchored=false;
        scan([&](const RowPage& p,Index i,Index a,Index b) {
            if (!anchored) anchored=witness.observe(p.weights[i],-1,
                std::span(p.coefficients).subspan(a,b-a),false);
        });
        return anchored;
    }
};
} // namespace wf::flow::disk
