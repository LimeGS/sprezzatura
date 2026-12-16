// SPDX-License-Identifier: Apache-2.0
#include "../native/trace_ablation.hpp"

int main() {
    using namespace f9trace;
    auto check = [](bool ok) { if (!ok) throw std::runtime_error("auxiliary decoding regression"); };
    auto base = wf::flow::RidgeNode{{4.25f,2.2f,6},{1,0,0},{0,0,1},.8f};
    const std::array<int,3> xyz{4,2,6}, shape{12,12,12};
    Aux a{.75f,{-1,-1,3},{.2f,-.2f,0},{.1f,.2f,.3f,.4f,.5f,.6f}};
    for (auto mode : {"A","B","C","D","E","F","G","H"}) {
        auto test = experiment(mode[0]=='G' ? "qual" : "fiber9q",mode,"250");
        Evidence e;
        auto n=base;
        e.apply(n,a,test,0,xyz,shape);
        check((n.strength==1.f)==test.centre());
        check((n.position[1]!=base.position[1])==test.move());
        check((n.direction[1]>0)==test.turn());
        check(n.direction[2]==0 && n.direction[0]>0);
        check(e.sites[0].size()==std::size_t(test.link()));
        if (test.variant=='C') check(n.position[0]==base.position[0] && n.position[1]==2.f);
        if (test.variant=='D') {
            auto opposite = base;
            Aux b = a;
            for (auto& value : b.direction) value = -value;
            e.apply(opposite,b,test,0,xyz,shape);
            for (int d=0; d<3; ++d) check(n.direction[d]==opposite.direction[d]);
            b.direction[0]=b.direction[1]=0;
            e.apply(opposite,b,test,0,xyz,shape);
            check(e.rotated==2);
        }
    }
    auto mode=experiment("fiber9q","E","250");
    Evidence e;
    e.apply(base,a,mode,1,xyz,shape);
    for (int step : {1,4}) for (int axis=0; axis<3; ++axis) {
        auto other=xyz;
        other[axis]+=step;
        e.apply(base,Aux{},mode,1,other,shape);
        auto i=std::uint32_t(e.sites[1].size()-1);
        const auto expected=1.5*(1.-a.affinity[2-axis+(step==4?3:0)]);
        check(std::abs(e.penalty(1,0,i)-expected)<1e-6);
        check(e.penalty(1,0,i)==e.penalty(1,i,0));
    }
    check(e.penalty(1,1,2)==.75 && e.penalty(1,1,4)==.75);
    check(e.affinity_edges==18);
    check(experiment("fiber9q","B","150").threshold()==.15f);
    for (auto name : {"A","G","Z","FF",""}) {
        bool rejected=false;
        try { experiment("fiber9q",name,"300"); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected);
    }
}
