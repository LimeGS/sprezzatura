// SPDX-License-Identifier: Apache-2.0
#include "../native/trace_ablation.hpp"
#include <utility>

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
    auto trial = [](std::string_view code) { return refine_experiment("fiber9q",code); };
    for (auto invalid : {"","B","G","V","CC","a","2"}) {
        bool rejected=false;
        try { trial(invalid); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected);
    }
    for (auto kind : {"qual","unknown"}) {
        bool rejected=false;
        try { refine_experiment(kind,"A"); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected);
    }
    check(refine_experiment("qual","G").threshold()==.25f);
    for (auto code : {"A","C","D","E","F","H","I","J","K","L","M","N","O","P","Q","R","S","T","U"}) {
        auto t=trial(code);
        check(t.variant==code[0] && t.threshold()==.25f);
        check(t.auxiliary()==(std::string_view("AQRTU").find(t.variant)==std::string_view::npos));
    }
    auto close = [](double v, double want) { return std::abs(v-want)<1e-6; };
    auto apply = [&](std::string_view code, Evidence& ev, const Aux& aux, int family=0) {
        auto n=base;
        ev.apply(n,aux,trial(code),family,xyz,shape);
        return n;
    };
    // The head gives -0.2 relative to the voxel. The original node is 0.2 above it.
    for (auto [code,expected] : {std::pair{"J",2.18},{"K",2.16},{"L",2.10},{"S",2.10}}) {
        Evidence ev;
        auto n=apply(code,ev,a);
        check(close(n.position[1],expected) && n.position[0]==base.position[0]);
        check(ev.shifted==1 && ev.post[0].empty() && ev.rotated==0);
    }
    // S must ignore the offset value. This separates grid attraction from prediction.
    Aux b=a;
    b.offset[1]=.45f;
    Evidence control;
    check(close(apply("S",control,b).position[1],2.10));
    // Deferred positions retain original node IDs, including zero-move nodes.
    Evidence after;
    auto n=apply("M",after,a);
    check(n.position[1]==base.position[1] && close(after.post[0].at(0)[1],2));
    b.offset[1]=base.position[1]-float(xyz[1]);
    apply("M",after,b);
    apply("M",after,a,1);
    check(after.shifted==2 && after.post[0].size()==2 && after.post[1].size()==1);
    check(after.post[0][1][1]==base.position[1] && close(after.post[1][0][1],2));
    // The confidence gate leaves low confidence samples strictly unchanged.
    Evidence gate;
    b=a;
    b.centre=.499f;
    check(apply("N",gate,b).position[1]==base.position[1] && gate.shifted==0);
    b.centre=.5f;
    n=apply("N",gate,b);
    check(close(n.position[1],2) && gate.shifted==1 && n.strength==base.strength);
    // Adaptive angle and confidence independently attenuate the aligned tangent.
    Evidence adaptive;
    b.centre=0;
    check(apply("O",adaptive,b).direction[1]==0 && adaptive.rotated==0);
    b.centre=.75f;
    n=apply("O",adaptive,b);
    double w=.5*.75*(std::sqrt(2.)-1);
    check(close(n.direction[1]/n.direction[0],w/(std::sqrt(2.)*(1-w)+w)));
    check(close(std::hypot(n.direction[0],n.direction[1]),1) && n.direction[2]==0);
    for (auto& value : b.direction) value=-value;
    check(apply("O",adaptive,b).direction[1]==n.direction[1]);
    b.direction[0]=0;
    check(apply("O",adaptive,b).direction[1]==0 && adaptive.rotated==2);
    Evidence combined, global;
    n=apply("I",combined,a);
    check(combined.shifted==0 && combined.rotated==1 && combined.centre_nodes==1);
    check(combined.sites[0].size()==1 && n.position[1]==base.position[1]);
    n=apply("P",global,a);
    check(global.sites[0].size()==1 && global.shifted==0 && global.rotated==0 && global.centre_nodes==0);
}
