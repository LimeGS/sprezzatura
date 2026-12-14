#include "wf/patches.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
using Index=std::size_t;
void check(bool ok,const char* error) {
    if (!ok) throw std::runtime_error(error);
}
void near(double x,double y,double tolerance=1e-9) {
    check(std::abs(x-y)<=tolerance,"patch reference mismatch");
}
template<class F> void reject(F call) {
    try { call(); } catch (const std::exception&) {return;}
    throw std::runtime_error("invalid patch accepted");
}
PatchChart square(Index x,Index y,Index n=1) {
    PatchChart c;
    for (Index j=0;j<=n;++j) for (Index i=0;i<=n;++i) {
        double u=x+i,v=y+j;
        c.mesh.vertices.push_back({u,v,0});
        c.mesh.uv.push_back({u,v});
        c.source_ids.push_back((y+j)*(2*n+1)+x+i);
        if (i<n && j<n) {
            auto k=j*(n+1)+i;
            c.mesh.faces.push_back({k,k+1,k+n+2});
            c.mesh.faces.push_back({k,k+n+2,k+n+1});
        }
    }
    return c;
}
void seam_cycle() {
    std::vector<PatchChart> charts={square(0,0),square(1,0),square(1,1),square(0,1)};
    charts[0].mesh.uv[3]={1.1,1.2};
    auto l=seam_links(charts);
    check(l.shared_edges==4 && l.unmatched_edges==8 && !l.ambiguous_edges,"wrong edge counts");
    std::array<Index,4> component{0,1,2,3};
    auto fit=fit_poses(charts,l.links,component);
    // Reference from flattening/patches.py and SciPy on this perturbed loop.
    check(fit.converged && fit.iterations==6,"pose convergence");
    near(fit.initial_cost,.0708913252654042);
    near(fit.cost,.020402690880548097);
    near(fit.poses.at(2)[0],.03155422555168795);
    auto targets=seam_targets(charts,l.links,fit);
    check(targets[0][3]==targets[1][2] && targets[1][2]==targets[2][0] &&
          targets[2][0]==targets[3][1],"target at four-chart junction");
    near(targets[0][3][0],1.0600089715929886);
    near(targets[0][3][1],1.13864338443931);
    auto uv=weld_chart(charts[0].mesh,fit.poses[0],targets[0]);
    near(uv[0][0],.01425539357216903);
    near(uv[0][1],.02538491190754723);
    check(uv[3]==targets[0][3],"fixed target drift");
    auto scaled=charts;
    auto poses=fit;
    for (Index i=0;i<charts.size();++i) {
        for (auto& p:scaled[i].mesh.vertices) for (auto& x:p) x/=9.6;
        for (auto& p:scaled[i].mesh.uv) for (auto& x:p) x/=9.6;
        for (int d=1;d<3;++d) poses.poses[i][d]/=9.6;
    }
    auto result=seam_targets(scaled,l.links,poses,9.6);
    for (auto& [i,row]:targets) for (auto& [j,p]:row)
        for (int d=0;d<2;++d) near(result.at(i).at(j)[d]*9.6,p[d]);

    auto isolated=charts.front();
    for (auto& id:isolated.source_ids) id+=100;
    charts.push_back(isolated);
    auto assembly=assemble_patches(charts);
    check(assembly.registrations.size()==2 && assembly.uv[0][3]==assembly.uv[2][0] &&
          assembly.uv[4][0][0]>assembly.uv[2][3][0],"disconnected component packing");
    check(charts[0].mesh.uv[3]==PatchUV{1.1,1.2},"input mutation");
    std::array<Index,2> separate{0,4};
    reject([&]{fit_poses(charts,l.links,separate);});
    reject([&]{seam_targets(charts,l.links,fit,0);});
    reject([&]{weld_chart(charts[0].mesh,{},{{100,{1,2}}});});
    charts[1].mesh.vertices[0][0]+=.01;
    reject([&]{seam_links(charts);});
}
void large_extension() {
    // A uniform boundary displacement has the same harmonic extension.
    auto c=square(0,0,24);
    PatchTargets fixed;
    for (Index i=0;i<25;++i) fixed[i]={double(i)+3,4};
    auto out=weld_chart(c.mesh,{},fixed);
    for (Index i=0;i<out.size();++i) {
        near(out[i][0],c.mesh.uv[i][0]+3);
        near(out[i][1],c.mesh.uv[i][1]+4);
    }
}
void large_registration() {
    std::vector<PatchChart> charts;
    for (Index y=0;y<9;++y) for (Index x=0;x<9;++x) {
        auto c=square(x,y);
        for (Index i=0;i<c.source_ids.size();++i)
            c.source_ids[i]=(x+i%2)+10*(y+i/2);
        c.mesh.uv[3][0]+=.01*std::sin(x+2.*y);
        charts.push_back(c);
    }
    auto result=assemble_patches(charts);
    auto& fit=result.registrations.at(0);
    check(fit.iterations>0 && fit.cost<fit.initial_cost,"sparse registration did not descend");
    for (auto& link:result.seams.links) for (auto [i,j]:link.vertices)
        check(result.uv[link.i][i]==result.uv[link.j][j],"large seam drift");
}
void rigid() {
    std::vector<PatchChart> charts={square(0,0),square(1,0)};
    for (auto& p:charts[1].mesh.uv) p={3-p[1],p[0]+2};
    auto result=assemble_patches(charts);
    check(result.registrations[0].iterations==0,"rigid seam did not match");
    near(result.uv[1][3][0],2);
    near(result.uv[1][3][1],1);
    charts.push_back(charts[1]);
    check(seam_links(charts).ambiguous_edges>0,"ambiguous edge");
    charts[0].mesh.faces[0][2]=55;
    reject([&]{seam_links(charts);});
}
} // namespace
int main() {
    try { seam_cycle(); large_extension(); large_registration(); rigid(); }
    catch (const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
