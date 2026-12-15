#include "wf/disk.hpp"
#include "wf/mesh.hpp"
#include "wf/slim_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>

using namespace wf::flow;
namespace {
void expect(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted an invalid chart");
}
void correspondence(const Mesh& original,const Disk& d) {
    expect(original.faces.size()==d.mesh.faces.size(),"lost triangles");
    expect(d.mesh.vertices.size()==d.parent.size(),"missing parents");
    for (std::size_t i=0;i<d.parent.size();++i)
        expect(d.mesh.vertices[i]==original.vertices.at(d.parent[i]),"source moved");
    for (std::size_t i=0;i<original.faces.size();++i)
        for (std::size_t k=0;k<3;++k)
            expect(d.parent.at(d.mesh.faces[i][k])==original.faces[i][k],"face correspondence");
    std::set<std::size_t> ring(d.boundary.begin(),d.boundary.end());
    expect(ring.size()==d.boundary.size() && ring.size()>=3,"repeated boundary");
}
Mesh plane(std::size_t n) {
    Mesh m;
    for (std::size_t y=0;y<n;++y) for (std::size_t x=0;x<n;++x) {
        const auto i=m.vertices.size();
        m.vertices.push_back({double(x)+0.03*double(y),1.1*double(y),0});
        if (x+1<n && y+1<n) {
            m.faces.push_back({i,i+1,i+n+1});
            m.faces.push_back({i,i+n+1,i+n});
        }
    }
    return m;
}
}

int main() try {
    const auto m=plane(6);
    auto tilted=m;
    for (auto& p:tilted.vertices) { p[0]-=0.03*p[1]/1.1; p[2]=p[0]*0.75; }
    const auto projected=prepare_disk(tilted,"pca");
    correspondence(tilted,projected);
    expect(std::abs(projected.mesh.uv[1][0]-projected.mesh.uv[0][0]-1.25)<1e-10,"PCA scale");
    const auto uniform=prepare_disk(m,"tutte");
    const auto mvc=prepare_disk(m,"mvc");
    correspondence(m,mvc);
    expect(mvc.mesh.faces==m.faces && mvc.boundary.size()==20,"unexpected disk seam");
    for (auto i:mvc.boundary) expect(mvc.mesh.uv[i]==uniform.mesh.uv[i],"moved circle");
    expect(mvc.mesh.uv!=uniform.mesh.uv,"uniform substituted for MVC");
    auto rigid=mvc.mesh;
    const auto pins=refine_arap(rigid,mvc.boundary);
    expect(pins[0]==35 && pins[1]==0,"pin selection changed");
    for (auto i:pins) expect(rigid.uv[i]==mvc.mesh.uv[i],"pin moved");
    expect(prepare_disk(m,"arap").mesh.uv==rigid.uv,"ARAP changed across runs");
    auto crossed=prepare_disk(plane(19),"mvc");
    const auto before=crossed.mesh.uv;
    reject([&]{refine_arap(crossed.mesh,crossed.boundary);});
    expect(crossed.mesh.uv==before,"rejected chart changed the seed");
    Mesh sphere{{{1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1}},
                {{0,1,2},{0,3,1},{1,3,2},{0,2,3}},{}};
    const auto opened=prepare_disk(sphere,"mvc");
    correspondence(sphere,opened);
    expect(opened.parent.size()>4,"uncut sphere");
    Mesh cylinder;
    constexpr std::size_t count=12;
    for (int z=0;z<3;++z) for (std::size_t i=0;i<count;++i) {
        const double a=2*std::acos(-1.)*double(i)/count;
        cylinder.vertices.push_back({std::cos(a),std::sin(a),double(z)});
        if (z==2) continue;
        const auto low=std::size_t(z)*count, j=low+i, k=low+(i+1)%count;
        cylinder.faces.push_back({j,k,k+count});
        cylinder.faces.push_back({j,k+count,j+count});
    }
    const auto split=prepare_disk(cylinder,"mvc");
    correspondence(cylinder,split);
    expect(split.parent.size()>cylinder.vertices.size(),"uncut cylinder");
    auto invalid=m;
    invalid.faces[0][0]=m.vertices.size();
    reject([&]{cut_component(invalid);});
    invalid=m;
    invalid.vertices.insert(invalid.vertices.end(),{{8,8,8},{8,7,8},{9,8,8}});
    invalid.faces.push_back({36,37,38});
    reject([&]{cut_component(invalid);});
    reject([&]{prepare_disk(m,"unknown");});
    std::cout<<"disk charts passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
