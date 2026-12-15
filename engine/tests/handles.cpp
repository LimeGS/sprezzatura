#include "wf/handles.hpp"
#include "wf/mesh.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace wf::flow;
using Id=std::size_t;
void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected handle result");
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid handle operation succeeded");
}
Mesh torus() {
    Mesh m;
    constexpr Id rows=20,cols=12;
    for (Id i=0;i<rows;++i) for (Id j=0;j<cols;++j) {
        double u=2*std::numbers::pi*i/rows,v=2*std::numbers::pi*j/cols;
        m.vertices.push_back({(4+std::cos(v))*std::cos(u),(4+std::cos(v))*std::sin(u),std::sin(v)});
        Id a=i*cols+j,b=((i+1)%rows)*cols+j,c=((i+1)%rows)*cols+(j+1)%cols,d=i*cols+(j+1)%cols;
        m.faces.push_back({a,b,c});
        m.faces.push_back({c,d,a});
    }
    return m;
}
void verify(const Mesh& m,Id genus) {
    auto cut=cut_handles(m);
    check(cut.seams.size()==genus && cut.lengths.size()==genus && cut.mesh.faces.size()==m.faces.size());
    for (Id i=0;i<m.faces.size();++i) for (Id j=0;j<3;++j) {
        Id v=cut.mesh.faces[i][j];
        check(cut.parent[v]==m.faces[i][j] && m.vertices[m.faces[i][j]]==cut.mesh.vertices[v]);
    }
    check(cut_handles(cut.mesh).seams.empty());
}
void run(const Path& dir) {
    Mesh m=torus();
    verify(m,1);
    auto cut=cut_handles(m);
    check(cut.seams[0].size()==12);
    auto inner=handle_collars(m,0),outer=handle_collars(m,0.5);
    auto count=std::count(inner.begin(),inner.end(),true);
    check(count>0 && count<std::count(outer.begin(),outer.end(),true));
    for (Id i=0;i<inner.size();++i) check(!inner[i] || outer[i]);
    auto none=handle_collars(cut.mesh);
    check(std::count(none.begin(),none.end(),true)==0);
    reject([&]{handle_collars(m,-1);});

    auto file=dir/"mesh.obj",out=dir/"out";
    write_obj(file,m);
    check(parse_json(prepare_handles(file,out,0)).at("genus").integer()==1);
    check(read_obj(out/"mesh.obj").faces==cut.mesh.faces);
    auto parents=load_array(out/"parent.npy"),mask=load_array(out/"aside.npy");
    check(std::equal(parents.data.begin(),parents.data.end(),cut.parent.begin(),cut.parent.end()));
    check(std::equal(mask.data.begin(),mask.data.end(),inner.begin(),inner.end()));
    check(load_array(out/"edges.npy").shape==std::vector<Id>{12,2});
    check(load_array(out/"offsets.npy").data==std::vector<double>{0,12});
    reject([&]{prepare_handles(file,out);});
    Mesh flat{{{0,0,0},{1,0,0},{2,0,0}},{{0,1,2}}, {}};
    reject([&]{cut_handles(flat);});

    // Contract a boundary, then glue another punctured torus to that rim.
    auto hole=m.faces.back();
    m.faces.pop_back();
    verify(m,1);
    Mesh other=m;
    auto n=m.vertices.size();
    for (auto p:other.vertices) {p[0]+=11;m.vertices.push_back(p);}
    for (auto f:other.faces) m.faces.push_back({f[0]+n,f[1]+n,f[2]+n});
    reject([&]{cut_handles(m);});
    for (Id i=0;i<3;++i) {
        auto a=hole[i],b=hole[(i+1)%3],c=hole[(3-i)%3]+n,d=hole[(5-i)%3]+n;
        m.faces.push_back({a,b,d});
        m.faces.push_back({d,c,a});
    }
    verify(m,2);
    m.faces.push_back(m.faces.front());
    reject([&]{cut_handles(m);});
    m.faces.back()[0]=m.vertices.size();
    reject([&]{cut_handles(m);});
}
} // namespace
int main() {
    char path[]="/tmp/wf-handles-XXXXXX";
    if (!::mkdtemp(path)) return 2;
    try {run(path);}
    catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        std::filesystem::remove_all(path);
        return 1;
    }
    std::filesystem::remove_all(path);
}
