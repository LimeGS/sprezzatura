#include "wf/sheet_checks.hpp"
#include "wf/chart_checkpoint.hpp"
#include <dlfcn.h>
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
#include <zlib.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
using Index=std::size_t;
void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
void near(double a,double b) {check(std::abs(a-b)<1e-10,"sheet metric mismatch");}
template<class F> void reject(F call) {
    try {call();} catch (const std::exception&) {return;}
    throw std::runtime_error("bad sheet accepted");
}
Mesh plane() {
    return {{{2,0,0},{4,0,0},{4,0,2},{2,0,2}},{{0,1,2},{0,2,3}},
            {{5,7},{5,11},{1,11},{1,7}}};
}
void geometry() {
    auto source=plane();
    auto fit=calibrate_sheet(source);
    near(fit.scale,.5);
    near(fit.z_correlation,1);
    near(fit.z_direction[0],-1);
    check(fit.unique_edges==5,"edge census");
    near(fit.mesh.uv[0][1],-2);
    near(fit.mesh.uv[2][0],2);
    std::vector<Vec> center{{0,0,0},{0,0,2}};
    auto anchor=reference_anchor(fit.mesh,center,.5);
    check(anchor.edge==SheetEdge{0,3} && anchor.xyz==Vec{2,0,.5},"leftmost angular tie");
    near(anchor.weight,.25);
    near(anchor.uv[1],-1.5);
    auto q=sheet_quality(fit.mesh);
    near(q.display_fraction,1);
    near(q.scientific_fraction,1);
    near(q.p95_metric_error.value(),0);
    check(domain_edges(fit.mesh,q.display)==std::vector<SheetEdge>{{0,1},{0,3},{1,2},{2,3}},
          "domain incidence");
    auto folded=fit.mesh;
    std::swap(folded.faces[0][1],folded.faces[0][2]);
    q=sheet_quality(folded);
    near(q.invalid_fraction,.5);
    near(q.scientific_fraction,.5);
    check(domain_edges(folded,q.display).size()==3,"inverted UV counted");
    reject([&]{calibrate_sheet(folded);});
    reject([&]{reference_anchor(source,center,4);});
    reject([&]{reference_anchor(source,{},1);});
    source.uv[1]=source.uv[0];
    reject([&]{calibrate_sheet(source);});
    auto horizontal=plane();
    for (auto& v:horizontal.vertices) std::swap(v[1],v[2]);
    near(scale_uv_to_world(horizontal).scale,.5);
    reject([&]{calibrate_sheet(horizontal);});
}

void bounds() {
    auto m=plane();
    m.uv={{0,10},{2,10},{2,8},{0,8}};
    m.vertices.push_back({9,8,0});m.uv.push_back({9,8});
    m.vertices.push_back({8,8,0});m.uv.push_back({8,8});
    m.vertices.push_back({9,9,0});m.uv.push_back({9,9});
    m.faces.push_back({4,5,6});
    auto query=[](const SheetPixelBounds& boxes) {
        std::vector<Index> ids;
        boxes.batches(7,0,3,4,[&](auto batch){ids.insert(ids.end(),batch.begin(),batch.end());});
        return ids;
    };
    SheetPixelBounds normal(m,{0,10},1,11,11);
    check(query(normal)==std::vector<Index>{2},"small pixel region");
    SheetPixelBounds coarse(m,{0,10},1,11,11,8);
    check(query(coarse)==std::vector<Index>{0,1,2},"grouped pixel region");
    SheetPixelBounds wide(m,{0,10},1,70000,11);
    check(query(wide)==std::vector<Index>{2},"wide pixel region");
    reject([&]{wide.batches(1,1,70000,11,[](auto){});});
    reject([&]{SheetPixelBounds small(m,{0,10},1,11,11,1);});
}

struct Fixture {
    Path dir=fs::temp_directory_path()/("wf-checks-"+std::to_string(getpid()));
    Fixture(){check(fs::create_directory(dir),"test directory exists");}
    ~Fixture(){std::error_code ec;fs::remove_all(dir,ec);}
};
std::string little(Index n,int size) {
    std::string out;
    for (int i=0;i<size;++i) out.push_back(char((n>>(8*i))&255));
    return out;
}
// Uncompressed ZIP32 members keep this fixture independent of Python.
void archive(Path file,const std::map<std::string,Array>& members) {
    std::string body,directory;
    for (auto& [key,array]:members) {
        auto name=key+".npy";
        auto path=file.parent_path()/name;
        save_array(path,array,array.dtype);
        std::ifstream input(path,std::ios::binary);
        std::string data(std::istreambuf_iterator<char>(input),{});
        fs::remove(path);
        auto crc=crc32(0,reinterpret_cast<const Bytef*>(data.data()),data.size());
        auto header=little(20,2)+little(0,8)+little(crc,4)+little(data.size(),4)+
                    little(data.size(),4)+little(name.size(),2)+little(0,2);
        directory+=little(0x02014b50,4)+little(20,2)+header+std::string(10,0)+little(body.size(),4)+name;
        body+=little(0x04034b50,4)+header+name+data;
    }
    auto n=little(members.size(),2);
    std::ofstream(file,std::ios::binary)<<body<<directory<<little(0x06054b50,4)<<little(0,4)<<n<<n
                                      <<little(directory.size(),4)<<little(body.size(),4)<<little(0,2);
}
struct sqlite3;
void ledger(const Path& file,const std::string& rows) {
#ifdef __APPLE__
    auto library=dlopen("/usr/lib/libsqlite3.dylib",RTLD_NOW|RTLD_LOCAL);
#else
    auto library=dlopen("libsqlite3.so.0",RTLD_NOW|RTLD_LOCAL);
#endif
    check(library,"missing SQLite");
    auto open=reinterpret_cast<int(*)(const char*,sqlite3**)>(dlsym(library,"sqlite3_open"));
    using Callback=int(*)(void*,int,char**,char**);
    auto exec=reinterpret_cast<int(*)(sqlite3*,const char*,Callback,void*,char**)>(dlsym(library,"sqlite3_exec"));
    auto close=reinterpret_cast<int(*)(sqlite3*)>(dlsym(library,"sqlite3_close"));
    sqlite3* handle=nullptr;
    check(open && exec && close && open(file.c_str(),&handle)==0,"cannot create CT ledger");
    auto sql="CREATE TABLE chunks(key TEXT PRIMARY KEY,sha TEXT NOT NULL);INSERT INTO chunks VALUES "+rows;
    check(!exec(handle,sql.c_str(),nullptr,nullptr,nullptr) && !close(handle),"invalid CT ledger fixture");
    dlclose(library);
}

void levels() {
    Fixture f;
    auto root=f.dir;
    auto missing=parse_json(R"({"unavailable_ct_chunks":["0/0.1.2"]})");
    verify_missing_ct(root,missing);
    fs::create_directory(root/"0");
    std::ofstream(root/"0/0.1.2")<<"new data";
    reject([&]{verify_missing_ct(root,missing);});
    reject([&]{verify_missing_ct(root,parse_json(R"({"unavailable_ct_chunks":["../bad"]})"));});
    auto current=root/"now.sqlite";
    std::string one="('b','"+std::string(64,'a')+"')",two="('z','"+std::string(64,'b')+"')";
    ledger(root/"ct-used.sqlite",one+","+two);
    ledger(current,two+","+one+",('a','"+std::string(64,'e')+"')");
    ledger(root/"missing.sqlite",two);
    ledger(root/"wrong.sqlite",two+",('b','"+std::string(64,'c')+"')");
    std::ofstream(root/"map.dat")<<"sheet";
    std::ofstream(root/"LEVEL.json")<<R"({"identity":{"i":3},"files":{"map.dat":")"
        <<file_hash(root/"map.dat")<<R"("}})";
    auto id=parse_json(R"({"i":3})");
    check(verify_level(root,id,current).at("identity").dump()==id.dump(),"unexpected matrix identity");
    reject([&]{verify_level(root,Json(),current);});
    reject([&]{verify_level(root,id,root/"missing.sqlite");});
    reject([&]{verify_level(root,id,root/"wrong.sqlite");});
    std::ofstream(root/"map.dat")<<"changed";
    reject([&]{verify_level(root,id,current);});
}

void checkpoints() {
    Fixture f;
    auto root=f.dir;
    auto original=root/"initial.obj",identity=root/"IDENTITY.json",latest=root/"LATEST.json";
    auto m=plane();
    write_obj(original,m);
    std::ofstream(identity)<<R"({"energy":"symmetric_dirichlet","source_obj_sha256":")"
        <<file_hash(original)<<R"("})";
    auto id=file_hash(identity);
    auto record=publish_checkpoint(root,original,m,id,"",10,8.,false);
    auto sha=file_hash(latest);
    auto recovered=load_checkpoint(root,original,id,sha);
    check(recovered.mesh.uv==m.uv && recovered.record.dump()==record.dump(),"chart publication differs");
    reject([&]{publish_checkpoint(root,original,m,id,"",20,5.,false);});
    reject([&]{publish_checkpoint(root,original,m,id,sha,5,5.,false);});
    auto changed=m;
    changed.vertices[0][1]=10;
    reject([&]{publish_checkpoint(root,original,changed,id,sha,20,5.,false);});
    check(file_hash(latest)==sha,"failed update replaced checkpoint");
    auto next=publish_checkpoint(root,original,m,id,sha,20,5.,true);
    auto second_hash=file_hash(latest);
    // Simulate a stop after the second batch and before the pointer rename.
    std::ofstream(latest)<<record.dump()<<'\n';
    check(file_hash(latest)==sha,"prior pointer fixture");
    check(publish_checkpoint(root,original,m,id,sha,20,5.,true).dump()==next.dump(),"orphan reuse");
    check(file_hash(latest)==second_hash && load_checkpoint(root,original,id,second_hash).record.dump()==next.dump(),
          "checkpoint replay");
    reject([&]{publish_checkpoint(root,original,m,id,second_hash,30,4.,true);});
}

void samples() {
    Fixture f;
    auto path=f.dir/"ct.npy";
    Array ct{{2,3,70},{}};
    for (int i=0;i<420;++i) ct.data.push_back(i);
    save_array(path,ct);
    std::array<std::vector<Index>,3> axes{{{1,0},{1,2},{69,0,69,42}}};
    auto values=sample_volume(path,axes);
    check(values.shape==std::vector<Index>{2,2,4},"sample shape");
    Index i=0;
    for (auto z:axes[0]) for (auto y:axes[1]) for (auto x:axes[2])
        near(values.data.at(i++),ct.data[(z*3+y)*70+x]);
    axes[0]={2};
    reject([&]{sample_volume(path,axes);});
    axes[0].clear();
    reject([&]{sample_volume(path,axes);});
    auto dir=f.dir/"ct.zarr";
    fs::create_directory(dir);
    std::ofstream(dir/".zarray")<<R"({"zarr_format":2,"shape":[2,2,1000000],"chunks":[2,2,2],
       "dtype":"|u1","order":"C","fill_value":0,"filters":null,"compressor":null})";
    std::ofstream(dir/"0.0.0",std::ios::binary)<<"abcdefgh";
    std::ofstream(dir/"0.0.499999",std::ios::binary)<<"ABCDEFGH";
    axes={{{1},{1,0},{999999,0}}};
    auto sparse=sample_volume(dir,axes);
    check(sparse.dtype=="|u1" && sparse.data==std::vector<double>{72,103,70,101},"sparse Zarr sample");
    axes[2]={400};
    reject([&]{sample_volume(dir,axes);});
}
void prepared() {
    Fixture fixture;
    auto path=fixture.dir;
    auto m=plane();
    write_obj(path/"inputmesh.obj",m);
    archive(path/"initial-map.npz",{
        {"world",{{4,3},{2,0,0,4,0,0,4,0,2,2,0,2}}},
        {"faces",{{2,3},{0,1,2,0,2,3},"<i8"}},
        {"uv",{{4,2},{5,7,5,11,1,11,1,7}}},
        {"source_vertex_ids",{{4},{20,30,40,50},"<i8"}},
        {"source_face_ids",{{2},{6,7},"<i8"}},
        {"source_vertex_rows",{{4},{0,1,2,3},"<i8"}},
        {"source_face_rows",{{2},{0,1},"<i8"}}});
    archive(path/"disconnected-source.npz",{
        {"world",{{3,3},{20,0,0,21,0,0,21,1,0}}},
        {"faces",{{1,3},{0,1,2},"<i8"}},
        {"source_vertex_ids",{{3},{60,70,80},"<i8"}},
        {"source_face_ids",{{1},{8},"<i8"}}});
    std::string db(64,'d');
    std::ofstream(path/"MESH.json")<<R"({"metadata":{"sheet_step":2},"database_sha256":")"<<db
        <<R"(","levels":[{"id":2,"level":5}]})";
    Json::Object files;
    for (auto& entry:fs::directory_iterator(path))
        files[entry.path().filename().string()]=Json(file_hash(entry.path()));
    auto manifest=path/"PREPARED.json";
    std::ofstream(manifest)<<R"({"status":"CONSTANT_W_INITIALIZED","principal_faces":2,"source_faces":3,
        "disconnected_faces":1,"centerline":[[0,0,0],[0,0,2]],"level_index":2,"w":2.5,
        "source_geometry":{"sheet_step":2},"source_database_sha256":")"<<db
        <<R"(","source_manifest_sha256":")"<<file_hash(path/"MESH.json")<<R"(","files":)"<<Json(files).dump()<<"}";
    auto hash=file_hash(manifest);
    auto p=load_prepared_sheet(path,hash);
    SheetLevel source{m,{20,30,40,50,60,70,80},{6,7,8}};
    source.mesh.vertices.insert(source.mesh.vertices.end(),{{20,0,0},{21,0,0},{21,1,0}});
    source.mesh.faces.push_back({4,5,6});
    const std::array<Index,2> ids{0,0};
    auto counts=sheet_coverage(source.mesh,p.face_rows,ids);
    check(counts.components==1 && counts.mapped_faces==2 && counts.source_faces==3,"coverage census");
    near(counts.coverage_fraction,4./4.5);
    reject([&]{sheet_coverage(source.mesh,ids,ids);});
    auto report=validate_sheet(p,source,m,1);
    check(report.passes_native_metric && report.anchor.xyz==Vec{2,0,1},"principal chart rejected");
    auto changed=m;
    changed.vertices[0][2]+=.25;
    reject([&]{validate_sheet(p,source,changed,1);});
    p.disconnected.face_ids[0]=6;
    reject([&]{validate_sheet(p,source,m,1);});
    reject([&]{load_prepared_sheet(path,"wrong");});
    std::ofstream(path/"inputmesh.obj",std::ios::app)<<"# revised";
    reject([&]{load_prepared_sheet(path,hash);});
}
} // namespace
int main() {
    try {geometry();bounds();prepared();samples();levels();checkpoints();}
    catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
