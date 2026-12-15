#include "wf/patch_keys.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"
#include "../../engine/src/workflow/afv_detail.hpp"
#include <cstdlib>
#include <iostream>
#include <zlib.h>

namespace {
using namespace wf::flow;
using namespace wf::flow::afv_detail;
namespace fs=std::filesystem;
using Id=std::int64_t;
void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<class F> void reject(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid patch input accepted");
}
struct Fixture {
    Path root;
    Fixture() {
        auto p=(fs::temp_directory_path()/"patch ?#-XXXXXX").string();
        check(::mkdtemp(p.data()),"scratch");
        root=p;
    }
    ~Fixture() { std::error_code e; fs::remove_all(root,e); }
};

std::string little(Index n,int bytes) {
    std::string value;
    while (bytes--) {
        value+=char(n&255);
        n>>=8;
    }
    return value;
}
void make_map(const Path& root) {
    std::string local,central;
    for (std::string name : {"source_vertex_ids.npy","source_face_ids.npy"}) {
        Array a=name=="source_face_ids.npy"?Array{{1},{30}}:Array{{4},{99,7,13,7}};
        save_array(root/name,a,"<i8");
        std::ifstream in(root/name,std::ios::binary);
        const std::string bytes{std::istreambuf_iterator<char>(in),{}};
        auto crc=crc32(0,reinterpret_cast<const Bytef*>(bytes.data()),bytes.size());
        auto meta=little(20,2)+std::string(8,0)+little(crc,4)+little(bytes.size(),4)+little(bytes.size(),4)
                  +little(name.size(),2);
        central+=little(0x02014b50,4)+little(20,2)+meta+std::string(12,0)+little(local.size(),4)+name;
        local+=little(0x04034b50,4)+meta+little(0,2)+name+bytes;
    }
    std::ofstream(root/"map.npz",std::ios::binary)<<local<<central<<little(0x06054b50,4)<<little(0,4)
        <<little(2,2)<<little(2,2)<<little(central.size(),4)<<little(local.size(),4)<<little(0,2);
}

void fixture(const Path& path,bool range) {
    fs::create_directories(path);
    auto recipe=parse_json(R"({"samples_per_w":8})");
    auto digest=wf::sha256(recipe.dump());
    auto id=range?parse_json(R"({"kind":"continuous_range","ticks":[0,1],"recipe":{"samples_per_w":8},
        "recipe_sha256":")"+digest+R"("})"):parse_json("{}");
    auto summary=parse_json(R"([{"id":0,"level":0.0,"faces":2,"vertices":4,"area_world2":1.0}])");
    Json binding(Json::Object{{"schema",Json(std::string("winding-mesh-db-v1"))},
                              {"identity",id},{"metadata",parse_json("{}")}});
    std::ofstream(path/"RUN.json")<<binding.dump();
    {
        sqlite3* raw=nullptr;
        auto rc=api().open_v2((path/"mesh.sqlite").c_str(),&raw,2|4,nullptr);
        Database db(raw,api().close_v2);
        check(!rc && raw,"fixture open");
        auto exec=[&](std::string sql){Query(raw,sql.c_str()).execute();};
        exec("CREATE TABLE levels(id INTEGER PRIMARY KEY,value REAL)");
        exec("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT)");
        exec("CREATE TABLE vertices(id INTEGER PRIMARY KEY,key TEXT,level INTEGER,x REAL,y REAL,z REAL)");
        exec("CREATE TABLE faces(id INTEGER PRIMARY KEY,key TEXT,level INTEGER,a INTEGER,b INTEGER,c INTEGER)");
        exec("INSERT INTO levels VALUES(0,0)");
        exec("INSERT INTO meta VALUES('complete','true'),('binding','"+binding.dump()+"'),('summary','"+summary.dump()+"')");
        exec("INSERT INTO vertices VALUES(7,'α',0,0,0,0),(13,'b',0,1,0,0),(99,'c',0,1,1,0),(109,'d',0,0,1,0)");
        exec("INSERT INTO faces VALUES(30,'cell:0',0,7,13,99),(42,'cell:1',0,7,99,109)");
        if (range) {
            exec("CREATE TABLE range_nodes(tick_w,tick_z,key,state,x,y,z)");
            exec("UPDATE vertices SET key='"+digest+":n:'||CAST(x AS INTEGER)||':'||CAST(y AS INTEGER)");
            exec("INSERT INTO range_nodes SELECT CAST(x AS INTEGER),CAST(y AS INTEGER),key,'unique',x,y,z FROM vertices");
            exec("CREATE TABLE range_cells(key,state,triangles)");
            const auto a=digest+":n:0:0",b=digest+":n:1:0",c=digest+":n:1:1",d=digest+":n:0:1";
            const auto triangles=Json(Json::List{Json(Json::List{Json(a),Json(b),Json(c)}),
                                                Json(Json::List{Json(a),Json(c),Json(d)})});
            exec("INSERT INTO range_cells VALUES('cell','accepted','"+triangles.dump()+"')");
        }
    }
    std::ofstream(path/"MESH.json")<<R"({"schema":"winding-mesh-v1","status":"MESH_READY","metadata":{},
        "levels":)"<<summary.dump()<<R"(,"identity":)"<<id.dump()<<R"(,"database_sha256":")"
        <<file_hash(path/"mesh.sqlite")<<"\"}";
    if (range) std::ofstream(path.parent_path()/"RANGE.json")<<R"({"schema":"winding-range-v1",
        "status":"RANGE_READY","complete":true,"kind":"continuous_range","ticks":[0,1],
        "vertices":4,"faces":2,"area_world2":1.0,"node_states":{"unique":4},"cell_states":{"accepted":1},
        "recipe":{"samples_per_w":8},"recipe_sha256":")"<<digest<<R"(","mesh_manifest_sha256":")"
        <<file_hash(path/"MESH.json")<<"\"}";
}

void run(const Path& root) {
    auto path=root/"source",map=root/"map.npz",dest=root/"published";
    fixture(path,false);
    make_map(root);
    auto mesh=open_mesh(path,file_hash(path/"MESH.json"));
    auto level=read_level(mesh,0,192);
    check(level.vertex_ids==std::vector<Id>{7,13,99,109} && level.face_ids==std::vector<Id>{30,42},"IDs");
    check(level.mesh.faces[1]==Shape{0,2,3} && level.mesh.vertices[2]==Vec{1,1,0},"geometry");
    reject([&]{ read_level(mesh,0,191); });
    reject([&]{ read_level(mesh,2,192); });
    reject([&]{ open_mesh(path,"bad"); });
    std::vector<std::string> keys;
    auto sink=[&](Id id,std::string_view name){keys.push_back(std::to_string(id)+":"+std::string(name));};
    iter_pairs(mesh,PatchKeyKind::faces,level.face_ids,sink);
    check(keys==std::vector<std::string>{"30:cell:0","42:cell:1"},"source keys");
    reject([&]{ iter_pairs(mesh,PatchKeyKind::faces,std::array<Id,1>{8},sink); });
    keys.clear();
    auto result=write_key_mapping(mesh,0,map,dest);
    check(read_json(dest/"MAPPING.json").dump()==result.dump(),"receipt");
    auto sha=file_hash(dest/"MAPPING.json");
    iter_keys(dest,sha,PatchKeyKind::vertices,sink);
    check(keys==std::vector<std::string>{"99:c","7:α","13:b","7:α"},"map order and repeats");
    auto db=open_database(dest/"keys.sqlite");
    Query q(db.get(),"SELECT key FROM faces WHERE id=42");
    check(q.next() && q.text(0)=="cell:1","missing omitted face");
    reject([&]{ write_key_mapping(mesh,0,map,dest); });
    reject([&]{ write_key_mapping(mesh,0,map,path/"nested"); });
    std::ofstream(dest/"map.npz",std::ios::app)<<"!";
    reject([&]{ iter_keys(dest,sha,PatchKeyKind::faces,sink); });
    auto range=root/"range";
    fixture(range/"mesh",true);
    auto r=open_mesh(range,file_hash(range/"RANGE.json"));
    check(read_level(r,0,192).mesh.faces==level.mesh.faces,"range slot");
    reject([&]{ open_mesh(range/"mesh",file_hash(range/"mesh"/"MESH.json")); });
    std::ofstream(range/"RANGE.json",std::ios::app)<<" ";
    reject([&]{read_level(r,0,192);});
    std::ofstream(path/"mesh.sqlite",std::ios::app)<<"!";
    reject([&]{ read_level(mesh,0,192); });
}
}

int main() {
    try {
        Fixture f;
        run(f.root);
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
