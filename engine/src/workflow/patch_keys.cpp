#include "wf/patch_keys.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"
#include "afv_detail.hpp"
#include "transactions.hpp"

namespace wf::flow {
namespace {
using namespace afv_detail;
namespace fs=std::filesystem;
using Id=std::int64_t;

std::string hash(const Path& file) {
    require(file.native().find('\0')==std::string::npos &&
            fs::is_regular_file(fs::symlink_status(file)),"expected regular patch input");
    return file_hash(file);
}
void pin(const Path& file,std::string_view digest) {
    require(digest.size()==64 && hash(file)==digest,"patch input digest mismatch");
}
Json receipt(const Path& path,std::string_view digest) {
    pin(path,digest);
    auto value=read_json(path);
    pin(path,digest);
    return value;
}
Database reader(const Path& file,std::string_view digest) {
    pin(file,digest);
    checkpointed(file);
    auto db=open_database(file);
    Query(db.get(),"PRAGMA query_only=ON").execute();
    Query(db.get(),"PRAGMA trusted_schema=OFF").execute();
    Query(db.get(),"PRAGMA cache_size=-4096").execute();
    Query trusted(db.get(),"PRAGMA trusted_schema");
    require(trusted.next() && trusted.integer(0)==0,"SQLite trusted schema still active");
    Query tables(db.get(),"SELECT sql FROM sqlite_master WHERE type='table' AND name IN ('vertices','faces')");
    int found=0;
    while (tables.next()) {
        require(tables.text(0).starts_with("CREATE TABLE "),"unexpected key table");
        ++found;
    }
    require(found==2,"incomplete key tables");
    return db;
}
Json metadata(sqlite3* db,const std::string& key) {
    Query q(db,"SELECT value FROM meta WHERE key=?");
    q.bind_text(1,key);
    require(q.next(),"missing mesh metadata");
    auto value=parse_json(q.text(0));
    require(!q.next(),"duplicate mesh metadata");
    return value;
}
const char* table(PatchKeyKind kind) {
    if (kind==PatchKeyKind::vertices) return "vertices";
    require(kind==PatchKeyKind::faces,"invalid patch key table");
    return "faces";
}

void check_range(const Json& r,const Json& m,sqlite3* db) {
    const auto& identity=m.at("identity");
    require(r.at("schema").str()=="winding-range-v1" && r.at("kind").str()=="continuous_range" &&
            r.at("complete").boolean() && r.at("recipe").dump()==identity.at("recipe").dump() &&
            r.at("ticks").dump()==identity.at("ticks").dump() &&
            r.at("recipe_sha256").str()==identity.at("recipe_sha256").str() &&
            r.at("recipe_sha256").str()==sha256(r.at("recipe").dump()),"invalid continuous range identity");
    const auto& ticks=r.at("ticks").array();
    require(ticks.size()==2 && ticks[0].integer()<ticks[1].integer() &&
            r.at("recipe").at("samples_per_w").size_value()>0,"invalid continuous range bounds");
    const auto& levels=m.at("levels").array();
    require(levels.size()==1 && levels[0].at("id").integer()==0 &&
            levels[0].at("level").number()==0,"expected range storage slot zero");
    for (const auto* key : {"vertices","faces","area_world2"})
        require(r.at(key).number()==levels.front().at(key).number(),"range summary mismatch");
    require(r.at("status").str()==(r.at("faces").size_value()?"RANGE_READY":"EMPTY"),
            "inconsistent range status");
    for (bool nodes : {true,false}) {
        Query q(db,nodes?"SELECT state,count(*) FROM range_nodes GROUP BY state":
                         "SELECT state,count(*) FROM range_cells GROUP BY state");
        const auto& counts=r.at(nodes?"node_states":"cell_states");
        Index seen=0;
        while (q.next()) {
            require(counts.at(q.text(0)).integer()==q.integer(1),"range state mismatch");
            ++seen;
        }
        require(seen==counts.object().size(),"missing range states");
    }
    Query vertices(db,"SELECT COUNT(*) FROM range_nodes n JOIN vertices v ON v.key=n.key AND v.level=0 "
                      "WHERE n.state='unique' AND n.x=v.x AND n.y=v.y AND n.z=v.z "
                      "AND n.key=?||':n:'||n.tick_w||':'||n.tick_z");
    vertices.bind_text(1,r.at("recipe_sha256").str());
    require(vertices.next() && vertices.integer(0)==r.at("vertices").integer(),"range vertex mismatch");
    Query triangles(db,"SELECT key,state,triangles FROM range_cells");
    Id n=0;
    while (triangles.next()) {
        const auto rows=parse_json(triangles.text(2));
        require(rows.array().size()==(triangles.text(1)=="accepted"?2u:0u),"range cell mismatch");
        Index part=0;
        for (const auto& row : rows.array()) {
            Query face(db,"SELECT a.key,b.key,c.key FROM faces f JOIN vertices a ON a.id=f.a "
                          "JOIN vertices b ON b.id=f.b JOIN vertices c ON c.id=f.c WHERE f.level=0 AND f.key=?");
            face.bind_text(1,triangles.text(0)+":"+std::to_string(part++));
            require(face.next() && row.array().size()==3,"missing range triangle");
            for (std::size_t k=0;k<3;++k)
                require(row.array()[k].str()==face.text(static_cast<int>(k)),"range orientation mismatch");
            require(!face.next(),"duplicate range triangle");
            ++n;
        }
    }
    require(n==r.at("faces").integer(),"range face count mismatch");
}

Path folder(const PatchMesh& mesh) {
    return mesh.range.is_null()?mesh.root:mesh.root/"mesh";
}
Database mesh_reader(const PatchMesh& mesh) {
    const auto path=folder(mesh);
    if (!mesh.range.is_null()) {
        pin(mesh.root/"RANGE.json",mesh.digest);
        pin(path/"MESH.json",mesh.range.at("mesh_manifest_sha256").str());
    } else pin(path/"MESH.json",mesh.digest);
    return reader(path/"mesh.sqlite",mesh.manifest.at("database_sha256").str());
}
Index count(sqlite3* db,Id level,const char* t) {
    Query q(db,("SELECT count(*) FROM "+std::string(t)+" WHERE level=?").c_str());
    q.bind_id(1,level);
    require(q.next(),"missing level count");
    const auto value=q.integer(0);
    require(value>=0,"negative level count");
    return static_cast<Index>(value);
}
void level_exists(const PatchMesh& mesh,Id level) {
    for (const auto& item : mesh.manifest.at("levels").array())
        if (item.at("id").integer()==level) return;
    throw std::invalid_argument("unknown mesh level");
}
} // namespace

PatchMesh open_mesh(const Path& root,std::string_view digest) {
    require(fs::is_directory(fs::symlink_status(root)),"invalid mesh directory");
    PatchMesh mesh{fs::canonical(root),std::string(digest),{},{}};
    const auto range=mesh.root/"RANGE.json";
    if (fs::exists(fs::symlink_status(range))) {
        mesh.range=receipt(range,digest);
        require(mesh.range.is_object(),"invalid range wrapper");
    }
    const auto path=folder(mesh);
    require(fs::is_directory(fs::symlink_status(path)),"invalid mesh path");
    auto& m=mesh.manifest;
    m=receipt(path/"MESH.json",mesh.range.is_null()?mesh.digest:mesh.range.at("mesh_manifest_sha256").str());
    const auto& identity=m.at("identity");
    const bool continuous=identity.has("kind") && identity.at("kind").str()=="continuous_range";
    require(continuous==!mesh.range.is_null() && m.at("schema").str()=="winding-mesh-v1" &&
            m.at("status").str()=="MESH_READY","incomplete or detached mesh");
    auto db=mesh_reader(mesh);
    const auto binding=metadata(db.get(),"binding");
    require(metadata(db.get(),"complete").boolean() &&
            binding.at("schema").str()=="winding-mesh-db-v1" &&
            binding.at("metadata").dump()==m.at("metadata").dump() &&
            binding.at("identity").dump()==identity.dump() &&
            binding.dump()==read_json(path/"RUN.json").dump() &&
            metadata(db.get(),"summary").dump()==m.at("levels").dump(),"mesh input binding mismatch");
    Query levels(db.get(),"SELECT id FROM levels ORDER BY id");
    for (const auto& row : m.at("levels").array()) {
        const auto level=row.at("id").integer();
        require(levels.next() && levels.integer(0)==level,"mesh level inventory mismatch");
        Query value(db.get(),"SELECT 1 FROM levels WHERE id=? AND value=?");
        value.bind_id(1,level);
        value.bind_coordinate(2,row.at("level").number());
        require(value.next(),"mesh level value mismatch");
        for (auto t : {"vertices","faces"})
            require(count(db.get(),level,t)==row.at(t).size_value(),"mesh summary mismatch");
    }
    require(!levels.next(),"unexpected mesh levels");
    if (continuous) check_range(mesh.range,m,db.get());
    return mesh;
}

PatchLevel read_level(const PatchMesh& source,Id level,Index max_bytes) {
    level_exists(source,level);
    auto db=mesh_reader(source);
    const auto nv=count(db.get(),level,"vertices"),nf=count(db.get(),level,"faces");
    constexpr Index vertex_size=sizeof(Vec)+sizeof(Id),face_size=sizeof(Shape)+sizeof(Id);
    require(nv<=max_bytes/vertex_size && nf<=(max_bytes-nv*vertex_size)/face_size,
            "mesh level exceeds resident numeric budget");
    PatchLevel out;
    out.vertex_ids.reserve(nv);
    out.face_ids.reserve(nf);
    out.mesh.vertices.reserve(nv);
    out.mesh.faces.reserve(nf);
    const auto& sql=api();
    auto real=sql.lib.symbol<double(*)(sqlite3_stmt*,int)>("sqlite3_column_double");
    sqlite3_stmt* raw=nullptr;
    const int rc=sql.prepare_v2(db.get(),"SELECT id,x,y,z FROM vertices WHERE level=? ORDER BY id",-1,&raw,nullptr);
    std::unique_ptr<sqlite3_stmt,decltype(sql.finalize)> vertices(raw,sql.finalize);
    require(!rc && raw && !sql.bind_int64(raw,1,level),"invalid mesh vertex table");
    int status = 0;
    while ((status=sql.step(raw))==100) {
        const auto id=sql.column_int64(raw,0);
        require(sql.column_type(raw,0)==1 && (out.vertex_ids.empty() || id>out.vertex_ids.back()) &&
                out.vertex_ids.size()<nv,"invalid mesh vertex ID");
        Vec v{};
        for (std::size_t i=0;i<3;++i) {
            const int col=static_cast<int>(i)+1;
            const auto type=sql.column_type(raw,col);
            require(type==1 || type==2,"expected numeric coordinates");
            v[i]=checked(real(raw,col));
        }
        out.mesh.vertices.push_back(v);
        out.vertex_ids.push_back(id);
    }
    require(status==101 && out.vertex_ids.size()==nv,"mesh vertex count changed");
    Query faces(db.get(),"SELECT id,a,b,c FROM faces WHERE level=? ORDER BY id");
    faces.bind_id(1,level);
    while (faces.next()) {
        const Id id=faces.integer(0);
        require((out.face_ids.empty() || id>out.face_ids.back()) && out.face_ids.size()<nf,"invalid mesh face ID");
        Shape face{};
        for (std::size_t i=0;i<3;++i) {
            const auto v=faces.integer(static_cast<int>(i)+1);
            auto it=std::lower_bound(out.vertex_ids.begin(),out.vertex_ids.end(),v);
            require(it!=out.vertex_ids.end() && *it==v,"unknown vertex in mesh level");
            face[i]=static_cast<std::size_t>(it-out.vertex_ids.begin());
        }
        out.mesh.faces.push_back(face);
        out.face_ids.push_back(id);
    }
    require(out.face_ids.size()==nf,"mesh face count changed");
    pin(folder(source)/"mesh.sqlite",source.manifest.at("database_sha256").str());
    return out;
}

namespace {
template<class IDs>
void lookup(sqlite3* db,PatchKeyKind kind,const IDs& ids,const PatchKeySink& sink) {
    require(bool(sink),"missing patch key callback");
    const auto sql="SELECT key FROM "+std::string(table(kind))+" WHERE id=?";
    Query q(db,sql.c_str());
    for (auto value : ids) {
        const auto id=static_cast<Id>(value);
        q.bind_id(1,id);
        require(q.next(),"patch references missing source key");
        auto key=q.text(0);
        q.execute(); // Require the end of this result and reset the statement.
        sink(id,key);
    }
}
Array mapping_ids(const Path& file,PatchKeyKind kind) {
    const auto a=load_npz(file,kind==PatchKeyKind::vertices?"source_vertex_ids":"source_face_ids");
    require(a.shape.size()==1 && a.dtype=="<i8","expected flat int64 source IDs");
    for (double value : a.data)
        require(value>=-0x1p63 && value<0x1p63,"source ID exceeds int64");
    return a;
}
void copy_keys(sqlite3* in,sqlite3* out,PatchKeyKind kind,Id level) {
    const std::string name=table(kind);
    Query(out,("CREATE TABLE "+name+"(id INTEGER PRIMARY KEY,key TEXT NOT NULL)").c_str()).execute();
    Query read(in,("SELECT id,key FROM "+name+" WHERE level=? ORDER BY id").c_str());
    read.bind_id(1,level);
    Query write(out,("INSERT INTO "+name+" VALUES(?,?)").c_str());
    while (read.next()) {
        write.bind_id(1,read.integer(0));
        write.bind_text(2,read.text(1));
        write.execute();
    }
}
} // namespace

void iter_pairs(const PatchMesh& source,PatchKeyKind kind,std::span<const Id> ids,const PatchKeySink& sink) {
    auto db=mesh_reader(source);
    lookup(db.get(),kind,ids,sink);
    pin(folder(source)/"mesh.sqlite",source.manifest.at("database_sha256").str());
}

Json write_key_mapping(const PatchMesh& source,Id level,const Path& map_npz,const Path& output) {
    level_exists(source,level);
    auto db=mesh_reader(source);
    require(output.has_filename() && !fs::exists(fs::symlink_status(output)) &&
            output.native().find('\0')==std::string::npos,"expected new patch mapping directory");
    const auto dest=fs::canonical(fs::absolute(output).parent_path())/output.filename();
    auto rel=dest.lexically_relative(source.root);
    require(!rel.empty() && *rel.begin()=="..","output inside source mesh");
    const auto map_hash=hash(map_npz);
    transaction::Staging stage(dest.parent_path());
    const auto keys=stage.path()/"keys.sqlite";
    const auto map=stage.path()/"map.npz";
    fs::copy_file(map_npz,map);
    pin(map,map_hash);
    {
        sqlite3* raw=nullptr;
        auto rc=api().open_v2(keys.c_str(),&raw,2|4,nullptr);
        Database target(raw,api().close_v2);
        require(!rc && raw,"cannot create patch key database");
        Query(raw,"PRAGMA cache_size=-4096").execute();
        Query(raw,"BEGIN").execute();
        for (auto k : {PatchKeyKind::vertices,PatchKeyKind::faces}) {
            copy_keys(db.get(),raw,k,level);
            auto ids=mapping_ids(map,k);
            lookup(raw,k,ids.data,[](Id,std::string_view){});
        }
        Query(raw,"COMMIT").execute();
    }
    pin(folder(source)/"mesh.sqlite",source.manifest.at("database_sha256").str());
    const auto manifest_hash=source.range.is_null()?source.digest:source.range.at("mesh_manifest_sha256").str();
    pin(folder(source)/"MESH.json",manifest_hash);
    if (!source.range.is_null()) pin(source.root/"RANGE.json",source.digest);
    Json result(Json::Object{
        {"schema",Json(std::string("patch-key-mapping-v1"))},
        {"map_sha256",Json(map_hash)},{"keys_sha256",Json(hash(keys))},
        {"source_mesh_manifest_sha256",Json(manifest_hash)},
        {"source_database_sha256",source.manifest.at("database_sha256")},
        {"key_semantics",Json(std::string("exact source database IDs and keys, including omitted source faces"))}});
    transaction::save_json(stage.path()/"MAPPING.json",result.dump());
    stage.publish(dest);
    return result;
}

void iter_keys(const Path& root,std::string_view digest,PatchKeyKind kind,const PatchKeySink& sink) {
    require(fs::is_directory(fs::symlink_status(root)),"expected patch mapping folder");
    const auto manifest=receipt(root/"MAPPING.json",digest);
    require(manifest.at("schema").str()=="patch-key-mapping-v1","unknown key mapping schema");
    const auto map=root/"map.npz",keys=root/"keys.sqlite";
    pin(map,manifest.at("map_sha256").str());
    auto db=reader(keys,manifest.at("keys_sha256").str());
    const auto ids=mapping_ids(map,kind);
    lookup(db.get(),kind,ids.data,sink);
    pin(map,manifest.at("map_sha256").str());
    pin(keys,manifest.at("keys_sha256").str());
}
}
