#include <charconv>
#include "wf/split_afv.hpp"
#include "wf/pipeline.hpp"
#include "afv_detail.hpp"
#include "transactions.hpp"

namespace wf::flow {
namespace {
using namespace afv_detail;
namespace fs=std::filesystem;
using Object=Json::Object;
Json count(Index n) { return Json(Json::Number{std::to_string(n)}); }

struct Bounds {
    Vec lo,hi;
    void add(Vec p) {
        for (Index k=0;k<3;++k) {
            lo[k]=std::min(lo[k],p[k]);
            hi[k]=std::max(hi[k],p[k]);
        }
    }
    void bind(Query& q,int first) const {
        for (int k=0;k<3;++k) {
            q.bind_coordinate(first+2*k,lo[k]);
            q.bind_coordinate(first+2*k+1,hi[k]);
        }
    }
};

Bounds voxel_box(const Json& value,const Geometry& grid,double margin) {
    const auto& pair=value.array();
    require(pair.size()==2,"expected two XYZ corners");
    Bounds box{vector3(pair[0]),vector3(pair[1])};
    for (Index k=0;k<3;++k) {
        require(box.lo[k]<=box.hi[k],"inverted AFV tile box");
        box.lo[k]=checked((box.lo[k]-margin-grid.origin[k])/grid.spacing[k]);
        box.hi[k]=checked((box.hi[k]+margin-grid.origin[k])/grid.spacing[k]);
    }
    return box;
}

void execute(sqlite3* db,const char* sql) { Query(db,sql).execute(); }
void attach(sqlite3* db,const char* sql,const std::string& uri) {
    Query q(db,sql);
    q.bind_text(1,uri);
    q.execute();
}

// Compute bounds once from validated XYZ blocks. Store the index in a
// temporary SQLite database, so resident storage does not scale with fibres.
Database index_source(const Path& source,sqlite3* input,const Json& h) {
    sqlite3* raw=nullptr;
    constexpr int read_write_create_uri=2|4|64;
    const int rc=api().open_v2("",&raw,read_write_create_uri,nullptr);
    Database db(raw,api().close_v2);
    require(!rc && db,"cannot create temporary AFV index");
    api().limit(raw,0,2*max_json);
    execute(raw,"PRAGMA trusted_schema=OFF");
    attach(raw,"ATTACH ? AS src","file:"+encode(source.string())+"?mode=ro&immutable=1");
    require(api().db_readonly(raw,"src")==1,"expected read-only AFV source");
    execute(raw,"CREATE TABLE extent(id INTEGER PRIMARY KEY,x0 REAL,x1 REAL,y0 REAL,y1 REAL,z0 REAL,z1 REAL)");
    execute(raw,"CREATE TABLE pick(id INTEGER PRIMARY KEY)");
    execute(raw,"BEGIN");
    Query insert(raw,"INSERT INTO extent VALUES(?,?,?,?,?,?,?)");
    std::optional<Bounds> bounds;
    std::int64_t id=0;
    auto flush=[&] {
        if (!bounds) return;
        insert.bind_id(1,id);
        bounds->bind(insert,2);
        insert.execute();
        bounds.reset();
    };
    read_blocks(input,h,Geometry{},PhysicalGrid{{},{},{1,1,1}},
        [&](Vec a,Vec b) {
            if (!bounds) bounds=Bounds{a,a};
            bounds->add(b);
        },
        [&](std::int64_t fid) { flush(); id=fid; });
    flush();
    execute(raw,"COMMIT");
    return db;
}

// Derive an R-tree from the copied blocks. Never trust stored spatial bounds.
void rebuild_tree(sqlite3* db) {
    execute(db,"CREATE VIRTUAL TABLE dst.block_bounds USING rtree(id,min_x,max_x,min_y,max_y,min_z,max_z)");
    Query blocks(db,"SELECT id,fiber_id,first_segment,points FROM dst.blocks ORDER BY id");
    Query insert(db,"INSERT INTO dst.block_bounds VALUES(?,?,?,?,?,?,?)");
    while (blocks.next()) {
        const auto bytes=blocks.points();
        const auto first=point(bytes);
        Bounds b{first,first};
        for (Index i=24;i<bytes.size();i+=24) b.add(point(bytes.subspan(i,24)));
        for (Index k=0;k<3;++k)
            require(std::max(std::abs(b.lo[k]),std::abs(b.hi[k]))<=std::numeric_limits<float>::max(),
                    "AFV block outside R-tree range");
        insert.bind_id(1,blocks.integer(0));
        b.bind(insert,2);
        insert.execute();
    }
    Query check(db,"SELECT rtreecheck('dst','block_bounds')");
    require(check.next() && check.text(0)=="ok","invalid AFV tile spatial index");
}

Json make_tile(sqlite3* db,const Path& path,const Bounds& box,const Json& provenance,
               bool spatial,bool length) {
    attach(db,"ATTACH ? AS dst","file:"+encode(path.string())+"?mode=rwc");
    execute(db,"BEGIN");
    execute(db,"DELETE FROM main.pick");
    {
        Query pick(db,"INSERT INTO main.pick SELECT id FROM main.extent WHERE "
                      "x1>=? AND x0<=? AND y1>=? AND y0<=? AND z1>=? AND z0<=?");
        box.bind(pick,1);
        pick.execute();
    }
    // Preserve column values and names. Never execute schema SQL from the archive.
    execute(db,"PRAGMA dst.application_id=1447249475");
    execute(db,"PRAGMA dst.user_version=1");
    execute(db,"CREATE TABLE dst.metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)");
    execute(db,"INSERT INTO dst.metadata SELECT key,value FROM src.metadata");
    execute(db,"CREATE TABLE dst.fibers AS SELECT f.* FROM main.pick p "
               "CROSS JOIN src.fibers f ON f.id=p.id ORDER BY f.id");
    execute(db,"CREATE UNIQUE INDEX dst.fibers_id ON fibers(id)");
    if (length) execute(db,"CREATE INDEX dst.fibers_length ON fibers(length DESC,id)");
    execute(db,"CREATE TABLE dst.blocks AS SELECT b.* FROM main.pick p "
               "CROSS JOIN src.blocks b ON b.fiber_id=p.id ORDER BY b.id");
    execute(db,"CREATE UNIQUE INDEX dst.blocks_id ON blocks(id)");
    execute(db,"CREATE UNIQUE INDEX dst.blocks_sequence ON blocks(fiber_id,first_segment)");
    if (spatial) rebuild_tree(db);
    Index fibres,points,blocks;
    {
        Query totals(db,"SELECT count(*),coalesce(sum(point_count),0),"
                     "(SELECT count(*) FROM dst.blocks) FROM dst.fibers");
        require(totals.next(),"missing AFV tile counts");
        fibres=totals.integer(0);
        points=totals.integer(1);
        blocks=totals.integer(2);
        Query update(db,"INSERT OR REPLACE INTO dst.metadata VALUES(?,?)");
        for (const auto& [key,value]:Object{{"fiber_count",count(fibres)},{"point_count",count(points)},
                                          {"block_count",count(blocks)},{"scroll_split",provenance}}) {
            update.bind_text(1,key);
            update.bind_text(2,value.dump());
            update.execute();
        }
    }
    execute(db,"COMMIT");
    execute(db,"DETACH dst");
    // Reopen each tile through the same reader as the next scientific stage.
    auto output=open_database(path);
    const auto metadata=header(output.get());
    read_blocks(output.get(),metadata,Geometry{},PhysicalGrid{{},{},{1,1,1}},
                [](Vec,Vec){},[](std::int64_t){});
    return Json(Object{{"path",Json(path.filename().string())},{"sha256",Json(file_hash(path))},
                       {"fibres",count(fibres)},{"blocks",count(blocks)},{"points",count(points)}});
}
} // namespace

std::string split_afv(const Path& config,const Path& output) {
    const auto recipe_hash=file_hash(config);
    const auto request=read_json(config);
    for (const auto& [key,value]:request.object())
        require(key=="schema" || key=="afv" || key=="sha256" || key=="geometry" ||
                key=="margin_um" || key=="boxes","unknown split-afv option");
    require(request.at("schema").str()=="sprezzatura-split-afv-v1","unknown split-afv schema");
    const auto input=[&](const char* key) {
        const auto& name=request.at(key).str();
        require(!name.empty() && name.find('\0')==std::string::npos,"invalid AFV input path");
        return fs::canonical(config.parent_path()/name);
    };
    const auto source=input("afv");
    const auto& boxes=request.at("boxes").object();
    require(!boxes.empty(),"no AFV tile boxes");
    const auto margin=request.has("margin_um") ? request.at("margin_um") : count(0);
    const auto pad=margin.number();
    require(pad>=0,"negative AFV margin");
    checkpointed(source);
    const auto hash=file_hash(source);
    if (request.has("sha256")) require(request.at("sha256").str()==hash,"AFV digest mismatch");
    AfvOptions options;
    std::string geometry_hash;
    if (request.has("geometry")) {
        options.geometry_path=input("geometry");
        geometry_hash=file_hash(options.geometry_path);
    }
    const auto db=open_database(source);
    const auto h=header(db.get());
    const auto grid=calibration(h,options);
    const bool spatial=Query(db.get(),"SELECT 1 FROM sqlite_master WHERE name='block_bounds'").next();
    const bool length=Query(db.get(),"SELECT 1 FROM pragma_table_info('fibers') WHERE name='length'").next();
    const auto dest=fs::absolute(output);
    require(dest.has_filename() && !fs::exists(fs::symlink_status(dest)),"choose a new tile directory");
    transaction::Staging stage(dest.parent_path());
    auto scratch=index_source(source,db.get(),h);
    Object tiles;
    for (const auto& [id,value]:boxes) {
        require(!id.empty() && id.size()<=200 && id!="." && id!=".." &&
                id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
                  ==std::string::npos,"invalid AFV tile ID");
        const auto path=stage.path()/(id+".afv");
        require(!fs::exists(fs::symlink_status(path)),"duplicate AFV tile path");
        const Json provenance(Object{{"parent_sha256",Json(hash)},{"tile",Json(id)},
            {"box_xyz_um",value},{"margin_um",margin},
            {"rule",Json(std::string("whole fibres whose stored bounds intersect the box"))}});
        tiles.emplace(id,make_tile(scratch.get(),path,voxel_box(value,grid,pad),provenance,spatial,length));
    }
    scratch.reset();
    const auto text=Json(Object{{"schema",Json(std::string("sprezzatura-split-afv-result-v1"))},
        {"source_sha256",Json(hash)},{"config_sha256",Json(recipe_hash)},
        {"geometry_sha256",geometry_hash.empty()?Json{}:Json(geometry_hash)},
        {"tiles",Json(std::move(tiles))}}).dump();
    transaction::save_json(stage.path()/"SPLIT.json",text);
    checkpointed(source);
    require(file_hash(config)==recipe_hash && file_hash(source)==hash &&
            (geometry_hash.empty() || file_hash(options.geometry_path)==geometry_hash),"AFV inputs changed");
    stage.publish(dest);
    return text;
}
std::string export_afv(const Path& config,const Path& output) {
    const auto hash=file_hash(config);
    const auto request=read_json(config);
    require(request.object().size()==3 && request.at("schema").str()=="sprezzatura-export-afv-v1",
            "invalid AFV export schema");
    const auto& src=request.at("source");
    const auto& rows=request.at("curves").array();
    const auto shape=shape3(src.at("shape"));
    auto level=src.at("level");
    (void)level.size_value();
    const auto order=Json(std::string("XYZ"));
    Object root{{"type",Json(std::string("vc3d_fiber_collection"))},{"version",count(1)},{"scale",count(1)},
        {"source",src.at("source")},{"coordinate_order",order},{"coordinate_units",Json(std::string("voxel"))},
        {"coordinate_base_shape_zyx",src.at("shape")},{"vc_open_data_source_coordinate_level",level}};
    Object frame{{"source",src},{"coordinate_order",order},{"units",Json(std::string("selected-source voxels"))},
        {"level",level},{"spacing_xyz_um",src.at("spacing_xyz")},{"origin_xyz_um",src.at("origin_xyz")}};
    Object meta{{"root",Json(root)},{"frame",Json(frame)},{"complete",Json(true)},{"uuid",Json(hash)},
        {"fiber_count",count(rows.size())},{"block_segments",count(256)},{"export_identity",Json(hash)}};
    const auto grid=calibration(Json(meta),{});
    auto number=[](double x) {
        char out[64];
        auto end=std::to_chars(out,out+sizeof(out),checked(x));
        require(end.ec==std::errc{},"invalid AFV coordinate");
        return Json(Json::Number{std::string(out,end.ptr)});
    };
    auto xyz=[&](Vec v) {return Json(Json::List{number(v[0]),number(v[1]),number(v[2])});};
    if (grid.spacing[0]==grid.spacing[1] && grid.spacing[1]==grid.spacing[2]) {
        root.emplace("voxel_size_mm",number(grid.spacing[0]/1000));
        meta["root"]=Json(root);
    }
    const auto dest=fs::absolute(output);
    transaction::Staging stage(dest.parent_path());
    const auto path=stage.path()/"fibres.afv";
    sqlite3* raw=nullptr;
    const int rc=api().open_v2("",&raw,2|4|64,nullptr);
    Database db(raw,api().close_v2);
    require(!rc && db,"cannot open AFV builder");
    attach(raw,"ATTACH ? AS dst","file:"+encode(path.string())+"?mode=rwc");
    execute(raw,"PRAGMA foreign_keys=ON");
    execute(raw,"BEGIN");
    execute(raw,"PRAGMA dst.application_id=1447249475");
    execute(raw,"PRAGMA dst.user_version=1");
    execute(raw,"CREATE TABLE dst.metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)");
    execute(raw,"CREATE TABLE dst.fibers(id INTEGER PRIMARY KEY,name TEXT NOT NULL,family TEXT NOT NULL,"
                "point_count INTEGER NOT NULL,length REAL NOT NULL,min_x REAL,max_x REAL,min_y REAL,"
                "max_y REAL,min_z REAL,max_z REAL,annotation TEXT NOT NULL)");
    execute(raw,"CREATE TABLE dst.blocks(id INTEGER PRIMARY KEY,fiber_id INTEGER REFERENCES fibers(id),"
                "first_segment INTEGER,points BLOB,UNIQUE(fiber_id,first_segment))");
    execute(raw,"CREATE INDEX dst.fibers_length ON fibers(length DESC,id)");
    Index blocks=0,points=0;
    {
        Query fibre(raw,"INSERT INTO dst.fibers VALUES(?,?,?,?,?,?,?,?,?,?,?,?)");
        Query block(raw,"INSERT INTO dst.blocks VALUES(?,?,?,?)");
        for (const auto& row:rows) {
            const auto id=row.at("id").integer();
            const auto& family=row.at("family").str();
            require(row.object().size()==3 && id>0 && (family=="V" || family=="H" || family=="unknown"),
                    "invalid fibre identity");
            const auto& world=row.at("xyz_um").array();
            require(world.size()>=2,"short AFV curve");
            std::vector<Vec> curve;
            double length=0,mm=0;
            Bounds box{};
            for (const auto& triple:world) {
                auto p=vector3(triple);
                Vec d{};
                for (Index k=0;k<3;++k) {
                    p[k]=(p[k]-grid.origin[k])/grid.spacing[k];
                    require(p[k]>=0 && p[k]<static_cast<double>(shape[2-k]),"curve outside AFV frame");
                    if (!curve.empty()) d[k]=p[k]-curve.back()[k];
                }
                if (curve.empty()) box={p,p};
                box.add(p);
                length+=std::hypot(d[0],d[1],d[2]);
                mm+=std::hypot(d[0]*grid.spacing[0],d[1]*grid.spacing[1],d[2]*grid.spacing[2])/1000;
                curve.push_back(p);
            }
            Object note{{"type",Json(std::string("vc3d_fiber"))},{"version",count(1)},
                {"sequence",row.at("id")},{"fragment",Json(true)},{"length_voxels",number(length)},
                {"length_mm",number(mm)},{"control_points",Json(Json::List{xyz(curve.front()),xyz(curve.back())})}};
            if (family!="unknown") {
                note.emplace("hv_classification",Json(Object{{"manual_tag",Json(family)}}));
                note.emplace("classification_source",Json(std::string("supplied")));
            }
            fibre.bind_id(1,id);
            fibre.bind_text(2,"fiber-"+std::to_string(id));
            fibre.bind_text(3,family);
            fibre.bind_id(4,static_cast<std::int64_t>(curve.size()));
            fibre.bind_coordinate(5,length);
            box.bind(fibre,6);
            fibre.bind_text(12,Json(std::move(note)).dump());
            fibre.execute();
            points+=curve.size();
            for (Index start=0;start+1<curve.size();start+=256) {
                std::vector<unsigned char> buffer;
                for (Index i=start;i<std::min(start+257,curve.size());++i)
                    for (auto x:curve[i]) {
                        auto bits=std::bit_cast<std::uint64_t>(x);
                        for (int b=0;b<8;++b) buffer.push_back(static_cast<unsigned char>(bits>>(8*b)));
                    }
                block.bind_id(1,static_cast<std::int64_t>(++blocks));
                block.bind_id(2,id);
                block.bind_id(3,static_cast<std::int64_t>(start));
                block.bind_blob(4,buffer);
                block.execute();
            }
        }
        meta.emplace("point_count",count(points));
        meta.emplace("block_count",count(blocks));
        Query store(raw,"INSERT INTO dst.metadata VALUES(?,?)");
        for (const auto& [k,v]:meta) {
            store.bind_text(1,k);
            store.bind_text(2,v.dump());
            store.execute();
        }
    }
    rebuild_tree(raw);
    execute(raw,"COMMIT");
    execute(raw,"DETACH dst");
    db.reset();
    {
        const auto verify=open_database(path);
        const auto h=header(verify.get());
        calibration(h,{});
        require(!Query(verify.get(),"PRAGMA foreign_key_check").next(),"invalid exported AFV");
    }
    transaction::sync_path(path);
    auto text=Json(Object{{"schema",Json(std::string("sprezzatura-afv-export-v1"))},{"config_sha256",Json(hash)},
        {"afv_sha256",Json(file_hash(path))},{"fiber_count",count(rows.size())},
        {"block_count",count(blocks)},{"point_count",count(points)}}).dump();
    transaction::save_json(stage.path()/"EXPORT.json",text);
    require(file_hash(config)==hash,"AFV export input changed");
    stage.publish(dest);
    return text;
}
} // namespace wf::flow
