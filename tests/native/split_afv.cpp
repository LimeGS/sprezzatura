#include "afv_fixture.hpp"
#include "wf/split_afv.hpp"
#include "wf/pipeline.hpp"
#include "wf/json.hpp"
#include "../../engine/src/workflow/afv_detail.hpp"

namespace {
namespace fs=std::filesystem;
constexpr auto boxes=R"({"edge":[[146,218,327],[148,218,327]],
    "middle":[[116,218,327],[117,218,327]],"outside":[[0,0,0],[1,1,1]],
    "all":[[100,200,300],[300,300,500]]})";

void run(const Fixture& f,bool spatial) {
    f.make(spatial);
    f.exec(R"(
        ALTER TABLE fibers ADD COLUMN family TEXT;
        ALTER TABLE fibers ADD COLUMN length REAL;
        ALTER TABLE fibers ADD COLUMN max_x REAL;
        UPDATE fibers SET family='H',length=4,max_x=-1;
        INSERT INTO fibers VALUES(9007199254740993,2,'{}','V',1,-1);
        INSERT INTO blocks VALUES(3,9007199254740993,0,)" + Fixture::blob({{10,2,3},{11,2,3}}) + R"();
        UPDATE metadata SET value='2' WHERE key='fiber_count';
        UPDATE metadata SET value='3' WHERE key='block_count';
        UPDATE metadata SET value='5' WHERE key='point_count';
        CREATE TRIGGER lose_fibres AFTER DELETE ON fibers BEGIN DELETE FROM blocks; END;
    )");
    if (spatial) f.exec(R"(
        CREATE VIRTUAL TABLE block_bounds USING rtree(id,min_x,max_x,min_y,max_y,min_z,max_z);
        INSERT INTO block_bounds SELECT id,-2,-1,0,0,0,0 FROM blocks;
    )");
    const auto hash=file_hash(f.path);
    const auto cfg=f.folder/"split.json";
    const auto out=f.folder/(spatial?"indexed":"plain");
    auto recipe=[&](std::string selection,std::string extra="") {
        std::ofstream(cfg)<<R"({"schema":"sprezzatura-split-afv-v1","afv":"sample ?#%23.afv","sha256":")"
            <<hash<<"\","<<(spatial?"":R"("geometry":"geometry.json",)")<<extra
            <<R"("margin_um":1,"boxes":)"<<selection<<"}";
    };
    recipe(boxes);
    const auto report=parse_json(split_afv(cfg,out));
    const auto& tiles=report.at("tiles");
    check(report.dump()==read_json(out/"SPLIT.json").dump(),"changed AFV report");
    check(file_hash(f.path)==hash && report.at("source_sha256").str()==hash,"source changed");
    check(tiles.at("all").at("fibres").size_value()==2 &&
          tiles.at("all").at("blocks").size_value()==3 &&
          tiles.at("all").at("points").size_value()==5,"bad total counts");
    check(tiles.at("outside").at("fibres").size_value()==0,"expected empty tile");
    const auto frame=spatial?Path{}:f.frame;
    const auto all=read_fibre_chains(out/"all.afv",frame,"V",1,0);
    check(all.size()==1 && all.front().id==9007199254740993LL,"lost 64-bit fibre ID");
    for (const std::string id:{"edge","middle"}) {
        const auto path=out/(id+".afv");
        check(tiles.at(id).at("sha256").str()==file_hash(path),"wrong tile checksum");
        const auto chains=read_fibre_chains(path,frame,"all",2,1);
        check(chains.size()==1 && chains.front().family=="H" && chains.front().id==7 &&
              chains.front().points==std::vector<Vec>{{109,218,327},{127,218,327},{145,218,327}},
              "failed to preserve a complete fibre");
        auto db=afv_detail::open_database(path);
        afv_detail::Query q(db.get(),"SELECT value FROM metadata WHERE key='scroll_split'");
        check(q.next() && parse_json(q.text(0)).at("tile").str()==id &&
              parse_json(q.text(0)).at("parent_sha256").str()==hash,"missing tile provenance");
        check(!afv_detail::Query(db.get(),"SELECT 1 FROM sqlite_master WHERE type='trigger'").next(),
              "source trigger copied");
        if (spatial) check(afv_detail::Query(db.get(),
            "SELECT 1 FROM block_bounds WHERE id=1 AND min_x=1 AND max_x=3").next(),
            "stale index copied");
    }
    reject([&] { split_afv(cfg,out); });
    const auto bad=f.folder/"bad";
    auto fail=[&] {
        reject([&] { split_afv(cfg,bad); });
        check(!fs::exists(bad),"partial AFV tiles published");
    };
    recipe(R"({"../escape":[[0,0,0],[1,2,3]]})");
    fail();
    check(!fs::exists(f.folder/"escape.afv"),"tile escaped stage");
    recipe(R"({"a":[[0,0,0],[1,2,3]],"b":[[1,2,3],[0,0,0]]})");
    fail();
    recipe(boxes,R"("extra":true,)");
    fail();
    recipe(boxes);
    std::ofstream(f.path.string()+"-wal")<<"pending";
    fail();
    fs::remove(f.path.string()+"-wal");
    f.exec("UPDATE blocks SET first_segment=10 WHERE id=3");
    fail();
    recipe(boxes);
    auto source=read_json(cfg).object();
    source.erase("sha256");
    std::ofstream(cfg)<<Json(std::move(source)).dump();
    fail();
}
} // namespace

int main() try {
    Fixture f;
    run(f,false);
    run(f,true);
    const auto config=f.folder/"export.json";
    const auto dest=f.folder/"exported";
    {
        std::ofstream stream(config);
        stream<<R"({"schema":"sprezzatura-export-afv-v1","source":{"source":"scan",
          "level":0,"origin_xyz":[100,200,300],"spacing_xyz":[1,2,3],"shape":[4,4,512]},
          "curves":[{"id":9007199254740993,"family":"H","xyz_um":[)";
        for (int k=0;k<300;++k) stream<<(k?",":"")<<"["<<100+k<<",202,303]";
        stream<<"]}]}";
    }
    auto report=parse_json(export_afv(config,dest));
    check(report.at("block_count").size_value()==2,"block count");
    auto curves=read_fibre_chains(dest/"fibres.afv",{},"H",1,0);
    check(curves.size()==1 && curves[0].id==9007199254740993LL && curves[0].points.size()==300,
          "lost exported AFV points");
    for (std::size_t i=0;i<300;++i)
        check(curves[0].points[i]==Vec{100+static_cast<double>(i),202,303},"wrong physical coordinates");
    std::cout<<"AFV tile selection, metadata and validation passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
