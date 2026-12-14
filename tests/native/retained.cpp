#include "wf/retained.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"
#include "afv_fixture.hpp"

namespace {
using Object=Json::Object;
namespace fs=std::filesystem;
void write(const Path& path,const Json& json) { std::ofstream(path)<<json.dump(); }
template<class F> void fail(F fn) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error("changed retained data accepted");
}

void validate(const Fixture& f,bool embedded) {
    f.make(embedded);
    const auto root=f.folder/"fibres";
    fs::create_directory(root);
    auto config=Object{{"fibres",Json(f.path.filename().string())}};
    auto input=read_json(f.frame).object();
    input["path"]=Json(fs::canonical(f.path).string());
    input["sha256"]=Json(file_hash(f.path));
    input["input_count"]=parse_json("1");
    input["block_count"]=parse_json("2");
    input["geometry_path"]=Json{};
    input["geometry_sha256"]=Json{};
    if (!embedded) {
        config["fibres_geometry"]=Json(f.frame.filename().string());
        input["geometry_path"]=Json(fs::canonical(f.frame).string());
        input["geometry_sha256"]=Json(file_hash(f.frame));
    }
    auto run=[&] { return validate_retained(f.folder,Json(config),f.folder); };
    check(run()==RetainedStatus::absent,"accepted missing binding");
    const auto prepared=f.folder/"PREPARED.json",binding=root/"IMPORT.json";
    auto metadata=parse_json(R"({"source":{"source":"https://scan.s3.amazonaws.com/data%20set",
        "level":0,"shape":[8,8,24],"origin_xyz":[100,200,300],"spacing_xyz":[9,9,9]}})").object();
    metadata["tiles_sha256"]=Json(wf::sha256("tiles"));
    write(prepared,Json(metadata));
    const auto identity=Json(Object{{"input",Json(input)},{"maps",metadata.at("tiles_sha256")}});
    write(binding,identity);
    check(run()==RetainedStatus::importing,"incomplete import reported as ready");
    const auto payload=root/"fibres.sqlite",receipt=f.folder/"FIBRES.json";
    std::ofstream(payload)<<"frozen";
    write(receipt,Json(Object{{"identity",identity},{"sha256",Json(file_hash(payload))}}));
    check(run()==RetainedStatus::complete,"retained AFV verification failed");
    config["input_recipe_sources"]=Json(Object{{"geometry.json",Json(file_hash(f.frame))}});
    check(run()==RetainedStatus::complete,"source pin ignored");
    std::ofstream(f.frame)<<"{}";
    fail(run);
    config.erase("input_recipe_sources");
    if (!embedded) fail(run);
    else check(run()==RetainedStatus::complete,"unrelated file affected embedded geometry");
    std::ofstream(f.frame)<<R"({"source":"s3://scan/data set","origin_xyz_um":[100,200,300],"spacing_xyz_um":[9,9,9]})";
    check(run()==RetainedStatus::complete,"descriptor restoration failed");
    metadata["tiles_sha256"]=Json(wf::sha256("changed"));
    write(prepared,Json(metadata));
    fail(run);
    metadata["tiles_sha256"]=identity.at("maps");
    write(prepared,Json(metadata));
    std::ofstream(payload)<<"changed";
    fail(run);
    std::ofstream(payload)<<"frozen";
    f.exec("UPDATE fibers SET annotation='{\"label\":1}'");
    fail(run);
}

void journal() {
    Fixture f;
    // These little-endian blobs and seed hashes come from CurveJournal.commit.
    f.exec(R"(
      CREATE TABLE metadata(identity TEXT NOT NULL);
      INSERT INTO metadata VALUES('{"source":"483A"}');
      CREATE TABLE progress(family INTEGER PRIMARY KEY,next_seed INTEGER NOT NULL);
      INSERT INTO progress VALUES(1,2);
      CREATE TABLE curves(id INTEGER PRIMARY KEY,family INTEGER,seed INTEGER,points BLOB,tangents BLOB,digest TEXT);
      CREATE VIRTUAL TABLE bounds USING rtree(id,x0,x1,y0,y1,z0,z1);
      CREATE TABLE commits(family INTEGER,seed INTEGER,digest TEXT,PRIMARY KEY(family,seed));
      INSERT INTO curves VALUES(1,1,0,
        X'0000a0400000004000004040000000410000004000004040',
        X'0000803f00000000000000000000803f0000000000000000',
        '1faddaea8c81a4cc2be38eabf01b6af80217a54afca6b3ed982754132a27a979');
      INSERT INTO bounds VALUES(1,5,8,2,2,3,3);
      INSERT INTO commits VALUES(1,0,'4936cfb6f286054b072d547439d2b0918a37d04292f32fe62be879fb0cca11e3');
      INSERT INTO commits VALUES(1,1,'e718fe8edf8a7c2917cd7444286b7048042a74abf5208f1d70933c08dbd6b7e9');
    )");
    auto id=parse_json(R"({"source":"483A"})");
    auto run=[&] { return journal_curves(f.path,id,1,{3,2,8},{4,3,9}); };
    auto result=run();
    check(result.next_seed==2 && result.curves.size()==1,"missing touching curve or empty seed");
    const auto& c=result.curves.front();
    check(c.id==1 && c.seed==0 && c.points_xyz==std::vector<Vec>{{5,2,3},{8,2,3}} &&
          c.tangents_xyz==std::vector<Vec>{{1,0,0},{1,0,0}},"incorrect curve decoding");
    check(journal_curves(f.path,id,1,{0,0,9},{4,3,10}).curves.empty(),"remote curve included");
    check(journal_curves(f.path,id,2,{0,0,0},{9,9,9}).curves.empty(),"wrong family");
    fail([&] { journal_curves(f.path,id,1,{0,0,0},{9,9,9},1); });
    fail([&] { journal_curves(f.path,Json{},1,{0,0,0},{9,9,9}); });
    f.exec("UPDATE progress SET next_seed=1");
    fail(run);
    f.exec("UPDATE progress SET next_seed=2;UPDATE bounds SET x1=9");
    fail(run);
    f.exec("UPDATE bounds SET x1=8;UPDATE curves SET points=tangents");
    fail(run);
}
} // namespace

int main() try {
    validate(Fixture{},false);
    validate(Fixture{},true);
    journal();
    std::cout<<"Retained AFV receipts and curve journal checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
