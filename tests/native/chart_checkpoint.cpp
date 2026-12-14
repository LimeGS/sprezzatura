#include "wf/chart_checkpoint.hpp"
#include "wf/pipeline.hpp"
#include <fstream>
#include <stdexcept>
#include <unistd.h>

using namespace wf::flow;
namespace fs=std::filesystem;
struct Fixture {
    Path root=fs::temp_directory_path()/("wf-checkpoint-"+std::to_string(getpid()));
    Fixture() {
        if (!fs::create_directory(root)) throw std::runtime_error("test directory exists");
    }
    ~Fixture(){std::error_code ec; fs::remove_all(root,ec);}
};
int main() {
    Fixture fixture;
    const auto& base=fixture.root;
    auto old=base/"old",batch=old/"b01",obj=batch/"sheet.obj",input=base/"original.obj";
    fs::create_directories(batch);
    std::string xyz="v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n";
    std::ofstream(input)<<xyz<<"f 1 2 3\nf 1 3 4\n";
    std::ofstream(obj)<<xyz<<"vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n";
    auto identity=old/"IDENTITY.json",latest=old/"LATEST.json",receipt=batch/"CHECKPOINT.json";
    Json meta(Json::Object{{"source_obj_sha256",Json(file_hash(input))},{"energy",Json(std::string("symmetric_dirichlet"))}});
    std::ofstream(identity)<<meta.dump();
    auto record=Json(Json::Object{{"obj",Json(std::string("b01/sheet.obj"))},{"identity",meta},
        {"iterations",parse_json("20")},{"energy",parse_json("4")},{"converged",Json(false)},
        {"obj_sha256",Json(file_hash(obj))}}).dump();
    std::ofstream(latest)<<record;
    std::ofstream(receipt)<<record;
    auto config=base/"recipe.json";
    std::ofstream(config)<<Json(Json::Object{{"schema",Json(std::string("sprezzatura-chart-recovery-v1"))},
        {"original",Json(std::string("original.obj"))},{"source",Json(std::string("old"))},
        {"identity_sha256",Json(file_hash(identity))},{"latest_sha256",Json(file_hash(latest))}}).dump();
    auto result=parse_json(import_checkpoint(config,base/"good"));
    if (result.at("mesh_sha256").str()!=file_hash(base/"good/mesh.obj")) return 1;
    auto reject=[&]() {
        try {import_checkpoint(config,base/"bad");} catch(const std::exception&) {
            return !fs::exists(base/"bad");
        }
        return false;
    };
    std::ofstream(receipt)<<"{}";
    if (!reject()) return 2;
    std::ofstream(receipt)<<record;
    fs::rename(obj,base/"external");
    fs::create_symlink(base/"external",obj);
    if (!reject()) return 3;
    fs::remove(obj);
    fs::rename(base/"external",obj);
    std::ofstream(obj,std::ios::app)<<"# tamper\n";
    if (!reject()) return 4;
    auto level=old/"level";
    std::string name="tile-000000000-000000000";
    auto dir=level/"render"/name;
    fs::create_directories(dir);
    std::ofstream(level/"map.npz")<<"map";
    std::ofstream(identity)<<R"({"ct":{"backend":"vc_reader-zarr-v2-checked-v1",
        "sampler":"vc_reader-float64-support-v1","native_runtime":"test",
        "sampler_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},"export_tifxyz":false})";
    auto canvas=parse_json(R"({"pitch":1,"width":32,"height":16,"row_offset":0,"column_offset":0,
        "u0":10,"v_top":30,"global_u0":10,"global_v_top":30})");
    Json::Object files;
    for (auto file:{"image.png","mask.png","mapping.npz"}) {
        std::ofstream(dir/file)<<file;
        files.emplace(file,Json(file_hash(dir/file)));
    }
    std::ofstream(dir/"TILE.json")<<Json(Json::Object{{"canvas",canvas},{"directory",Json(name)},
        {"rendering",Json(Json::Object{{"canvas",canvas}})},{"tifxyz",Json(Json::Object{})},
        {"files",Json(files)}}).dump();
    Json tile(Json::Object{{"level_index",parse_json("0")},{"canvas",canvas},
        {"receipt_sha256",Json(file_hash(dir/"TILE.json"))}});
    Json recipe(Json::Object{{"schema",Json(std::string("sprezzatura-tile-recovery-v1"))},
        {"identity_sha256",Json(file_hash(identity))},{"map_sha256",Json(file_hash(level/"map.npz"))},
        {"levels",parse_json(R"(["old/level"])")},{"tiles",Json(Json::List{tile})}});
    std::ofstream(config)<<recipe.dump();
    continue_export(config,base/"tiles");
    if (file_hash(base/"tiles/render"/name/"image.png")!=file_hash(dir/"image.png")) return 5;
    std::ofstream(dir/"mask.png")<<"changed";
    try {continue_export(config,base/"bad");}
    catch (const std::invalid_argument&) {return fs::exists(base/"bad")?6:0;}
    return 7;
}
