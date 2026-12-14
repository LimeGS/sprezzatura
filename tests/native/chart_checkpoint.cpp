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
    return reject()?0:4;
}
