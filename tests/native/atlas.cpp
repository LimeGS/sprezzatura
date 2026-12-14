#include "wf/atlas.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"

#include <fstream>
#include <zlib.h>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}
struct Fixture {
    Path root=fs::temp_directory_path()/("wf-atlas-"+std::to_string(getpid()));
    Fixture() { check(fs::create_directory(root),"atlas test directory exists"); }
    ~Fixture() { std::error_code ec; fs::remove_all(root,ec); }
    Json run(const std::string& name,const std::string& recipe) {
        std::ofstream(root/"job.json")<<recipe;
        auto report=parse_json(build_atlas(root/"job.json",root/name));
        check(report.dump()==read_json(root/name/"RESULT.json").dump(),"atlas receipt differs");
        return report;
    }
    void reject(const std::string& recipe) {
        try { run("bad",recipe); } catch (const std::exception&) {
            check(!fs::exists(root/"bad"),"invalid atlas published");
            return;
        }
        throw std::runtime_error("invalid atlas accepted");
    }
};

std::string job(std::string options="",std::string first="2",std::string anchor="[1,1]") {
    return R"({"schema":"sprezzatura-atlas-v1","frame":"example","ct":"ct.npy",
      "ct_origin_xyz_um":[0,0,0],"ct_spacing_xyz_um":[1,1,1],"reference_z_um":1,
      "pitch_um":1,"sheets":[{"mesh":"b.obj","w":)"+first+R"(,"anchor_uv":)"+anchor+
      R"(},{"mesh":"a.obj","w":1,"anchor_uv":[1,1]}],
      "pixels_xy":[[0,1],[2,3],[5,1],[38,0],[35,0],[36,2],[0,0],[400,400]])"+options+"}";
}
void sheet(const Path& path,double length,double y) {
    Mesh m{{{0,y,0},{length,y,0},{length,y,length},{0,y,length}},
           {{0,1,2},{0,2,3}},{{0,0},{length,0},{length,length},{0,length}}};
    write_obj(path,m);
}
void test() {
    Fixture f;
    Array ct{{4,3,3},{}};
    for (int z=0;z<4;++z) for (int y=0;y<3;++y) for (int x=0;x<3;++x)
        ct.data.push_back(100*z+10*y+x);
    save_array(f.root/"ct.npy",ct);
    sheet(f.root/"a.obj",2,1);
    sheet(f.root/"b.obj",3,2);
    auto r=f.run("first",job());
    auto dir=f.root/"first/atlas";
    check(r.at("atlas_sha256").str()==artifact_hash(dir) && !r.at("replay_verified").boolean(),"bad digest");
    auto layout=read_json(dir/"ATLAS.json");
    check(!layout.at("physical_acceptance").boolean() && !layout.at("physical_continuity_verified").boolean(),
          "unverified physical claim");
    check(layout.at("shape_yx").dump()=="[4,39]","layout extent");
    auto& sheets=layout.at("sheets").array();
    check(sheets[0].at("offset_xy").dump()=="[0,1]" && sheets[1].at("offset_xy").dump()=="[35,0]",
          "anchor placement");
    auto& q=r.at("pixels").array();
    check(q[0].at("xyz_um").dump()=="[0,1,2]" && q[0].at("source_face_id").integer()==1 &&
          q[0].at("intensity").integer()==210,"wrong UV orientation");
    check(q[1].at("uv").dump()=="[2,0]" && q[1].at("source_face_id").integer()==0,"wrong triangle");
    for (auto i:{2,6,7})
        check(q[i].at("mask").integer()==0 && q[i].at("w").is_null(),"separator leaked");
    check(q[3].at("mask").integer()==1 && q[3].at("source_face_id").is_null() &&
          q[3].at("xyz_um").is_null(),"unobserved pixel");
    check(q[4].at("intensity").integer()==320 && q[4].at("w").integer()==2,"unclipped CT");
    check(q[5].at("source_face_id").integer()==0 && q[5].at("xyz_um").dump()=="[1,2,1]","edge tie");
    std::ifstream png(dir/"atlas.png",std::ios::binary);
    std::string bytes(std::istreambuf_iterator<char>(png),{}),encoded;
    check(bytes.starts_with("\x89PNG\r\n\x1a\n"),"PNG signature");
    for (std::size_t i=8;i<bytes.size();) {
        std::size_t n=0;
        for (int j=0;j<4;++j) n=n*256+static_cast<unsigned char>(bytes.at(i+j));
        check(i+12+n<=bytes.size(),"invalid PNG chunk");
        if (bytes.substr(i+4,4)=="IDAT") encoded+=bytes.substr(i+8,n);
        i+=12+n;
    }
    unsigned char data[160]{};
    uLongf size=sizeof data;
    check(uncompress(data,&size,reinterpret_cast<const unsigned char*>(encoded.data()),encoded.size())==Z_OK &&
          size==sizeof data && data[36]==255 && data[41]==210,"incorrect grayscale image");
    std::string verify=R"(,"verify_against":"first/atlas")";
    auto replay=f.run("replay",job(verify));
    check(replay.at("replay_verified").boolean() && replay.at("pixels").dump()==r.at("pixels").dump(),
          "inconsistent atlas replay");
    auto offline=R"({"schema":"sprezzatura-atlas-query-v1","atlas":{"path":"first/atlas","sha256":")"+
                 r.at("atlas_sha256").str()+R"("},"pixels_xy":[[0,1],[38,0],[6,2]]})";
    fs::rename(f.root/"ct.npy",f.root/"moved.npy");
    auto read=f.run("offline",offline);
    auto& pixels=read.at("pixels").array();
    check(pixels[0].dump()==q[0].dump() && pixels[1].dump()==q[3].dump() &&
          pixels[2].at("mask").integer()==0 && !fs::exists(f.root/"offline/atlas"),"offline lookup");
    fs::rename(f.root/"moved.npy",f.root/"ct.npy");
    f.reject(job("","1"));
    f.reject(job("","2","[1,1.5]"));
    f.reject(job("","2","[5,1]"));
    f.reject(job(R"(,"rogue":true)"));
    std::ofstream(dir/"mask.png",std::ios::app)<<"x";
    f.reject(job(verify));
    f.reject(offline);
}
} // namespace
int main() {
    try { test(); }
    catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
