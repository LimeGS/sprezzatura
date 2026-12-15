#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/pyramid.hpp"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <zlib.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}
struct Scratch {
    Path dir;
    Scratch() {
        auto pattern=(fs::temp_directory_path()/"pyramid-XXXXXX").string();
        check(mkdtemp(pattern.data()),"cannot create scratch");
        dir=pattern;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(dir,ec); }
};

Mesh grid(std::size_t n,bool curve=false) {
    Mesh m;
    for (std::size_t y=0;y<n;++y) for (std::size_t x=0;x<n;++x) {
        m.vertices.push_back({double(x),double(y),curve ? 2+std::sin(x/8.)*std::cos(y/8.) : 2});
        if (x+1==n || y+1==n) continue;
        auto i=y*n+x;
        m.faces.push_back({i,i+1,i+n});
        m.faces.push_back({i+n,i+1,i+n+1});
    }
    return m;
}

void geometry(const Path& dir) {
    auto plane=grid(20);
    auto simplified=decimate_mesh(plane,4);
    auto receipt=parse_json(simplified.receipt);
    check(receipt.at("source_faces").size_value()==722 && simplified.mesh.faces.size()<=180,
          "plane target");
    check(receipt.at("deviation_um").at("max").number()<1e-9,"plane error");
    auto repeat=decimate_mesh(plane,4);
    check(repeat.mesh.faces==simplified.mesh.faces && repeat.mesh.vertices==simplified.mesh.vertices &&
          repeat.receipt==simplified.receipt,"nondeterministic contraction");
    auto curve=grid(30,true);
    write_obj(dir/"curve.obj",curve);
    auto stats=parse_json(decimate_obj(dir/"curve.obj",dir/"reduced",9));
    auto result=read_obj(dir/"reduced/mesh.obj");
    check(result.faces.size()==stats.at("faces").size_value() && result.faces.size()<=186,"curve target");
    check(read_json(dir/"reduced/DECIMATION.json").dump()==stats.dump(),"saved receipt");
    auto error=stats.at("deviation_um");
    check(error.at("p50").number()>0 && error.at("p99").number()<0.04 &&
          error.at("max").number()<0.08,"curved sheet error");
    auto square=parse_json(decimate_mesh(grid(2),2).receipt);
    check(std::abs(square.at("deviation_um").at("max").number()-std::sqrt(.2))<1e-12,
          "point-to-triangle distance");
    auto touching=grid(12);
    auto other=touching;
    for (auto v:other.vertices) touching.vertices.push_back({v[0]+11,v[1]+11,v[2]});
    for (auto f:other.faces) {
        for (auto& v:f) v=v ? v+144 : 143;
        touching.faces.push_back(f);
    }
    touching.faces.push_back({0,0,0});
    auto repaired=decimate_mesh(touching,4);
    auto proof=parse_json(repaired.receipt);
    check(proof.at("dropped_degenerate_faces").size_value()==1 &&
          proof.at("split_vertex_fans").size_value()==1 &&
          proof.at("deviation_um").at("max").number()<1e-9,"fan repair");
    write_obj(dir/"repaired.obj",repaired.mesh);
    reject([&]{decimate_mesh(plane,0);});
    auto invalid=plane;
    invalid.faces.push_back({1,20,399});
    reject([&]{decimate_mesh(invalid,4);});
    std::swap(plane.faces.front()[0],plane.faces.front()[1]);
    reject([&]{decimate_mesh(plane,4);});
}

std::string bytes(const Path& path) {
    std::ifstream input(path,std::ios::binary);
    return {std::istreambuf_iterator<char>(input),{}};
}
void fixture(const Path& path,std::string hex) {
    std::ofstream file(path,std::ios::binary);
    for (std::size_t i=0;i<hex.size();i+=2) file.put(char(std::stoi(hex.substr(i,2),nullptr,16)));
}

void pyramid(const Path& dir) {
    auto source=dir/"render",png=source/"png",out=dir/"out";
    fs::create_directories(png);
    std::ofstream(source/"RENDER.json")<<R"({"grid":{"tile_pixels":2,"shape_yx":[2,2]}})";
    auto first=png/"000-000.png";
    // A Pillow LA fixture with transparent and partially transparent pixels.
    fixture(first,"89504e470d0a1a0a0000000d4948445200000002000000020804000000d8bfc5af0000001249444154"
                  "789c6364f8dfd0c8e0c8f0df060011d0037ed9659ebb0000000049454e44ae426082");
    reject([&]{build_pyramid(source,png/"nested"/"out");});
    check(!fs::exists(png/"nested"),"modified the source tree");
    auto doc=parse_json(build_pyramid(source,out));
    check(doc.at("tile").size_value()==2 && doc.at("dzi").str()=="w.dzi","bad DZI");
    check(bytes(out/"w_files/1/0_0.png")==bytes(first),"top level changed");
    auto tile=bytes(out/"w_files/0/0_0.png");
    unsigned char pixel[3]{};
    uLongf n=3;
    check(tile.size()>41 && uncompress(pixel,&n,reinterpret_cast<const Bytef*>(tile.data()+41),
          tile.size()-41)==Z_OK && n==3 && pixel[0]==0 && pixel[1]==71 && pixel[2]==111,
          "premultiplied alpha BOX result");
    reject([&]{build_pyramid(source,out);});
    std::ofstream(source/"RENDER.json")<<R"({"grid":{"tile_pixels":2,"shape_yx":[3,5]}})";
    fixture(png/"2-4.png","89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c020000000b"
                          "49444154789c6308f80f0001a20150f3a30bf20000000049454e44ae426082");
    build_pyramid(source,dir/"odd");
    check(!fs::exists(dir/"odd/w_files/3/1_0.png") &&
          fs::exists(dir/"odd/w_files/2/1_0.png") && fs::exists(dir/"odd/w_files/0/0_0.png"),
          "sparse edge tile missing");
    fs::copy_file(first,png/"0-0.png");
    reject([&]{build_pyramid(source,dir/"bad");});
    fs::remove(png/"0-0.png");
    std::ofstream(first,std::ios::app)<<"corrupt";
    reject([&]{build_pyramid(source,dir/"bad");});
    check(!fs::exists(dir/"bad"),"published incomplete pyramid");
}
} // namespace

int main() {
    try {
        Scratch work;
        geometry(work.dir);
        pyramid(work.dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
