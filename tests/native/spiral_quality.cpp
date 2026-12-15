#include "wf/spiral_quality.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"

#include <bit>
#include <cstdint>
#include <cmath>
#include <zlib.h>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
void check(bool ok,const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Test {
    Path base=fs::temp_directory_path()/("wf-spiral-qc-"+std::to_string(getpid()));
    Test() { check(fs::create_directory(base),"scratch collision"); }
    ~Test() { std::error_code ec; fs::remove_all(base,ec); }
    Json run(std::string name,std::string turns) {
        const auto file=base/"config.json";
        std::ofstream(file)<<R"({"umbilicus":[[0,0,-1],[0,0,10]],"z_step_um":1,"turns":[)"<<turns<<"]}";
        const auto report=parse_json(spiral_quality(file,base/name));
        check(read_json(base/name/"SPIRAL-QUALITY.json").dump()==report.dump(),"receipt mismatch");
        return report;
    }
    void reject(const std::string& turns) {
        try { run("bad",turns); }
        catch (const std::exception&) { check(!fs::exists(base/"bad"),"invalid report published"); return; }
        throw std::runtime_error("invalid job accepted");
    }
};

Grid cylinder(double radius,bool reverse=false) {
    Grid g;
    g.xyz.shape=g.normals.shape={5,8,3};
    g.mask={{5,8},std::vector<double>(40,1)};
    for (int y=0;y<5;++y) for (int x=0;x<8;++x) {
        const auto t=(reverse?-1:1)*std::numbers::pi*x/4.;
        g.xyz.data.insert(g.xyz.data.end(),{radius*std::cos(t),radius*std::sin(t),double(y)});
        g.normals.data.insert(g.normals.data.end(),{std::cos(t),std::sin(t),0});
    }
    return g;
}

// Small deterministic fixture for the old turn writer. Match its little-endian
// TIFF tags, deflated 256x256 tile and reversed catalog row/column order.
void historical(const Path& dir,const Grid& g) {
    fs::create_directory(dir);
    std::ofstream(dir/"meta.json")<<R"({
      "format":"tifxyz","type":"seg","dtype":"float32","turn":1,
      "invalid_xyz_sentinel":-1,"shape_yx":[5,8],"grid":{"columns":8,"rows":[1,6]},
      "coordinate_units":"output voxels of 0.5 um","output_origin_xyz_um":[-3,-3,-1],
      "scale":[1,0.5],"grid_orientation":{"reverse_columns":true,"reverse_rows":true}})";
    for (int plane=0;plane<5;++plane) {
        std::vector<unsigned char> data;
        auto put=[&](unsigned n,int bytes) {
            while (bytes--) { data.push_back(n&255); n>>=8; }
        };
        bool floating=plane<3;
        put(0x002a4949,4); put(8,4); put(floating?14:13,2);
        auto tag=[&](unsigned id,unsigned type,unsigned value) {
            put(id,2);put(type,2);put(1,4);put(value,4);
        };
        std::vector<unsigned char> raw(256*256*(floating?4:1));
        const Vec origin{-3,-3,-1};
        for (int i=0;i<256*256;++i) {
            int x=i%256,y=i/256,p=39-(8*y+x);
            bool ok=y<5 && x<8 && g.mask.data[p];
            if (floating) {
                float value=ok?float((g.xyz.data[p*3+plane]-origin[plane])*2):-1.f;
                auto bits=std::bit_cast<std::uint32_t>(value);
                for (int k=0;k<4;++k) raw[4*i+k]=(bits>>(8*k))&255;
            } else raw[i]=ok && plane==3?255:0;
        }
        uLong length=compressBound(raw.size());
        std::vector<unsigned char> compressed(length);
        check(compress2(compressed.data(),&length,raw.data(),raw.size(),1)==Z_OK,"deflate");
        tag(256,4,8);tag(257,4,5);tag(258,3,floating?32:8);
        tag(259,3,32946);tag(262,3,1);tag(277,3,1);
        tag(282,5,floating?182:170);tag(283,5,floating?190:178);
        tag(296,3,1);tag(322,4,256);tag(323,4,256);
        tag(324,4,208);tag(325,4,length);
        if (floating) tag(339,3,3);
        put(0,4);
        for (int i=0;i<4;++i) put(1,4);
        data.resize(208);
        data.insert(data.end(),compressed.begin(),compressed.begin()+length);
        const char* names[]{"x","y","z","mask","cut_recovered"};
        std::ofstream(dir/(std::string(names[plane])+".tif"),std::ios::binary)
            .write(reinterpret_cast<char*>(data.data()),data.size());
    }
}

void exercise() {
    Test t;
    auto a=cylinder(2),b=cylinder(3,true);
    Array recovered{{5,8},std::vector<double>(40)};
    for (int i=16;i<24;++i) a.mask.data[i]=0;
    for (int i=0;i<40;++i) if (i%8==0) {
        b.xyz.data[3*i]=1;
        recovered.data[i]=1;
    }
    save_array(t.base/"a.npy",a.xyz);
    save_array(t.base/"b.npy",b.xyz);
    save_array(t.base/"ma.npy",a.mask);
    save_array(t.base/"mb.npy",b.mask);
    save_array(t.base/"r.npy",recovered);
    const std::string left=R"({"turn":-1,"xyz":"a.npy","mask":"ma.npy"})";
    const std::string right=R"({"turn":0,"xyz":"b.npy","mask":"mb.npy","recovered":"r.npy"})";
    auto report=t.run("pair",right+","+left);
    const auto& turns=report.at("per_turn").array();
    const auto& q=turns.at(0).at("qc");
    check(q.at("pieces").number()==2 && q.at("largest_piece_share").number()==.5 &&
        q.at("empty_interior_rows").number()==1 && q.at("fill").number()==.8,"components");
    check(q.at("stretch_theta_p50_p99").array()[0].number()==.974 &&
          q.at("stretch_z_p50_p99").array()[1].number()==1,"stretch");
    check(q.at("flipped_quad_share").number()==0 &&
          turns.at(1).at("qc").at("flipped_quad_share").number()==1,"orientation");
    auto gap=report.at("pairs").array().at(0);
    check(gap.at("nodes").number()==32 && gap.at("crossing_share").number()==.125 &&
          gap.at("gap_um_p10_p50_p90").array()[0].number()==-.8,"crossing");
    check(!report.at("physical_acceptance").boolean(),"unsafe acceptance");
    t.reject(left+","+left);
    t.reject(R"({"turn":0,"xyz":"a.npy","mask":"ma.npy","recovered":"r.npy"})");
    t.reject(R"({"turn":1,"xyz":"a.npy","mask":"mb.npy","bogus":12})");
    std::fill(recovered.data.begin(),recovered.data.end(),0);
    save_array(t.base/"empty.npy",recovered);
    auto sparse=t.run("empty",R"({"turn":1,"xyz":"a.npy","mask":"empty.npy"})");
    check(sparse.at("per_turn").array()[0].at("qc").at("degenerate_edge_share").is_null(),"empty support");
    Array ct{{5,9,9},std::vector<double>(405,1)};
    export_tifxyz(t.base/"native",a,Geometry{{-4,-4,0},{1,1,1}},ct,{0});
    auto product=t.run("decoded",R"({"turn":-1,"tifxyz":"native"})");
    check(product.at("per_turn").array()[0].at("qc").dump()==q.dump(),"native geometry drift");
    historical(t.base/"old",a);
    const std::string legacy=R"({"turn":1,"tifxyz":"old"})";
    auto old=t.run("legacy",right+","+legacy);
    check(old.at("per_turn").array()[1].at("qc").dump()==q.dump(),"historical geometry drift");
    check(old.at("pairs").array()[0].at("nodes").number()==24,"row alignment");
    std::ofstream(t.base/"old/z.tif",std::ios::app)<<"x";
    t.reject(legacy);
    std::ofstream(t.base/"native/x.tif",std::ios::app)<<"x";
    t.reject(R"({"turn":-1,"tifxyz":"native"})");
}
}

int main() try { exercise(); }
catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
