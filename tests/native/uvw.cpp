#include "wf/uvw.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace wf::flow;
namespace fs = std::filesystem;

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected UVW result");
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("accepted invalid UVW request");
}

void curved(const Path& dir) {
    fs::create_directory(dir);
    Array field{{8,8,8},{}};
    for(unsigned i=0;i<512;i++) field.data.push_back((i/64)*(i%8));
    save_array(dir/"field.npy",field);
    auto ct=dir/"ct.zarr";
    fs::create_directory(ct);
    std::ofstream(ct/".zarray") << R"({"zarr_format":2,"dtype":"|u1","shape":[8,8,8],
        "chunks":[8,8,8],"order":"C","filters":null,"compressor":null,"fill_value":0})";
    Mesh m;
    for(unsigned y=0;y<4;y++) for(unsigned x=0;x<4;x++) {
        double u=2.8+x*.2,v=3.8+y*.2;
        m.vertices.push_back({u,v,6/u});
        m.uv.push_back({u,v});
        auto i=m.vertices.size()-1;
        if(x && y) {
            m.faces.push_back({i-5,i-4,i});
            m.faces.push_back({i-5,i,i-1});
        }
    }
    auto obj=dir/"mesh.obj";
    write_obj(obj,m);
    auto cfg=dir/"recipe.json";
    std::ofstream(cfg) << R"({"field":"field.npy","ct":"ct.zarr","canvas_samples":4,
        "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},
        "output_frame":{"voxel_um":1,"origin_xyz_um":[0,0,0],"id":"test"},
        "reference":{"mesh":"mesh.obj","w":6,"span_um":0.15,"u0_um":3,"v_top_um":4.1},
        "levels":[6,6.2]})";
    const auto out=dir/"curved";
    reject([&]{export_uvw(cfg,ct/"nested");});
    check(!fs::exists(ct/"nested"));
    auto summary=parse_json(export_uvw(cfg,out)).at("quality");
    check(summary.at("common_geometry_pixels").size_value()==16);
    check(summary.at("common_ct_pixels").size_value()==0);
    check(summary.at("levels").array()[1].at("roundtrip_max_um").number()<1e-7);
    std::ofstream(ct/"0.0.0",std::ios::binary) << std::string(512,90);
    reject([&]{export_uvw(cfg,out);});
    // The second chart is far away in UV. In XYZ every trajectory has
    // two distinct UV preimages, including the common edges.
    Mesh duplicate=m;
    for(auto v:m.vertices) duplicate.vertices.push_back(v);
    for(auto uv:m.uv) duplicate.uv.push_back({uv[0]+20,uv[1]+20});
    for(auto face:m.faces) {
        for(auto& i:face) i+=m.vertices.size();
        duplicate.faces.push_back(face);
    }
    fs::remove(obj);
    write_obj(obj,duplicate);
    auto result=parse_json(export_uvw(cfg,dir/"duplicate"));
    check(result.at("status").str()=="UVW_EMPTY_DIAGNOSTIC");
    check(result.at("quality").at("levels").array()[0].at("causes")
          .at("reference_ambiguous").size_value()==16);
}

void exercise(const Path& dir) {
    Array field{{7,7,7},{}}, ct{{7,7,7},{}};
    for (unsigned i=0;i<343;i++) {
        field.data.push_back(i/49);
        ct.data.push_back(i%7==3 ? std::numeric_limits<double>::quiet_NaN() : 90);
    }
    save_array(dir/"field.npy",field);
    save_array(dir/"ct.npy",ct);
    Mesh sheet{{{1,1,3.1},{5,1,3.1},{5,5,3.1},{1,5,3.1}},
               {{0,1,2},{2,3,0}},{{0,0},{4,0},{4,4},{0,4}}};
    write_obj(dir/"sheet.obj",sheet);
    const auto cfg=dir/"input.json", out=dir/"out";
    auto recipe=[&](std::string levels) {
        std::ofstream(cfg) << R"({"field":"field.npy","ct":"ct.npy","canvas_samples":5,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},
            "output_frame":{"voxel_um":2,"origin_xyz_um":[1,1,1],"id":"test"},
            "reference":{"mesh":"sheet.obj","w":3,"span_um":4,"u0_um":0,"v_top_um":4},
            "levels":)" << levels << "}";
    };
    auto run=[&]{return export_uvw(cfg,out);};
    recipe("[3,3]");
    reject(run);
    recipe("[2,3,4]");
    fs::create_directories(out);
    std::ofstream(out/"STOP");
    check(parse_json(run()).at("status").str()=="PAUSED");
    fs::remove(out/"STOP");
    const auto result=run();
    check(run()==result);
    const auto q=read_json(out/"quality.json");
    check(q.at("common_geometry_pixels").size_value()==25);
    check(q.at("common_ct_pixels").size_value()==20);
    auto level=out/"level-0000";
    // Read the first XYZ sample independently of the exporter. This is
    // the upper-left UV point (0,4), encoded in two-micrometre voxels.
    auto first=[&](std::string axis) {
        std::ifstream file(level/"tifxyz"/(axis+".tif"),std::ios::binary);
        file.seekg(136);
        std::uint64_t word=0;
        for(unsigned j=0;j<8;j++) word|=std::uint64_t(file.get())<<(8*j);
        check(file.good());
        return std::bit_cast<double>(word);
    };
    check(first("x")==0 && first("y")==2 && first("z")==.5);
    auto quality=read_json(level/"quality.json");
    check(quality.at("sampled_jacobian").at("sampled_cells").size_value()==16);
    check(quality.at("normal_residual_max_um").number()<1e-10);
    recipe("[2,3,5]");
    reject(run);
    recipe("[2,3,4]");
    fs::remove(out/"UVW.json");
    fs::remove(out/"quality.json");
    fs::remove_all(out/"level-0002");
    check(run()==result);
    std::ofstream(level/"tifxyz/z.tif",std::ios::app) << 'x';
    reject(run);
}
}
int main() {
    char temp[]="/tmp/wf-uvw-XXXXXX";
    if (!::mkdtemp(temp)) return 2;
    try { exercise(temp); curved(Path(temp)/"curved-case"); }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        fs::remove_all(temp);
        return 1;
    }
    fs::remove_all(temp);
}
