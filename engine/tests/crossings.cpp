#include "wf/arrays.hpp"
#include "wf/crossings.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;

void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class F>
void reject(F fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid crossing request succeeded");
}

struct Fixture {
    Path root,config;
    Fixture() {
        std::string name=(fs::temp_directory_path()/"crossings-XXXXXX").string();
        check(mkdtemp(name.data()),"temporary directory");
        root=name;
        config=root/"job.json";
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(root,ec);
    }
    Json run(const std::string& name,const std::string& options="",int stride=8) const {
        std::ofstream(config)<<R"({"schema":"sprezzatura-native-crossings-v1","field":"field.npy","grid":{"shape_zyx":[24,64,64],
            "origin_xyz":[0,0,0],"spacing_xyz":[10,10,10]},"sheet_step":1,
            "fit_voxel_um":5,"seed_spacing":)"<<stride<<R"(,"max_ray_um":400,"block_nodes":16,"edge_trim":1)"
            <<options<<"}\n";
        return parse_json(export_spiral_crossings(config,root/name));
    }
};

void cylinders(const Fixture& f) {
    Array field{{24,64,64},{}};
    for (int z=0;z<24;++z) for (int y=0;y<64;++y) for (int x=0;x<64;++x)
        field.data.push_back(std::hypot(10*x-315.,10*y-315.)/50+.3);
    save_array(f.root/"field.npy",field,"<f4");
    const auto summary=f.run("first");
    check(summary.at("rays").integer()==1030 && summary.at("crossings").integer()==4050 &&
          summary.at("seeds_considered").integer()==1125,"cylinder counts");
    const auto path=f.root/"first";
    const auto report=read_json(path/"REPORT.json");
    const auto manifest=read_json(path/"manifest.json");
    auto identity=manifest.object();
    identity.erase("fingerprint");
    check(wf::sha256(Json(identity).dump())==summary.at("fingerprint").str() &&
          manifest.at("fingerprint").str()==report.at("fingerprint").str(),"fingerprint");
    check(std::abs(report.at("median_gap_um").number()-50.01079559)<1e-5 &&
          std::abs(report.at("ray_confidence_quantiles").at("p05").number()-.99314243)<1e-6 &&
          report.at("cut_reasons").at("retreat").integer()==340,"confidence summary");

    // Independent NPY digests from test_spiral_crossings.run(cylinders()).
    auto verify=[&](const Json& arrays,const Path& dir,const char* name,const char* expected) {
        const auto& desc=arrays.at(name);
        const auto file=dir/desc.at("file").str();
        check(file_hash(file)==expected && desc.at("sha256").str()==expected,"reference bytes");
        check(fs::file_size(file)==desc.at("bytes").size_value(),"array size");
        const auto array=load_array(file);
        check(array.dtype==desc.at("dtype").str(),"array dtype");
        const auto& shape=desc.at("shape").array();
        check(shape.size()==array.shape.size(),"array rank");
        for (std::size_t i=0;i<shape.size();++i)
            check(shape[i].size_value()==array.shape[i],"array shape");
    };
    const auto shard=path/"shard_0",side=path/"confidence";
    const auto& arrays=manifest.at("shards").array().at(0).at("arrays");
    const auto& confidence=report.at("confidence");
    verify(arrays,shard,"ray_origin_zyx","6ebe3509c74c10d23b29b587757a8e5ffa9732f972252af70cb4d27bedb24a58");
    verify(arrays,shard,"ray_step_zyx","0393369db2e53125206aaf64f14f0392b7b2cec283f5c2f490c9b0c02ebeb99b");
    verify(arrays,shard,"crossing_offsets","e9bc5b0d191e8b4e890133c6c0fb5f2f4fa297ea56c9ca3dae67a03a899774d4");
    verify(arrays,shard,"crossing_t","15ec5b811ee265415f7fe25a039d21275b52b9b0d54121692c51a22d1f4d5a68");
    verify(arrays,shard,"crossing_level","43b50fa999531f5f52611fe9d8555b2856b67762dfb7d98de81bae3765d4a4dc");
    verify(arrays,shard,"seed_winding","4926189c37dadba3d875ea87841a2c9632c96f60472241d022ab76dafb7541cc");
    verify(confidence,side,"seed_node_zyx","701383b97e46c16e7a63e4085499d3fa7f16245c7ded53ca2f22e8215c61c404");
    verify(confidence,side,"cut_reason","794ae38cb31d5ad6d77be656b6b5428f8a5e172428d481010614755dd658e769");
    verify(confidence,side,"ray_confidence","09eb78d97483aee18e64402001afd9ee3d5839a4b4645163d1269e70cef8e430");
    verify(confidence,side,"median_gap_um","e763d6a169f4de43c8aa8e8f35f71d385652b95b678c6f1330e2d6da0cb872d8");

    auto origin=load_array(shard/"ray_origin_zyx.npy").data;
    auto step=load_array(shard/"ray_step_zyx.npy").data;
    auto offsets=load_array(shard/"crossing_offsets.npy").data;
    auto t=load_array(shard/"crossing_t.npy").data;
    auto level=load_array(shard/"crossing_level.npy").data;
    for (std::size_t i=0;i+1<offsets.size();++i) {
        const auto begin=static_cast<std::size_t>(offsets[i]);
        for (auto j=begin;j<offsets[i+1];++j) {
            const double x=5*(origin.at(3*i+2)+t.at(j)*step.at(3*i+2));
            const double y=5*(origin.at(3*i+1)+t.at(j)*step.at(3*i+1));
            check(std::abs(std::hypot(x-315,y-315)-(level.at(j)-.3)*50)<1,"radius in micrometres");
            check(j==begin ? t[j]==0 : (t[j]>t[j-1] && level[j]==level[j-1]+1),"crossing sequence");
        }
    }
    reject([&]{ f.run("first"); });

    // Stop the writer at block 1. It must reuse block 0 only after checking
    // its digest and the complete request. Partial work is never a store.
    const auto partial=f.root/"resume.partial";
    fs::create_directories(partial/"1");
    std::ofstream(partial/"REQUEST.json")<<manifest.at("source_attributes").dump();
    reject([&]{ f.run("resume"); });
    check(!fs::exists(f.root/"resume") && fs::is_regular_file(partial/"0/record.json"),"missing checkpoint");
    fs::remove(partial/"1");
    reject([&]{ f.run("resume",R"(,"max_crossings":3)"); });
    fs::copy_file(partial/"0/values",f.root/"copy");
    std::ofstream(partial/"0/values",std::ios::app)<<"damage";
    reject([&]{ f.run("resume"); });
    fs::copy_file(f.root/"copy",partial/"0/values",fs::copy_options::overwrite_existing);
    const auto resumed=f.run("resume");
    check(resumed.at("fingerprint").str()==summary.at("fingerprint").str() &&
          !fs::exists(partial),"resumed result");
}

void partial_support(const Fixture& f) {
    // A level every three micrometres, across two Zarr chunk boundaries.
    const auto grid=f.root/"plane.zarr";
    fs::create_directory(grid);
    std::ofstream(grid/".zarray")<<R"({"zarr_format":2,"shape":[5,5,27],"chunks":[5,5,9],
        "dtype":"|u1","order":"C","filters":null,"compressor":null,"fill_value":0})";
    for (int chunk=0;chunk<3;++chunk) {
        std::ofstream out(grid/("0.0."+std::to_string(chunk)),std::ios::binary);
        for (int i=0;i<5*5*9;++i) out.put(static_cast<char>(chunk*9+i%9));
    }
    Array mask{{5,5,27},{}};
    for (int i=0;i<5*5*27;++i) mask.data.push_back(i%27<18);
    save_array(f.root/"support.npy",mask,"|u1");
    std::ofstream(f.config)<<R"({"field":{"path":"plane.zarr","sha256":")"<<artifact_hash(grid)
        <<R"("},"mask":"support.npy","grid":{"shape_zyx":[5,5,27],"origin_xyz":[10,20,30],
        "spacing_xyz":[1,2,3]},"sheet_step":3,"seed_spacing":3,"max_ray_um":40,
        "fit_origin_um":[4,20,30],"fit_voxel_um":1,"edge_margin":1,"edge_trim":0})";
    reject([&]{ export_spiral_crossings(f.config,grid/"result"); });
    check(!fs::exists(grid/"result.partial"),"changed source tree");
    auto result=parse_json(export_spiral_crossings(f.config,f.root/"plane"));
    check(result.at("rays").integer()==15 && result.at("crossings").integer()==75,"masked plane counts");
    const auto shard=f.root/"plane/shard_0";
    auto origins=load_array(shard/"ray_origin_zyx.npy").data;
    const auto levels=load_array(shard/"crossing_level.npy").data;
    const auto times=load_array(shard/"crossing_t.npy").data;
    for (std::size_t i=0;i<origins.size();i+=3)
        check(origins[i+1]==4 && origins[i+2]==9,"shifted fit origin");
    for (std::size_t i=0;i<levels.size();++i)
        check(levels[i]==1+i%5 && times.at(i)==3*(i%5),"masked plane crossings");
}

void halo(const Fixture& f) {
    // Each block must see the full erosion stencil and the last actual
    // sample, even when the half-ray length is not divisible by the step.
    const auto grid=f.root/"lattice.npy";
    Array plane{{36,36,36},{}};
    for (int i=0;i<36*36*36;++i) plane.data.push_back(i%36);
    save_array(grid,plane);
    auto run=[&](int block,int scale,int margin,double step,int ray) {
        std::ofstream(f.config)<<R"({"field":"lattice.npy","grid":{"shape_zyx":[36,36,36],
            "origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},"fit_voxel_um":1,"seed_spacing":6,
            "edge_trim":0,"sheet_step":)"<<scale<<R"(,"edge_margin":)"<<margin<<R"(,"step_um":)"<<step
            <<R"(,"max_ray_um":)"<<ray<<R"(,"block_nodes":)"<<block<<"}";
        auto path=f.root/("halo-"+std::to_string(scale)+"-"+std::to_string(block));
        return parse_json(export_spiral_crossings(f.config,path));
    };
    for (int block:{6,36}) {
        check(run(block,1,6,.5,6).at("rays").integer()==64,"margin clipped at internal block edge");
        check(run(block,5,2,5,12).at("crossings").integer()==375,"coarse step clipped at block edge");
    }
}

void options(const Fixture& f) {
    check(f.run("empty",R"(,"min_gap_um":100)").at("rays").integer()==0,"minimum gap");
    check(read_json(f.root/"empty/REPORT.json").at("median_gap_um").is_null(),"empty median");
    check(load_array(f.root/"empty/shard_0/crossing_offsets.npy").data==std::vector<double>{0},"empty offsets");
    Array mask{{24,64,64},std::vector<double>(24*64*64,1)};
    for (std::size_t i=0;i<mask.data.size();++i) if (i%64>=32) mask.data[i]=0;
    save_array(f.root/"mask.npy",mask,"|u1");
    f.run("cropped",R"(,"subnode_seeds":true,"z_range":[8,16],"w_range":[[2,4],[6,8]],
      "support_mask":"mask.npy","support_mask_voxels":2,"fit_origin_um":[0,0,0],"max_crossings":3)",5);
    const auto root=f.root/"cropped";
    const auto seeds=load_array(root/"confidence/seed_node_zyx.npy");
    check(!seeds.data.empty() && seeds.dtype=="<f4","subnode seeds");
    for (std::size_t i=0;i<seeds.data.size();i+=3)
        check(seeds.data[i]>=4 && seeds.data[i]<8 && seeds.data[i+2]<32,"fit support and z range");
    check(std::any_of(seeds.data.begin(),seeds.data.end(),[](double v){return std::floor(v)!=v;}),
          "fractional seed coordinates");
    for (auto k:load_array(root/"shard_0/crossing_level.npy").data)
        check((k>=2 && k<=4) || (k>=6 && k<=8),"disjoint winding bands");
    for (auto bad:{R"(,"mask":{"path":"mask.npy","sha256":"bad"})",R"(,"step_um":0)",
                  R"(,"min_crossings":1)",R"(,"w_range":[[4,3]])",R"(,"block_nodes":0)",
                  R"(,"support_mask_voxels":1)",R"(,"unknown":0)"})
        reject([&]{ f.run("invalid",bad); });
    check(!fs::exists(f.root/"invalid"),"published invalid request");
}
} // namespace

int main() {
    try {
        Fixture fixture;
        cylinders(fixture);
        options(fixture);
        halo(fixture);
        partial_support(fixture);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
