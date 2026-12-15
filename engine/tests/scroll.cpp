#include "wf/scroll.hpp"
#include "wf/arrays.hpp"
#include "wf/session.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;

void check(bool valid,const char* why) {
    if (!valid) throw std::runtime_error(why);
}

template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid scroll accepted");
}

struct Scratch {
    Path root;
    Scratch() {
        auto pattern=(fs::temp_directory_path()/"scroll-XXXXXX").string();
        check(mkdtemp(pattern.data()),"mkdtemp");
        root=pattern;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(root,ec); }
};

void plan_test(const Path& root) {
    const auto config=root/"plan.json";
    const std::string request=R"({"schema":"sprezzatura-scroll-v1",
        "shape_zyx":[200,200,1030],"bounds":[4,37,8,41,3,1027],
        "origin_xyz":[7,20,33],"level_spacing_um":8.64,
        "field_spacing_um":34.56,"tile_nodes":192,"overlap_nodes":32})";
    std::ofstream(config)<<request;
    const auto result=parse_json(scroll_plan(config));
    const auto& grid=result.at("grid");
    check(grid.at("shape_zyx").dump()=="[9,9,256]" && grid.at("ratio").size_value()==4,
          "wrong selected grid");
    const auto& origin=grid.at("origin_zyx_um").array();
    check(std::abs(origin[0].number()-67.56)<1e-10 && std::abs(origin[2].number()-32.92)<1e-10,
          "XYZ/ZYX conversion failed");
    const auto& t=result.at("tiles").array();
    check(t.size()==2 && t[0].at("id").str()=="000-000-000" && t[1].at("id").str()=="000-000-001",
          "tile indexing failed");
    check(t[0].at("core_hi").dump()=="[8,8,127]" && t[1].at("core_lo").dump()=="[0,0,128]" &&
          t[0].at("nodes_hi").dump()=="[8,8,159]" && t[1].at("nodes_lo").dump()=="[0,0,96]",
          "imbalanced cores");
    check(t[0].at("roi").dump()=="[4,37,8,41,3,640]" && t[1].at("roi").dump()=="[4,37,8,41,387,1024]",
          "incorrect CT upper bound");
    for (auto [from,to] : {std::pair<std::string,std::string>{"34.56","35"},
                           {"192","193"},{"32}","17}"},{"1027","1032"},
                           {"4,37","4,8"},{"192","0"},{"32}","32,\"constraints\":\"unhandled.npz\"}"}}) {
        auto bad=request;
        bad.replace(bad.find(from),from.size(),to);
        std::ofstream(config)<<bad;
        reject([&] { scroll_plan(config); });
    }
}

void run_test(const Path& root) {
    Array one{{5,5,128},std::vector<double>(5*5*128,1)};
    Array t{{5,5,128,3},std::vector<double>(5*5*128*3)};
    for (std::size_t k=0;k<one.data.size();++k) t.data[3*k]=0.5;
    save_array(root/"t.npy",t,"<f4");
    save_array(root/"w.npy",one);
    save_array(root/"m.npy",one,"|b1");
    Array ct{{9,9,255},std::vector<double>(9*9*255)};
    for (std::size_t k=0;k<ct.data.size();++k) ct.data[k]=double(k%255);
    save_array(root/"ct.npy",ct,"|u1");
    const auto file=root/"scroll.json";
    const std::string request=R"({
        "schema":"sprezzatura-scroll-v1","shape_zyx":[9,9,255],
        "origin_xyz":[200,20,4],"level_spacing_um":1,"field_spacing_um":2,
        "tile_nodes":64,"overlap_nodes":16,
        "frame":"analytic","calibration":"one unit per field step","sheet_step":1,
        "observations":{"target":"t.npy","weights":"w.npy","observed":"m.npy"},
        "solver":{"mode":"session","maxiter":1000},"ct":"ct.npy",
        "surface":{"level":20.5,"pitch_um":1,"offsets_um":[-1,0,1]}
    })";
    std::ofstream(file)<<request;
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    o.output=root/"run";
    auto invoke=[&]{return parse_json(scroll_tiles(file,o));};
    auto first=o.output/"tile-000-000-000", second=o.output/"tile-000-000-001";
    o.iterations=0;
    check(invoke().at("status").str()=="PAUSED" && !fs::exists(second),"failed to pause");
    reject([&] { verify_scroll_seal(o.output,o.binary_sha256); });
    check(!fs::exists(second),"verification continued an unfinished run");
    o.iterations=1000;
    std::ofstream(o.output/"STOP")<<"stop";
    check(invoke().at("status").str()=="PAUSED","ignored stop request");
    fs::remove(o.output/"STOP");
    const auto finished=invoke();
    check(finished.at("status").str()=="COMPLETE" && finished.at("global_converged").is_null() &&
          finished.at("tile_receipts").array().size()==2,"incorrect completion");
    check(fs::is_regular_file(o.output/"merged/render/data/tifxyz/VERIFIED.json"),"missing render");
    const auto path=o.output/"merged/field";
    const auto data=load_array(path/"data/field.npy");
    check(data.shape==one.shape,"incorrect field shape");
    check(read_json(path/"receipt.json").at("result").at("pairs").size_value()==1,"missing fit");
    for (std::size_t i=0;i<one.data.size();++i)
        check(std::abs(data.data[i]-(double(i%128)-24))<0.0001,"incorrect linear field");
    check(invoke().dump()==finished.dump(),"completed result changed");
    check(verify_scroll_seal(o.output,o.binary_sha256)==finished.dump(),"wrong verified seal");
    o.binary_sha256[0]='b';
    reject(invoke);
    o.binary_sha256[0]='a';
    std::ofstream(file)<<request<<" ";
    reject(invoke);
    std::ofstream(file)<<request;
    fs::rename(first,root/"lost");
    reject(invoke);
    check(!fs::exists(first),"regenerated missing tile");
    fs::rename(root/"lost",first);
    std::ofstream(second/"field/data/field.npy",std::ios::app)<<"broken";
    reject(invoke);
}

void winding_test(const Path& root) {
    Array phase{{5,5,128},std::vector<double>(5*5*128)};
    for (std::size_t k=0;k<phase.data.size();++k) phase.data[k]=double(k%128);
    save_array(root/"phase.npy",phase);
    const auto file=root/"winding.json";
    std::ofstream(file)<<R"({"schema":"sprezzatura-scroll-v1","shape_zyx":[5,5,128],
        "origin_xyz":[10,10,10],"level_spacing_um":1,"field_spacing_um":1,
        "tile_nodes":64,"overlap_nodes":16,"frame":"synthetic",
        "calibration":"one turn per sample","sheet_step":1,
        "winding":{"normal":"t.npy","probability":"w.npy","phase":"phase.npy","sign":-1}})";
    RunOptions o;
    o.binary_sha256=std::string(64,'c');
    o.output=root/"winding";
    check(parse_json(scroll_tiles(file,o)).at("status").str()=="COMPLETE","incomplete winding run");
    const auto f=load_array(o.output/"merged/field/data/field.npy");
    for (std::size_t i=0;i<phase.data.size();++i)
        check(std::abs(f.data[i]-(24.-phase.data[i]))<1e-4,"signed winding orientation changed");
}

void refinement_test(const Path& root) {
    const auto file=root/"refine.json";
    const std::string header=R"({"schema":"sprezzatura-scroll-v1","shape_zyx":[5,5,128],
        "origin_xyz":[0,0,0],"level_spacing_um":2,"field_spacing_um":2,
        "tile_nodes":64,"overlap_nodes":16,"frame":"synthetic",
        "calibration":"one turn per sample","sheet_step":1,
        "observations":{"target":"t.npy","weights":"w.npy","observed":"m.npy"},)";
    RunOptions o;
    o.binary_sha256=std::string(64,'e');
    o.output=root/"global";
    auto run=[&]{ return parse_json(scroll_tiles(file,o)); };
    for (const auto tail:{R"("pairs":"p.npy"})",R"("refine":true,"merge":false})",
                          R"("refine":true,"pair_weight":3})",R"("refine":true,"reference":"r.npy"})",
                          R"("refine":true,"refinement_solver":{"mode":"resident"}})"}) {
        std::ofstream(file)<<header<<tail;
        reject(run);
        check(!fs::exists(o.output),"partial unsupported refinement");
    }
    Array hard{{5,5,128},std::vector<double>(5*5*128,NAN)};
    hard.data[0]=2;
    save_array(root/"hard.npy",hard);
    for (std::size_t i=0;i<hard.data.size();++i) hard.data[i]=2+double(i%128);
    save_array(root/"r.npy",hard);
    save_array(root/"p.npy",Array{{1,2},{0,127}},"<i4");
    save_array(root/"lambda.npy",Array{{},{.125}});
    std::ofstream(file)<<header<<R"("refine":true,"pairs":"p.npy","pair_weight":3,
        "fixed":"hard.npy","reference":"r.npy","reference_weight":"lambda.npy"})";
    const auto refined=o.output/"refined";
    o.iterations=0;
    auto start=run();
    check(start.at("status").str()=="PAUSED" && start.at("workspace").str()=="refined" &&
          start.at("global_converged").is_null(),"missing refinement pause");
    {
        const auto p=wf::Problem::load_file((refined/"prepare/data/problem.rows").c_str(),false);
        const auto seed=wf::Session((refined/"state").c_str(),false,true).load(p);
        check(seed.iterations==0,"unexpected initial cursor");
        for (std::size_t i=0;i<hard.data.size();++i)
            check(std::abs(seed.field[i]-hard.data[i])<1e-4,"wrong global warm start");
    }
    reject([&] { verify_scroll_seal(o.output,o.binary_sha256); });
    o.iterations=1000;
    auto end=run();
    check(end.at("status").str()=="COMPLETE" && end.at("global_converged").boolean() &&
          !end.at("refined_receipt").is_null() && !end.at("seed_receipt").is_null(),"incomplete refinement");
    const auto data=load_array(refined/"field/data/field.npy");
    check(data.data[0]==2 && data.data[127]<128,"cross-tile pair or anchor not enforced");
    check(verify_scroll_seal(o.output,o.binary_sha256)==end.dump(),"refinement seal mismatch");
    std::ofstream(refined/"state/field.seed",std::ios::app)<<"tampered";
    reject(run);
    o.output=root/"gauge";
    std::ofstream(file)<<header<<R"("refine":true,"refinement_solver":{"spill_rows":true},
        "surface":{"level":20.5,"pitch_um":1}})";
    auto gauge=run();
    check(gauge.at("global_converged").boolean() && fs::exists(o.output/"refined/flatten/receipt.json") &&
          !fs::exists(o.output/"merged/mesh"),"surface did not follow refinement");
    auto field=load_array(o.output/"refined/field/data/field.npy");
    for (std::size_t i=0;i<field.data.size();++i)
        check(std::abs(field.data[i]-double(i%128))<1e-6,"incorrect global zero gauge");
    check(verify_scroll_seal(o.output,o.binary_sha256)==gauge.dump(),"spill refinement integrity failed");
}

void ct_test(const Path& root) {
    Array ct{{6,8,40},std::vector<double>(6*8*40)};
    for (std::size_t i=0;i<ct.data.size();++i) ct.data[i]=i%4<2?255:0;
    save_array(root/"pattern.npy",ct,"|u1");
    auto file=root/"ct.json";
    std::ofstream(file)<<R"({"schema":"sprezzatura-scroll-v1","shape_zyx":[6,8,40],
        "bounds":[0,6,0,8,4,36],"origin_xyz":[1,2,3],"level_spacing_um":1,
        "field_spacing_um":1,"tile_nodes":64,"overlap_nodes":16,
        "frame":"analytic","calibration":"planar","sheet_step":1,
        "ct":"pattern.npy","merge":false})";
    RunOptions o;
    o.binary_sha256=std::string(64,'b');
    o.output=root/"ct";
    auto result=parse_json(scroll_tiles(file,o));
    check(result.at("merged_receipt").is_null() && result.at("status").str()=="COMPLETE",
          "unexpected merge in tile-only mode");
    auto tile=o.output/"tile-000-000-000";
    auto recipe=read_json(tile/"RUN.json").at("recipe");
    check(recipe.at("ct").at("lo").dump()=="[0,0,4]" &&
          recipe.at("grid").at("origin_xyz").dump()=="[5,2,3]","CT crop origin mismatch");
}

void stride_test(const Path& root) {
    auto value=[](int z,int y,int x) {
        if (z%4!=1 || y%4!=2 || x%4!=3) return 0;
        return ((x/4)%4<2 ? 180 : 0) + (z+y+x)%37;
    };
    const auto folder=root/"full.zarr";
    fs::create_directory(folder);
    std::ofstream(folder/".zarray")<<R"({"zarr_format":2,"shape":[27,35,520],
        "chunks":[9,7,65],"dtype":"|u1","order":"C","filters":null,
        "fill_value":0,"compressor":null})";
    Array ct{{27,35,520},std::vector<double>(27*35*520)};
    for (int a=0;a<3;++a) for (int b=0;b<5;++b) for (int c=0;c<8;++c) {
        auto name=std::to_string(a)+"."+std::to_string(b)+"."+std::to_string(c);
        std::ofstream chunk(folder/name,std::ios::binary);
        for (int z=a*9;z<a*9+9;++z) for (int y=b*7;y<b*7+7;++y) for (int x=c*65;x<c*65+65;++x) {
            const int p=value(z,y,x);
            ct.data[(z*35+y)*520+x]=p;
            chunk.put(static_cast<char>(p));
        }
    }
    save_array(root/"full.npy",ct,"|u1");
    const auto file=root/"stride.json";
    std::string merged;
    for (std::string fmt:{"npy","zarr"}) {
        std::ofstream(file)<<R"({"schema":"sprezzatura-scroll-v1","shape_zyx":[27,35,520],
            "bounds":[1,25,2,34,3,515],"origin_xyz":[5,7,11],"level_spacing_um":2,
            "field_spacing_um":8,"tile_nodes":64,"overlap_nodes":16,
            "frame":"analytic","calibration":"one turn per four samples","sheet_step":1,
            "threshold":100,"ct":"full.)"<<fmt<<R"("})";
        RunOptions o;
        o.binary_sha256=std::string(64,'d');
        o.output=root/("stride-"+fmt);
        auto reply=scroll_tiles(file,o);
        check(parse_json(reply).at("status").str()=="COMPLETE","stride run incomplete");
        check(verify_scroll_seal(o.output,o.binary_sha256)==reply,"stride replay failed");
        for (int tile=0;tile<2;++tile) {
            const auto key=std::string("000-000-00")+std::to_string(tile);
            auto sample=load_array(o.output/("sample-"+key)/"ct.npy");
            check(sample.shape==std::vector<std::size_t>({6,8,80}),"wrong decimated shape");
            auto recipe=read_json(o.output/("tile-"+key)/"RUN.json").at("recipe");
            auto grid=recipe.at("grid");
            check(grid.at("origin_xyz").dump()==(tile?"[395,11,13]":"[11,11,13]") &&
                  grid.at("spacing_xyz").dump()=="[8,8,8]","wrong physical lattice");
            for (int z=0;z<6;++z) for (int y=0;y<8;++y) for (int x=0;x<80;++x)
                check(sample.data[(z*8+y)*80+x]==value(1+4*z,2+4*y,3+4*(x+48*tile)),
                      "incorrect stride or origin");
        }
        auto hash=file_hash(o.output/"merged/field/data/field.npy");
        check(merged.empty() || hash==merged,"NPY and Zarr results differ");
        merged=hash;
        std::ofstream(o.output/"sample-000-000-001/ct.npy",std::ios::app)<<"corrupt";
        reject([&] { verify_scroll_seal(o.output,o.binary_sha256); });
    }
}
} // namespace

int main() try {
    Scratch d;
    plan_test(d.root);
    run_test(d.root);
    refinement_test(d.root);
    winding_test(d.root);
    ct_test(d.root);
    stride_test(d.root);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
