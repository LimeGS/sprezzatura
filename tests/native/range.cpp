#include "wf/range.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
void check(bool ok,const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
using Command=std::string (*)(const Path&,const Path&);
struct Test {
    Path base=fs::temp_directory_path()/("wf-range-"+std::to_string(getpid()));
    Test() { check(fs::create_directory(base),"scratch collision"); }
    ~Test() { std::error_code ec; fs::remove_all(base,ec); }
    Json run(Command fn,const std::string& name,const std::string& request) {
        auto file=base/"job.json";
        std::ofstream(file)<<request;
        auto result=parse_json(fn(file,base/name));
        auto receipt=fn==cut_range?"PIECES.json":"RANGE.json";
        check(read_json(base/name/receipt).dump()==result.dump(),"range receipt differs");
        return result;
    }
    void reject(Command fn,const std::string& request) {
        try { run(fn,"bad",request); }
        catch (const std::exception&) { check(!fs::exists(base/"bad"),"published invalid job"); return; }
        throw std::runtime_error("accepted invalid job");
    }
};
std::string job(std::string endpoints,std::string extra="",std::string field="field.npy",int h=1) {
    return R"({"field":")"+field+R"(","origin_xyz":[11,-7,19],"spacing_xyz":[2,3,5],)"
           R"("umbilicus":[[19,5,19],[19,5,29]],"samples_per_w":8,"sheet_step":2,"h":)"
           +std::to_string(h)+R"(,"w_range":[)"+endpoints+"]"+extra+"}";
}

Array analytic() {
    Array field{{3,9,9},{}};
    for (int z=0;z<3;++z) for (int y=0;y<9;++y) for (int x=0;x<9;++x)
        field.data.push_back(2*(std::abs(x-4)+std::abs(y-4)-63));
    return field;
}
void zarr(const Path& dir,const Array& field) {
    fs::create_directory(dir);
    std::ofstream(dir/".zarray")<<R"({"zarr_format":2,"shape":[3,9,9],"chunks":[3,9,9],)"
        R"("dtype":"<f8","order":"C","compressor":null,"filters":null,"fill_value":0})";
    std::ofstream data(dir/"0.0.0",std::ios::binary);
    for (double value:field.data) {
        auto bits=std::bit_cast<std::uint64_t>(value);
        for (int i=0;i<8;++i) data.put(char((bits>>(8*i))&255));
    }
}

// A diamond has a closed-form ray intersection. No interpolator from the
// implementation under test is needed for the reference radius or area.
void geometry(const Path& data,int h,const Json& report) {
    check(report.at("node_states").at("unique").integer()==51,"wrong unique count");
    check(report.at("cell_states").at("accepted").integer()==32,"wrong cell count");
    check(!report.at("physical_acceptance").boolean(),"unexpected acceptance claim");
    auto mesh=read_obj(data/"mesh.obj");
    check(mesh.vertices.size()==51 && mesh.faces.size()==64,"wrong geometry count");
    std::ifstream trace(data/"vertices.csv");
    std::string line;
    std::getline(trace,line);
    double expected_area=0;
    Vec last{};
    for (int t=-488;t<=-472;++t) {
        double angle=h*2*std::numbers::pi*(t/8.+60);
        double c=std::cos(angle),s=std::sin(angle);
        double radius=(t/8.+63)/(std::abs(c)/2+std::abs(s)/3);
        Vec p{19+c*radius,5+s*radius,0};
        if (t!=-488) expected_area+=10*std::hypot(p[0]-last[0],p[1]-last[1]);
        last=p;
    }
    check(std::abs(report.at("area_world2").number()-expected_area)<1e-10,"wrong physical area");
    for (std::size_t i=0;i<mesh.vertices.size();++i) {
        check(bool(std::getline(trace,line)),"missing trace");
        std::replace(line.begin(),line.end(),',',' ');
        std::size_t id;
        int t,z;
        check(bool(std::istringstream(line)>>id>>t>>z) && id==i+1,"wrong vertex id");
        double angle=h*2*std::numbers::pi*(t/8.+60);
        double c=std::cos(angle),s=std::sin(angle);
        double radius=(t/8.+63)/(std::abs(c)/2+std::abs(s)/3);
        auto p=mesh.vertices[i];
        check(std::abs(p[0]-19-c*radius)<1e-11 && std::abs(p[1]-5-s*radius)<1e-11 &&
              p[2]==19+z*5,"anisotropic ray mismatch");
    }
    flatten(mesh);
    check(check_chart(mesh),"flattened chart rejected");
    auto grid=rasterize(mesh,128,32);
    check(std::count(grid.mask.data.begin(),grid.mask.data.end(),1.)>100,"missing raster");
}
void run() {
    Test t;
    auto field=analytic();
    save_array(t.base/"field.npy",field);
    zarr(t.base/"field.zarr",field);
    auto pinned=job("-61,-59",R"(,"block_ticks":3)");
    auto offset=pinned.find(R"("field.npy")");
    auto hash=artifact_hash(t.base/"field.npy");
    pinned.replace(offset,11,R"({"path":"field.npy","sha256":")"+hash+R"("})");
    auto full=t.run(extract_range,"full",pinned);
    pinned.replace(pinned.find(hash),64,std::string(64,'0'));
    t.reject(extract_range,pinned);
    geometry(t.base/"full/data",1,full);

    // Model an interrupted writer after its first three ticks. The next
    // writer must verify this block before it can add another block.
    auto partial=t.base/"resumed.partial",block=partial/"-488",nodes=block/"nodes";
    fs::create_directories(nodes);
    std::ofstream(partial/"REQUEST.json")<<R"({"schema":"sprezzatura.range.v1","recipe":)"
        <<full.at("recipe").dump()<<R"(,"ticks":[-488,-472],"block_ticks":3})";
    for (int i=-488;i<-485;++i) {
        auto name=std::to_string(i)+".tsv";
        fs::copy_file(t.base/"full/data/nodes"/name,nodes/name);
    }
    std::ofstream(block/"BLOCK.json")<<R"({"start":-488,"stop":-485,"sha256":")"
        <<artifact_hash(nodes)<<R"("})";
    auto resume=job("-61,-59",R"(,"block_ticks":3,"cache_bytes":0)");
    auto fails=[&](const std::string& request) {
        try { t.run(extract_range,"resumed",request); }
        catch (const std::exception&) { return !fs::exists(t.base/"resumed"); }
        return false;
    };
    check(fails(job("-61,-59")),"block size changed across resume");
    std::ofstream(nodes/"-487.tsv",std::ios::app)<<"tampered\n";
    check(fails(resume),"damaged checkpoint reused");
    fs::copy_file(t.base/"full/data/nodes/-487.tsv",nodes/"-487.tsv",fs::copy_options::overwrite_existing);
    auto resumed=t.run(extract_range,"resumed",resume);
    check(resumed.dump()==full.dump() && !fs::exists(partial),"incorrect checkpoint replay");
    check(fs::exists(t.base/"resumed/data/mesh.obj"),"missing resumed mesh");
    auto back=t.run(extract_range,"back",job("-61,-59",R"(,"cache_bytes":0)","field.zarr",-1));
    geometry(t.base/"back/data",-1,back);
    t.run(extract_range,"left",job(R"("-6.1e1","-60.375")",R"(,"block_ticks":1)"));
    t.run(extract_range,"right",job("-60.375,-59",R"(,"cache_bytes":0)"));
    t.run(extract_range,"overlap",job("-60.5,-59.5"));
    auto joined=t.run(join_ranges,"joined",R"({"inputs":["right","left"]})");
    auto duplicate=t.run(join_ranges,"duplicate",R"({"inputs":["right","left","overlap","left"]})");
    check(full.dump()==joined.dump() && full.dump()==duplicate.dump(),"partition changed result");
    auto pieces=t.run(cut_range,"pieces",
                      R"({"input":"joined","max_turns":1,"overlap_ticks":1,"z_samples":2})");
    check(pieces.at("pieces").array().size()==6 && pieces.at("core_faces").integer()==64,"wrong split");
    for (auto& p:pieces.at("pieces").array()) {
        auto& ticks=p.at("ticks").array();
        check(ticks[1].integer()-ticks[0].integer()<=8,"padding exceeds turn budget");
        auto path=t.base/"pieces"/p.at("directory").str();
        check(artifact_hash(path)==p.at("payload_sha256").str(),"wrong piece checksum");
        check(read_obj(path/"mesh.obj").faces.size()==p.at("faces").size_value(),"wrong piece faces");
    }
    auto columns=t.run(cut_range,"columns",R"({"input":"full","columns":[[-61,-60.5],[-60,-59]]})");
    check(columns.at("core_faces").integer()==48,"incorrect column selection");
    t.reject(cut_range,R"({"input":"full","columns":[[-61,-60],[-60.5,-59]]})");
    t.reject(cut_range,R"({"input":"full","max_turns":1,"overlap_ticks":4})");
    t.reject(extract_range,job("-60.0000000000000000000000000001,-59"));
    t.reject(extract_range,job("-61,-59",R"(,"block_ticks":0)"));
    t.reject(extract_range,job("-61,-59",R"(,"ray_support":"skip")"));
    t.reject(extract_range,job("-61,-59",R"(,"silent_unknown_option":true)"));
    t.reject(join_ranges,R"({"inputs":["left","back"]})");
    t.run(extract_range,"gap",job("-60,-59"));
    t.reject(join_ranges,R"({"inputs":["left","gap"]})");

    auto clipped=t.run(extract_range,"clipped",job("-61,-59",R"(,"max_edge_world":4.99)"));
    check(clipped.at("cell_states").at("long_edge").integer()==32 &&
          clipped.at("mesh_vertices").integer()==0 && clipped.at("vertices").integer()==51 &&
          !fs::exists(t.base/"clipped/data/mesh.obj"),"wrong edge policy");
    Array mask{field.shape,std::vector<double>(field.data.size(),1)};
    mask.data[4*9+8]=0;
    save_array(t.base/"mask.npy",mask,"|u1");
    auto all=t.run(extract_range,"all",job("-61,-60",R"(,"mask":"mask.npy")"));
    auto root=t.run(extract_range,"root",job("-61,-60",R"(,"mask":"mask.npy","ray_support":"root")"));
    check(all.at("node_states").at("unsupported").integer()>=2,"ignored ray gaps");
    check(root.at("node_states").at("unique").integer()>all.at("node_states").at("unique").integer(),
          "root support did not skip gap");
    check(root.at("node_states").at("degenerate").integer()>=1,"accepted root at gap edge");
    std::fill(field.data.begin(),field.data.end(),-120.);
    save_array(t.base/"flat.npy",field);
    auto flat=t.run(extract_range,"flat",job("-60,-59.875","","flat.npy"));
    check(flat.at("node_states").at("degenerate").integer()==3 &&
          flat.at("node_states").at("no_root").integer()==3,"constant segment misclassified");
    for (std::size_t i=0;i<field.data.size();++i) field.data[i]=-120+(i%9%2?1:-1);
    save_array(t.base/"wave.npy",field);
    auto wave=t.run(extract_range,"wave",job("-60,-59.875","","wave.npy"));
    check(wave.at("node_states").at("multiple").integer()>=3,"multiple roots merged");
    std::ofstream(t.base/"left/data/nodes/-488.tsv",std::ios::app)<<"damage\n";
    t.reject(join_ranges,R"({"inputs":["left","right"]})");
    t.reject(cut_range,R"({"input":"left"})");
}
} // namespace

int main() try { run(); }
catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
