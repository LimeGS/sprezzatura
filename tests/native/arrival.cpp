#include "wf/arrival.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;

void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Trial {
    Path base=fs::temp_directory_path()/("wf-arrival-"+std::to_string(getpid()));
    Trial() { check(fs::create_directory(base),"scratch collision"); }
    ~Trial() { std::error_code ec; fs::remove_all(base,ec); }

    Json run(const std::string& name,const std::string& choices) {
        const Path recipe=base/"config.json";
        std::ofstream(recipe)<<"{"<<choices<<"}";
        const auto report=parse_json(solve_arrival(recipe,base/name));
        check(read_json(base/name/"receipt.json").dump()==report.dump(),"receipt mismatch");
        return report;
    }
    Array result(const std::string& name) const { return load_array(base/name/"arrival.npy"); }
    void reject(const std::string& choices) {
        try { run("bad",choices); }
        catch (const std::exception&) {
            check(!fs::exists(base/"bad"),"invalid arrival published");
            return;
        }
        throw std::runtime_error("invalid arrival accepted");
    }
};

void exterior() {
    Array air{{3,5,5},std::vector<double>(75),"|b1"};
    Array material=air, verified=air;
    air.data[10]=air.data[11]=air.data[36]=air.data[37]=1;
    air.data[18]=1; // isolated on the Z face
    auto rim=exterior_seeds(material,air);
    check(rim.data[37] && !rim.data[18],"lateral propagation or open end");
    verified.data[37]=1;
    check(exterior_seeds(material,air,&verified).data==verified.data,"crop membership");
    material.data[10]=1;
    try { exterior_seeds(material,air); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("overlapping air and material accepted");
}

void plane(Trial& trial) {
    Array seeds{{3,5,7},std::vector<double>(105),"|b1"}, chart=seeds, wall=seeds, material=seeds;
    Array normals{{3,5,7,3},std::vector<double>(315)}, oblique=normals;
    for (int i=0;i<105;++i) {
        seeds.data[i]=i%7==0;
        material.data[i]=!seeds.data[i];
        chart.data[i]=i%7>=3;
        wall.data[i]=i%7!=3;
        normals.data[i*3]=1;
        oblique.data[i*3]=.3;
        oblique.data[i*3+1]=.4;
        oblique.data[i*3+2]=std::sqrt(.75);
    }
    save_array(trial.base/"n.npy",normals);
    save_array(trial.base/"oblique.npy",oblique);
    for (auto& v : oblique.data) v=-v;
    save_array(trial.base/"reverse.npy",oblique);
    save_array(trial.base/"seed.npy",seeds,"|b1");
    save_array(trial.base/"material.npy",material,"|b1");
    save_array(trial.base/"wall.npy",wall,"|b1");
    save_array(trial.base/"chart.npy",chart,"<i8");
    save_array(trial.base/"parallel.npy",Array{{5,1},std::vector<double>(5,.1)});
    const std::string grid=R"("directors":"n.npy","spacing_xyz":[1,1,1])";
    const auto cfg=grid+R"(,"seeds":"seed.npy")";
    const auto complete=trial.run("plane",grid+R"(,"observed_air":"seed.npy","material":"material.npy")");
    check(complete.at("converged").boolean() && complete.at("iterations").integer()==7,"plane convergence");
    const auto plane=trial.result("plane");
    check(plane.dtype=="<f4" && plane.shape==seeds.shape,"arrival storage");
    for (int i=0;i<105;++i) check(plane.data[i]==i%7,"wraparound");
    const auto wall_info=trial.run("wall",cfg+R"(,"support":"wall.npy")");
    check(wall_info.at("unknown_nodes").integer()==15 &&
          wall_info.at("unreachable_nodes").integer()==45,"wall classification");
    const auto cut=cfg+R"(,"charts":"chart.npy")";
    trial.run("cut",cut);
    for (auto name : {"cut","wall"}) {
        const auto a=trial.result(name);
        for (int i=0;i<105;++i) check(std::isnan(a.data[i])==(i%7>=3),"ray crossed cut");
    }
    auto lifted=trial.run("lift",cut+R"(,"transitions":[[0,1,1]])");
    check(lifted.at("chart_offsets").at("1").number()==1,"missing chart offset");
    const auto local=trial.result("lift");
    for (int i=0;i<105;++i) check(local.data[i]+chart.data[i]==i%7,"local coordinate");
    trial.reject(cut+R"(,"transitions":[[0,1,1],[1,0,1]])");
    trial.reject(cfg+R"(,"support":"material.npy")");
    trial.reject(cfg+R"(,"c_perp":0)");
    trial.reject(cfg+R"(,"chunk":0)");
    fs::create_directory(trial.base/"cost.zarr");
    std::ofstream(trial.base/"cost.zarr"/".zarray")<<R"({"zarr_format":2,"shape":[1,1,1],"chunks":[1,1,1],
        "dtype":"<f8","order":"C","filters":null,"fill_value":1,"compressor":null})";
    std::ofstream(trial.base/"cost.zarr"/"0.0.0",std::ios::binary).write("\0\0\0\0\0\0\xf0\x3f",8);
    const auto zarr=cfg+R"(,"c_perp":"cost.zarr")";
    trial.run("cost-out",zarr);
    check(trial.result("cost-out").data==plane.data,"Zarr cost");
    bool rejected=false;
    try { trial.run("cost.zarr/nested",zarr); }
    catch (const std::exception&) { rejected=true; }
    check(rejected && !fs::exists(trial.base/"cost.zarr/nested"),"published inside Zarr input");
    trial.reject(cfg+R"(,"invalid":true)");
    fs::create_symlink(trial.base/"wall.npy",trial.base/"linked.npy");
    trial.reject(cfg+R"(,"support":"linked.npy")");
    trial.reject(cfg+R"(,"support":"wall.npy\u0000extra")");
    trial.reject(cfg+R"(,"material":"material.npy")");
    auto limit=trial.run("limited",cfg+R"(,"maxiter":1)");
    check(!limit.at("converged").boolean() && limit.at("known_nodes").integer()==30,"premature convergence");

    // Values from anisotropic_reference.solve_arrival, spacing [1,1.3,.8].
    const std::string ob=R"("spacing_xyz":[1,1.3,0.8],"seeds":"seed.npy","chunk":40,"c_parallel":"parallel.npy")";
    const auto positive=ob+R"(,"directors":"oblique.npy")";
    const auto full=trial.run("full",positive);
    const auto field=trial.result("full");
    check(full.at("iterations").integer()==15 && full.at("converged").boolean(),"oblique convergence");
    const double expected[]={0,.10903444,.2370972,.38962123,.5708647,.7798095,1.0127344};
    for (int x=0;x<7;++x) check(std::abs(field.data[49+x]-expected[x])<2e-7,"oblique reference");
    trial.run("reverse",ob+R"(,"directors":"reverse.npy","max_cache_bytes":0)");
    check(trial.result("reverse").data==field.data,"unsigned director invariance");
    const auto part=trial.run("partial",positive+R"(,"max_cache_bytes":70000)");
    check(part.at("stencil_cache_mode").str()=="partial" &&
          part.at("stencil_cache_bytes").integer()==25*2600 &&
          part.at("stencil_cache_hits").integer()==14 &&
          part.at("stencil_rebuilds").integer()==31,"partial admission");
    check(trial.result("partial").data==field.data,"cache changed solution");
    try { trial.run("plane",cfg); }
    catch (const std::exception&) {
        check(trial.result("plane").data==plane.data,"changed previous result");
        return;
    }
    throw std::runtime_error("accepted existing output");
}

void radial(Trial& trial) {
    Array seeds{{3,17,17},std::vector<double>(867),"|b1"}, support=seeds;
    Array n{{3,17,17,3},std::vector<double>(2601)};
    for (int i=0;i<867;++i) {
        const double x=i%17-8, y=i/17%17-8, r=std::hypot(x,y);
        seeds.data[i]=r>=7;
        support.data[i]=r>=1;
        n.data[3*i]=x/std::max(1.,r);
        n.data[3*i+1]=y/std::max(1.,r);
    }
    save_array(trial.base/"radial.npy",n);
    save_array(trial.base/"outer.npy",seeds,"|b1");
    save_array(trial.base/"annulus.npy",support,"|b1");
    auto report=trial.run("radial",R"("directors":"radial.npy","spacing_xyz":[1,1,1],
        "seeds":"outer.npy","support":"annulus.npy","c_parallel":0.01)");
    check(report.at("converged").boolean(),"radial convergence");
    const auto a=trial.result("radial");
    const int center=17*17+8*17+8;
    check(std::isnan(a.data[center]),"unknown center");
    check(std::abs(a.data[center+3]-3.9105408)<1e-5 &&
          std::abs(a.data[center+5]-1.9819015)<1e-5,"integrated curved metric");
}
}

int main() {
    try {
        Trial trial;
        exterior();
        plane(trial);
        radial(trial);
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
