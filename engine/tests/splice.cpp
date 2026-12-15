#include "wf/splice.hpp"
#include "wf/spiral_quality.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
void check(bool condition,const char* error) {
    if (!condition) throw std::runtime_error(error);
}
struct Fixture {
    Path dir=fs::temp_directory_path()/("wf-splice-"+std::to_string(getpid()));
    Fixture() {check(fs::create_directory(dir),"cannot create directory");}
    ~Fixture() {std::error_code ec;fs::remove_all(dir,ec);}
    Json run(const std::string& name,std::string recipe) {
        std::ofstream(dir/"job.json")<<recipe;
        auto result=parse_json(splice_turns(dir/"job.json",dir/name));
        check(result.dump()==read_json(dir/name/"SPLICE.json").dump(),"receipt differs");
        check(!result.at("physical_acceptance").boolean(),"physical claim");
        return result;
    }
    void reject(std::string recipe) {
        try { run("bad",recipe); } catch (const std::exception&) {
            check(!fs::exists(dir/"bad"),"invalid result published");
            return;
        }
        throw std::runtime_error("invalid splice accepted");
    }
};

std::string base=R"({"schema":"sprezzatura-splice-v1","z_origin_um":0,"z_step_um":2,
 "umbilicus":[[50,60,-5],[50,60,50]],"h":1,)";
std::string job(std::string src,std::string extra="") {
    return base+R"("turns":[{"turn":0,"xyz":"base.npy","mask":"base-mask.npy"},
        {"turn":1,"xyz":"other.npy","mask":"base-mask.npy"}],"patches":[)"+src+"]"+extra+"}";
}
Vec cylinder(double x,double y,double radius) {
    double theta=(x+.5)*std::numbers::pi/16;
    return {50+radius*std::cos(theta),60+radius*std::sin(theta),2*y};
}
void surfaces(Fixture& t) {
    Array xyz{{10,32,3},{}},other=xyz;
    for (int y=0;y<10;++y) for (int x=0;x<32;++x) {
        for (auto a:cylinder(x,y,20)) xyz.data.push_back(a);
        for (auto a:cylinder(x,y,24)) other.data.push_back(a);
    }
    save_array(t.dir/"base.npy",xyz);
    save_array(t.dir/"other.npy",other);
    save_array(t.dir/"base-mask.npy",{{10,32},std::vector<double>(320,1)},"|u1");
    save_array(t.dir/"patch-mask.npy",{{6,10},std::vector<double>(60,1)},"|u1");
    for (auto name:{"patch","far","wrap"}) {
        Array patch{{6,10,3},{}};
        for (int y=0;y<6;++y) for (int x=0;x<10;++x) {
            double u=x+2.8,v=y+1.88;
            double r=20+.22*std::sin(u+v);
            if (std::string(name)=="far") r+=2;
            if (std::string(name)=="wrap") {
                u-=7;r=u<-.5?20:24;
            }
            for (auto a:cylinder(u,v,r)) patch.data.push_back(a);
        }
        save_array(t.dir/(std::string(name)+".npy"),patch);
    }
    auto patch=[](const std::string& name) {
        return R"({"xyz":")"+name+R"(.npy","mask":"patch-mask.npy"})";
    };
    auto p=patch("patch");
    auto before=file_hash(t.dir/"base.npy");
    auto result=t.run("ok",job(p,R"(,"blend_cells":2,"write_mesh":true)"));
    auto& first=result.at("turns").array().at(0);
    check(first.at("spliced_nodes").integer()==45 && first.at("blended_nodes").integer()==32,"patch coverage");
    check(read_obj(t.dir/"ok/turn_0.obj").faces.size()==558,"mesh topology");
    auto weights=load_array(t.dir/"ok/turn_0_splice.npy");
    check(weights.data[2*32+3]==255 && weights.data[2*32+2]==127 && weights.data[2*32+1]==0,
          "cosine collar");
    auto qc=parse_json(spiral_quality(t.dir/"ok/quality.json",t.dir/"qc"));
    check(qc.at("per_turn").array().size()==2,"quality handoff");
    check(file_hash(t.dir/"base.npy")==before,"base changed");
    auto far=t.run("far",job(patch("far")));
    check(far.at("patches").array()[0].at("accepted_components").integer()==0,"adjacent gap crossed");
    check(load_array(t.dir/"far/turn_0_xyz.npy").data==xyz.data,"rejected component changed turn");
    auto wrap=t.run("seam",job(patch("wrap"),R"(,"blend_cells":0)"));
    for (auto& v:wrap.at("turns").array()) check(v.at("spliced_nodes").integer()>0,"lost seam side");
    Array ring{{2,2,3},{51,60,0,50,61,0,50,59,1,49,60,1}};
    save_array(t.dir/"ring.npy",ring);
    save_array(t.dir/"all.npy",{{2,2},{1,1,1,1}});
    auto dropped=t.run("dropped",job(R"({"xyz":"ring.npy","mask":"all.npy"})"));
    check(dropped.at("patches").array()[0].at("dropped_holonomy").integer()==1,"inconsistent loop");
    t.reject(job(p,R"(,"min_quad_fraction":0)"));
    t.reject(job(p,R"(,"blend_cells":-1)"));
    t.reject(job(""));
    save_array(t.dir/"row.npy",{{1,2,3},{1,2,3,4,5,6}});
    save_array(t.dir/"row-mask.npy",{{1,2},{1,1}});
    t.reject(job(R"({"xyz":"row.npy","mask":"row-mask.npy"})"));
    t.reject(job(R"({"xyz":{"path":"patch.npy","sha256":"bad"},"mask":"patch-mask.npy"})"));
    t.reject(job(R"({"xyz":"ring.npy","mask":"patch-mask.npy"})"));
}

void holes(Fixture& t) {
    Array xyz{{12,12,3},{}},valid{{12,12},std::vector<double>(144,1)};
    for (int y=0;y<12;++y) for (int x=0;x<12;++x) {
        xyz.data.insert(xyz.data.end(),{double(x),double(y),2.*x-y});
    }
    xyz.data[3*99+2]=1000;
    for (int i:{0,12,39,40,51,52,98,91}) valid.data[i]=0;
    save_array(t.dir/"plane.npy",xyz);
    save_array(t.dir/"support.npy",valid);
    auto config=base+R"("turns":[{"turn":1,"xyz":"plane.npy","mask":"support.npy"}],
        "patches":[],"fill_max_nodes":)";
    t.run("fill",config+"4}");
    auto mask=load_array(t.dir/"fill/turn_1_filled.npy");
    auto out=load_array(t.dir/"fill/turn_1_xyz.npy");
    check(std::count(mask.data.begin(),mask.data.end(),1.)==5,"border or cliff filled");
    for (int i:{39,40,51,52,91}) {
        check(mask.data[i]==1,"missing interior node");
        for (int j=0;j<3;++j)
            check(std::abs(xyz.data[3*i+j]-out.data[3*i+j])<1e-12,"harmonic interpolation");
    }
    t.run("small",config+"3}");
    mask=load_array(t.dir/"small/turn_1_filled.npy");
    check(std::count(mask.data.begin(),mask.data.end(),1.)==1,"ignored hole budget");
    t.reject(config+"1025}");
}
} // namespace

int main() try {
    Fixture t;
    surfaces(t);
    holes(t);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
