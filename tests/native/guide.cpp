#include "wf/guide.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/render.hpp"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void reject(F f,const std::string& expected) {
    try { f(); }
    catch (const std::exception& e) {
        if (std::string(e.what()).find(expected)==std::string::npos) throw;
        return;
    }
    throw std::runtime_error("expected rejection: "+expected);
}
struct Scratch {
    Path dir;
    Scratch() {
        auto pattern=(fs::temp_directory_path()/"guide-XXXXXX").string();
        check(mkdtemp(pattern.data()),"cannot create scratch");
        dir=pattern;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(dir,ec); }
};

template<class F> Array volume(Shape s,F f) {
    Array result{{s[0],s[1],s[2]},{}};
    for (std::size_t z=0;z<s[0];++z)
        for (std::size_t y=0;y<s[1];++y)
            for (std::size_t x=0;x<s[2];++x)
                result.data.push_back(f(double(x),double(y),double(z)));
    return result;
}
void rays() {
    auto diagonal=[](auto function,double tolerance=1e-6) {
        auto field=volume({2,2,2},function);
        return guide_ray_roots(field,{},{},{0,0,0},{1,1,1},0,2,tolerance,0);
    };
    auto cubic=diagonal([](double x,double y,double z){return (x-.25)*(y-.5)*(z-.75);});
    check(cubic.reason=="MULTIPLE_ROOTS" && cubic.roots.size()==3,"missed triple crossing");
    for (int i=0;i<3;++i) for (double d:cubic.roots[i].xyz_um)
        check(std::abs(d-.25*(i+1))<1e-6,"wrong cubic root");
    check(diagonal([](double x,double y,double z){return (x-.5)*(y-.5)*(z+.25);}).status=="AMBIGUOUS",
          "double root accepted");
    check(diagonal([](double x,double y,double z){return (x-.25)*(y-.2501)*(z+.25);},.001).reason==
          "MULTIPLE_ROOTS","near roots merged");
    auto across=[](auto fn,bool reverse=false) {
        auto v=volume({2,2,3},[&](double x,double,double){return fn(x);});
        return guide_ray_roots(v,{},{},{reverse ? 2. : 0.,.5,.5},{reverse ? -1. : 1.,0,0},0,3,1e-6,0);
    };
    for (bool reverse:{false,true}) {
        auto r=across([](double x){return x-1;},reverse);
        check(r.status=="UNIQUE" && r.roots.front().xyz_um[0]==1,"shared face");
    }
    check(across([](double x){return std::abs(x-1);}).status=="AMBIGUOUS","cusp accepted");
    check(across([](double){return 0.;}).status=="AMBIGUOUS","plateau accepted");
    check(across([](double){return 1.;}).status=="ABSENT","invented crossing");
    auto endpoint=across([](double x){return x-2;});
    check(endpoint.status=="UNIQUE" && endpoint.roots[0].one_sided,"ROI endpoint");
    auto curved=volume({5,5,5},[](double x,double y,double z){return z-.1*x*y;});
    auto ray=guide_ray_roots(curved,{},{},{2,3,1},{0,0,1},-1,3,1e-6,0);
    check(ray.status=="UNIQUE" && std::abs(ray.roots[0].xyz_um[2]-.6)<1e-6 &&
          ray.roots[0].error_um<1.1e-6,"fine curved crossing");
    auto line=volume({2,2,3},[](double x,double,double){return x-1.5;});
    Array mask{line.shape,std::vector<double>(line.data.size(),1)};
    mask.data[0]=0;
    check(guide_ray_roots(line,mask,{},{0,.5,.5},{1,0,0},0,2,1e-6,0).status=="UNSUPPORTED","missing support");
    auto huge=volume({2,2,5000},[](double x,double,double){return x;});
    reject([&]{guide_ray_roots(huge,{},{},{0,.5,.5},{1,0,0},0,4999,1e-6,0);},"RAY_WORK_LIMIT");
    auto iso=guide_ray_roots(huge,{},{{0,0,0},{1,1,100}},{1000,1,100},{1,0,0},-10,10,1e-5,1000.25);
    check(iso.status=="UNIQUE" && std::abs(iso.roots[0].xyz_um[0]-1000.25)<1e-5,"anisotropic crossing");
}
void charts() {
    check(guide_stride_schedule({8193,8193,8193})==Shape{256,128,64},"stride");
    reject([]{guide_stride_schedule({2,2,2});},"COARSE_GRID");
    auto plane=volume({5,5,5},[](double x,double,double){return x;});
    Array mask{plane.shape,std::vector<double>(plane.data.size(),1)};
    mask.data[31]=0; // Interior sample between the eight guide nodes.
    reject([&]{build_guide(plane,mask,{},1.5,4);},"no supported crossings");
    auto pair=volume({17,17,17},[](double x,double,double){return (x-4.5)*(x-12.5);});
    reject([&]{build_guide(pair,{},{},0,2);},"MULTIPLE_COMPONENTS");
    for (int kind=0;kind<3;++kind) {
        auto surface=volume({33,33,33},[&](double x,double y,double z){
            x-=16; y-=16; z-=16;
            auto radius=std::sqrt(x*x+y*y)-10;
            if (kind==0) return x*x+y*y+z*z-64;
            if (kind==1) return radius*radius+z*z-9;
            return x*x+y*y-64;
        });
        auto chart=build_guide(surface,{},{},0,2);
        check(chart.faces.size()>100,"truncated guide");
        check_chart(chart,false);
    }
}
void product(const Path& dir) {
    auto field=volume({17,17,17},[](double x,double,double){return x;});
    save_array(dir/"field.npy",field);
    auto config=dir/"request.json";
    std::ofstream(config)<<R"({"schema":"sprezzatura-guide-v1","field":"field.npy",
        "ct":"field.npy","origin_xyz_um":[0,0,0],"spacing_xyz_um":[1,1,1],
        "level":8.5,"pitch_um":2,"stride":4})";
    auto output=dir/"product";
    auto receipt=parse_json(project_guide(config,output));
    check(receipt.at("valid_pixels").size_value()>4,"insufficient projection");
    check(receipt.at("precheck_samples").size_value()==std::min<std::size_t>(64,receipt.at("valid_pixels").size_value()),
          "missing or wrong precheck count");
    auto grid=read_tifxyz(output/"tifxyz");
    auto bounds=load_array(output/"root_error_um.npy");
    check(bounds.shape==grid.mask.shape && receipt.at("max_root_error_um").number()>0,
          "missing encoding error");
    reject([&]{project_guide(config,output);},"new guide output");
    for (std::size_t i=0;i<grid.mask.data.size();++i) if (grid.mask.data[i])
        check(std::abs(grid.xyz.data[3*i]-8.5)<.001 && grid.normals.data[3*i]>.99,"plane projection");
}
} // namespace
int main() {
    try {
        Scratch work;
        rays();
        charts();
        product(work.dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
