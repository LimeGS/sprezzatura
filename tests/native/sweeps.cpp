#include "wf/sweeps.hpp"
#include "wf/arrays.hpp"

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

template<class F> void reject(F run) {
    try { run(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected invalid sweep to fail");
}

struct Scratch {
    Path dir;
    Scratch() {
        auto pattern=(fs::temp_directory_path()/"sweeps-XXXXXX").string();
        check(mkdtemp(pattern.data()),"temp directory");
        dir=pattern;
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir,ec);
    }
};

void write(const Path& file,const std::string& text) {
    std::ofstream out(file);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<text;
    out.close();
}

Path fixture(const Path& dir,int variant=0) {
    fs::create_directories(dir);
    Array target{{2,3,5,3},std::vector<double>(90)};
    Array weights{{2,3,5},std::vector<double>(30,1)}, mask=weights;
    for (std::size_t i=0; i<30; ++i) {
        target.data[3*i]=variant==1 ? 0 : (variant==2 ? (i/5)%3 : 1);
        weights.data[i]=i%3 ? .75 : 1;
    }
    mask.data[3]=0;
    save_array(dir/"g.npy",target);
    save_array(dir/"w.npy",weights);
    save_array(dir/"m.npy",mask,"|b1");
    const auto config=dir/"recipe.json";
    write(config,R"({"schema":"sprezzatura-native-v1","frame":"test","calibration":"linear",
      "sheet_step":1,"grid":{"origin_xyz":[1,2,3],"spacing_xyz":[2,3,4],"shape_zyx":[2,3,5]},
      "observations":{"target":"g.npy","weights":"w.npy","observed":"m.npy"},
      "solver":{"method":"schwarz","chunk":2,"halo":1,"maxiter":300,"rtol":1e-8}})");
    return config;
}

// Optional capacity probe. The CLI runs separately under an address-space
// limit. A unit field on a single interior 2x2x2 cube has an analytic gradient
// whose edge means are exactly +1, 0 and -1 on the three affected edges.
void capacity(const Path& dir) {
    check(fs::create_directory(dir),"choose a new fixture directory");
    constexpr std::size_t side=192,n=side*side*side;
    {
        Array g{{side,side,side,3},std::vector<double>(n*3)};
        for (std::size_t z=175;z<=176;++z)
            for (std::size_t y=175;y<=176;++y)
                for (std::size_t x=175;x<=176;++x) {
                    auto i=((z*side+y)*side+x)*3;
                    for (auto a:{x,y,z}) g.data[i++]=a==175 ? 2 : -2;
                }
        save_array(dir/"target.npy",g);
    }
    Array ones{{side,side,side},std::vector<double>(n,1)};
    save_array(dir/"weights.npy",ones);
    save_array(dir/"observed.npy",ones,"|b1");
    write(dir/"grid.json",R"({"schema":"sprezzatura-native-v1","frame":"test/large",
      "calibration":"unit spacing","sheet_step":1,"grid":{"origin_xyz":[0,0,0],
      "spacing_xyz":[1,1,1],"shape_zyx":[192,192,192]},
      "observations":{"target":"target.npy","weights":"weights.npy","observed":"observed.npy"},
      "solver":{"method":"schwarz","chunk":32,"local_rtol":1e-12,"maxiter":3,"rtol":1e-8}})");
}

void check_capacity(const Path& file) {
    const auto field=load_array(file);
    check(field.shape==std::vector<std::size_t>{192,192,192},"wrong field shape");
    auto inside=[](std::size_t i){ return i==175 || i==176; };
    double maximum=0;
    for (std::size_t i=0;i<field.data.size();++i) {
        const bool expected=inside(i%192) && inside(i/192%192) && inside(i/(192*192));
        const auto error=std::abs(field.data[i]-double(expected));
        check(error<=1e-9,"capacity fixture field differs");
        maximum=std::max(maximum,error);
    }
    std::cout<<"max_absolute_error="<<maximum<<'\n';
}

void exercise(const Path& base) {
    auto config=fixture(base);
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    o.output=base/"paused";
    o.iterations=0;
    auto run=[&]{return parse_json(scroll_solve(config,o));};
    auto start=run();
    check(!start.at("global_converged").boolean() && start.at("relative").number()==1,
            "initial state accepted");
    check(start.at("observed_nodes").size_value()==29 && start.at("free_nodes").size_value()==29 &&
          start.at("windows").size_value()==6,"core accounting");
    o.iterations=2;
    auto partial=run();
    check(partial.at("status").str()=="PAUSED" && partial.at("sweeps").size_value()==2,
          "sweep did not pause");
    check(partial.dump()==run().dump(),"checkpoint replay changed");
    o.iterations=1;
    reject(run);
    o.iterations.reset();
    int calls=0;
    o.stop=[&]{return ++calls==4;};
    check(run().dump()==partial.dump() && !fs::exists(o.output/"sweep-3"),"partial sweep published");
    o.stop={};
    write(o.output/"STOP","");
    check(run().dump()==partial.dump(),"ignored STOP");
    fs::remove(o.output/"STOP");
    auto solved=run();
    check(solved.at("status").str()=="COMPLETE" && solved.at("global_converged").boolean(),
          "global solve failed to converge");
    auto values=load_array(o.output/solved.at("field").str());
    for (std::size_t i=0; i<30; ++i)
        check(std::abs(values.data.at(i)-2.*(i%5))<1e-6,"incorrect physical ramp");
    check(solved.dump()==run().dump(),"reopened solution changed");
    o.output=base/"continuous";
    check(solved.dump()==run().dump(),"interrupted solution differs");
    o.binary_sha256=std::string(64,'b');
    reject(run);
    o.binary_sha256=std::string(64,'a');
    write(o.output/"sweep-1/field.npy","damaged history");
    reject(run);
    o.output=base/"paused";
    write(o.output/solved.at("field").str(),"damaged field");
    reject(run);
    config=fixture(base/"zero",1);
    o.output=base/"zero/run";
    auto zero=run();
    check(zero.at("global_converged").boolean() && zero.at("sweeps").size_value()==0 &&
          zero.at("rhs_norm").number()==0,"zero RHS");
    write(o.output/"complete/receipt.json","{}");
    reject(run);
    config=fixture(base/"curl",2);
    o.output=base/"curl/run";
    auto result=run();
    check(result.at("global_converged").boolean(),"inconsistent target did not converge");
    auto r=read_recipe(read_json(config),config.parent_path());
    auto check_result=verify_field(observe(r),r.geometry,load_array(o.output/result.at("field").str()),r.solver);
    check(check_result.converged,"resident check disagrees");
    write(config,read_json(config).dump());
    reject(run);
    config=fixture(base/"oversize");
    auto oversized=read_json(config).dump();
    auto key=oversized.find("\"chunk\":2");
    oversized.replace(key,9,"\"chunk\":67108865");
    write(config,oversized);
    o.output=base/"oversize/run";
    reject(run);
    check(!fs::exists(o.output),"invalid chunk created a checkpoint");
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==3 && std::string(argv[1])=="--capacity") { capacity(argv[2]); return 0; }
    if (argc==3 && std::string(argv[1])=="--check-capacity") { check_capacity(argv[2]); return 0; }
    check(argc==1,"invalid fixture command");
    Scratch tmp;
    exercise(tmp.dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
