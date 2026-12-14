#include "wf/sweeps.hpp"
#include "wf/arrays.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <zlib.h>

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

// Tiny six-member stored ZIP to exercise the same NPZ contract accepted
// by the resident solver, including a group spanning disjoint windows.
std::string little(std::uint64_t n,int bytes) {
    std::string out;
    for (int k=0;k<bytes;++k) {
        out+=static_cast<char>(n&255);
        n>>=8;
    }
    return out;
}
void archive(const Path& dir,bool absolute) {
    std::string local,central;
    auto add=[&](const std::string& key,const Array& member,bool integer) {
        auto filename=key+".npy";
        const auto tmp=dir/filename;
        save_array(tmp,member,integer ? "<i8" : "<f8");
        std::ifstream stream(tmp,std::ios::binary);
        std::string data(std::istreambuf_iterator<char>(stream),{});
        fs::remove(tmp);
        auto crc=crc32(0,reinterpret_cast<const Bytef*>(data.data()),static_cast<uInt>(data.size()));
        auto fields=little(20,2)+little(0,8)+little(crc,4)+little(data.size(),4)+little(data.size(),4)
                   +little(filename.size(),2)+little(0,2);
        central+=little(0x02014b50,4)+little(20,2)+fields+little(0,10)+little(local.size(),4)+filename;
        local+=little(0x04034b50,4)+fields+filename+data;
    };
    add("nodes",{{4,3},{0,0,1,29,29,15,12,9,7,28,28,28}},true);
    add("coefficients",{{4,3},{.25,.25,.5, .5,.5,0, .5,.5,-1, 1,-1,1}},false);
    add("shape_zyx",{{3},{2,3,5}},true);
    add("targets",{{4},{-1,3,2,1}},false);
    add("weights",{{4},{2,5,1.5,7}},false);
    add("groups",{{4},{6,6,-1,absolute ? -1. : 6.}},true);
    write(dir/"rows.npz",local+central+little(0x06054b50,4)+little(0,4)+little(6,2)+little(6,2)
                         +little(central.size(),4)+little(local.size(),4)+little(0,2));
}

void constrained(const Path& dir,int mode) {
    const auto file=fixture(dir,2);
    auto data=read_json(file).object();
    const auto add=[&](const std::string& key,const Array& array,const std::string& type="<f8") {
        const auto path=dir/(key+".npy");
        save_array(path,array,type);
        data[key]=Json(Json::Object{{"path",Json(path.filename().string())},{"sha256",Json(file_hash(path))}});
    };
    Array grid{{2,3,5},std::vector<double>(30)};
    for (std::size_t i=0;i<30;++i) grid.data[i]=(i%9)*.75+3;
    add("initial",grid);
    add("pairs",{{4,2},{0,29,17,14,19,1,0,0}},"<i8");
    data["pair_weight"]=parse_json("2.75");
    if (mode<3) {
        add("reference",grid);
        grid.data.assign(30,0);
        grid.data[29]=9;
        if (mode==0) {
            grid.data[1]=.1;
            grid.data[20]=1.25;
        }
        if (mode==1) add("reference_weight",{{},{.5}});
        else add("reference_weight",grid);
    }
    if (mode==0 || mode==3) {
        grid.data.assign(30,std::numeric_limits<double>::quiet_NaN());
        grid.data[29]=-2;
        grid.data[2]=2.5;
        add("fixed",grid);
    }
    if (mode==0 || mode==4 || mode==5) {
        archive(dir,mode==4);
        data["constraints"]=Json(std::string("rows.npz"));
    }
    write(file,Json(data).dump());
    data.erase("solver");
    const auto resident=read_recipe(Json(data),dir);
    const auto observed=observe(resident);
    const auto constraints=constraints_for(resident,observed.mask);
    RunOptions options;
    options.output=dir/"out";
    options.binary_sha256=std::string(64,'a');
    auto run=[&](){return parse_json(scroll_solve(file,options));};
    auto compare=[&](const Json& result,bool converged) {
        auto field=load_array(options.output/result.at("field").str());
        const auto checked=verify_field(observed,resident.geometry,field,resident.solver,constraints);
        check(checked.converged==converged && result.at("global_converged").boolean()==converged,
              "constrained convergence mismatch");
        check(checked.max_anchor_error==0 && result.at("max_anchor_error").number()==0,"anchor drift");
        check(result.at("implicit_gauge").boolean()==(mode==5),"incorrect automatic gauge");
        check(result.at("free_nodes").size_value()==(mode==5 ? 29 : mode==0 || mode==3 ? 28 : 30),
              "incorrect constrained free count");
        check(std::abs(checked.rhs_norm-result.at("rhs_norm").number())<1e-11,"wrong reduced RHS");
        check(std::abs(checked.residual-result.at("residual").number())<1e-11,"wrong residual");
        if (converged) {
            SolveOptions solver;
            solver.rtol=1e-12;
            auto oracle=solve(observed,resident.geometry,solver,constraints);
            check(oracle.converged,"resident oracle failure");
            for (std::size_t i=0;i<field.data.size();++i)
                check(std::abs(oracle.field.data[i]-field.data[i])<1e-5,"solution differs from resident");
        }
    };
    options.iterations=0;
    compare(run(),false);
    options.iterations=2;
    compare(run(),false);
    options.iterations.reset();
    auto result=run();
    compare(result,true);
    check(result.dump()==run().dump(),"reopening constrained solve changed it");
    if (mode==0) {
        options.output=dir/"continuous";
        check(result.dump()==run().dump(),"constrained restart changed field");
        write(dir/"fixed.npy","changed");
        reject(run);
    }
}

void fibres(const Path& dir) {
    fs::create_directory(dir);
    constexpr std::size_t count=32*16*16;
    Array scalar{{32,16,16},std::vector<double>(count,1)};
    Array gradient{{32,16,16,3},std::vector<double>(count*3)};
    Array channels{{2,32,16,16},std::vector<double>(count*2)};
    Array interleaved{{32,16,16,2},std::vector<double>(count*2)};
    // A z-directed fibre crosses the boundary between two Schwarz cores.
    for (std::size_t i=0;i<count;++i) {
        const auto x=i%16-6.5,y=i/16%16-6.5;
        channels.data[i]=interleaved.data[2*i]=std::exp(-(x*x+y*y)/10.);
        gradient.data[i*3+2]=.5;
    }
    save_array(dir/"g.npy",gradient);
    save_array(dir/"w.npy",scalar);
    save_array(dir/"valid.npy",scalar,"|b1");
    save_array(dir/"channels.npy",channels,"<f4");
    save_array(dir/"interleaved.npy",interleaved,"<f4");
    scalar.data[9*256+6*16+6]=0;
    save_array(dir/"observed.npy",scalar,"|b1");
    for (std::size_t i=0;i<count;++i) scalar.data[i]=i/256;
    save_array(dir/"prior.npy",scalar);
    save_array(dir/"lambda.npy",{{},{3}});
    scalar.data.assign(count,0);
    save_array(dir/"empty.npy",scalar,"|b1");
    auto data=parse_json(R"({"schema":"sprezzatura-native-v1","frame":"test/qual",
      "calibration":"spacing","sheet_step":1,"grid":{"origin_xyz":[1,2,3],
      "spacing_xyz":[1,1.5,2],"shape_zyx":[32,16,16]},
      "observations":{"target":"g.npy","weights":"w.npy","observed":"observed.npy"},
      "reference":"prior.npy","reference_weight":"lambda.npy"})").object();
    const auto file=dir/"grid.json";
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    auto run=[&]{return parse_json(scroll_solve(file,o));};
    auto configure=[&](const Json& spec) {
        data["fibres"]=spec;
        auto request=data;
        request["solver"]=parse_json(R"({"method":"schwarz","chunk":16,"rtol":1e-10})");
        write(file,Json(request).dump());
    };
    const auto compare=[&](const char* name,const Json& spec,bool active) {
        configure(spec);
        const auto resident=read_recipe(Json(data),dir);
        const auto obs=observe(resident);
        const auto rows=constraints_for(resident,obs.mask);
        check(rows.weights.data.empty()!=active,"unexpected supported Qual trace");
        SolveOptions solver;
        solver.rtol=1e-12;
        const auto reference=solve(obs,resident.geometry,solver,rows);
        check(reference.converged,"Qual oracle did not converge");
        o.output=dir/name;
        o.iterations=1;
        const auto early=run();
        check(early.at("windows").size_value()==2,"Qual window count");
        const auto current=load_array(o.output/early.at("field").str());
        const auto residual=verify_field(obs,resident.geometry,current,solver,rows);
        check(std::abs(early.at("residual").number()-residual.residual)<1e-9,"Qual residual mismatch");
        o.iterations.reset();
        const auto result=run();
        check(result.at("global_converged").boolean() && result.dump()==run().dump(),
              "Qual restart or convergence failure");
        const auto solved=load_array(o.output/result.at("field").str());
        for (std::size_t i=0;i<count;++i)
            check(std::abs(reference.field.data[i]-solved.data[i])<1e-7,"Qual field mismatch");
        return result.at("field_sha256").str();
    };
    const auto standard=parse_json(R"({"qual":"channels.npy"})");
    auto packed=parse_json(R"({"qual":"interleaved.npy","layout":"ZYX2","weight":2.5,
                               "downsample":2,"support":"valid.npy"})").object();
    const auto active=compare("supported",Json(packed),true);
    packed["support"]=Json(std::string("empty.npy"));
    check(active!=compare("masked",Json(packed),false),"Qual support ignored");
    fs::copy_file(dir/"valid.npy",dir/"empty.npy",fs::copy_options::overwrite_existing);
    reject(run);
    compare("default",standard,true);
    data.erase("reference");
    data.erase("reference_weight");
    configure(standard);
    o.output=dir/"gauge";
    o.iterations=0;
    check(run().at("implicit_gauge").boolean(),"Qual rows shifted the gauge");
    o.output=dir/"invalid";
    for (auto bad:{R"({"qual":"channels.npy","support":"w.npy"})",
                   R"({"qual":"channels.npy","weight":0})",R"({"qual":"channels.npy","downsample":3})",
                   R"({"qual":"channels.npy","layout":"ZYX2"})",R"({"qual":"channels.npy","layout":"xy"})"}) {
        configure(parse_json(bad));
        reject(run);
        check(!fs::exists(o.output),"created checkpoint with invalid Qual input");
    }
    data["constraints"]=Json(std::string("g.npy"));
    configure(standard);
    reject(run);
    data.erase("constraints");
    auto grid=data.at("grid").object();
    grid["shape_zyx"]=parse_json("[257,4,4]");
    data["grid"]=Json(grid);
    constexpr std::size_t n=257*4*4;
    save_array(dir/"oversize.npy",{{257,4,4,3},std::vector<double>(n*3)});
    save_array(dir/"ones.npy",{{257,4,4},std::vector<double>(n,1)});
    save_array(dir/"large.npy",{{2,257,4,4},std::vector<double>(n*2)});
    save_array(dir/"seen.npy",{{257,4,4},std::vector<double>(n,1)},"|b1");
    data["observations"]=parse_json(R"({"target":"oversize.npy","weights":"ones.npy","observed":"seen.npy"})");
    configure(parse_json(R"({"qual":"large.npy"})"));
    o.output=dir/"long-narrow";
    check(run().at("stencil_rows").size_value()==0,"unexpected fibre in long empty input");

    // Exceed the total node budget before decoding a single chunk.
    grid["shape_zyx"]=parse_json("[257,256,256]");
    data["grid"]=Json(grid);
    for (bool target:{false,true}) {
        const auto array=dir/(target?"big-target":"big-scalar");
        fs::create_directory(array);
        const std::string axis=target?",3":"";
        write(array/".zarray",R"({"zarr_format":2,"shape":[257,256,256)"+axis+
              R"(],"chunks":[16,16,16)"+axis+R"(],"dtype":"<f4","compressor":null,)"
              R"("fill_value":0,"order":"C","filters":null})");
    }
    data["observations"]=parse_json(R"({"target":"big-target","weights":"big-scalar","observed":"big-scalar"})");
    configure(parse_json(R"({"qual":"large.npy"})"));
    o.output=dir/"oversize";
    reject(run);
    check(!fs::exists(o.output),"oversized Qual map created checkpoint");
}

void malformed(const Path& dir) {
    const auto file=fixture(dir,1);
    auto data=read_json(file).object();
    RunOptions o;
    o.output=dir/"output";
    o.binary_sha256=std::string(64,'b');
    auto run=[&]{return parse_json(scroll_solve(file,o));};
    const auto path=dir/"pairs.npy";
    data["pairs"]=Json(std::string("pairs.npy"));
    write(file,Json(data).dump());
    save_array(path,{{1,2},{1,30}},"<i8");
    reject(run);
    fs::remove(path);
    save_array(path,{{1,2},{1,2}});
    o.output=dir/"float-pairs";
    reject(run);
    data.erase("pairs");
    data["reference"]=Json(std::string("w.npy"));
    write(file,Json(data).dump());
    o.output=dir/"missing-prior";
    reject(run);
    data["reference_weight"]=Json(std::string("negative.npy"));
    save_array(dir/"negative.npy",{{},{-1}});
    write(file,Json(data).dump());
    reject(run);
    data.erase("reference");
    data.erase("reference_weight");
    data["fixed"]=Json(std::string("w.npy"));
    write(file,Json(data).dump());
    o.output=dir/"all-fixed";
    auto all=run();
    check(all.at("free_nodes").size_value()==0 && all.at("global_converged").boolean() &&
          !all.at("implicit_gauge").boolean(),"fully fixed solution");
    data.erase("fixed");
    data["initial"]=Json(std::string("warm.npy"));
    Array warm{{2,3,5},std::vector<double>(30,1)};
    warm.data[19]=2;
    save_array(dir/"warm.npy",warm);
    write(file,Json(data).dump());
    o.output=dir/"warm";
    o.iterations=0;
    auto first=run();
    check(first.at("relative").is_null() && !first.at("global_converged").boolean(),"zero RHS warm start");
    o.iterations=1;
    check(run().at("residual").number()==0,"exact homogeneous solution");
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
    for (int i=0;i<6;++i) constrained(tmp.dir/("constraints-"+std::to_string(i)),i);
    fibres(tmp.dir/"qual");
    malformed(tmp.dir/"invalid");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
