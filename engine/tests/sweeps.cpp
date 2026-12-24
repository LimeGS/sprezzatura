#include "wf/sweeps.hpp"
#include "../src/workflow/prepare_detail.hpp"
#include "../src/workflow/cuda_field.hpp"
#include "../src/workflow/row_replay.hpp"
#include "../src/solvers/field_replay_cuda.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/observations.hpp"
#include "wf/pipeline.hpp"
#include "wf/prepare_grid.hpp"
#include "wf/render.hpp"
#include "wf/stream_verify.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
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
void capacity_archive(const Path& dir);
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
    capacity_archive(dir);
    write(dir/"grid.json",R"({"schema":"sprezzatura-native-v1","frame":"test/large",
      "constraints":"rows.npz",
      "calibration":"unit spacing","sheet_step":1,"grid":{"origin_xyz":[0,0,0],
      "spacing_xyz":[1,1,1],"shape_zyx":[192,192,192]},
      "observations":{"target":"target.npy","weights":"weights.npy","observed":"observed.npy"},
      "solver":{"method":"schwarz","chunk":32,"local_rtol":1e-12,"maxiter":3,"rtol":1e-8}})");
}

// An exact Z ramp lets us verify both unknown field values and the
// absolute height of every surface vertex near opposite ends of the scan.
void multi_capacity(const Path& dir) {
    check(fs::create_directory(dir),"choose a new volume fixture directory");
    constexpr std::size_t n=8192*16*48;
    {
        Array g{{8192,16,48,3},std::vector<double>(n*3)};
        for (std::size_t i=0;i<n;++i) g.data[3*i+2]=1;
        save_array(dir/"target.npy",g);
    }
    Array a{{8192,16,48},std::vector<double>(n,1)};
    save_array(dir/"weights.npy",a);
    save_array(dir/"observed.npy",a,"|b1");
    for (std::size_t i=0;i<n;++i) a.data[i]=i/(16*48);
    save_array(dir/"initial.npy",a);
    write(dir/"grid.json",R"({"schema":"sprezzatura-native-v1","frame":"test/multiple",
      "calibration":"unit spacing","sheet_step":1,"grid":{"origin_xyz":[0,0,0],
      "spacing_xyz":[1,1,1],"shape_zyx":[8192,16,48]},"initial":"initial.npy",
      "observations":{"target":"target.npy","weights":"weights.npy","observed":"observed.npy"},
      "solver":{"method":"schwarz","chunk":32,"local_rtol":1e-12,"maxiter":3,"rtol":1e-8}})");
    write(dir/"volume.json",R"({"schema":"sprezzatura-volume-v1","source":"grid.json","ct":"initial.npy",
      "surface":{"slab_cells":16,"levels":[123.25,8000.75],"pitch_um":1,"offsets_um":[-1,0,1]}})");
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

// Six-member stored or deflated ZIP to exercise the same NPZ contract accepted
// by the resident solver, including a group spanning disjoint windows.
std::string little(std::uint64_t n,int bytes) {
    std::string out;
    for (int k=0;k<bytes;++k) {
        out+=static_cast<char>(n&255);
        n>>=8;
    }
    return out;
}
template<class F> void archive_file(const Path& dir,bool compressed,F members) {
    std::string local,central;
    std::size_t count=0;
    auto add=[&](const std::string& key,const Array& member,bool integer) {
        ++count;
        auto filename=key+".npy";
        const auto tmp=dir/("member-"+filename);
        save_array(tmp,member,integer ? "<i8" : "<f8");
        std::ifstream stream(tmp,std::ios::binary);
        std::string data(std::istreambuf_iterator<char>(stream),{});
        fs::remove(tmp);
        auto crc=crc32(0,reinterpret_cast<const Bytef*>(data.data()),static_cast<uInt>(data.size()));
        const auto original=data.size();
        if (compressed) {
            std::string payload(compressBound(original),0);
            uLongf bytes=payload.size();
            check(compress2(reinterpret_cast<Bytef*>(payload.data()),&bytes,
                            reinterpret_cast<const Bytef*>(data.data()),original,1)==Z_OK,"deflate fixture");
            data=payload.substr(2,bytes-6); // ZIP stores raw DEFLATE without zlib header and Adler checksum.
        }
        auto fields=little(20,2)+little(0,2)+little(compressed?8:0,2)+little(0,4)
                   +little(crc,4)+little(data.size(),4)+little(original,4)
                   +little(filename.size(),2)+little(0,2);
        central+=little(0x02014b50,4)+little(20,2)+fields+little(0,10)+little(local.size(),4)+filename;
        local+=little(0x04034b50,4)+fields+filename+data;
    };
    members(add);
    write(dir/"rows.npz",local+central+little(0x06054b50,4)+little(0,4)+little(count,2)+little(count,2)
                         +little(central.size(),4)+little(local.size(),4)+little(0,2));
}

// A pair difference in each row uses two of 16 slots. Each page touches
// one small region, disjoint from the analytic cube. The two slot tables
// alone require 128 MiB after decoding. Both scalar shapes are intentional.
void capacity_archive(const Path& dir) {
    archive_file(dir,true,[](auto add) {
        constexpr std::size_t n=524288,width=16;
        Array a{{n,width},std::vector<double>(n*width)};
        for (std::size_t i=0;i<n;++i) {
            const auto k=i/4096;
            const auto node=((16+k/30*32)*192+16+k/5%6*32)*192+16+k%5*32;
            a.data[i*width]=node;
            a.data[i*width+1]=node+1;
        }
        add("nodes",a,true);
        for (std::size_t i=0;i<n;++i) {
            a.data[i*width]=1;
            a.data[i*width+1]=-1;
        }
        add("coefficients",a,false);
        add("shape_zyx",{{3},{192,192,192}},true);
        add("weights",{{},{1}},false);
        add("targets",{{1},{0}},false);
        add("groups",{{n},std::vector<double>(n,-1)},true);
    });
}

void archive(const Path& dir,bool absolute) {
    archive_file(dir,false,[&](auto add) {
        add("nodes",{{4,3},{0,0,1,29,29,15,12,9,7,28,28,28}},true);
        add("coefficients",{{4,3},{.25,.25,.5, .5,.5,0, .5,.5,-1, 1,-1,1}},false);
        add("shape_zyx",{{3},{2,3,5}},true);
        add("targets",{{4},{-1,3,2,1}},false);
        add("weights",{{4},{2,5,1.5,7}},false);
        add("groups",{{4},{6,6,-1,absolute ? -1. : 6.}},true);
    });
}

// Inspect during a sweep, before RAII cleanup. A hard stop here must not
// strand the expanded NPZ or generated fibre pages beside the workspace.
bool check_scratch(const Path& dir) {
    for (const auto& entry:fs::directory_iterator(dir)) {
        const auto name=entry.path().filename().string();
        check(!name.starts_with(".constraints-") && !name.starts_with("sweep-"),
              "named stencil scratch would survive a hard stop");
    }
    return false;
}

void paged_archive(const Path& dir,double last,double last_node,bool csr=false) {
    archive_file(dir,true,[&](auto add) {
        constexpr std::size_t n=8193;
        if (csr) {
            // The middle page consists entirely of empty rows.
            Array offsets{{n+1},std::vector<double>(n+1,1)};
            offsets.data.front()=0;
            offsets.data.back()=2;
            add("indptr_v1",offsets,true);
            add("nodes",{{2},{0,last_node}},true);
            add("coefficients",{{2},{1,last}},false);
        } else {
            Array table{{n,2},std::vector<double>(2*n)};
            table.data[2*n-2]=last_node;
            add("nodes",table,true);
            table.data[0]=1;
            table.data[2*n-2]=last;
            add("coefficients",table,false);
        }
        add("shape_zyx",{{3},{2,3,5}},true);
        Array vector{{n},std::vector<double>(n)};
        vector.data.back()=3;
        add("targets",vector,false);
        add("weights",{{},{2}},false);
        // The only multirow group spans the first and last pages.
        // Singleton labels exercise the bounded gauge range fallback.
        for (std::size_t i=0;i<n;++i) vector.data[i]=i;
        vector.data.back()=0;
        add("groups",vector,true);
    });
}

void recovery_fixture(const Path& dir) {
    auto data=read_json(fixture(dir)).object();
    paged_archive(dir,1,29);
    data["constraints"]=Json(std::string("rows.npz"));
    auto solver=data.at("solver").object();
    solver["spill_rows"]=parse_json("true");
    data["solver"]=Json(solver);
    write(dir/"paged.json",Json(data).dump());
}

void paged(const Path& dir) {
    const auto config=fixture(dir,2);
    auto data=read_json(config).object();
    data["constraints"]=Json(std::string("rows.npz"));
    write(config,Json(data).dump());
    data.erase("solver");
    const auto path=dir/"rows.npz";
    const auto generate=[&](double last,double last_node) { paged_archive(dir,last,last_node); };
    RunOptions options;
    options.binary_sha256=std::string(64,'a');
    options.output=dir/"sweep";
    options.iterations=1;
    options.stop=[&]{return check_scratch(dir);};
    auto run=[&](){return parse_json(scroll_solve(config,options));};
    generate(1,30);
    reject(run);
    generate(std::nextafter(1.,2.),29);
    reject(run);
    generate(1,29);
    {
        std::fstream file(path,std::ios::binary|std::ios::in|std::ios::out);
        file.seekg(48);
        const auto original=file.get();
        check(original!=EOF,"missing DEFLATE data");
        file.seekp(48);
        file.put(static_cast<char>(original^1));
    }
    reject(run);
    check(!fs::exists(options.output),"invalid rows left a workspace");
    for (double last:{1.,2.}) {
        generate(last,29);
        options.output=dir/(last==1?"relative":"absolute");
        const auto r=read_recipe(Json(data),dir);
        const auto observed=observe(r);
        const auto c=constraints_for(r,observed.mask);
        const auto result=run();
        check(result.at("implicit_gauge").boolean()==(last==1),"cross-page gauge mismatch");
        check(result.at("stencil_rows").size_value()==8193,"paged row count mismatch");
        const auto field=load_array(options.output/result.at("field").str());
        const auto reference=verify_field(observed,r.geometry,field,r.solver,c);
        check(std::abs(result.at("residual").number()-reference.residual)<1e-11 &&
              std::abs(result.at("rhs_norm").number()-reference.rhs_norm)<1e-11,
              "cross-page restriction differs from resident");
        check(result.dump()==run().dump(),"paged restart differs");
        const auto solution=solve(observed,r.geometry,r.solver,c);
        check(solution.converged,"paged oracle did not converge");
        const auto prep=options.output/"prepare/data",saved=options.output/"field/data";
        fs::create_directories(prep);
        fs::create_directories(saved);
        save_array(prep/"target.npy",observed.target);
        save_array(prep/"weights.npy",observed.weights);
        save_array(prep/"observed.npy",observed.mask,"|b1");
        save_array(saved/"observed.npy",observed.mask,"|b1");
        save_array(saved/"field.npy",solution.field);
        auto streamed=r;
        streamed.resources.spill_rows=true;
        const auto audit=parse_json(verify_streamed(streamed,options.output,1));
        check(audit.at("paged_windows").size_value()==audit.at("windows").size_value(),
              "grouped verification ignored spill_rows");
        check(audit.at("implicit_gauge").boolean()==(last==1) &&
              std::abs(audit.at("rhs_norm").number()-reference.rhs_norm)<1e-11,
              "streamed audit differs from resident");
        paged_archive(dir,last,29,true);
        const auto compressed=read_recipe(Json(data),dir);
        const auto sparse=solve(observed,r.geometry,r.solver,constraints_for(compressed,observed.mask));
        check(sparse.converged && sparse.field.data==solution.field.data,"resident CSR changed the solution");
        const auto saved_output=options.output;
        options.output+="-csr";
        const auto csr=run();
        for (const auto* key:{"implicit_gauge","stencil_rows","residual","rhs_norm","field_sha256","global_converged"})
            check(csr.at(key).dump()==result.at(key).dump(),"paged CSR changed the sweep");
        check(csr.dump()==run().dump(),"paged CSR restart differs");
        options.output=saved_output;
        auto sparse_audit=compressed;
        sparse_audit.resources.spill_rows=true;
        const auto verified=parse_json(verify_streamed(sparse_audit,options.output,1));
        for (const auto* key:{"implicit_gauge","rhs_norm","residual","global_converged"})
            check(verified.at(key).dump()==audit.at(key).dump(),"paged CSR changed verification");
    }
    // FP64 resolves this group offset. The FP32 gauge envelope cannot.
    generate(1.+1e-10,29);
    auto fp32=read_recipe(Json(data),dir);
    fp32.solver.dtype="float32";
    bool rejected=false;
    try { (void)verify_streamed(fp32,options.output,1); }
    catch (const std::exception& e) {
        rejected=std::string(e.what()).find("absolute constraint gauge")!=std::string::npos;
    }
    check(rejected,"streamed verification ignored FP32 gauge ambiguity");

    // The slot order loses half a unit, whereas sorted CSR columns yield
    // 22.5. Only the latter is above the binary64 summation envelope.
    fs::remove(path);
    archive_file(dir,true,[](auto add) {
        add("nodes",{{1,3},{0,2,1}},true);
        add("coefficients",{{1,3},{1e16,22.5,-1e16}},false);
        add("shape_zyx",{{3},{2,3,5}},true);
        add("targets",{{},{0}},false);
        add("weights",{{},{1}},false);
        add("groups",{{1},{-1}},true);
    });
    options.output=dir/"order";
    options.iterations=0;
    check(!run().at("implicit_gauge").boolean(),"unsorted stencil changed gauge");
    for (const auto& item:fs::directory_iterator(dir))
        check(!item.path().filename().string().starts_with(".constraints-"),"retained constraint scratch");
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
    {
        auto d=read_json(file).object();
        auto solver=d.at("solver").object();
        solver["spill_rows"]=Json(true);
        d["solver"]=Json(solver);
        write(file,Json(d).dump());
        auto expected=load_array(options.output/result.at("field").str());
        options.output=dir/"replay";
        options.iterations=2;
        auto paused=run();
        compare(paused,false);
        options.iterations.reset();
        int calls=0;
        options.stop=[&]{return ++calls==4;};
        check(run().dump()==paused.dump() && !fs::exists(options.output/"sweep-3"),
              "published incomplete replay");
        options.stop={};
        auto paged=run();
        compare(paged,true);
        check(load_array(options.output/paged.at("field").str()).data==expected.data &&
              paged.at("residual").number()==result.at("residual").number() &&
              paged.at("rhs_norm").number()==result.at("rhs_norm").number() &&
              paged.at("sweeps").size_value()==result.at("sweeps").size_value() &&
              paged.dump()==run().dump(),"replay changed multiplicative sweep");
        d=read_json(file).object();
        solver.erase("spill_rows");
        d["solver"]=Json(solver);
        write(file,Json(d).dump());
    }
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
    o.stop=[&]{return check_scratch(dir);};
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
        const auto prep=o.output/"prepare/data",saved=o.output/"field/data";
        fs::create_directories(prep);
        fs::create_directories(saved);
        save_array(prep/"target.npy",obs.target);
        save_array(prep/"weights.npy",obs.weights);
        save_array(prep/"observed.npy",obs.mask,"|b1");
        save_array(saved/"observed.npy",obs.mask,"|b1");
        save_array(saved/"field.npy",solved);
        const auto audit=parse_json(verify_streamed(resident,o.output,16));
        check(audit.at("paged_windows").size_value()==2 &&
              audit.at("rhs_norm").number()==result.at("rhs_norm").number() &&
              audit.at("residual").number()==result.at("residual").number(),
              "streamed Qual differs from sweep verification");
        if (active) {
            auto mixed=resident;
            mixed.map_shape=mixed.shape;
            reject([&]{(void)verify_streamed(mixed,o.output,16);});
            auto cropped=resident;
            cropped.qual.lo={0,0,0,0};
            cropped.qual.hi=channels.shape;
            reject([&]{(void)verify_streamed(cropped,o.output,16);});
            if (resident.qual_support) {
                auto member=resident;
                member.qual_support.key="unused";
                reject([&]{(void)verify_streamed(member,o.output,16);});
            }
            auto request=read_json(file).object();
            auto replay=request.at("solver").object();
            replay["spill_rows"]=Json(true);
            request["solver"]=Json(replay);
            write(file,Json(request).dump());
            o.output=dir/(std::string(name)+"-replay");
            auto paged=run();
            check(paged.at("field_sha256").str()==result.at("field_sha256").str() &&
                  paged.at("residual").number()==result.at("residual").number(),"Qual row replay");
        }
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

    // The larger grid is valid for disk tracing. The probability shape differs.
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
    check(!fs::exists(o.output),"mismatched Qual map created checkpoint");
}

// A dense table exceeds the former 65,536-row cap in a tiny window.
// The same exact dyadic penalty appears as a single row in the oracle.
void row_replay(const Path& dir,std::size_t n,bool capacity=false) {
    const auto file=fixture(dir);
    auto data=read_json(file).object();
    {
        Array pairs{{n,2},std::vector<double>(2*n)};
        for (std::size_t i=0;i<n;++i) {
            pairs.data[2*i]=i%15;
            pairs.data[2*i+1]=15+(i*7)%15;
        }
        save_array(dir/"pairs.npy",pairs,"<i8");
    }
    data["pairs"]=Json(std::string("pairs.npy"));
    data["pair_weight"]=parse_json("0.000123");
    data["reference"]=Json(std::string("w.npy"));
    data["reference_weight"]=Json(std::string("w.npy"));
    auto run=[&](bool spill) {
        auto solver=data.at("solver").object();
        solver["spill_rows"]=Json(spill);
        solver["chunk"]=parse_json("5");
        data["solver"]=Json(solver);
        write(file,Json(data).dump());
        RunOptions options;
        options.binary_sha256=std::string(64,'f');
        options.output=dir/(spill?"paged":"resident");
        auto report=parse_json(scroll_solve(file,options));
        check(report.at("global_converged").boolean() && report.at("sweeps").size_value()==1 &&
              report.at("pair_rows").size_value()==n,"row replay failed to converge");
        return std::make_pair(load_array(options.output/report.at("field").str()).data,
                              report.at("residual").number());
    };
    auto actual=run(true);
    if (!capacity) check(actual==run(false),"paged PCG differs from resident field or residual");
    // verify --chunk can be requested even when the original recipe did
    // not opt into a paged solver. Replaying must also bound dense crops.
    data.erase("solver");
    const auto recipe=read_recipe(Json(data),dir);
    const auto prep=dir/"prepare/data",saved=dir/"field/data";
    fs::create_directories(prep);
    fs::create_directories(saved);
    fs::copy_file(dir/"g.npy",prep/"target.npy");
    fs::copy_file(dir/"w.npy",prep/"weights.npy");
    fs::copy_file(dir/"m.npy",prep/"observed.npy");
    fs::copy_file(dir/"m.npy",saved/"observed.npy");
    save_array(saved/"field.npy",{{2,3,5},actual.first});
    const auto audit=parse_json(verify_streamed(recipe,dir,5));
    check(audit.at("paged_windows").size_value()==1 &&
          audit.at("residual").number()==actual.second,"dense pair audit differs from solver");
}

void cancellation_across_pages(const Path& dir) {
    const wf::Vector values{0x1p53,1,-0x1p53};
    const std::vector<wf::Row> rows(3,wf::Row{1,0,{{0,1}}});
    check(wf::ConsensusOperator(1,rows).adjoint(values)==wf::Vector{1},"lost resident adjoint term");
    disk::RowReplay replay(dir,1);
    disk::RowPage first{{0,1,2},{0,0},{1,1},{1,1},{values[0],values[1]},{0,0},{-1,-1}};
    disk::RowPage last{{0,1},{0},{1},{1},{values[2]},{0},{-1}};
    replay.append(first);
    replay.append(last);
    check(replay.rhs(false)==wf::Vector{1},"lost adjoint correction across pages");
}

// Three visits per label span several disk pages. Shared columns and an
// empty exterior row test the rank-one diagonal and both target vectors.
void grouped_replay(const Path& dir) {
    using namespace wf;
    constexpr std::size_t n=18,labels=4103;
    Vector x(n);
    for (std::size_t i=0;i<n;++i) x[i]=.3*(i+1);
    disk::RowReplay paged(dir,n);
    disk::RowPage page;
    std::vector<Row> rows;
    std::vector<std::int64_t> ids;
    for (std::size_t i=0;i<3*labels;++i) {
        const auto label=i%labels;
        const double weight=label ? .3*(1+i%5) : 0;
        auto& row=rows.emplace_back(Row{weight,.7*(i%9),{}});
        ids.push_back(label);
        for (std::size_t j=0;i%19 && j<n;++j) {
            const double c=(j%2 ? -.3 : .4)*(i%7+1);
            row.terms.push_back({j,c});
            page.columns.push_back(j);
            page.coefficients.push_back(c);
        }
        page.starts.push_back(page.columns.size());
        page.weights.push_back(weight);
        page.groups.push_back(label);
        page.current.push_back(row.target);
        page.rhs.push_back(-.17*(i%11));
        if (page.weights.size()==4096 || page.columns.size()>=65536) paged.append(page);
    }
    paged.append(page);
    const ConsensusOperator reference(n,rows,ids);
    const detail::ReplaySource source{paged,n};
    const detail::PluginReplay bridge(&source,detail::ReplaySource::visit,n);
    check(bridge.anchor() && bridge.diagonal()==reference.diagonal() &&
          bridge.rhs(false)==reference.rhs() && bridge.matvec(x)==reference.matvec(x),
          "grouped replay disagrees with resident operator");
    for (std::size_t i=0;i<rows.size();++i) rows[i].target=-.17*(i%11);
    check(paged.rhs(true)==ConsensusOperator(n,rows,ids).rhs(),"grouped fixed RHS changed");
    reject([&]{ (void)bridge.rhs(true); });
    reject([&]{ (void)detail::PluginReplay(&source,detail::ReplaySource::visit,n+1).diagonal(); });
    reject([&]{ (void)detail::PluginReplay(&source,nullptr,n); });
}

// One group spans all pages. Half its rows are exterior-only, so the
// expected scalar diagonal is n/2 - (n/2)^2/n and the mean target is one.
void group_capacity(const Path& dir) {
    constexpr std::size_t n=524288;
    disk::RowReplay replay(dir,1);
    disk::RowPage page;
    for (std::size_t i=0;i<n;++i) {
        if (i<n/2) {
            page.columns.push_back(0);
            page.coefficients.push_back(1);
        }
        page.starts.push_back(page.columns.size());
        page.weights.push_back(1);
        page.current.push_back(i<n/2 ? 2 : 0);
        page.rhs.push_back(i<n/2 ? 0 : 2);
        page.groups.push_back(0);
        if (page.weights.size()==4096) replay.append(page);
    }
    replay.append(page);
    check(replay.anchor() && replay.diagonal()==wf::Vector{n/4.} &&
          replay.matvec(wf::Vector{4})==wf::Vector{double(n)} &&
          replay.rhs(false)==wf::Vector{n/2.} && replay.rhs(true)==wf::Vector{-double(n)/2},
          "lost wide consensus group");
}

void preconditioned(const Path& dir) {
    const auto config=fixture(dir,2);
    archive(dir,false);
    auto data=read_json(config).object();
    data["constraints"]=Json(std::string("rows.npz"));
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    auto run=[&](std::string name,std::string policy,bool spill,int chunk) {
        auto solver=data.at("solver").object();
        solver["preconditioner"]=Json(policy);
        solver["spill_rows"]=Json(spill);
        solver["chunk"]=parse_json(std::to_string(chunk));
        data["solver"]=Json(solver);
        write(config,Json(data).dump());
        o.output=dir/name;
        auto advance=[&]{return parse_json(scroll_solve(config,o));};
        o.iterations=0;
        check(!advance().at("global_converged").boolean(),"trivial preconditioner test");
        o.iterations.reset();
        auto result=advance();
        check(result.at("preconditioner").str()==policy && result.at("global_converged").boolean() &&
              advance().dump()==result.dump(),"local preconditioner replay mismatch");
        return result;
    };
    for (const std::string policy:{"amg","spectral"}) {
        const auto chunk=policy=="amg" ? 2 : 5;
        const auto resident=run(policy,policy,false,chunk);
        const auto paged=run(policy+"-paged",policy,true,chunk);
        check(resident.at("field_sha256").str()==paged.at("field_sha256").str() &&
              resident.at("residual").number()==paged.at("residual").number() &&
              resident.at("sweeps").size_value()==paged.at("sweeps").size_value(),
              "paging changed preconditioned solve");
    }
    reject([&]{run("partial-face","spectral",true,2);});
    check(fs::exists(o.output/"sweep-0") && !fs::exists(o.output/"sweep-1"),
          "invalid spectral mask advanced checkpoint");
    reject([&]{run("invalid","unknown",true,2);});
    check(!fs::exists(o.output),"unknown preconditioner created a checkpoint");
}

// Invoked on real devices only. Force nonlocal, centered rows so a plugin
// that drops the callback or its shifted targets cannot pass the comparison.
void cuda_replay(const Path& dir,int devices) {
    const auto config=fixture(dir,2);
    archive(dir,false);
    auto data=read_json(config).object();
    data["constraints"]=Json(std::string("rows.npz"));
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    auto run=[&](std::string name,const std::string& device,bool spill,bool resume) {
        auto solver=data.at("solver").object();
        solver["device"]=parse_json(device);
        solver["spill_rows"]=Json(spill);
        data["solver"]=Json(solver);
        write(config,Json(data).dump());
        o.output=dir/name;
        auto advance=[&]{return parse_json(scroll_solve(config,o));};
        if (resume) {
            o.iterations=1;
            check(!advance().at("global_converged").boolean(),"trivial grouped GPU test");
        }
        o.iterations=3;
        const auto result=advance();
        check(result.at("sweeps").size_value()==3 && result.dump()==advance().dump(),
              "CUDA replay restart mismatch");
        if (name!="cpu" && spill) {
            check(result.at("row_operator").str()=="host-paged-fp64" &&
                  result.at("schedule").str()=="zyx" && result.at("stencil_rows").size_value()==4,
                  "missing CUDA replay identity");
            std::cout<<result.dump()<<'\n';
        }
        return load_array(o.output/result.at("field").str()).data;
    };
    const auto cpu=run("cpu",R"("cpu")",false,false);
    for (int count=1;count<=devices;++count) {
        const std::string d=count==1 ? R"("cuda:0")" : R"(["cuda:0","cuda:1"])";
        const auto tag=std::to_string(count);
        const auto resident=run("resident"+tag,d,false,false);
        const auto paged=run("paged"+tag,d,true,true);
        check(paged==run("continuous"+tag,d,true,false),"paged GPU checkpoint altered solve");
        for (std::size_t i=0;i<cpu.size();++i)
            check(std::abs(cpu[i]-paged[i])<=1e-9 && std::abs(resident[i]-paged[i])<=1e-9,
                  "paged GPU field differs from resident reference");
    }
}

void dense_pairs(const Path& dir) {
    const auto file=fixture(dir,1);
    auto data=read_json(file).object();
    Array initial{{2,3,5},std::vector<double>(30)};
    initial.data[1]=1;
    save_array(dir/"start.npy",initial);
    data["initial"]=Json(std::string("start.npy"));
    RunOptions o;
    o.iterations=0;
    o.binary_sha256=std::string(64,'e');
    auto run=[&](std::size_t n) {
        Array pairs{{n,2},std::vector<double>(2*n)};
        for (std::size_t i=0;i<n;++i) {
            pairs.data[2*i+i%2]=1;
            pairs.data[2*i+1-i%2]=4;
        }
        const auto path=std::to_string(n)+".npy";
        save_array(dir/path,pairs,"<i8");
        data["pairs"]=Json(path);
        data["pair_weight"]=parse_json(std::to_string(131072/n));
        write(file,Json(data).dump());
        o.output=dir/std::to_string(n);
        const auto report=parse_json(scroll_solve(file,o));
        check(report.at("pair_rows").size_value()==n,"pair table truncated");
        return report.at("residual").number();
    };
    const double expected=run(1);
    check(expected>131072 && run(131072)==expected,"lost dense pair contributions");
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

// Manufacture an exact non-planar solution, without using a solver to
// generate its reference. The six-neighbour Laplacian L includes only
// physical edges. For affine gradient a and perturbation d, prior u*+Ld/4
// makes (L+4I)u* the RHS. No periodic wrap or homogeneous outer faces.
struct ReplayGrid {
    static constexpr std::size_t nz=35, ny=63, nx=95, n=nz*ny*nx;
    using Values=std::vector<double>;
    Values exact=Values(n);
    const std::string binary_hash;
    double rhs_norm=0;

    static double laplacian(const Values& v,std::size_t i) {
        double value=0;
        auto axis=[&](std::size_t coordinate,std::size_t end,std::size_t stride) {
            if (coordinate) value+=v[i]-v[i-stride];
            if (coordinate+1<end) value+=v[i]-v[i+stride];
        };
        axis(i%nx,nx,1);
        axis((i/nx)%ny,ny,nx);
        axis(i/(nx*ny),nz,nx*ny);
        return value;
    }

    ReplayGrid(const Path& dir,const Path& binary):binary_hash(file_hash(binary)) {
        Array gradient{{nz,ny,nx,3},Values(3*n)},prior{{nz,ny,nx},Values(n)};
        Array fixed{{nz,ny,nx},Values(n,NAN)},weight{{nz,ny,nx},Values(n,1)};
        Values delta(n);
        for (std::size_t i=0;i<n;++i) {
            const auto x=i%nx,y=(i/nx)%ny,z=i/(nx*ny);
            delta[i]=double((x*y+3*z)%13)/64;
            exact[i]=1+(x+2.*y-3.*z)/128+delta[i];
            gradient.data[3*i]=1./128;
            gradient.data[3*i+1]=2./128;
            gradient.data[3*i+2]=-3./128;
        }
        fixed.data[0]=exact[0];
        fixed.data[n-1]=exact.back();
        for (std::size_t i=0;i<n;++i) prior.data[i]=exact[i]+laplacian(delta,i)/4;
        save_array(dir/"g.npy",gradient);
        save_array(dir/"w.npy",weight);
        save_array(dir/"m.npy",weight,"|b1");
        save_array(dir/"prior.npy",prior);
        save_array(dir/"anchors.npy",fixed);
        save_array(dir/"penalty.npy",Array{{},{4}});
        auto free=exact;
        free.front()=free.back()=0;
        for (std::size_t i=1;i+1<n;++i) {
            const auto b=laplacian(free,i)+4*free[i];
            rhs_norm+=b*b;
        }
        rhs_norm=std::sqrt(rhs_norm);
    }

    struct Measurement {
        Values field;
        std::vector<std::string> trajectory;
    };

    Measurement run(const Path& dir,const std::string& name,const std::string& settings,
                    const Measurement* cpu=nullptr,const Measurement* repeat=nullptr,bool resume=false) const {
        const auto config=dir/(name+".json");
        write(config,R"({"schema":"sprezzatura-native-v1","frame":"test/device",
          "sheet_step":1,"calibration":"analytic","grid":{"origin_xyz":[0,0,0],
          "spacing_xyz":[1,1,1],"shape_zyx":[35,63,95]},
          "observations":{"target":"g.npy","weights":"w.npy","observed":"m.npy"},
          "fixed":"anchors.npy","reference":"prior.npy","reference_weight":"penalty.npy",
          "solver":{"method":"schwarz","chunk":32,"local_rtol":1e-12,"rtol":1e-11,
          "maxiter":24,)"+settings+"}}");
        RunOptions op;
        op.output=dir/name;
        op.binary_sha256=binary_hash;
        if (resume) {
            op.iterations=1;
            const auto paused=parse_json(scroll_solve(config,op));
            check(!paused.at("global_converged").boolean(),"expected paused sweep");
            op.iterations.reset();
            if (!paused.has("preconditioner")) {
                const auto* mode=std::getenv("WF_CUDA_PCG_GRAPH");
                const std::string saved=mode ? mode : "0";
                check(paused.at("cuda_graph").boolean()==(saved=="1"),"wrong graph profile");
                check(!setenv("WF_CUDA_PCG_GRAPH",saved=="1" ? "0" : "1",1),"set graph mode");
                bool rejected=false;
                try { scroll_solve(config,op); }
                catch (const std::exception& e) {
                    rejected=std::string_view(e.what()).find("changed inputs or executable")!=std::string_view::npos;
                }
                check(rejected && !fs::exists(op.output/"sweep-2"),"changed graph profile accepted");
                check(!(mode ? setenv("WF_CUDA_PCG_GRAPH",saved.c_str(),1) : unsetenv("WF_CUDA_PCG_GRAPH")),
                      "restore graph mode");
            }
        }
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        const auto result=parse_json(scroll_solve(config,op));
        const auto seconds=std::chrono::duration<double>(Clock::now()-start).count();
        const auto count=result.at("sweeps").size_value();
        check(seconds>0 && count>1 && result.at("global_converged").boolean() &&
              result.at("windows").size_value()==12 && result.at("free_nodes").size_value()==n-2 &&
              result.at("relative").number()<=1e-11,"invalid benchmark convergence");
        check(result.dump()==parse_json(scroll_solve(config,op)).dump(),"benchmark reopen differs");
        auto output=load_array(op.output/result.at("field").str());
        check(output.shape==std::vector<std::size_t>{nz,ny,nx} && output.data.size()==n,
              "benchmark field shape");
        Measurement measurement{std::move(output.data),{}};
        for (std::size_t i=0;i<=count;++i)
            measurement.trajectory.push_back(file_hash(op.output/("sweep-"+std::to_string(i))/"field.npy"));
        check(measurement.trajectory.back()==result.at("field_sha256").str(),"invalid final digest");
        if (repeat) check(measurement.trajectory==repeat->trajectory,"device trajectory mismatch");
        const auto& field=measurement.field;
        check(field.front()==exact.front() && field.back()==exact.back(),"anchor mismatch");
        Values error(n);
        double maximum=0,cpu_delta=0;
        for (std::size_t i=0;i<n;++i) {
            check(std::isfinite(field[i]),"nonfinite benchmark field");
            error[i]=field[i]-exact[i];
            maximum=std::max(maximum,std::abs(error[i]));
            if (cpu) cpu_delta=std::max(cpu_delta,std::abs(field[i]-cpu->field[i]));
        }
        double squared=0;
        for (std::size_t i=1;i+1<n;++i) {
            const auto r=laplacian(error,i)+4*error[i];
            squared+=r*r;
        }
        const double residual=std::sqrt(squared);
        check(maximum<=1e-8 && cpu_delta<=1e-8,"field differs from CPU or analytic solution");
        check(std::abs(rhs_norm-result.at("rhs_norm").number())<=1e-12*rhs_norm &&
              residual<=1e-11*rhs_norm &&
              std::abs(residual-result.at("residual").number())<1e-10,"fresh residual mismatch");
        if (resume) return measurement;
        Json::List hashes;
        for (const auto& digest:measurement.trajectory) hashes.emplace_back(digest);
        std::cout<<std::setprecision(17)<<R"({"profile":)"<<quote_json(name)
                 <<R"(,"trajectory_sha256":)"<<Json(std::move(hashes)).dump()
                 <<R"(,"nodes":)"<<n<<R"(,"seconds":)"<<seconds
                 <<R"(,"nodes_updated_per_second":)"<<(n-2)*count/seconds
                 <<R"(,"max_abs_exact":)"<<maximum<<R"(,"max_abs_cpu":)"<<cpu_delta
                 <<R"(,"fresh_residual":)"<<residual<<R"(,"receipt":)"<<result.dump()<<"}\n";
        return measurement;
    }
};

void benchmark_devices(const Path& dir,int devices,const Path& executable) {
    ReplayGrid grid(dir,executable);
    auto cpu=grid.run(dir,"cpu",R"("device":"cpu")");
    grid.run(dir,"cpu-parallel",R"("workers":2)",&cpu,&cpu);
    if (!devices) return;
    const auto single=R"("device":"cuda:0")";
    auto gpu=grid.run(dir,"gpu",single,&cpu);
    grid.run(dir,"gpu-repeat",single,&cpu,&gpu);
    grid.run(dir,"gpu-resume",single,&cpu,&gpu,true);
    const auto geometric=R"("device":"cuda:0","preconditioner":"geometric")";
    auto cycle=grid.run(dir,"geometric",geometric,&cpu);
    grid.run(dir,"geometric-resume",geometric,&cpu,&cycle,true);
    try { grid.run(dir,"geometric-paged",std::string(geometric)+R"(,"spill_rows":true)"); }
    catch (const std::exception& e) {
        if (std::string_view(e.what()).find("CUDA geometric requires resident window rows")==std::string_view::npos)
            throw;
    }
    check(!fs::exists(dir/"geometric-paged"/"sweep-0"),"paged geometric checkpoint created");
    if (devices==2) {
        const auto multi=R"("device":["cuda:0","cuda:1"])";
        grid.run(dir,"dual",multi,&cpu,&gpu);
        grid.run(dir,"dual-repeat",multi,&cpu,&gpu);
    }
}

void parallel_replay(const Path& dir,int devices,int chunk) {
    auto config=fixture(dir,2);
    auto original=read_json(config).object();
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    o.iterations=3;
    auto run=[&](std::string name,const std::string& settings) {
        auto recipe=original;
        recipe["solver"]=parse_json(R"({"method":"schwarz","chunk":)" + std::to_string(chunk) +
            R"(,"local_rtol":1e-10,)" + settings + "}");
        write(config,Json(std::move(recipe)).dump());
        o.output=dir/name;
        auto result=parse_json(scroll_solve(config,o));
        check(result.at("sweeps").size_value()==3 && result.at("windows").size_value()==(chunk==1?30U:6U) &&
              result.at("residual").number()>0,"trivial sweep");
        check(result.dump()==parse_json(scroll_solve(config,o)).dump(),"changed on resume");
        if (devices) std::cout << result.dump() << '\n';
        return result;
    };
    auto reference=run("serial",R"("device":"cpu")");
    for (auto workers : {2,3,8}) {
        auto result=run("cpu"+std::to_string(workers),"\"workers\":"+std::to_string(workers));
        check(result.at("schedule").str()=="wavefront" &&
              result.at("field_sha256").str()==reference.at("field_sha256").str() &&
              result.at("residual").number()==reference.at("residual").number(),"changed dependency order");
    }
    if (!devices) {
        // Interrupt between dispatching the first and second independent
        // windows on the third wave. Only the initial checkpoint may exist.
        o.output=dir/"stopped";
        int calls=0;
        o.stop=[&]{return ++calls==5;};
        auto stopped=parse_json(scroll_solve(config,o));
        check(!fs::exists(o.output/"sweep-1") && stopped.at("sweeps").size_value()==0,"torn sweep");
        o.stop={};
        check(parse_json(scroll_solve(config,o)).at("field_sha256").str()==reference.at("field_sha256").str(),
              "restart after wave cancellation");
    }
    for (auto invalid:{R"("workers":0)",R"("workers":9)",R"("device":[])",R"("device":"cuda:00")",
            R"("device":["cuda:0","cuda:0"])",R"("device":["cpu","cuda:0"])"}) {
        reject([&]{run("invalid",invalid);});
        check(!fs::exists(dir/"invalid"),"invalid device created workspace");
    }
    if (!devices) {
        unsetenv("WF_CUDA_LIBRARY");
        reject([&]{run("unavailable",R"("device":"cuda:0")");});
        check(!fs::exists(dir/"unavailable"),"unexpected CPU fallback");
        reject([&]{run("no-replay",R"("device":"cuda:0","spill_rows":true)");});
        check(!fs::exists(dir/"no-replay"),"unexpected CPU fallback for paged rows");
        return;
    }
    auto gpu=run("single",R"("device":"cuda:0")");
    auto compare=[&](const Json& result) {
        auto cpu=load_array(dir/"serial"/reference.at("field").str());
        auto actual=load_array(o.output/result.at("field").str());
        check(cpu.shape==actual.shape,"device shape");
        for (std::size_t i=0;i<cpu.data.size();++i)
            check(std::abs(cpu.data[i]-actual.data[i])<=1e-9,"CPU/CUDA sweep mismatch");
        check(gpu.at("field_sha256").str()==result.at("field_sha256").str(),"GPU sweep hashes differ");
    };
    compare(gpu);
    compare(run("single-repeat",R"("device":"cuda:0")"));
    if (devices==2) {
        compare(run("multi",R"("device":["cuda:0","cuda:1"])"));
        compare(run("multi-repeat",R"("device":["cuda:0","cuda:1"])"));
    }
}

void retention(const Path& base) {
    const auto config=fixture(base);
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    o.output=base/"run";
    o.iterations=3;
    auto run=[&]{return parse_json(scroll_solve(config,o));};
    auto audit=[&]{return parse_json(verify_sweeps(config,o.output,o.binary_sha256));};
    const auto paused=run();
    check(paused.at("status").str()=="PAUSED","unexpected early convergence");
    const auto oldest=o.output/"sweep-0", next=o.output/"sweep-1";
    const auto marker=oldest/"PRUNED";
    const auto latest=o.output/paused.at("field").str();
    const auto original=file_hash(latest);
    o.keep_sweeps=2;
    o.iterations=1;
    reject(run);
    check(fs::exists(oldest/"field.npy") && !fs::exists(marker),"invalid restart pruned history");

    // The absolute target is unchanged. A new generation might not fit
    // until the caller can reclaim an old field on this restart.
    o.iterations=3;
    check(run().dump()==paused.dump() && !fs::exists(oldest/"field.npy") &&
          !fs::exists(next/"field.npy") && fs::exists(o.output/"sweep-2/field.npy") &&
          file_hash(latest)==original && audit().dump()==paused.dump(),"restart ignored retention");

    // A stop between publication of a marker and removal of the payload
    // leaves both files. A verifier must not finish the removal.
    const auto pending=o.output/"sweep-2";
    fs::create_symlink(marker,pending/"PRUNED");
    reject(audit);
    reject(run);
    check(fs::exists(pending/"field.npy"),"linked marker removed a field");
    fs::remove(pending/"PRUNED");
    fs::copy_file(marker,pending/"PRUNED");
    check(audit().dump()==paused.dump() && fs::exists(pending/"field.npy"),"audit pruned history");
    o.keep_sweeps=1;
    check(run().dump()==paused.dump() && !fs::exists(pending/"field.npy") &&
          file_hash(latest)==original && audit().dump()==paused.dump(),"incomplete retention on replay");
    write(marker,"truncated");
    reject(audit);
    reject(run);
    fs::copy_file(next/"PRUNED",marker,fs::copy_options::overwrite_existing);
    const auto latest_marker=latest.parent_path()/"PRUNED";
    fs::copy_file(marker,latest_marker);
    reject(audit);
    reject(run);
    fs::remove(latest_marker);
    o.keep_sweeps=0;
    reject(run);
    check(file_hash(latest)==original && audit().dump()==paused.dump(),"invalid retention removed latest");

    o.output=base/"bad";
    reject(run);
    check(!fs::exists(o.output),"zero retention created a workspace");
    o.output=base/"run";
    o.keep_sweeps=1;
    o.iterations=4;
    const auto resumed=run();
    o.output=base/"control";
    o.keep_sweeps.reset();
    check(run().dump()==resumed.dump(),"retention changed the solution");
}

void audit_sweeps(const Path& base) {
    const auto config=fixture(base);
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    o.output=base/"run";
    o.iterations=0;
    auto run=[&]{return parse_json(scroll_solve(config,o));};
    auto audit=[&]{return parse_json(verify_sweeps(config,o.output,o.binary_sha256));};
    reject(audit);
    check(!fs::exists(o.output),"audit created a workspace");
    const auto initial=run();
    const auto stale=o.output/".sweep-Ab12Cd";
    fs::create_directory(stale);
    write(stale/"field.npy","unpublished");
    check(audit().dump()==initial.dump() && initial.at("status").str()=="PAUSED" &&
          !fs::exists(o.output/"sweep-1") && !fs::exists(o.output/"complete") &&
          fs::exists(stale/"field.npy"),"audit changed a paused workspace");

    o.iterations=300;
    o.keep_sweeps=2;
    const auto done=run();
    const auto n=done.at("sweeps").size_value();
    const auto field=o.output/done.at("field").str();
    const auto receipt=field.parent_path()/"receipt.json";
    const auto seal=o.output/"complete/receipt.json";
    check(n>2 && n<*o.iterations && done.at("global_converged").boolean() &&
          fs::exists(o.output/"sweep-0/PRUNED") && !fs::exists(o.output/"sweep-0/field.npy"),
          "missing early convergence or retention fixture");
    const auto hash=file_hash(seal);
    check(audit().dump()==done.dump() && file_hash(seal)==hash,"wrong verified generation");
    o.binary_sha256=std::string(64,'b');
    reject(audit);
    o.binary_sha256=std::string(64,'a');
    fs::copy_file(config,base/"other.json");
    reject([&]{verify_sweeps(base/"other.json",o.output,o.binary_sha256);});
    fs::rename(base/"w.npy",base/"original.npy");
    save_array(base/"w.npy",{{2,3,5},std::vector<double>(30,1)});
    reject(audit);
    fs::rename(base/"original.npy",base/"w.npy");
    fs::rename(o.output/"complete",base/"saved");
    reject(audit);
    check(!fs::exists(o.output/"complete"),"audit repaired the seal");
    fs::rename(base/"saved",o.output/"complete");
    write(seal,"{}");
    reject(audit);
    write(seal,done.dump()+"\n");
    check(audit().dump()==done.dump(),"restore failed");

    auto rehash=[&] {
        auto forged=done.object();
        forged["field_sha256"]=Json(file_hash(field));
        check(forged.at("field_sha256").str()!=done.at("field_sha256").str(),"unchanged test field");
        for (const auto& path:{receipt,seal}) write(path,Json(forged).dump()+"\n");
    };

    // Preserve the array values but enlarge the NPY header. This remains a
    // valid NPY file, yet restart reads FP64 row data at a fixed offset.
    const auto values=load_array(field);
    std::ifstream saved(field,std::ios::binary);
    std::string raw(std::istreambuf_iterator<char>{saved},{});
    saved.close();
    raw.at(8)=static_cast<char>(182);
    raw.insert(127,64,' ');
    write(field,raw);
    check(load_array(field).data==values.data,"layout fixture changed values");
    rehash();
    reject(audit);

    // A matching hash and matching final receipts cannot authorize a field
    // that violates the original objective. Keep the NPY header unchanged.
    fs::copy_file(o.output/("sweep-"+std::to_string(n-1))/"field.npy",field,
                  fs::copy_options::overwrite_existing);
    rehash();
    reject(audit);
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
    const auto stale=o.output/".sweep-Ab12Cd",other=o.output/".sweep-cd34AB";
    fs::create_directory(stale);
    fs::create_directory(other);
    write(stale/"field.npy","partial");
    write(other/"notes","keep");
    o.binary_sha256=std::string(64,'b');
    reject(run);
    check(fs::exists(stale/"field.npy"),"invalid restart removed a stage");
    o.binary_sha256=std::string(64,'a');
    o.iterations=2;
    auto partial=run();
    check(!fs::exists(stale) && fs::exists(other/"notes"),"unsafe sweep cleanup");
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

void robust_sweeps(const Path& dir) {
    fs::create_directories(dir);
    constexpr std::size_t nz = 6, ny = 6, nx = 9, count = nz * ny * nx;
    Array grad{{nz, ny, nx, 3}, std::vector<double>(3 * count, 0.)};
    Array w{{nz, ny, nx}, std::vector<double>(count, 1.)};
    Array m{{nz, ny, nx}, std::vector<double>(count, 1.)};
    Array fixed{{nz, ny, nx}, std::vector<double>(count, NAN)};
    const auto idx = [&](std::size_t z, std::size_t y, std::size_t x) { return (z * ny + y) * nx + x; };
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < nx; ++x) {
                const auto k = idx(z, y, x);
                grad.data[3 * k] = 0.5;
                grad.data[3 * k + 1] = 0.3;
                grad.data[3 * k + 2] = -0.2;
                w.data[k] = 0.7 + 0.3 * double((z + y + x) % 2);
            }
    for (std::size_t y = 0; y < ny; ++y)
        for (std::size_t x = 0; x < nx; ++x) {
            fixed.data[idx(0, y, x)] = 0.5 * double(x) + 0.3 * double(y);
            fixed.data[idx(nz - 1, y, x)] = 0.5 * double(x) + 0.3 * double(y) - 0.2 * double(nz - 1);
        }
    save_array(dir / "g.npy", grad);
    save_array(dir / "w.npy", w);
    save_array(dir / "m.npy", m, "|b1");
    save_array(dir / "fixed.npy", fixed);

    // Build ungrouped rows.npz spanning window boundaries with clean rows and extreme outliers.
    const std::vector<std::array<std::size_t, 2>> pairs{
        {idx(2, 2, 1), idx(2, 2, 2)}, // clean intra-window (target 0.5)
        {idx(2, 2, 3), idx(2, 2, 4)}, // clean cross-window chunk=4 boundary (target 0.5)
        {idx(1, 1, 1), idx(4, 4, 7)}, // huge cross-domain outlier (actual delta ~2.7, target -6.0)
        {idx(4, 1, 2), idx(1, 4, 6)}, // huge outlier (target +7.5)
    };
    const std::vector<double> r_weights{4.0, 4.0, 15.0, 15.0};
    const std::vector<double> r_targets{-0.5, -0.5, -6.0, 7.5};
    const std::size_t nr = pairs.size();
    Array r_nodes{{nr, 2}, std::vector<double>(2 * nr)};
    Array r_coeffs{{nr, 2}, std::vector<double>(2 * nr)};
    for (std::size_t i = 0; i < nr; ++i) {
        r_nodes.data[2 * i] = double(pairs[i][0]);
        r_nodes.data[2 * i + 1] = double(pairs[i][1]);
        r_coeffs.data[2 * i] = 1.0;
        r_coeffs.data[2 * i + 1] = -1.0;
    }
    archive_file(dir, false, [&](auto add) {
        add("nodes", r_nodes, true);
        add("coefficients", r_coeffs, false);
        add("groups", Array{{nr}, std::vector<double>(nr, -1)}, true);
        add("shape_zyx", Array{{3}, std::vector<double>{double(nz), double(ny), double(nx)}}, true);
        add("weights", Array{{nr}, r_weights}, false);
        add("targets", Array{{nr}, r_targets}, false);
    });

    const auto config = dir / "robust.json";
    auto write_cfg = [&](bool spill, const std::string& extra = "") {
        write(config,
              R"({"schema":"sprezzatura-native-v1","frame":"test/robust","calibration":"unit",)"
              R"("sheet_step":1,"grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,6,9]},)"
              R"("observations":{"target":"g.npy","weights":"w.npy","observed":"m.npy"},)"
              R"("fixed":"fixed.npy","constraints":"rows.npz","solver":{"method":"schwarz","chunk":4,)"
              R"("local_rtol":1e-12,"rtol":1e-10,"maxiter":80,"robust_delta":0.2)" +
                  std::string(spill ? R"(,"spill_rows":true)" : "") + extra + "}}");
    };

    // Resident relations reference.
    write_cfg(false);
    auto res_doc = read_json(config).object();
    res_doc.erase("solver");
    const auto resident = read_recipe(Json(res_doc), dir);
    const auto obs = observe(resident);
    const auto cons = constraints_for(resident, obs.mask);
    SolveOptions rel_opts;
    rel_opts.method = "relations";
    rel_opts.robust_delta = 0.2;
    rel_opts.rtol = 1e-12;
    rel_opts.outer_iterations = 80;
    const auto oracle = solve(obs, resident.geometry, rel_opts, cons);
    check(oracle.converged, "relations robust oracle failed");

    RunOptions op;
    op.binary_sha256 = std::string(64, 'c');
    op.output = dir / "res";
    op.iterations = 3;
    const auto paused = parse_json(scroll_solve(config, op));
    check(paused.at("status").str() == "PAUSED" && paused.at("robust_delta").number() == 0.2,
          "robust sweep did not pause cleanly");
    op.iterations.reset();
    const auto res = parse_json(scroll_solve(config, op));
    check(res.at("global_converged").boolean() && res.at("windows").size_value() == 12 &&
          res.at("robust_delta").number() == 0.2 &&
          parse_json(verify_sweeps(config, op.output, op.binary_sha256)).dump() == res.dump(),
          "robust sweep failed to converge or verify");

    write_cfg(true);
    op.output = dir / "paged";
    op.iterations = 3;
    (void)scroll_solve(config, op);
    op.iterations.reset();
    const auto paged = parse_json(scroll_solve(config, op));
    check(paged.at("global_converged").boolean() &&
          paged.at("field_sha256").str() == res.at("field_sha256").str() &&
          paged.at("residual").number() == res.at("residual").number() &&
          parse_json(verify_sweeps(config, op.output, op.binary_sha256)).dump() == paged.dump(),
          "spill_rows changed robust sweep field or residual");

    const auto f_sweep = load_array(op.output / paged.at("field").str());
    double max_diff = 0;
    for (std::size_t i = 0; i < count; ++i)
        max_diff = std::max(max_diff, std::abs(f_sweep.data[i] - oracle.field.data[i]));
    check(max_diff < 1e-6, "robust sweep differs from relations Huber oracle");

    // Grouped rows must be rejected when robust_delta > 0.
    archive_file(dir, false, [&](auto add) {
        add("nodes", r_nodes, true);
        add("coefficients", r_coeffs, false);
        add("groups", Array{{nr}, std::vector<double>{0, 0, -1, -1}}, true);
        add("shape_zyx", Array{{3}, std::vector<double>{double(nz), double(ny), double(nx)}}, true);
        add("weights", Array{{nr}, r_weights}, false);
        add("targets", Array{{nr}, r_targets}, false);
    });
    op.output = dir / "grouped-reject";
    reject([&] { scroll_solve(config, op); });
}

// Smooth-hinge monotonicity: contaminating rows u(x=5) - u(x=7) = 1.5 fold
// the field back against a +X target. With solver.min_normal_rate the sweep
// converges without foldback, verifies, and keeps spill parity. A fully
// unobserved grid receives no hinge rows, so its field is unchanged.
void monotonicity_sweeps(const Path& dir) {
    fs::create_directories(dir);
    constexpr std::size_t nz = 4, ny = 4, nx = 12, count = nz * ny * nx;
    Array grad{{nz, ny, nx, 3}, std::vector<double>(3 * count, 0.)};
    Array w{{nz, ny, nx}, std::vector<double>(count, 1.)};
    Array m{{nz, ny, nx}, std::vector<double>(count, 1.)};
    Array air{{nz, ny, nx}, std::vector<double>(count, 0.)};
    Array fixed{{nz, ny, nx}, std::vector<double>(count, NAN)};
    const auto idx = [&](std::size_t z, std::size_t y, std::size_t x) { return (z * ny + y) * nx + x; };
    for (std::size_t k = 0; k < count; ++k) grad.data[3 * k] = 1.;
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y) {
            fixed.data[idx(z, y, 0)] = 0.;
            fixed.data[idx(z, y, nx - 1)] = double(nx - 1);
        }
    save_array(dir / "g.npy", grad);
    save_array(dir / "w.npy", w);
    save_array(dir / "m.npy", m, "|b1");
    save_array(dir / "air.npy", air, "|b1");
    save_array(dir / "fixed.npy", fixed);
    const std::size_t nr = nz * ny;
    Array nodes{{nr, 2}, std::vector<double>(2 * nr)}, coeffs{{nr, 2}, std::vector<double>(2 * nr)};
    for (std::size_t z = 0, r = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y, ++r) {
            nodes.data[2 * r] = double(idx(z, y, 5));
            nodes.data[2 * r + 1] = double(idx(z, y, 7));
            coeffs.data[2 * r] = 1.;
            coeffs.data[2 * r + 1] = -1.;
        }
    archive_file(dir, false, [&](auto add) {
        add("nodes", nodes, true);
        add("coefficients", coeffs, false);
        add("groups", Array{{nr}, std::vector<double>(nr, -1)}, true);
        add("shape_zyx", Array{{3}, std::vector<double>{double(nz), double(ny), double(nx)}}, true);
        add("weights", Array{{nr}, std::vector<double>(nr, 1.)}, false);
        add("targets", Array{{nr}, std::vector<double>(nr, 1.5)}, false);
    });
    const auto config = dir / "monotone.json";
    auto write_cfg = [&](const std::string& observed, const std::string& extra) {
        write(config,
              R"({"schema":"sprezzatura-native-v1","frame":"test/monotone","calibration":"unit",)"
              R"("sheet_step":1,"grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,4,12]},)"
              R"("observations":{"target":"g.npy","weights":"w.npy","observed":")" + observed + R"("},)"
              R"("fixed":"fixed.npy","constraints":"rows.npz","solver":{"method":"schwarz","chunk":4,)"
              R"("local_rtol":1e-12,"rtol":1e-9,"maxiter":120)" + extra + "}}");
    };
    auto run = [&](const std::string& name) {
        RunOptions op;
        op.binary_sha256 = std::string(64, 'd');
        op.output = dir / name;
        auto result = parse_json(scroll_solve(config, op));
        check(result.at("global_converged").boolean(), "monotonicity fixture did not converge");
        check(parse_json(verify_sweeps(config, op.output, op.binary_sha256)).dump() == result.dump(),
              "monotonicity fixture failed verification");
        return std::pair{result, load_array(op.output / result.at("field").str())};
    };
    auto foldback = [&](const Array& field) {
        std::size_t folded = 0;
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x + 1 < nx; ++x)
                    if (field.data[idx(z, y, x + 1)] - field.data[idx(z, y, x)] <= 0) ++folded;
        return folded;
    };
    write_cfg("m.npy", "");
    const auto [plain, plain_field] = run("plain");
    check(foldback(plain_field) > 0 && !plain.has("min_normal_rate"), "contaminated fixture did not fold back");
    write_cfg("m.npy", R"(,"min_normal_rate":0.5)");
    const auto [mono, mono_field] = run("monotone");
    check(foldback(mono_field) == 0 && mono.at("min_normal_rate").number() == 0.5,
          "min_normal_rate left foldback");
    write_cfg("m.npy", R"(,"min_normal_rate":0.5,"spill_rows":true)");
    const auto [spill, spill_field] = run("monotone-spill");
    (void)spill_field;
    check(spill.at("field_sha256").str() == mono.at("field_sha256").str(),
          "spill_rows changed the monotone sweep field");
    write_cfg("air.npy", "");
    const auto [air_plain, air_plain_field] = run("air-plain");
    write_cfg("air.npy", R"(,"min_normal_rate":0.5)");
    const auto [air_mono, air_mono_field] = run("air-monotone");
    check(air_mono_field.data == air_plain_field.data, "unobserved nodes received monotonicity rows");
    (void)air_plain;
    (void)air_mono;
    for (const char* bad : {R"(,"min_normal_rate":0)", R"(,"min_normal_rate":0.95)"}) {
        write_cfg("m.npy", bad);
        RunOptions op;
        op.binary_sha256 = std::string(64, 'd');
        op.output = dir / "reject";
        reject([&] { scroll_solve(config, op); });
    }
}

// Sweep, jump guard, extraction and render clearance on one contaminated
// stack of sheets. The true sheet L lies at x = 4 L. A crease rotates and
// weakens the observed gradient, an air gap removes support, and jumper rows
// claim a reversed winding across one sheet. A vertex of level L is
// contaminated when its nearest true sheet is not L.
void zero_contamination_e2e(const Path& dir) {
    fs::create_directories(dir);
    constexpr std::size_t nz = 4, ny = 4, nx = 16, count = nz * ny * nx;
    constexpr double rate = 0.25;  // field change per voxel; one sheet = 4 voxels
    const auto idx = [&](std::size_t z, std::size_t y, std::size_t x) { return (z * ny + y) * nx + x; };
    Array grad{{nz, ny, nx, 3}, std::vector<double>(3 * count, 0.)};
    Array w{{nz, ny, nx}, std::vector<double>(count, 1.)};
    Array m{{nz, ny, nx}, std::vector<double>(count, 1.)};
    Array fixed{{nz, ny, nx}, std::vector<double>(count, NAN)};
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < nx; ++x) {
                const auto k = idx(z, y, x);
                if (x == 6 || x == 7) {  // crease / damaged papyrus
                    grad.data[3 * k] = 0.18;
                    grad.data[3 * k + 1] = 0.06;
                    w.data[k] = 0.5;
                } else if (x == 14 && (y == 1 || y == 2)) {  // localized air pocket outside sheet 3
                    w.data[k] = 0.05;
                    m.data[k] = 0.;
                } else {
                    grad.data[3 * k] = rate;
                }
                if (x == 0) fixed.data[k] = 0.;
                if (x == nx - 1) fixed.data[k] = rate * double(nx - 1);
            }
    save_array(dir / "g.npy", grad);
    save_array(dir / "w.npy", w);
    save_array(dir / "m.npy", m, "|b1");
    save_array(dir / "fixed.npy", fixed);
    const std::size_t nr = nz * ny;
    Array nodes{{nr, 2}, std::vector<double>(2 * nr)}, coeffs{{nr, 2}, std::vector<double>(2 * nr)};
    for (std::size_t z = 0, r = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y, ++r) {
            nodes.data[2 * r] = double(idx(z, y, 5));
            nodes.data[2 * r + 1] = double(idx(z, y, 9));
            coeffs.data[2 * r] = 1.;
            coeffs.data[2 * r + 1] = -1.;
        }
    archive_file(dir, false, [&](auto add) {
        add("nodes", nodes, true);
        add("coefficients", coeffs, false);
        add("groups", Array{{nr}, std::vector<double>(nr, -1)}, true);
        add("shape_zyx", Array{{3}, std::vector<double>{double(nz), double(ny), double(nx)}}, true);
        add("weights", Array{{nr}, std::vector<double>(nr, 0.8)}, false);
        add("targets", Array{{nr}, std::vector<double>(nr, 1.5)}, false);  // jumper: reversed sheet
    });
    const auto config = dir / "e2e.json";
    auto solve = [&](const std::string& name, std::size_t chunk, const std::string& extra) {
        write(config,
              R"({"schema":"sprezzatura-native-v1","frame":"test/e2e","calibration":"unit",)"
              R"("sheet_step":1,"grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,4,16]},)"
              R"("observations":{"target":"g.npy","weights":"w.npy","observed":"m.npy"},)"
              R"("fixed":"fixed.npy","constraints":"rows.npz","solver":{"method":"schwarz","chunk":)" +
              std::to_string(chunk) +
              R"(,"local_rtol":1e-12,"rtol":1e-9,"maxiter":320)" + extra + "}}");
        RunOptions op;
        op.binary_sha256 = std::string(64, 'e');
        op.output = dir / name;
        auto result = parse_json(scroll_solve(config, op));
        check(result.at("global_converged").boolean(), "e2e fixture did not converge");
        check(parse_json(verify_sweeps(config, op.output, op.binary_sha256)).dump() == result.dump(),
              "e2e fixture failed verification");
        return load_array(op.output / result.at("field").str());
    };
    const Geometry geometry{{0, 0, 0}, {1, 1, 1}};
    struct Audit { std::size_t foldback = 0, contaminated = 0, vertices = 0, excised = 0, cleared = 0; };
    auto audit = [&](const Array& field) {
        Audit a;
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x + 1 < nx; ++x)
                    if (field.data[idx(z, y, x + 1)] - field.data[idx(z, y, x)] <= 0) ++a.foldback;
        const auto mask = guard_jumps(field, {}, 0.75, &a.excised);
        for (double level : {1.0, 2.0, 3.0}) {
            Mesh mesh;
            try { mesh = extract_mesh(field, mask, geometry, level); }
            catch (const std::exception&) { ++a.contaminated; continue; }  // a lost sheet also fails
            Grid grid{{{1, mesh.vertices.size(), 3}, {}}, {{1, mesh.vertices.size(), 3}, {}},
                      {{1, mesh.vertices.size()}, std::vector<double>(mesh.vertices.size(), 1.)}};
            for (const auto& p : mesh.vertices) {
                ++a.vertices;
                if (std::lround(p[0] / 4.) != std::lround(level)) ++a.contaminated;
                grid.xyz.data.insert(grid.xyz.data.end(), {p[0], p[1], p[2]});
                grid.normals.data.insert(grid.normals.data.end(), {1., 0., 0.});
            }
            a.cleared += clear_render_offsets(grid, field, {}, geometry, 1., {-1., 0., 1.}, 0.5);
        }
        return a;
    };
    const auto plain_field = solve("plain", 4, "");
    const auto guarded_field = solve("guarded", 4, R"(,"robust_delta":0.1,"min_normal_rate":0.5)");
    const auto single_field = solve("guarded-single", 16, R"(,"robust_delta":0.1,"min_normal_rate":0.5)");
    double max_parity_diff = 0.;
    for (std::size_t k = 0; k < count; ++k)
        max_parity_diff = std::max(max_parity_diff, std::abs(guarded_field.data[k] - single_field.data[k]));
    check(max_parity_diff <= 1e-7, "e2e multi-block and single-block parity mismatch");
    const auto before = audit(plain_field);
    const auto after = audit(guarded_field);
    std::cout << "zero_contamination_e2e BEFORE foldback=" << before.foldback
              << " contaminated=" << before.contaminated << " cleared=" << before.cleared
              << " | AFTER foldback=" << after.foldback << " contaminated=" << after.contaminated
              << " vertices=" << after.vertices << " excised=" << after.excised
              << " cleared=" << after.cleared << " parity_diff=" << max_parity_diff << '\n';
    check(before.foldback > 0 && before.contaminated > 0, "e2e fixture did not contaminate without guards");
    check(after.foldback == 0 && after.contaminated == 0 && after.vertices > 0 && after.cleared == 0,
          "e2e guards left sheet contamination");
    Grid over{{{1, 1, 3}, {4., 1.5, 1.5}}, {{1, 1, 3}, {1., 0., 0.}}, {{1, 1}, {1.}}};
    check(clear_render_offsets(over, guarded_field, {}, geometry, 1., {-3., 3.}, 0.5) == 1,
          "render clearance failed to clear over-reaching offset");
}

void fusion_benchmark(const Path& dir) {
    fs::create_directories(dir);
    constexpr std::size_t nz = 8, ny = 12, nx = 24, n = nz * ny * nx;
    const auto idx = [&](std::size_t z, std::size_t y, std::size_t x) { return (z * ny + y) * nx + x; };

    // Ground-truth cylindrical multi-wrap scroll scalar field (~6.7 turns around core).
    std::vector<double> u_true(n);
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < nx; ++x) {
                const double r = std::hypot(double(x) - 2.0, double(y) - 6.0);
                u_true[idx(z, y, x)] = r / 3.0;
            }

    // Two 12-voxel-overlapping tiles simulating a damaged winding band & localized overlap flip.
    auto make_tile_npz = [&](const Path& out_npz, std::size_t x0, std::size_t wx, bool corrupt_overlap) {
        const std::size_t m = nz * ny * wx;
        Array tp{{nz, ny, wx}, std::vector<double>(m, 0.92)}, tph = tp;
        Array tn{{nz, ny, wx, 3}, std::vector<double>(m * 3, 0.0)};
        Array temb{{nz, ny, wx, 2}, std::vector<double>(m * 2, 0.0)};
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t xl = 0; xl < wx; ++xl) {
                    const std::size_t x = x0 + xl;
                    const std::size_t k = (z * ny + y) * wx + xl;
                    const double dx = double(x) - 2.0, dy = double(y) - 6.0;
                    const double r = std::hypot(dx, dy);
                    double gx = r > 1e-6 ? dx / (3.0 * r * 12.0) : 0.0;
                    double gy = r > 1e-6 ? dy / (3.0 * r * 12.0) : 0.0;
                    const double gz = 0.0;
                    double p = 0.92;
                    double phi = u_true[idx(z, y, x)];
                    // Damaged winding band at x in [9..10]: low probability + strong wrong-sign bias.
                    if (x >= 9 && x <= 10) {
                        p = 0.22;
                        gx = -gx - 0.15;
                        gy = -gy;
                        phi = (x == 9) ? (u_true[idx(z, y, x)] + 1.4) : (u_true[idx(z, y, x)] - 1.4);
                    }
                    // Localized overlap flip in tile 1 (small enough that sync_tiles keeps signs={+1,+1}).
                    if (corrupt_overlap && x >= 12 && x <= 13 && y >= 5 && y <= 6) {
                        gx = 0.0;
                        gy = 0.35 / 12.0;
                        phi = 0.35 * double(y);
                    }
                    const double gnorm = std::hypot(gx, gy, gz);
                    tn.data[3 * k] = gnorm > 0 ? gx / gnorm : 1.0;
                    tn.data[3 * k + 1] = gnorm > 0 ? gy / gnorm : 0.0;
                    tn.data[3 * k + 2] = gnorm > 0 ? gz / gnorm : 0.0;
                    tp.data[k] = p;
                    tph.data[k] = phi;
                    const double th = 3.14159265358979323846 * u_true[idx(z, y, x)];
                    temb.data[2 * k] = std::cos(th);
                    temb.data[2 * k + 1] = std::sin(th);
                }
        std::string local, central;
        auto add = [&](std::string key, const Array& arr) {
            const auto member = key + ".npy";
            const auto tmp = dir / ("tiletmp-" + member);
            save_array(tmp, arr);
            std::ifstream stream(tmp, std::ios::binary);
            std::string data(std::istreambuf_iterator<char>(stream), {});
            stream.close();
            fs::remove(tmp);
            const auto crc = crc32(0, reinterpret_cast<const Bytef*>(data.data()), static_cast<uInt>(data.size()));
            const auto hdr = little(20, 2) + little(0, 8) + little(crc, 4) +
                             little(data.size(), 4) + little(data.size(), 4) +
                             little(member.size(), 2) + little(0, 2);
            central += little(0x02014b50, 4) + little(20, 2) + hdr + little(0, 10) +
                       little(local.size(), 4) + member;
            local += little(0x04034b50, 4) + hdr + member + data;
        };
        add("surface_prob", tp);
        add("normal_xyz", tn);
        add("phase", tph);
        add("embedding", temb);
        std::ofstream(out_npz, std::ios::binary)
            << local << central << little(0x06054b50, 4) << little(0, 4) << little(4, 2)
            << little(4, 2) << little(central.size(), 4) << little(local.size(), 4) << little(0, 2);
    };

    make_tile_npz(dir / "t0.npz", 0, 18, false);
    make_tile_npz(dir / "t1.npz", 6, 18, true);
    write(dir / "manifest.json",
          R"({"schema":"winding-tiles-v1","frame":"test/fusion","voxel_um":12,"spacing_xyz":[12,12,12],"tiles":[)"
          R"({"id":"t0","path":"t0.npz","sha256":)" +
              quote_json(file_hash(dir / "t0.npz")) +
              R"(,"origin_xyz":[0,0,0],"shape_zyx":[8,12,18]},)"
              R"({"id":"t1","path":"t1.npz","sha256":)" +
              quote_json(file_hash(dir / "t1.npz")) +
              R"(,"origin_xyz":[72,0,0],"shape_zyx":[8,12,18]}]})");

    // Generate clean intra-wrap H & V fibre pairs (u_true(a) == u_true(b)) + realistic flaws.
    struct PRec { float a[3], b[3], w; std::uint32_t tag; };
    auto write_pairs = [&](const Path& path, bool attenuated_bridge) {
        std::vector<PRec> recs;
        auto push = [&](float ax, float ay, float az, float bx, float by, float bz, float pw, std::uint32_t lag) {
            recs.push_back({{ax, ay, az}, {bx, by, bz}, pw, lag << 8});
        };
        // Clean intra-wrap circumferential H arcs & bridge chords around the damaged band.
        for (std::size_t z = 1; z + 1 < nz; ++z) {
            for (std::size_t y = 1; y + 2 < ny; ++y) {
                for (std::size_t x = 4; x + 1 < nx; ++x) {
                    const double r = std::hypot(double(x) - 2.0, double(y) - 6.0);
                    if (r < 2.5) continue;
                    const double th0 = std::atan2(double(y) - 6.0, double(x) - 2.0);
                    const double dth = (x >= 7 && x <= 14) ? 0.42 : 0.25;
                    const double th1 = th0 + dth;
                    const double nx1 = 2.0 + r * std::cos(th1), ny1 = 6.0 + r * std::sin(th1);
                    if (nx1 >= 0.5 && nx1 <= nx - 1.5 && ny1 >= 0.5 && ny1 <= ny - 1.5)
                        push(float(x), float(y), float(z), float(nx1), float(ny1), float(z), 0.95F, 0);
                }
            }
        }
        // Clean axial V pairs along constant cylinder radius (u_true constant in Z).
        for (std::size_t z = 0; z + 2 < nz; ++z)
            for (std::size_t y = 1; y + 1 < ny; ++y)
                for (std::size_t x = 4; x + 1 < nx; ++x)
                    push(float(x), float(y), float(z), float(x), float(y), float(z + 2), 0.95F, 0);

        // Flaw A: Cross-sheet jumpers in high-prob zone (dr = 1.8 => delta_phase = 0.6 >= 0.45), cut by winding_cuts.
        for (std::size_t z = 1; z < 6; ++z)
            for (std::size_t x : {5, 6, 15, 16, 18})
                push(float(x), 6.0F, float(z), float(x) + 1.8F, 6.0F, float(z), 0.95F, 0);
        // Flaw B: Damaged-band cross-sheet jumpers (left p=0.22 < 0.3 bypasses winding_cuts; crushed by robust_delta).
        for (std::size_t z : {std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{5}})
            for (std::size_t y : {std::size_t{4}, std::size_t{7}})
                push(9.1F, float(y), float(z), 10.9F, float(y), float(z), 0.95F, 1);
        // Flaw C: Long-lag serial-bridge false pairs spanning multiple wraps (0.90 before vs 0.28 after).
        for (std::size_t z = 2; z < 6; ++z)
            for (std::size_t y = 2; y < 10; ++y)
                push(4.5F, float(y), float(z), 8.4F, float(y), float(z), attenuated_bridge ? 0.28F : 0.90F, 1);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write("SPZPAIR1", 8);
        for (const auto& pr : recs) out.write(reinterpret_cast<const char*>(&pr), 32);
    };
    write_pairs(dir / "pairs_before.bin", false);
    write_pairs(dir / "pairs_after.bin", true);

    auto eval_pipeline = [&](const std::string& tag, bool improved) {
        const std::string wc_line = improved ? R"("winding_confidence_weights":true,)" : "";
        const std::string pairs_file = improved ? "pairs_after.bin" : "pairs_before.bin";
        const std::string fibre_opts = improved
            ? R"(,"lag_scales":[1.0,0.25],"winding_cuts":true,"soft_phase_turns":0.25)"
            : "";
        const std::string robust_opts = improved ? R"(,"robust_delta":0.06)" : "";
        const auto prep_cfg = dir / ("prep_" + tag + ".json");
        write(prep_cfg,
              R"({"schema":"sprezzatura-native-v1","frame":"test/fusion","calibration":"unit",)"
              R"("sheet_step":1,"grid":{"shape_zyx":[8,12,24],"origin_xyz":[0,0,0],"spacing_xyz":[12,12,12]},)" +
                  wc_line + R"("winding_manifest":"manifest.json",)"
                  R"("fibres":{"fibre_pairs":")" +
                  pairs_file + R"(","spacing_um":[12,12,12],"origin_um":[0,0,0],"weight":10.0,"min_weight":0.2,"lags":[0,1])" +
                  fibre_opts + R"(},"solver":{"method":"schwarz","chunk":24,"local_rtol":1e-11,"rtol":1e-8,"maxiter":120)" +
                  robust_opts + "}}");
        RunOptions op;
        op.binary_sha256 = std::string(64, 'f');
        op.output = dir / ("prep-" + tag);
        check(parse_json(scroll_prepare(prep_cfg, op)).at("status").str() == "COMPLETE", "fusion prep");
        const auto solve_cfg = op.output / "complete/solve.json";
        op.output = dir / ("solve-" + tag);
        const auto rep = parse_json(scroll_solve(solve_cfg, op));
        check(rep.at("global_converged").boolean(), "fusion solve failed to converge");
        const auto field = load_array(op.output / rep.at("field").str());
        double shift = 0;
        for (std::size_t i = 0; i < n; ++i) shift += u_true[i] - field.data[i];
        shift /= double(n);
        double mse_all = 0, mse_dmg = 0, max_err = 0;
        std::size_t cnt_dmg = 0;
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x) {
                    const double err = (field.data[idx(z, y, x)] + shift) - u_true[idx(z, y, x)];
                    mse_all += err * err;
                    max_err = std::max(max_err, std::abs(err));
                    if (x >= 9 && x <= 14) {
                        mse_dmg += err * err;
                        ++cnt_dmg;
                    }
                }
        return std::tuple{std::sqrt(mse_all / double(n)), std::sqrt(mse_dmg / double(cnt_dmg)), max_err,
                          rep.at("stencil_rows").size_value()};
    };

    const auto [rmse_before, dmg_before, max_before, rows_before] = eval_pipeline("before", false);
    const auto [rmse_after, dmg_after, max_after, rows_after] = eval_pipeline("after", true);
    std::cout << std::setprecision(6)
              << "[fusion-benchmark] BEFORE rmse_turns=" << rmse_before << " damaged_rmse=" << dmg_before
              << " max_err=" << max_before << " rows=" << rows_before
              << " | AFTER rmse_turns=" << rmse_after << " damaged_rmse=" << dmg_after
              << " max_err=" << max_after << " rows=" << rows_after << '\n';
    check(rmse_after < 0.45 * rmse_before && dmg_after < 0.45 * dmg_before,
          "fusion improvements did not substantially reduce multi-sheet field RMSE");
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==2 && std::string(argv[1])=="--row-capacity") {
        Scratch tmp;
        row_replay(tmp.dir/"replay",524288,true);
        group_capacity(tmp.dir);
        return 0;
    }
#ifdef __linux__
    if (argc==3 && std::string(argv[1])=="--mapping") {
        Scratch tmp;
        const auto path=tmp.dir/"plugin.so";
        fs::copy_file(argv[2],path);
        std::unique_ptr<void,device::CloseLibrary> loaded(dlopen(path.c_str(),RTLD_NOW));
        check(bool(loaded),"cannot load fixture");
        const auto symbol=dlsym(loaded.get(),"nvmlInit_v2");
        device::verify_mapping(path,symbol);
        fs::copy_file(argv[2],tmp.dir/"replacement");
        fs::rename(tmp.dir/"replacement",path);
        reject([&]{device::verify_mapping(path,symbol);});
        return 0;
    }
#endif
    if (argc==3 && std::string(argv[1])=="--benchmark-devices") {
        Scratch tmp;
        const std::string count=argv[2];
        check(count=="0" || count=="1" || count=="2","expected 0, 1 or 2 devices");
        benchmark_devices(tmp.dir,count[0]-'0',fs::canonical(argv[0]));
        return 0;
    }
    if (argc==3 && std::string(argv[1])=="--multi-capacity") { multi_capacity(argv[2]); return 0; }
    if (argc==3 && std::string(argv[1])=="--recovery-fixture") { recovery_fixture(argv[2]); return 0; }
    if (argc==3 && std::string(argv[1])=="--capacity") { capacity(argv[2]); return 0; }
    if (argc==3 && std::string(argv[1])=="--check-capacity") { check_capacity(argv[2]); return 0; }
    if (argc==3 && std::string(argv[1])=="--devices") {
        Scratch tmp;
        check(std::string(argv[2])=="1" || std::string(argv[2])=="2","expected one or two devices");
        parallel_replay(tmp.dir/"devices",argv[2][0]-'0',2);
        cuda_replay(tmp.dir/"cuda-replay",argv[2][0]-'0');
        return 0;
    }
    check(argc==1,"invalid fixture command");
    for (const std::string key:{"dtype","maxiter","local_maxiter"}) {
        try {
            prep::validate_sweep_controls(parse_json("{\"solver\":{\""+key+"\":null}}"),{2,3,5});
        } catch (const std::invalid_argument& e) {
            check(std::string(e.what()).find("solver."+key)!=std::string::npos,"wrong solver field");
            continue;
        }
        throw std::runtime_error("invalid solver control accepted");
    }
    Scratch tmp;
    parallel_replay(tmp.dir/"parallel",0,1);
    parallel_replay(tmp.dir/"ragged",0,2);
    exercise(tmp.dir);
    retention(tmp.dir/"retention");
    audit_sweeps(tmp.dir/"audit");
    paged(tmp.dir/"paged");
    for (int i=0;i<6;++i) constrained(tmp.dir/("constraints-"+std::to_string(i)),i);
    fibres(tmp.dir/"qual");
    dense_pairs(tmp.dir/"dense");
    cancellation_across_pages(tmp.dir);
    grouped_replay(tmp.dir);
    preconditioned(tmp.dir/"policies");
    row_replay(tmp.dir/"replay",16385);
    malformed(tmp.dir/"invalid");
    robust_sweeps(tmp.dir/"robust");
    monotonicity_sweeps(tmp.dir/"monotone");
    zero_contamination_e2e(tmp.dir/"e2e");
    fusion_benchmark(tmp.dir/"fusion");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
