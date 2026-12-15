#include "wf/pipeline.hpp"
#include "wf/arrays.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
void check(bool valid,const char* reason) {
    if (!valid) throw std::runtime_error(reason);
}
template<class F> void rejects(F call) {
    try { call(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("accepted an invalid workflow request");
}

struct Scratch {
    Path dir;
    Scratch() {
        auto p=(fs::temp_directory_path()/"flow-test-XXXXXX").string();
        check(mkdtemp(p.data()),"mkdtemp failed");
        dir=p;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(dir,ec); }
};

void json_cases() {
    auto value=parse_json(R"({"a":"\uD83C\uDF0E\n","b":[true,null,-1.25e-6,9007199254740993]})");
    check(value.at("a").str()=="\xf0\x9f\x8c\x8e\n","Unicode decoding failed");
    check(parse_json(value.dump()).at("b").array()[3].integer()==9007199254740993LL,"rounded integer");
    for (auto bad:{"","01","false { }","[null,]","[-]","{1:1}",R"({"x":1,"\u0078":false})",
                   R"("\uDC00")", R"("\uD801x")","\"\xc0\x80\"","\"a\nb\"","NaN","1e999"})
        rejects([&] { (void)parse_json(bad); });
    rejects([] { (void)parse_json("1.0").size_value(); });
    rejects([] { (void)parse_json("-1").size_value(); });
    rejects([] { (void)parse_json("18446744073709551616").size_value(); });
    rejects([] { (void)parse_json(std::string(257,'[')+std::string(257,']')); });
}

void run_cases(const Path& base) {
    Array w{{3,4,6},std::vector<double>(72,1)};
    Array t{{3,4,6,3},std::vector<double>(216)};
    for (std::size_t i=0;i<72;++i) t.data[3*i]=0.5;
    save_array(base/"t.npy",t,"<f4");
    save_array(base/"w.npy",w);
    save_array(base/"m.npy",w,"|b1");
    auto desc=[&](const std::string& name) {
        return R"({"path":)"+quote_json(name)+R"(,"sha256":)"+quote_json(file_hash(base/name))+"}";
    };
    const std::string common=R"("frame":"lab","sheet_step":1,"calibration":"linear",
        "grid":{"origin_xyz":[-1,0,3],"spacing_xyz":[2,3,4],"shape_zyx":[3,4,6]},
        "observations":{"target":)"+desc("t.npy")+R"(,"weights":)"+desc("w.npy")+
        R"(,"observed":)"+desc("m.npy")+"}";
    auto recipe=[&](const std::string& extra) {
        return read_recipe(parse_json(R"({"schema":"sprezzatura-native-v1",)"+common+extra+"}"),base);
    };
    auto legacy=read_recipe(parse_json(R"({"schema":"winding-field-run-v1",)"+common+
        R"(,"voxel_um":1,"execution":{"chunk":8,"halo":0,"sweeps":1}})"),base);
    auto held=recipe(R"(,"solver":{"mode":"session","spill_rows":true})");
    auto direct=recipe(R"(,"solver":{"rtol":1e-11})");
    auto session=recipe(R"(,"solver":{"mode":"session"})");
    auto blocks=recipe(R"(,"solver":{"mode":"session","block_size":17})");
    auto amg=recipe(R"(,"solver":{"mode":"session","preconditioner":"amg"})");
    std::vector<Recipe> requests{legacy,held,direct,session,blocks,amg};
    std::size_t index=0;
    for (const auto& r:requests) {
        RunOptions opt;
        opt.output=base/std::to_string(index++);
        opt.binary_sha256=std::string(64,'a');
        check(parse_json(plan(r)).at("stages").array().size()==2,"wrong plan");
        if (r.persistent) opt.iterations=0;
        auto result=parse_json(run(r,opt));
        rejects([&] { run(r,opt); });
        if (r.persistent) {
            check(result.at("status").str()=="PAUSED","not paused");
            check(parse_json(verify(opt)).at("status").str()=="PAUSED","uncommitted field");
            check(parse_json(verify(opt,2)).at("status").str()=="PAUSED","chunked pause lost cursor");
            check(!fs::exists(opt.output/"field"),"published failed field");
            // The small AMG problem can converge on its first step.
            if (r.solver.preconditioner!="amg") {
                opt.iterations=3;
                check(parse_json(resume(opt)).at("status").str()=="PAUSED","premature convergence");
                opt.iterations=1;
                rejects([&]{ resume(opt); });
            }
            opt.iterations.reset();
            result=parse_json(resume(opt));
        }
        check(result.at("status").str()=="COMPLETE","unfinished field");
        check(parse_json(verify(opt)).at("receipt_sha256").str()==result.at("receipt_sha256").str(),
              "receipt changed");
        if (r.persistent)
            check(parse_json(verify(opt,2)).at("receipt_sha256").str()==result.at("receipt_sha256").str(),
                  "chunked verification changed receipt");
        auto output=load_array(opt.output/"field/data/field.npy");
        check(output.shape==w.shape,"field dimensions");
        for (std::size_t n=0;n<72;++n)
            check(std::abs(output.data[n]-double(n%6))<1e-8,"incorrect physical gradient");
        auto mismatch=opt;
        mismatch.binary_sha256[5]='b';
        rejects([&]{ verify(mismatch); });
        fs::rename(opt.output/"prepare",opt.output/"lost");
        rejects([&]{ resume(opt); });
        check(!fs::exists(opt.output/"prepare"),"regenerated a missing predecessor");
    }
    for (auto extra:{R"(,"invalid":1)",R"(,"solver":{"mode":"session","rtol":1e-9})",
                     R"(,"solver":{"workers":5})",R"(,"solver":{"device":"cuda:01"})",
                     R"(,"solver":{"method":"relations","outer_iterations":1000001})",
                     R"(,"surface":{"level":1,"width":8192,"height":4096})",
                     R"(,"surface":{"level":1,"spiral":{"umbilicus":[],"columns":4,"rows":5,"z_start":0,"z_step":1}})",
                     R"(,"solver":{"device":"gpu"})",R"(,"reference":"w.npy")",R"(,"mask":"m.npy")"})
        rejects([&]{ recipe(extra); });
    rejects([&]{ recipe(R"(,"surface":{"level":1,"offsets_um":[0]})"); });
    rejects([&]{ recipe(R"(,"solver":{"method":"schwarz","coarse_factor":1})"); });
    rejects([&]{ recipe(R"(,"ct":"w.npy")"); });
    fs::create_symlink("w.npy",base/"left");
    fs::create_symlink("m.npy",base/"right");
    const auto refs=R"(,"reference":"left","reference_weight":"right")";
    auto before=recipe(refs);
    fs::rename(base/"left",base/"swap");
    fs::rename(base/"right",base/"left");
    fs::rename(base/"swap",base/"right");
    check(before.digest!=recipe(refs).digest,"role swap accepted");
    std::ofstream(base/"w.npy",std::ios::app) << "corrupt";
    rejects([&] { confirm_sources(held); });
    rejects([&] { recipe(""); });
}

void calibrated_tiles(const Path& base) {
    Array raw{{2,3,5},std::vector<double>(30)};
    for (std::size_t i=0;i<30;++i) raw.data[i]=2*double(i%5)+0.5;
    save_array(base/"tile.npy",raw);
    save_array(base/"phase.npy",Array{raw.shape,std::vector<double>(30,1)});
    auto recipe=read_recipe(parse_json(R"({
      "schema":"sprezzatura-native-v1","frame":"lab","calibration":"2 units per turn",
      "sheet_step":2,"grid":{"shape_zyx":[2,3,5]},
      "merge":{"join":"none","overlap":0,"phase_weights":"phase.npy",
               "tiles":[{"lo":[0,0,0],"field":"tile.npy"}]}
    })"),base);
    RunOptions opt;
    opt.output=base/"tiles";
    opt.binary_sha256=std::string(64,'c');
    const auto data=parse_json(run(recipe,opt)).at("result");
    check(std::abs(data.at("phase_offset").number()-.25)<1e-12,"tile phase is not in turns");
    check(std::abs(data.at("levels").array().at(0).number()-2.5)<1e-12,"wrong raw level");
    check(load_array(opt.output/"field/data/field.npy").data==raw.data,"tile unit conversion");
}

void masked_qual(const Path& base) {
    Array mask{{64,32,32},std::vector<double>(64*32*32,1)};
    Array probabilities{{2,64,32,32},std::vector<double>(2*64*32*32)};
    for (int i=0;i<64*32*32;++i) {
        const double x=i%32-14.5, y=i/32%32-14.5;
        probabilities.data[i]=std::exp(-(x*x+y*y)/10.);
    }
    save_array(base/"vh.npy",probabilities);
    Recipe r;
    r.shape={64,32,32};
    r.qual.path=base/"vh.npy";
    check(!constraints_for(r,mask).weights.data.empty(),"missing Qual fibre");
    std::fill(mask.data.begin(),mask.data.end(),0);
    check(constraints_for(r,mask).weights.data.empty(),"unsupported fibre contributed constraints");
}
} // namespace

int main() try {
    Scratch scratch;
    json_cases();
    run_cases(scratch.dir);
    calibrated_tiles(scratch.dir);
    masked_qual(scratch.dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
