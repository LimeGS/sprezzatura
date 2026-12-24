#include "wf/infer_tiles.hpp"
#include "wf/arrays.hpp"
#include "wf/winding_import.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
namespace fs=std::filesystem;
using namespace wf::flow;

void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<typename F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) {return;}
    throw std::runtime_error("expected prediction refusal");
}
struct Scratch {
    Path dir;
    Scratch() {
        auto name=(fs::temp_directory_path()/"wf-model-XXXXXX").string();
        check(mkdtemp(name.data()),"scratch");
        dir=name;
    }
    ~Scratch() {std::error_code ec;fs::remove_all(dir,ec);}
};

int provider(char** argv) {
    const Path dir=argv[4];
    const Path weights=argv[3];
    const std::string model=argv[1];
    std::string mode;
    std::ifstream(weights)>>mode;
    std::ofstream(weights.parent_path()/"starts",std::ios::app)<<"s";
    char command;
    while (::read(0,&command,1)==1) {
        if (command!='P' || mode=="fail") return 1;
        auto ct=load_array(dir/"ct.npy");
        if (model=="winding-surface") {
            auto probability=ct,phase=ct;
            Array normal{ct.shape,std::vector<double>(3*ct.data.size())};
            Array embedding{ct.shape,std::vector<double>(2*ct.data.size())};
            normal.shape.push_back(3);
            embedding.shape.push_back(2);
            bool invert=ct.data[0]>0;
            for (std::size_t i=0;i<ct.data.size();++i) {
                probability.data[i]=mode=="invalid"?1.25:.875;
                phase.data[i]=invert ? 12-ct.data[i]/4 : ct.data[i]/4;
                normal.data[3*i]=invert?-1:1;
                embedding.data[2*i]=3;
                embedding.data[2*i+1]=4;
            }
            save_array(dir/"surface_prob.npy",probability,"<f4");
            save_array(dir/"phase.npy",phase,"<f4");
            save_array(dir/"normal_xyz.npy",normal,"<f4");
            if (mode!="partial") save_array(dir/"embedding.npy",embedding,"<f4");
            if (mode=="extra") std::ofstream(dir/"foo")<<"unexpected";
            if (mode=="tamper") std::ofstream(dir/"ct.npy",std::ios::app)<<"bad";
        } else {
            const std::size_t size=model=="sd2"?112:128;
            check(ct.shape==std::vector<std::size_t>({size,size,size}),"bad canonical window");
            const bool straight=mode=="straight";
            check(ct.data.front()==0 && ct.data.back()==(straight?31:55),"wrong CT halo");
            for (auto& x:ct.data) x=straight ? (int(x)%4<2?.5:.2) : x/255.;
            save_array(dir/"presence.npy",ct,"<f4");
            if (model=="fibre-maps") {
                auto qual=ct;
                qual.shape.push_back(2);
                qual.data.resize(2*ct.data.size());
                for (std::size_t i=0;i<ct.data.size();++i) {
                    qual.data[2*i]=ct.data[i];
                    qual.data[2*i+1]=.25;
                    if (straight) {
                        const double x=i%size-54.5,y=i/size%size-54.5;
                        qual.data[2*i]=std::exp(-(x*x+y*y)/10.);
                        qual.data[2*i+1]=0;
                    }
                }
                if (mode=="bad-layout") qual.shape={2,size,size,size};
                save_array(dir/"qual.npy",qual,"<f4");
            }
        }
        if (::write(0,"Y",1)!=1) return 2;
    }
    return mode=="late"?3:0;
}

void winding_case(const Path& root,const Path& exe,bool keep=false) {
    Array scan{{6,8,24},std::vector<double>(6*8*24)};
    for (std::size_t i=0;i<scan.data.size();++i) scan.data[i]=i%24;
    save_array(root/"ct.npy",scan,"|u1");
    const auto config=root/"ct.json",weight=root/"weights";
    std::ofstream(config)<<R"({"schema":"sprezzatura-native-v1","frame":"test",
    "calibration":"four voxels per period","sheet_step":1,
    "grid":{"shape_zyx":[6,8,24],"origin_xyz":[10,20,30],"spacing_xyz":[2,3,4]},
    "ct":"ct.npy","surface":{"level":2.125,"offsets_um":[-1,0,1]},
    "inference_tiles":{"shape_zyx":[6,8,16],"overlap_zyx":[0,0,8]}})";
    RunOptions options;
    options.output=root/"winding";
    options.binary_sha256=file_hash(exe);
    auto run_tiles=[&]{return parse_json(infer_tiles(config,exe,weight,"winding-surface","cpu",options));};
    std::ofstream(weight)<<"ok";
    options.stop=[&]{return fs::exists(options.output/"partial/tiles/z000_y000_x000");};
    const auto paused=run_tiles();
    check(paused.at("status").str()=="PAUSED" && paused.at("tiles").size_value()==1,"expected pause");
    options.stop={};
    std::ofstream(weight)<<"bad";
    reject(run_tiles);
    std::ofstream(weight)<<"ok";
    auto report=run_tiles();
    check(report.at("tiles").size_value()==2 && report.at("status").str()=="PREDICTED","expected resume");
    check(run_tiles().dump()==report.dump() && fs::file_size(root/"starts")==2,"unexpected provider launch");
    const auto dir=options.output/"complete";
    auto recipe=read_recipe(read_json(dir/"recipe.json"),dir);
    check(recipe.predictions.size()==2 && recipe.predictions[1].offset==Shape{0,0,8},"incorrect origin");
    auto material=winding_embedding(recipe.predictions[0].embedding)(0);
    check(std::abs(material[0]-.6)<1e-6 && std::abs(material[1]-.8)<1e-6,"embedding lost");
    RunOptions solve;
    solve.output=root/"run";
    solve.binary_sha256=options.binary_sha256;
    fs::remove(weight);
    check(parse_json(run(recipe,solve)).at("status").str()=="COMPLETE","frozen run failed");
    auto field=load_array(solve.output/"field/data/field.npy");
    for (std::size_t i=0;i<field.data.size();++i)
        check(std::abs(field.data[i]-(i%24)/4.)<1e-6,"incorrect orientation");
    std::ofstream(weight)<<"ok";
    if (keep) return;
    std::ofstream(dir/"tiles/z000_y000_x000/tile.npz",std::ios::app)<<"changed";
    reject(run_tiles);
    for (std::string mode:{"fail","invalid","partial","extra","late","tamper"}) {
        options.output=root/mode;
        std::ofstream(weight)<<mode;
        reject(run_tiles);
        if (mode=="late") reject(run_tiles);
        check(!fs::exists(options.output/"complete"),"published a failed inference");
    }
}

void presence_case(const Path& root,const Path& exe,bool keep=false) {
    Array ct{{6,8,56},std::vector<double>(6*8*56)};
    for (std::size_t i=0;i<ct.data.size();++i) ct.data[i]=i%56;
    save_array(root/"scan.npy",ct,"|u1");
    const auto config=root/"windows.json",weights=root/"network";
    std::ofstream(weights)<<"ok";
    std::ofstream(config)<<R"({"schema":"sprezzatura-native-v1","frame":"test",
    "calibration":"unit pitch","sheet_step":1,
    "grid":{"shape_zyx":[5,6,44],"origin_xyz":[3,2,1],"spacing_xyz":[1,1,1]},
    "ct":{"path":"scan.npy","lo":[1,2,3],"hi":[6,8,47]},
    "inference_tiles":{"invalid_value":17}})";
    for (std::string model:{"sd2","fibre-maps"}) {
        RunOptions options;
        options.output=root/model;
        options.binary_sha256=file_hash(exe);
        const auto starts=fs::file_size(root/"starts");
        auto report=parse_json(infer_tiles(config,exe,weights,model,"cpu",options));
        check(report.at("tiles").size_value()==(model=="sd2"?2u:1u),"bad canonical windows");
        check(fs::file_size(root/"starts")==starts+1,"model reloaded");
        const auto dir=options.output/"complete";
        auto r=read_recipe(read_json(dir/"recipe.json"),dir);
        check(read_json(dir/"prepare.json").dump()==read_json(dir/"recipe.json").dump(),
              "preparation and resident model inputs diverged");
        const auto scores=r.presence.read(),validity=r.validity.read();
        auto qual=r.qual?r.qual.read():Array{};
        for (std::size_t i=0;i<scores.data.size();++i) {
            double x=i%44+3,expected=x==17 ? 0 : x/255;
            check(std::abs(scores.data[i]-expected)<1e-7 && validity.data[i]==double(x!=17),"wrong score");
            if (model=="fibre-maps") {
                check(r.qual_layout=="ZYX2" && std::abs(qual.data[2*i]-expected)<1e-7 &&
                      qual.data[2*i+1]==(x==17?0:.25),"wrong Qual channels");
            }
        }
    }
    if (keep) fs::copy_file(config,root/"wide.json");
    // This selection has only three native samples in Z. Preserve inference
    // and require explicit opt-in for any presence-only reconstruction.
    std::ofstream(config)<<R"({"schema":"sprezzatura-native-v1","frame":"test",
    "calibration":"unit pitch","sheet_step":1,
    "grid":{"shape_zyx":[3,6,44],"origin_xyz":[3,2,1],"spacing_xyz":[1,1,1]},
    "ct":{"path":"scan.npy","lo":[1,2,3],"hi":[4,8,47]},
    "inference_tiles":{"invalid_value":17}})";
    RunOptions options;
    options.output=root/"narrow";
    options.binary_sha256=file_hash(exe);
    auto tiles=[&]{return parse_json(infer_tiles(config,exe,weights,"fibre-maps","cpu",options));};
    const auto report=tiles();
    check(report.at("qual_fibres").str()=="AXIS_OUT_OF_RANGE" &&
          report.at("status").str()=="PREDICTED","unsupported fibre shape not identified");
    const auto prepare=read_json(report.at("prepare").str());
    const auto fallback=read_json(report.at("prepare_presence_only").str());
    check(prepare.has("fibres") && !fallback.has("fibres") &&
          prepare.at("presence").dump()==fallback.at("presence").dump(),"incorrect presence opt-in");
    const auto dir=options.output/"complete";
    const auto receipt=read_json(dir/"receipt.json");
    check(report.at("ct_grid").dump()==receipt.at("ct_grid").dump() &&
          report.at("ct_grid").at("origin_xyz").dump()=="[0,0,0]" &&
          report.at("ct_grid").at("spacing_xyz").dump()=="[1,1,1]","lost original CT geometry");
    check(receipt.at("outputs").at("prepare-presence-only.json").str()==
          file_hash(dir/"prepare-presence-only.json"),"unbound presence opt-in");
    check(tiles().dump()==report.dump(),"rechecking narrow inference");
    if (keep) return;
    std::ofstream(dir/"prepare-presence-only.json")<<"{}";
    reject(tiles);
    options.output=root/"bad-layout";
    std::ofstream(weights)<<"bad-layout";
    reject(tiles);
    check(!fs::exists(options.output/"complete"),"published channel-first Qual maps");
}

void qual_case(const Path& root,const Path& exe,bool keep=false) {
    Array ct{{64,32,32},std::vector<double>(64*32*32)};
    for (std::size_t i=0;i<ct.data.size();++i) ct.data[i]=i%32;
    save_array(root/"straight.npy",ct,"|u1");
    const auto config=root/"straight.json",weights=root/"straight-weights";
    std::ofstream(weights)<<"straight";
    std::ofstream(config)<<R"({"schema":"sprezzatura-native-v1","frame":"test",
    "calibration":"striped CT","sheet_step":1,
    "grid":{"shape_zyx":[64,32,32],"origin_xyz":[1,2,3],"spacing_xyz":[1,1.5,2]},
    "ct":"straight.npy","inference_tiles":{"invalid_value":255}})";
    RunOptions options;
    options.output=root/"straight";
    options.binary_sha256=file_hash(exe);
    auto tiles=[&]{return parse_json(infer_tiles(config,exe,weights,"fibre-maps","cpu",options));};
    const auto report=tiles();
    check(report.at("tiles").size_value()==2 && report.at("qual_fibres").str()=="INCLUDED" &&
          !report.has("prepare_presence_only"),"missing Qual preparation");
    const auto dir=options.output/"complete";
    const auto prepare=read_json(report.at("prepare").str());
    check(prepare.dump()==read_json(report.at("recipe").str()).dump(),"Qual recipe mismatch");
    const auto& fibres=prepare.at("fibres");
    check(fibres.at("layout").str()=="ZYX2" && !fibres.has("support") &&
          fibres.at("qual").at("sha256").str()==file_hash(dir/"qual.npy"),"missing pinned fibres");
    const auto r=read_recipe(prepare,dir);
    const auto obs=observe(r);
    const auto constraints=constraints_for(r,obs.mask);
    check(constraints.weights.data.size()==152 && constraints.nodes.data.front()==1486 &&
          constraints.nodes.data.back()==63983,"fibre did not cross the tile boundary");
    if (keep) return;
    std::ofstream(dir/"qual.npy",std::ios::app)<<"changed";
    reject([&]{(void)read_recipe(prepare,dir);});
    reject(tiles);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==6 && std::string(argv[5])=="--tiles") return provider(argv);
    auto exe=fs::canonical(argv[0]);
    if (argc==3 && std::string(argv[1])=="--parity-fixture") {
        check(fs::create_directory(argv[2]),"choose a new fixture directory");
        winding_case(argv[2],exe,true);
        presence_case(argv[2],exe,true);
        return 0;
    }
    if (argc==3 && std::string(argv[1])=="--fixture") {
        check(fs::create_directory(argv[2]),"choose a new fixture directory");
        winding_case(argv[2],exe,true);
        return 0;
    }
    if (argc==3 && std::string(argv[1])=="--qual-fixture") {
        check(fs::create_directory(argv[2]),"choose a new fixture directory");
        qual_case(argv[2],exe,true);
        return 0;
    }
    check(argc==1,"unknown test arguments");
    Scratch root;
    winding_case(root.dir,exe);
    presence_case(root.dir,exe);
    qual_case(root.dir,exe);
    return 0;
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
