#include "wf/prepare_grid.hpp"
#include "../src/workflow/winding_pages.hpp"
#include "wf/winding_import.hpp"
#include "wf/volume.hpp"
#include "wf/sweeps.hpp"
#include "wf/arrays.hpp"
#include "afv_fixture.hpp"
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
void write(const Path& p, const std::string& contents) {
    std::ofstream out(p,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out << contents;
    out.close();
}

std::string little(std::uint64_t n, int size) {
    std::string result;
    for (int i=0; i<size; ++i) {
        result+=static_cast<char>(n&255);
        n>>=8;
    }
    return result;
}

// NumPy's savez uses ZIP64 local records even for tiny arrays.
void archive(const Path& file, const std::map<std::string,Array>& members) {
    std::string local,central;
    for (const auto& [key,array] : members) {
        const auto name=key+".npy";
        const auto tmp=file.parent_path()/name;
        save_array(tmp,array,"<f4");
        std::ifstream in(tmp,std::ios::binary);
        std::string bytes(std::istreambuf_iterator<char>(in),{});
        in.close();
        fs::remove(tmp);
        if (key=="embedding") {
            // The producer stores FP16. Our NPY writer normally emits FP32.
            bytes.resize(bytes.size()-4*array.data.size());
            bytes.replace(bytes.find("<f4"),3,"<f2");
            for (auto value : array.data) bytes+=little(value==3 ? 0x4200 : 0x4400,2);
        }
        auto crc=crc32(0,reinterpret_cast<const Bytef*>(bytes.data()),static_cast<uInt>(bytes.size()));
        auto base=little(45,2)+little(0,8)+little(crc,4);
        central+=little(0x02014b50,4)+little(45,2)+base+little(bytes.size(),4)+little(bytes.size(),4)
            +little(name.size(),2)+little(0,12)+little(local.size(),4)+name;
        local+=little(0x04034b50,4)+base+little(0xffffffff,4)+little(0xffffffff,4)
            +little(name.size(),2)+little(20,2)+name+little(1,2)+little(16,2)
            +little(bytes.size(),8)+little(bytes.size(),8)+bytes;
    }
    write(file,local+central+little(0x06054b50,4)+little(0,4)+little(members.size(),2)
        +little(members.size(),2)+little(central.size(),4)+little(local.size(),4)+little(0,2));
}

void tile(const Path& file, bool right, bool legacy, bool reduced=false, double left_gradient=.125) {
    constexpr std::size_t n=6*8*16;
    Array probability{{6,8,16},std::vector<double>(n,.875)};
    Array phase=probability;
    Array normal{{6,8,16,3},std::vector<double>(3*n)};
    Array embedding{{6,8,16,2},std::vector<double>(2*n)};
    for (std::size_t i=0; i<n; ++i) {
        const double x=(right ? 8 : 0)+i%16;
        phase.data[i]=right ? 12-x/4 : x/4;
        normal.data[legacy ? i : 3*i]=right ? -1 : 1;
        embedding.data[2*i]=3;
        embedding.data[2*i+1]=4;
    }
    if (reduced) {
        // Stored orientation and gradients differ from local phase derivatives.
        auto gradient=normal, feather=probability;
        for (std::size_t i=0; i<n; ++i) {
            gradient.data[3*i]=right ? -.5 : left_gradient;
            feather.data[i]=right ? .25 : .75;
        }
        archive(file,{{"normal_xyz",normal},{"phase",phase},{"surface_prob",probability},
                      {"grad_phi_xyz",gradient},{"feather",feather}});
    } else if (legacy) {
        normal.shape={3,6,8,16};
        probability.shape=phase.shape={1,6,8,16};
        probability.data[0]=0;
        archive(file,{{"normal",normal},{"phase",phase},{"band_p",probability}});
    } else {
        Source generated;
        generated.winding_shape={6,8,16};
        archive(file,{{"normal_xyz",normal},{"phase",phase},{"surface_prob",probability},
                      {"embedding",embedding},{"feather",read_winding_member(generated)}});
    }
}

std::string fixture(const Path& dir, bool legacy=false) {
    check(fs::create_directories(dir),"fixture requires a new directory");
    fs::create_directory(dir/"tiles");
    Array ct{{6,8,24},std::vector<double>(6*8*24)};
    for (std::size_t i=0; i<ct.data.size(); ++i) ct.data[i]=10*(i%24);
    save_array(dir/"ct.npy",ct,"|u1");
    auto left=dir/"tiles/left.npz", right=dir/"tiles/right.npz";
    tile(left,false,legacy);
    tile(right,true,false);
    auto manifest=R"({"schema":"winding-tiles-v1","frame":"synthetic/planar","voxel_um":3,
        "spacing_xyz":[2,3,4],"tiles":[{"id":"left","path":"tiles/left.npz","sha256":)"
        +quote_json(file_hash(left))+R"(,"origin_xyz":[10,20,30],"shape_zyx":[6,8,16]},
        {"id":"right","path":"tiles/right.npz","sha256":)"+quote_json(file_hash(right))
        +R"(,"origin_xyz":[26,20,30],"shape_zyx":[6,8,16],"spacing_xyz":[2,3,4]}]})";
    write(dir/"winding_tiles.json",manifest);
    write(dir/"recipe.json",R"({"schema":"sprezzatura-native-v1","frame":"synthetic/planar",
        "calibration":"four voxels per turn","sheet_step":1,"ct":"ct.npy",
        "grid":{"shape_zyx":[6,8,24],"origin_xyz":[10,20,30],"spacing_xyz":[2,3,4]},
        "winding_manifest":"winding_tiles.json","solver":{"mode":"session","maxiter":1000},
        "surface":{"level":2.125,"pitch_um":1,"offsets_um":[-1,0,1]}})");
    return manifest;
}

void validate(const Path& dir, bool legacy) {
    const auto r=read_recipe(read_json(dir/"recipe.json"),dir);
    check(r.inputs.size()==4 && r.ordered_sources.size()==4,"incomplete input identity");
    check(r.predictions.size()==2 && r.predictions[1].offset==Shape{0,0,8},"tile layout");
    check(bool(r.predictions[0].embedding)!=legacy,"optional embedding");
    auto embedding=r.predictions[1].embedding.read();
    check(std::abs(embedding.data.at(0)-.6)<1e-6 && std::abs(embedding.data.at(1)-.8)<1e-6,"embedding");
    auto vector=winding_embedding(r.predictions[1].embedding);
    check(vector(6*8*16-1)==std::vector<double>({embedding.data[0],embedding.data[1]}),
          "FP16 vector access");
    check(std::abs(r.predictions[0].feather.read().data.at(0)-1./96)<1e-6,"feather");
    const auto obs=observe(r);
    check(obs.mask.data.size()==6*8*24,"wrong grid");
    for (std::size_t i=0; i<obs.mask.data.size(); ++i) {
        const bool active=!legacy || i!=0;
        check(obs.mask.data[i]==active,"probability mask");
        check(obs.target.data[3*i]==(active ? .125 : 0) && !obs.target.data[3*i+1] &&
              !obs.target.data[3*i+2],"wrong physical gradient or orientation");
    }
}

void streamed(const Path& dir, bool global=false) {
    Fixture f;
    auto doc=read_json(dir/"recipe.json").object();
    doc.erase("surface");
    doc.erase("solver");
    doc.erase("ct");
    const auto config=dir/"prepare.json";
    // The right reduced tile contributes just one column to this crop.
    if (global) {
        doc["grid"]=parse_json(R"({"shape_zyx":[6,8,9],"origin_xyz":[10,20,30],"spacing_xyz":[2,3,4]})");
        f.make();
        f.single_edge({3,2,3},{6,2,3});
        write(f.frame,R"({"source":"s3://scan/data set","origin_xyz_um":[10,20,30],"spacing_xyz_um":[2,3,4]})");
        doc["fibres"]=Json(Json::Object{{"afv",Json(f.path.string())},{"geometry",Json(f.frame.string())},
                                       {"winding_cuts",Json(true)}});
    }
    write(config,Json(doc).dump());
    RunOptions request;
    request.output=dir/"observations";
    request.binary_sha256=std::string(64,'b');
    request.stop=[&] {return fs::exists(request.output/"aligned-0");};
    auto launch=[&]{return parse_json(scroll_prepare(config,request));};
    check(launch().at("status").str()=="PAUSED" && !fs::exists(request.output/"complete"),
          "unexpected tile preparation progress");
    request.stop={};
    const auto result=launch();
    check(result.at("status").str()=="COMPLETE" && launch().dump()==result.dump(),"sealed preparation");
    const auto saved=request.output/"complete";
    const auto measured=observe(read_recipe(read_json(saved/"solve.json"),saved));
    const auto expected=observe(read_recipe(Json(doc),dir));
    check(measured.target.data==expected.target.data && measured.weights.data==expected.weights.data &&
          measured.mask.data==expected.mask.data,"streaming changed winding products");
    const auto signs=read_json(request.output/"alignment/receipt.json").at("signs").dump();
    check(signs==(global ? "[-1,1]" : "[1,-1]"),"sign solution changed");
    if (global) {
        check(measured.target.data.at(0)==-.125 && measured.target.data.at(3*8)==-.21875,
              "stored gradient, feather or sign lost on thin crop");
        auto solve=request;
        solve.output=dir/"thin-solve";
        check(parse_json(scroll_solve(saved/"solve.json",solve)).at("afv_cuts").size_value()==1,
              "thin crop prevented an AFV cut");
        const auto original=read_json(dir/"winding_tiles.json");
        const auto tile_path=dir/"tiles/right.npz";
        std::map<std::string,Array> members;
        for (const auto& key:npz_keys(tile_path)) members.emplace(key,load_npz(tile_path,key));
        for (const auto* key:{"normal_xyz","grad_phi_xyz"}) {
            auto bad=members;
            bad.at(key).shape[2]=15;
            bad.at(key).data.resize(6*8*15*3);
            const auto damaged=dir/"tiles/bad.npz";
            archive(damaged,bad);
            auto manifest=original.object();
            auto tiles=manifest.at("tiles").array();
            auto right=tiles.back().object();
            right["path"]=Json(std::string("tiles/bad.npz"));
            right["sha256"]=Json(file_hash(damaged));
            tiles.back()=Json(std::move(right));
            manifest["tiles"]=Json(std::move(tiles));
            write(dir/"bad-manifest.json",Json(std::move(manifest)).dump());
            auto replay=read_json(saved/"solve.json").object();
            auto fibres=replay.at("fibres").object();
            fibres["winding_manifest"]=Json((dir/"bad-manifest.json").string());
            replay["fibres"]=Json(std::move(fibres));
            write(saved/"bad.json",Json(std::move(replay)).dump());
            solve.output=dir/key;
            try { (void)scroll_solve(saved/"bad.json",solve); }
            catch (const std::exception& e) {
                check(std::string(e.what()).find(key)!=std::string::npos && !fs::exists(solve.output),
                      "invalid winding vector must fail before publishing");
                continue;
            }
            throw std::runtime_error("accepted malformed winding vector");
        }
        fs::remove(saved/"bad.json");
    }
    std::ofstream(request.output/"aligned-1/tile.npy",std::ios::app)<<"broken";
    try { launch(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("accepted damaged tile cache");
}

void volume(const Path& dir, bool run, bool use_pair=true, float end_x=0) {
    // Use the signed prediction grid, same-fibre stencils and a separate
    // sampling CT. Verify both the published render and input identities.
    auto doc=read_json(dir/"recipe.json").object();
    doc.erase("ct");
    doc.erase("surface");
    doc["solver"]=parse_json(R"({"method":"schwarz","chunk":32,"spill_rows":true})");
    if (use_pair) doc["fibres"]=parse_json(R"({"fibre_pairs":"pairs.bin","spacing_um":[2,3,4],"origin_um":[10,20,30]})");
    write(dir/"source.json",Json(doc).dump());
    const float pair[]{0,0,0,end_x,3,2,1};
    write(dir/"pairs.bin","SPZPAIR1"+std::string(reinterpret_cast<const char*>(pair),sizeof(pair))+little(0,4));
    const auto file=dir/"volume.json";
    write(file,R"({"schema":"sprezzatura-volume-v1","source":"source.json","ct":"ct.npy",
        "ct_grid":{"origin_xyz":[10,20,30],"spacing_xyz":[2,3,4]},
        "surface":{"slab_cells":2,"level":-2.125,"pitch_um":1,"offsets_um":[-1,0,1]}})");
    if (!run) return;
    RunOptions op;
    op.output=dir/"volume";
    op.binary_sha256=std::string(64,'a');
    const auto receipt=parse_json(scroll_run(file,op));
    check(receipt.at("status").str()=="COMPLETE" && receipt.at("global_converged").boolean() &&
          receipt.at("stencil_rows").size_value()==1 && scroll_run(file,op)==receipt.dump(),
          "combined winding and fibre product replay");
    const auto pins=read_json(op.output/"VOLUME.json").at("inputs");
    for (const auto* name:{"pairs.bin","winding_tiles.json","tiles/left.npz","tiles/right.npz"})
        check(pins.at(fs::canonical(dir/name).string()).str()==file_hash(dir/name),"volume input not pinned");
    std::ofstream(dir/"pairs.bin",std::ios::app)<<"changed";
    try { scroll_run(file,op); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("sealed volume accepted changed fibre pairs");
}

void reduced(const Path& dir, bool global, bool run=true, double left_gradient=.125,
             bool use_pair=true, float end_x=0) {
    fixture(dir);
    const auto manifest=dir/"winding_tiles.json";
    auto meta=read_json(manifest).object();
    auto list=meta.at("tiles").array();
    for (std::size_t i=0;i<list.size();++i) {
        auto entry=list[i].object();
        const auto path=dir/entry.at("path").str();
        tile(path,i!=0,false,true,left_gradient);
        entry["sha256"]=Json(file_hash(path));
        list[i]=Json(entry);
    }
    meta["tiles"]=Json(list);
    if (global) meta["tile_signs"]=parse_json("[-1,1]");
    write(manifest,Json(meta).dump());
    if (run) streamed(dir,global);
    if (global) volume(dir,run,use_pair,end_x);
}

// An equal-x pair already fits the planar solution. Move its second endpoint
// across the gradient so an ignored constraint changes the sampled product.
void sensitivity(const Path& root) {
    struct Product {
        Array target,field;
        std::string x,ct;
    };
    auto solve=[](const Path& dir,bool paired,double gradient) {
        reduced(dir,true,false,gradient,paired,8.25f);
        RunOptions options;
        options.output=dir/"result";
        options.binary_sha256=std::string(64,'a');
        const auto result=parse_json(scroll_run(dir/"volume.json",options));
        const auto receipt=read_json(options.output/"solve/complete/receipt.json");
        check(result.at("status").str()=="COMPLETE" && result.at("global_converged").boolean() &&
              receipt.at("relative").number()<=1e-8 &&
              result.at("stencil_rows").size_value()==(paired ? 1u : 0u),"sensitivity solve");
        return Product{load_array(options.output/"prepare/complete/target.npy"),
                       load_array(options.output/"solve"/receipt.at("field").str()),
                       file_hash(options.output/"products/render/data/tifxyz/x.tif"),
                       file_hash(dir/"ct.npy")};
    };
    const auto original=solve(root/"original",true,.125);
    const auto unpaired=solve(root/"unpaired",false,.125);
    const auto adjusted=solve(root/"adjusted",true,.125*1.125);
    check(original.target.data==unpaired.target.data && original.target.data!=adjusted.target.data,
          "incorrect source of the prepared gradient");
    for (const auto* other:{&unpaired,&adjusted}) {
        check(original.ct==other->ct && original.x!=other->x,"insensitive TIFXYZ coordinates");
        check(original.field.shape==other->field.shape,"sensitivity grid changed");
        double delta=0;
        for (std::size_t i=0;i<original.field.data.size();++i)
            delta=std::max(delta,std::abs(original.field.data[i]-other->field.data.at(i)));
        check(delta>1e-8,"insensitive field");
    }
}

void afv_manifest() {
    Fixture f;
    f.make();
    f.single_edge({9,2,3},{12,2,3});
    write(f.frame,R"({"source":"s3://scan/data set","origin_xyz_um":[10,20,30],"spacing_xyz_um":[2,3,4]})");
    const auto dir=f.folder/"manifest";
    fixture(dir);
    auto source=read_json(dir/"recipe.json").object();
    for (auto key:{"ct","solver","surface"}) source.erase(key);
    source["fibres"]=parse_json(R"({"afv":"../sample ?#%23.afv","geometry":"../geometry.json","cut_min_cosine":0.25})");
    const auto resident=read_recipe(Json(source),dir);
    check(constraints_for(resident,observe(resident).mask).weights.data.empty(),"expected cut in overlapping tiles");
    write(dir/"source.json",Json(source).dump());
    RunOptions options;
    options.output=dir/"prepare";
    options.binary_sha256=std::string(64,'c');
    scroll_prepare(dir/"source.json",options);
    auto solve=options.output/"complete/solve.json";
    options.output=dir/"solve";
    const auto result=parse_json(scroll_solve(solve,options));
    check(result.at("stencil_rows").size_value()==0 && result.at("afv_cuts").size_value()==1,
          "paged winding manifest missed a phase cut");
    write(dir/"tiles/right.npz","changed");
    reject([&]{scroll_solve(solve,options);});
}

void tests(const Path& dir) {
    for (const std::string key:{"count","pages","pages[0]"}) {
        auto root=parse_json(R"({"count":1,"pages":[]})").object();
        if (key=="pages[0]") root["pages"]=Json(Json::List{Json{}});
        else root[key]=Json{};
        try {
            winding_pages::visit(Json(root),dir,false,[](const auto&...){});
        } catch (const std::invalid_argument& e) {
            check(std::string(e.what()).find(key)!=std::string::npos,"wrong winding field");
            continue;
        }
        throw std::runtime_error("invalid winding field accepted");
    }
    afv_manifest();
    auto manifest=fixture(dir);
    validate(dir,false);
    streamed(dir);
    RunOptions options;
    options.output=dir/"run";
    options.binary_sha256=std::string(64,'a');
    const auto recipe=read_recipe(read_json(dir/"recipe.json"),dir);
    check(parse_json(run(recipe,options)).at("status").str()=="COMPLETE","run did not complete");
    check(parse_json(verify(options)).at("last_stage").str()=="render","render verification");
    const auto field=load_array(options.output/"field/data/field.npy");
    check(field.data.size()==6*8*24,"field shape");
    for (std::size_t i=0; i<field.data.size(); ++i)
        check(std::abs(field.data[i]-(i%24)/4.)<1e-7,"planar field mismatch");
    fixture(dir/"legacy",true);
    validate(dir/"legacy",true);
    streamed(dir/"legacy");
    reduced(dir/"global",true);
    reduced(dir/"reduced",false);
    sensitivity(dir/"sensitivity");
    auto reject=[&](const std::string& before, const std::string& after) {
        auto bad=manifest;
        bad.replace(bad.find(before),before.size(),after);
        write(dir/"winding_tiles.json",bad);
        try { (void)read_recipe(read_json(dir/"recipe.json"),dir); }
        catch (const std::exception&) { return; }
        throw std::runtime_error("accepted invalid tile manifest change to "+after);
    };
    reject("{",R"({"sync":null,)");
    reject("{",R"({"sync":1,)");
    reject("synthetic/planar","different");
    reject("[2,3,4]","[2,3,5]");
    reject("[26,20,30]","[27,20,30]");
    reject("[26,20,30]","[24,20,30]");
    auto incomplete=recipe;
    incomplete.predictions.clear();
    incomplete.inputs.clear();
    ::reject([&]{index_winding(incomplete,dir/"winding_tiles.json");});
    reject("[26,20,30]","[28,20,30]");
    reject("[6,8,16]","[6,8,15]");
    reject("\"right\"","\"left\"");
    reject(file_hash(dir/"tiles/left.npz"),std::string(64,'0'));
    reject("tiles/left.npz",(dir/"tiles/left.npz").string());
    reject("tiles/left.npz","tiles/../tiles/left.npz");
    fs::create_directory_symlink(dir/"tiles",dir/"link");
    reject("tiles/left.npz","link/left.npz");
    fs::create_symlink(dir/"tiles/left.npz",dir/"tiles/link.npz");
    reject("tiles/left.npz","tiles/link.npz");
    write(dir/"winding_tiles.json",manifest);
    const auto r=read_recipe(read_json(dir/"recipe.json"),dir);
    write(dir/"tiles/left.npz","tampered");
    try { confirm_sources(r); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("accepted mutated archive");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc==3 && std::string(argv[1])=="--fixture") {
        fixture(argv[2]);
        validate(argv[2],false);
        return 0;
    }
    if (argc==3 && std::string(argv[1])=="--reduced-fixture") {
        reduced(argv[2],true,false);
        return 0;
    }
    if (argc==3 && std::string(argv[1])=="--paged-fixture") {
        const Path dir=argv[2];
        reduced(dir,true,false);
        const auto path=dir/"winding_tiles.json";
        auto root=read_json(path).object();
        const auto& tiles=root.at("tiles").array();
        const auto& signs=root.at("tile_signs").array();
        Json::List entries;
        for (std::size_t i=0;i<tiles.size();++i)
            entries.emplace_back(Json::List{tiles[i],signs.at(i)});
        const auto page=dir/"signed-tiles-0.json";
        write(page,Json(entries).dump());
        root.erase("tiles");
        root.erase("tile_signs");
        root["schema"]=Json(std::string("winding-tiles-paged-v1"));
        root["count"]=parse_json(std::to_string(entries.size()));
        root["pages"]=Json(Json::List{Json(file_hash(page))});
        write(path,Json(root).dump());
        return 0;
    }
    check(argc==1,"usage: workflow_winding_import_test [--fixture | --reduced-fixture | --paged-fixture] NEW_DIR");
    auto tmp=(fs::temp_directory_path()/"winding-test-XXXXXX").string();
    check(mkdtemp(tmp.data()),"mkdtemp");
    try { tests(Path(tmp)/"case"); }
    catch (...) { fs::remove_all(tmp); throw; }
    fs::remove_all(tmp);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
