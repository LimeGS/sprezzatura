#include "wf/pipeline.hpp"
#include "wf/arrays.hpp"
#include "wf/render.hpp"
#include "wf/sheets.hpp"
#include "wf/volume.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
#include <zlib.h>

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
    for (auto settings:{R"({"mode":"resident","mode":"session","maxiter":1000})",
                        R"({"mode":"session","maxiter":1e3})",
                        R"({"mode":"session","maxiter":1000.0})",
                        R"({"mode":"session","maxiter":-0})"})
        rejects([&]{recipe(std::string(R"(,"solver":)")+settings);});
    check(recipe(R"(,"solver":{"mode":"session","maxiter":1000})").solver.maxiter==1000,
          "session integer budget changed");
    auto bad_field=[&](const std::string& extra,const std::string& field) {
        try { (void)recipe(extra); }
        catch (const std::invalid_argument& e) {
            check(std::string(e.what()).find(field)!=std::string::npos,field.c_str());
            return;
        }
        throw std::runtime_error("invalid field accepted: "+field);
    };
    for (const std::string key:{"jump_guard_turns","max_sheet_fraction","width","height"})
        bad_field(",\"surface\":{\"level\":1,\""+key+"\":null"+
                  (key=="height" ? ",\"width\":2}" : "}"),key);
    bad_field(R"(,"surface":{"level":1,"flattening":"cuda-slim","cudss":null})","cudss");
    bad_field(R"(,"surface":{"level":1,"width":1,"height":20})","surface.width must be at least 2");
    bad_field(R"(,"surface":{"level":1,"width":20,"height":1})","surface.height must be at least 2");
    bad_field(R"(,"surface":{"level":1,"width":20,"height":20,"pitch_um":1})",
              "surface.pitch_um conflicts with pixel dimensions");
    bad_field(R"(,"tifxyz":{"invalid":0})","tifxyz");
    auto direct=recipe(R"(,"solver":{"rtol":1e-11})");
    auto schwarz=recipe(R"(,"solver":{"method":"schwarz","local_rtol":1e-12})");
    RunOptions interrupted;
    interrupted.output=base/"resident-stop";
    interrupted.binary_sha256=std::string(64,'a');
    for (auto keep:{0,1}) {
        interrupted.keep_sweeps=keep;
        rejects([&]{ run(schwarz,interrupted); });
        check(!fs::exists(interrupted.output),"retention outside a sweep created a workspace");
    }
    interrupted.keep_sweeps.reset();
    unsigned polls=0;
    // Poll once at the field boundary, once at zero, then at iteration one.
    interrupted.stop=[&] {return fs::exists(interrupted.output/"prepare") && ++polls>=3;};
    const auto paused=parse_json(run(schwarz,interrupted));
    check(paused.at("status").str()=="PAUSED" && paused.at("reason").str()=="stop" &&
          paused.at("last_stage").str()=="prepare" && !fs::exists(interrupted.output/"field"),
          "resident Schwarz published after stop");
    interrupted.stop={};
    interrupted.keep_sweeps=1;
    rejects([&]{ resume(interrupted); });
    rejects([&]{ verify(interrupted); });
    interrupted.keep_sweeps.reset();
    check(parse_json(resume(interrupted)).at("status").str()=="COMPLETE","resident restart failed");
    auto python=recipe(R"(,"solver":{"profile":"python-v1","method":"schwarz","maxiter":5})");
    auto settings=parse_json(plan(python)).at("solver");
    check(settings.at("profile").str()=="python-v1" && settings.at("maxiter").size_value()==5 &&
          settings.at("rtol").number()==1e-6 && settings.at("local_rtol").number()==1e-8 &&
          settings.at("coarse_factor").size_value()==8 && settings.at("preconditioner").str()=="amg",
          "Schwarz profile or override lost");
    rejects([&]{ recipe(R"(,"solver":{"profile":"unknown"})"); });
    rejects([&]{ recipe(R"(,"solver":{"profile":"native-v1","mode":"session"})"); });
    auto session=recipe(R"(,"solver":{"mode":"session"})");
    auto blocks=recipe(R"(,"solver":{"mode":"session","block_size":17})");
    auto amg=recipe(R"(,"solver":{"mode":"session","preconditioner":"amg"})");
    auto relations=recipe(R"(,"solver":{"profile":"native-v1","method":"relations","rtol":1e-11})");
    std::vector<Recipe> requests{legacy,held,direct,session,blocks,amg,relations};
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
                const auto pause=parse_json(resume(opt));
                check(pause.at("status").str()=="PAUSED","premature convergence");
                const auto cursor=pause.at("session_cursor");
                check(cursor.at("iterations").size_value()==3 &&
                      cursor.at("default_iterations").size_value()==r.solver.maxiter &&
                      parse_json(verify(opt)).at("session_cursor").dump()==cursor.dump(),
                      "lost committed session cursor");
                opt.iterations=1;
                rejects([&]{ resume(opt); });
            }
            opt.iterations.reset();
            result=parse_json(resume(opt));
        }
        check(result.at("status").str()=="COMPLETE","unfinished field");
        if (r.solver.method=="relations") {
            auto report=read_json(opt.output/"field/receipt.json").at("result");
            check(report.at("outer_iterations").size_value()==1 && report.at("iterations").size_value()==1 &&
                  report.at("inner_iterations").size_value()>1 && report.at("iterations_unit").str()=="outer",
                  "ambiguous relation iterations");
            check(report.at("inner_history").array().size()==1 &&
                  report.at("inner_history").array().front().size_value()==report.at("inner_iterations").size_value() &&
                  report.at("total_inner_iterations").size_value()==report.at("inner_iterations").size_value(),
                  "incorrect relation history");
        }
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
    check(data.at("anchors").array().size()==1 && data.at("anchors").array()[0].str()=="provided",
          "missing tile orientation anchor");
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

void full_scroll_guards(const Path& base) {
    const auto gdir=base/"guards";
    fs::create_directory(gdir);
    Array t{{6,10,8,3},{}}, w{{6,10,8},std::vector<double>(480,1.0)}, m=w, ct{{6,10,8},std::vector<double>(480,10.0)},
          fix{{6,10,8},std::vector<double>(480,std::numeric_limits<double>::quiet_NaN())};
    fix.data[0]=0.0;
    for (int z=0;z<6;++z)
        for (int y=0;y<10;++y)
            for (int x=0;x<8;++x) {
                const auto id=std::size_t((z*10+y)*8+x);
                if (y<=3) t.data.insert(t.data.end(),{0.4, 0.0, 0.0});
                else if (y<=5) {
                    t.data.insert(t.data.end(),{-1.8, 0.0, 0.0});
                    w.data[id]=0.01;
                } else t.data.insert(t.data.end(),{1.8, 0.0, 0.0});
                ct.data[id]=double(x+y+z);
            }
    save_array(gdir/"t.npy",t,"<f4");
    save_array(gdir/"w.npy",w);
    save_array(gdir/"m.npy",m,"|b1");
    save_array(gdir/"f.npy",fix,"<f8");
    save_array(gdir/"ct.npy",ct,"|u1");
    auto pin_json=[&](const std::string& name) {
        return R"({"path":)"+quote_json(name)+R"(,"sha256":)"+quote_json(file_hash(gdir/name))+"}";
    };
    const std::string source_body=
        R"("schema":"sprezzatura-native-v1","frame":"lab","calibration":"linear","sheet_step":4.0,)"
        R"("grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,10,8]},)"
        R"("observations":{"target":)"+pin_json("t.npy")+R"(,"weights":)"+pin_json("w.npy")
        +R"(,"observed":)"+pin_json("m.npy")+R"(},"fixed":)"+pin_json("f.npy")
        +R"(,"solver":{"method":"schwarz","chunk":16,"rtol":1e-8,"local_rtol":1e-12,"maxiter":4})";
    const auto res_cfg=parse_json("{"+source_body+R"(,"ct":)"+pin_json("ct.npy")
        +R"(,"surface":{"level":2.0,"pitch_um":1,"offsets_um":[-1.5,0,1.5],"jump_guard_turns":0.55,)"
        +R"("min_target_cosine":0.5,"max_sheet_fraction":0.5}})");
    const auto slab_cfg=parse_json("{"+source_body+R"(,"ct":)"+pin_json("ct.npy")
        +R"(,"surface":{"slab_cells":1,"level":2.0,"pitch_um":1,"offsets_um":[-1.5,0,1.5],)"
        +R"("jump_guard_turns":0.55,"min_target_cosine":0.5,"max_sheet_fraction":0.5}})");
    RunOptions ropt;
    ropt.binary_sha256=std::string(64,'d');
    ropt.output=gdir/"run-res";
    const auto res_r=parse_json(run(read_recipe(res_cfg,gdir),ropt));
    ropt.output=gdir/"run-slab";
    const auto slab_r=parse_json(run(read_recipe(slab_cfg,gdir),ropt));
    check(res_r.at("status").str()=="COMPLETE" && slab_r.at("status").str()=="COMPLETE","guard run incomplete");
    const auto res_mesh=read_json(gdir/"run-res/mesh/receipt.json").at("result");
    const auto slab_mesh=read_json(gdir/"run-slab/mesh/receipt.json").at("result");
    const auto res_ren=read_json(gdir/"run-res/render/receipt.json").at("result");
    const auto slab_ren=read_json(gdir/"run-slab/render/receipt.json").at("result");
    if (res_mesh.at("excised_nodes").size_value()==0 ||
        res_mesh.at("excised_nodes").size_value()!=slab_mesh.at("excised_nodes").size_value())
        throw std::runtime_error("slab vs resident excised_nodes mismatch: "+res_mesh.dump()+" vs "+slab_mesh.dump());
    if (res_ren.at("cleared_pixels").size_value()==0 ||
        res_ren.at("cleared_pixels").size_value()!=slab_ren.at("cleared_pixels").size_value())
        throw std::runtime_error("slab vs resident cleared_pixels mismatch: "+res_ren.dump()+" vs "+slab_ren.dump());

    // Imported field requires surface.target for min_target_cosine and succeeds with it.
    const std::string field_ref=R"("field":)"+quote_json((gdir/"run-res/field/data/field.npy").string())
        +R"(,"mask":)"+quote_json((gdir/"run-res/field/data/observed.npy").string());
    const std::string imp_base=R"("schema":"sprezzatura-native-v1","frame":"lab","calibration":"linear",)"
        R"("sheet_step":4.0,"grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,10,8]},)"
        R"("ct":"ct.npy",)"+field_ref;
    rejects([&] {
        (void)read_recipe(parse_json("{"+imp_base+R"(,"surface":{"level":2.0,"min_target_cosine":0.5}})"),gdir);
    });
    (void)read_recipe(parse_json("{"+imp_base
        +R"(,"surface":{"slab_cells":1,"level":2.0,"min_target_cosine":0.5,"target":"t.npy"}})"),gdir);

    // scroll_run with slab_cells + auto target and with explicit relative surface.target.
    std::ofstream(gdir/"solve.json")<<"{"+source_body+"}";
    std::ofstream(gdir/"vol1.json")<<R"({"schema":"sprezzatura-volume-v1","source":"solve.json","ct":"ct.npy",)"
        R"("surface":{"slab_cells":1,"level":2.0,"pitch_um":1,"offsets_um":[-1.5,0,1.5],)"
        R"("jump_guard_turns":0.55,"min_target_cosine":0.5,"max_sheet_fraction":0.5}})";
    ropt.output=gdir/"vol1";
    const auto v1=parse_json(scroll_run(gdir/"vol1.json",ropt));
    check(v1.at("status").str()=="COMPLETE" &&
          read_json(gdir/"vol1/products/render/receipt.json").at("result").at("cleared_pixels").size_value()==
              res_ren.at("cleared_pixels").size_value(),
          "volume auto-target guard mismatch");

    const auto sub=gdir/"nested";
    fs::create_directory(sub);
    std::ofstream(sub/"vol2.json")<<R"({"schema":"sprezzatura-volume-v1","source":"../solve.json","ct":"../ct.npy",)"
        R"("surface":{"slab_cells":1,"level":2.0,"pitch_um":1,"offsets_um":[-1.5,0,1.5],)"
        R"("min_target_cosine":0.5,"target":"../t.npy","max_sheet_fraction":0.5}})";
    ropt.output=gdir/"vol2";
    const auto v2=parse_json(scroll_run(sub/"vol2.json",ropt));
    check(v2.at("status").str()=="COMPLETE","volume relative surface.target failed");
    verify_tifxyz(gdir/"vol2/products/render/data/tifxyz");

    // Multi-turn run_sheets + stitch with guards & clearance (resident vs slab_cells).
    Array sf{{6,65,65},std::vector<double>(6*65*65)}, sm{sf.shape,std::vector<double>(sf.data.size(),1.0)},
          st{{6,65,65,3},std::vector<double>(3*6*65*65)}, sct{sf.shape,std::vector<double>(sf.data.size(),42.0)};
    for (int z=0;z<6;++z)
        for (int y=0;y<65;++y)
            for (int x=0;x<65;++x) {
                const auto id=std::size_t((z*65+y)*65+x);
                const double dx=double(x)-32.0, dy=double(y)-32.0;
                const double scale=(z<=2 ? 0.4 : 0.4+0.1*double(z-2));
                const double r=std::hypot(dx,dy);
                sf.data[id]=r*scale;
                const bool flip=(z>=2 && z<=3 && y>=21 && y<=22 && x>=31 && x<=32);
                const double s=flip ? -1.0 : 1.0;
                const double gz=(z<=1 ? 0.0 : (z==2 ? 0.05 : 0.1))*r;
                if (r>0) {
                    st.data[3*id]=s*scale*dx/r;
                    st.data[3*id+1]=s*scale*dy/r;
                    st.data[3*id+2]=s*gz;
                }
            }
    save_array(gdir/"sf.npy",sf);
    save_array(gdir/"sm.npy",sm,"|b1");
    save_array(gdir/"st.npy",st,"<f4");
    save_array(gdir/"sct.npy",sct,"|u1");
    const auto make_sheets=[&](const std::string& extra) {
        return std::string(R"({"schema":"sprezzatura-native-v1","frame":"spiral","calibration":"linear","sheet_step":2.0,)"
            R"("grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,65,65]},)"
            R"("field":"sf.npy","mask":"sm.npy","ct":"sct.npy","stitch":{"tolerance_um":0.5},)"
            R"("surface":{"levels":[2,3],"offsets_um":[-1.1,0,1.1],)"
            R"("turn":{"umbilicus":[[32,32,0],[32,32,5]],"h":1,"phase":0.37},)"
            R"("spiral":{"umbilicus":[[32,32,0],[32,32,5]],"columns":256,"rows":5,"z_start":0,"z_step":1,"smoothing_um":0},)"
            R"("jump_guard_turns":2.0,"min_target_cosine":0.5,"target":"st.npy","max_sheet_fraction":0.25)")
            + extra + "}}";
    };
    std::ofstream(gdir/"sh-res.json")<<make_sheets("");
    std::ofstream(gdir/"sh-slab.json")<<make_sheets(R"(,"slab_cells":1)");
    ropt.output=gdir/"sheets-res";
    const auto sr=parse_json(run_sheets(gdir/"sh-res.json",ropt));
    ropt.output=gdir/"sheets-slab";
    const auto ss=parse_json(run_sheets(gdir/"sh-slab.json",ropt));
    check(sr.at("status").str()=="COMPLETE" && ss.at("status").str()=="COMPLETE","sheets guards incomplete");
    const auto cp_r=sr.at("stitch").at("cleared_pixels").size_value();
    const auto cp_s=ss.at("stitch").at("cleared_pixels").size_value();
    check(cp_r>0 && cp_r==cp_s,"stitched cleared_pixels mismatch");
    check(file_hash(gdir/"sheets-res/complete/stitched/mesh.obj")==
          file_hash(gdir/"sheets-slab/complete/stitched/mesh.obj"),
          "stitched mesh mismatch between resident and slab_cells");
}

void write_npz(const Path& out_path, const std::vector<std::pair<std::string, Path>>& npy_entries) {
    // Minimal uncompressed ZIP writer (method=0 STORE) for small synthetic NPZ archives.
    struct CentralEntry {
        std::string name;
        std::uint32_t crc;
        std::uint32_t size;
        std::uint32_t offset;
    };
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto u16 = [&](std::uint16_t v) {
        char b[2]{static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff)};
        out.write(b, 2);
    };
    auto u32 = [&](std::uint32_t v) {
        char b[4]{static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff),
                  static_cast<char>((v >> 16) & 0xff), static_cast<char>((v >> 24) & 0xff)};
        out.write(b, 4);
    };
    std::vector<CentralEntry> cd;
    for (const auto& [name, npy_path] : npy_entries) {
        std::ifstream in(npy_path, std::ios::binary);
        check(bool(in), "write_npz: cannot read member");
        std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::uint32_t off = static_cast<std::uint32_t>(out.tellp());
        const std::uint32_t sz = static_cast<std::uint32_t>(bytes.size());
        const std::uint32_t crc = static_cast<std::uint32_t>(
            crc32(0L, reinterpret_cast<const Bytef*>(bytes.data()), sz));
        u32(0x04034b50u); u16(20); u16(0); u16(0); u16(0); u16(0);
        u32(crc); u32(sz); u32(sz);
        u16(static_cast<std::uint16_t>(name.size())); u16(0);
        out.write(name.data(), static_cast<std::streamsize>(name.size()));
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        cd.push_back({name, crc, sz, off});
    }
    const std::uint32_t cd_off = static_cast<std::uint32_t>(out.tellp());
    for (const auto& e : cd) {
        u32(0x02014b50u); u16(20); u16(20); u16(0); u16(0); u16(0); u16(0);
        u32(e.crc); u32(e.size); u32(e.size);
        u16(static_cast<std::uint16_t>(e.name.size())); u16(0); u16(0); u16(0); u16(0);
        u32(0); u32(e.offset);
        out.write(e.name.data(), static_cast<std::streamsize>(e.name.size()));
    }
    const std::uint32_t cd_sz = static_cast<std::uint32_t>(out.tellp()) - cd_off;
    u32(0x06054b50u); u16(0); u16(0);
    u16(static_cast<std::uint16_t>(cd.size()));
    u16(static_cast<std::uint16_t>(cd.size()));
    u32(cd_sz); u32(cd_off); u16(0);
}

void recipe_coverage_cases(const Path& base) {
    const Path rdir = base / "recipe_cov";
    fs::create_directory(rdir);
    const std::size_t n = 4 * 6 * 8;
    Array ct{{4, 6, 8}, std::vector<double>(n, 0.0)};
    Array f{{4, 6, 8}, std::vector<double>(n, 0.0)};
    Array m{{4, 6, 8}, std::vector<double>(n, 1.0)};
    Array t{{4, 6, 8, 3}, std::vector<double>(3 * n, 0.0)};
    Array w{{4, 6, 8}, std::vector<double>(n, 1.0)};
    for (std::size_t z = 0; z < 4; ++z)
        for (std::size_t y = 0; y < 6; ++y)
            for (std::size_t x = 0; x < 8; ++x) {
                const std::size_t i = (z * 6 + y) * 8 + x;
                ct.data[i] = (x % 4 < 2) ? 255.0 : 0.0;
                f.data[i] = 0.5 * double(x);
                t.data[3 * i + 0] = 0.5;
            }
    save_array(rdir / "ct.npy", ct, "|u1");
    save_array(rdir / "f.npy", f, "<f8");
    save_array(rdir / "m.npy", m, "|b1");
    save_array(rdir / "t.npy", t, "<f4");
    save_array(rdir / "w.npy", w, "<f8");
    // Larger 6x8x10 CT for crop & map_grid tests (with alternating sheets so classical() finds support).
    Array big_ct{{6, 8, 10}, std::vector<double>(6 * 8 * 10, 0.0)};
    for (std::size_t z = 0; z < 6; ++z)
        for (std::size_t y = 0; y < 8; ++y)
            for (std::size_t x = 0; x < 10; ++x)
                big_ct.data[(z * 8 + y) * 10 + x] = (x % 4 < 2) ? 255.0 : 0.0;
    save_array(rdir / "big_ct.npy", big_ct, "|u1");
    // Presence & winding & lasagna arrays (varying across X so material boundaries exist).
    Array prob{{4, 6, 8}, std::vector<double>(n, 0.0)};
    Array norm{{4, 6, 8, 3}, std::vector<double>(3 * n, 0.0)};
    Array phase{{4, 6, 8}, std::vector<double>(n, 0.0)};
    for (std::size_t z = 0; z < 4; ++z)
        for (std::size_t y = 0; y < 6; ++y)
            for (std::size_t x = 0; x < 8; ++x) {
                const std::size_t i = (z * 6 + y) * 8 + x;
                prob.data[i] = (x % 4 < 2) ? 0.9 : 0.1;
                norm.data[3 * i + 0] = 1.0;
                phase.data[i] = 0.25 * double(x % 4);
            }
    Array nx{{4, 6, 8}, std::vector<double>(n, 1.0)};
    Array ny{{4, 6, 8}, std::vector<double>(n, 0.0)};
    Array cos_a{{4, 6, 8}, std::vector<double>(n, 0.9)};
    Array gmag{{4, 6, 8}, std::vector<double>(n, 1.0)};
    save_array(rdir / "prob.npy", prob, "<f4");
    save_array(rdir / "norm.npy", norm, "<f4");
    save_array(rdir / "phase.npy", phase, "<f4");
    save_array(rdir / "nx.npy", nx, "<f4");
    save_array(rdir / "ny.npy", ny, "<f4");
    save_array(rdir / "cos.npy", cos_a, "<f4");
    save_array(rdir / "gmag.npy", gmag, "<f4");

    // Simple square OBJ with UVs for mesh / existing / slim seed tests.
    {
        std::ofstream obj(rdir / "sq.obj");
        obj << "v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\n"
            << "vt 0 0\nvt 2 0\nvt 2 2\nvt 0 2\n"
            << "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n";
    }

    // NPZ archive with an array key, plus constraints NPZ and lower NPZ with indptr_v1.
    write_npz(rdir / "field_pack.npz", {{"f.npy", rdir / "f.npy"}});
    save_array(rdir / "c_nodes.npy", Array{{2}, {0.0, 1.0}}, "<i8");
    save_array(rdir / "c_coeff.npy", Array{{2}, {1.0, -1.0}}, "<f8");
    save_array(rdir / "c_shape.npy", Array{{3}, {4.0, 6.0, 8.0}}, "<i8");
    save_array(rdir / "c_weights.npy", Array{{1}, {1.0}}, "<f8");
    save_array(rdir / "c_targets.npy", Array{{1}, {0.0}}, "<f8");
    save_array(rdir / "c_groups.npy", Array{{1}, {0.0}}, "<i8");
    save_array(rdir / "c_indptr.npy", Array{{2}, {0.0, 2.0}}, "<i8");
    save_array(rdir / "c_bool.npy", Array{{1}, {1.0}}, "|b1");
    write_npz(rdir / "constraints.npz", {
        {"nodes.npy", rdir / "c_nodes.npy"},
        {"coefficients.npy", rdir / "c_coeff.npy"},
        {"shape_zyx.npy", rdir / "c_shape.npy"},
        {"weights.npy", rdir / "c_weights.npy"},
        {"targets.npy", rdir / "c_targets.npy"},
        {"groups.npy", rdir / "c_groups.npy"},
        {"indptr_v1.npy", rdir / "c_indptr.npy"},
    });
    write_npz(rdir / "lower.npz", {
        {"nodes.npy", rdir / "c_nodes.npy"},
        {"coefficients.npy", rdir / "c_coeff.npy"},
        {"weights.npy", rdir / "c_weights.npy"},
        {"targets.npy", rdir / "c_targets.npy"},
        {"indptr_v1.npy", rdir / "c_indptr.npy"},
    });
    write_npz(rdir / "constraints_bad_bool.npz", {
        {"nodes.npy", rdir / "c_nodes.npy"},
        {"coefficients.npy", rdir / "c_coeff.npy"},
        {"shape_zyx.npy", rdir / "c_shape.npy"},
        {"weights.npy", rdir / "c_bool.npy"},
        {"targets.npy", rdir / "c_targets.npy"},
        {"groups.npy", rdir / "c_groups.npy"},
    });
    write_npz(rdir / "lower_bad_dtype.npz", {
        {"nodes.npy", rdir / "c_coeff.npy"},
        {"coefficients.npy", rdir / "c_coeff.npy"},
        {"weights.npy", rdir / "c_weights.npy"},
        {"targets.npy", rdir / "c_targets.npy"},
    });

    // Pairs array (integer and bad float).
    save_array(rdir / "pairs_i.npy", Array{{1, 2}, {0.0, 1.0}}, "<i8");
    save_array(rdir / "pairs_f.npy", Array{{1, 2}, {0.0, 1.0}}, "<f8");

    const std::string obs_common =
        R"("frame":"lab","sheet_step":1,"calibration":"linear",)"
        R"("grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,6,8]},)"
        R"("observations":{"target":"t.npy","weights":"w.npy","observed":"m.npy"})";
    auto mk = [&](const std::string& body) {
        return read_recipe(parse_json("{" + body + "}"), rdir);
    };
    auto mk_obs = [&](const std::string& extra) {
        return mk(R"("schema":"sprezzatura-native-v1",)" + obs_common + extra);
    };

    // 1) Source parsing: crop, NPZ key, sha256 mismatch, invalid crop/key, legacy missing sha256.
    {
        auto rc_crop = mk(R"("schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"lin",)"
                          R"("grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,6,8]},)"
                          R"("ct":{"path":"big_ct.npy","lo":[1,1,1],"hi":[5,7,9]})");
        check(rc_crop.ct.read().shape == std::vector<std::size_t>({4, 6, 8}), "cropped Source::read()");
        auto rc_npz = mk(R"("schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"lin",)"
                         R"("grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,6,8]},)"
                         R"("field":{"path":"field_pack.npz","key":"f"})");
        check(rc_npz.field.read().shape == std::vector<std::size_t>({4, 6, 8}), "NPZ Source::read()");
        rejects([&] { mk_obs(R"(,"ct":{"path":"field_pack.npz","key":""})"); });
        rejects([&] { mk_obs(R"(,"ct":{"path":"field_pack.npz","key":"f","lo":[0,0,0],"hi":[2,2,2]})"); });
        rejects([&] { mk_obs(R"(,"ct":{"path":"big_ct.npy","lo":[1,1],"hi":[2,2,2]})"); });
        rejects([&] { mk_obs(R"(,"ct":{"path":"big_ct.npy","lo":[2,1,1],"hi":[2,3,3]})"); });
        rejects([&] { mk_obs(R"(,"ct":{"path":"ct.npy","sha256":"0000000000000000000000000000000000000000000000000000000000000000"})"); });
        rejects([&] { mk_obs(R"(,"ct":"")"); });
        rejects([&] { mk(R"("schema":"unknown-v1",)" + obs_common); });
        rejects([&] { mk(R"("schema":"sprezzatura-native-v1","frame":"   ","sheet_step":1,"calibration":"lin","grid":{"shape_zyx":[4,6,8]},"ct":"ct.npy")"); });
    }

    // 2) Legacy parse_solve error paths.
    {
        auto pin = [&](const std::string& nm) {
            return R"({"path":)" + quote_json(nm) + R"(,"sha256":)" + quote_json(file_hash(rdir / nm)) + "}";
        };
        const std::string leg_head =
            R"("schema":"winding-field-run-v1","frame":"lab","voxel_um":1,"sheet_step":1,"calibration":"lin",)"
            R"("grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,6,8]},)"
            R"("observations":{"target":)" + pin("t.npy") + R"(,"weights":)" + pin("w.npy") +
            R"(,"observed":)" + pin("m.npy") + "}";
        rejects([&] { mk(leg_head + R"(,"execution":{"chunk":8,"halo":0,"sweeps":1},"solver":{"kernel":"lazy"})"); });
        rejects([&] { mk(leg_head + R"(,"execution":{"chunk":8,"halo":0,"sweeps":1},"solver":{"nonconvergence_policy":"warn"})"); });
        rejects([&] { mk(leg_head + R"(,"execution":{"chunk":4,"halo":0,"sweeps":1})"); });
        rejects([&] { mk(leg_head + R"(,"execution":{"chunk":8,"halo":0,"sweeps":0})"); });
        rejects([&] { mk(leg_head + R"(,"execution":{"chunk":8,"halo":0,"sweeps":1,"cache_bytes":1})"); });
        rejects([&] { mk(leg_head + R"(,"execution":{"chunk":8,"halo":0,"sweeps":1,"field_advice":true})"); });
        rejects([&] { mk(leg_head + R"(,"execution":{"chunk":8,"halo":0,"sweeps":1,"status_policy":"some"})"); });
        rejects([&] { mk(R"("schema":"winding-field-run-v1","frame":"lab","voxel_um":1,"sheet_step":1,"calibration":"lin",)"
                         R"("grid":{"shape_zyx":[4,6,8]},"observations":{"target":)" + pin("t.npy") +
                         R"(,"weights":)" + pin("w.npy") + R"(,"observed":)" + pin("m.npy") +
                         R"(},"execution":{"chunk":8,"halo":0,"sweeps":1})"); });
    }

    // 3) Native parse_solve options & rejections.
    {
        auto r_fa = mk_obs(R"(,"solver":{"method":"pcg","field_atol":1e-4,"rtol":1e-6})");
        check(parse_json(plan(r_fa)).at("solver").at("field_atol").number() == 1e-4, "plan field_atol");
        auto r_rel = mk_obs(R"(,"lower":"lower.npz","solver":{"method":"relations","outer_iterations":5,"robust_delta":0.5})");
        check(parse_json(plan(r_rel)).at("solver").at("robust_delta").number() == 0.5, "plan relations");
        auto r_sch = mk_obs(R"(,"solver":{"method":"schwarz","chunk":16,"halo":2,"local_rtol":1e-8,"local_maxiter":100,)"
                            R"("direct_coarse_limit":1000,"restricted":false,"reuse_local":true,"coarse_kind":"aggregation"})");
        check(parse_json(plan(r_sch)).at("solver").at("coarse_kind").str() == "aggregation", "plan schwarz");
        for (const char* bad_solver : {
            R"({"method":"bogus"})",
            R"({"method":"pcg","robust_delta":0.5})",
            R"({"method":"pcg","chunk":16})",
            R"({"method":"relations","outer_iterations":0})",
            R"({"mode":"bogus"})",
            R"({"mode":"session","rtol":1e-14})",
            R"({"method":"schwarz","coarse_kind":"bad"})",
            R"({"method":"schwarz","preconditioner":"spectral"})",
            R"({"workers":0})",
            R"({"coarse_factor":2})",
            R"({"dtype":"float16"})",
            R"({"preconditioner":"bogus"})",
            R"({"method":"pcg","field_atol":1e-4,"dtype":"float32"})",
            R"({"mode":"session","preconditioner":"amg","spill_rows":true})",
            R"({"mode":"resident","block_size":8})",
            R"({"mode":"resident","dtype":"float32","preconditioner":"amg"})",
            R"({"device":"cuda:0","preconditioner":"amg"})",
            R"({"device":"cuda:0"})",
        }) rejects([&] { mk_obs(std::string(R"(,"solver":)") + bad_solver); });
    }

    // 4) parse_surface: extractor, unmasked_guide, sheet_lock object, fibre_align, tiff_compression_level,
    //    surface_precision, cudss/surface_cuda rejections, seed, recover_cut, width/height, offsets.
    {
        auto r_sl = mk_obs(R"(,"ct":"ct.npy","surface":{"level":1.5,"extractor":"surface-nets","unmasked_guide":true,)"
                           R"("flattening":"fibre-slim","tiff_compression_level":3,"surface_precision":"fp64",)"
                           R"("sheet_lock":{"enabled":true,"max_shift_sheets":0.2,"max_shift_um":10.0,"ct_sigma_um":5.0,)"
                           R"("smoothness":0.1,"huber_um":2.0,"surface_side":"recto","side_offset_um":0.0,)"
                           R"("pixel_lock":true,"pixel_max_shift_um":4.0,"pixel_smoothness":0.1,"pixel_iterations":4,)"
                           R"("pixel_max_stretch":2.0,"anti_fold_min_cos":0.2,"mesh_max_stretch":2.5},)"
                           R"("fibre_align":{"align_weight":0.2,"iterations":20,"rtol":1e-5,"umbilicus":[[0,0,0],[0,0,4]],)"
                           R"("frame_smooth_passes":2,"max_p95_stretch":1.5,"solver":"direct"}})");
        check(r_sl.surface.sheet_lock && r_sl.surface.tiff_compression_level == 3 &&
              r_sl.surface.fibre_align_options.solver == "direct", "parse_surface full sheet_lock + fibre_align");
        check(mk_obs(R"(,"surface":{"level":1.5,"sheet_lock":true})").surface.sheet_lock, "sheet_lock bool");
        check(mk_obs(R"(,"surface":{"level":1.5,"flattening":"slim","seed":"tutte","iterations":10,"rtol":1e-4})").surface.seed == "tutte", "slim seed tutte");

        for (const char* bad_surf : {
            R"({"level":1.5,"slab_cells":0})",
            R"({"level":1.5,"slab_cells":99})",
            R"({"level":1.5,"jump_guard_turns":0})",
            R"({"level":1.5,"min_target_cosine":2.0})",
            R"({"level":1.5,"target":"t.npy"})",
            R"({"level":1.5,"max_sheet_fraction":0})",
            R"({"level":1.5,"flattening":"bogus"})",
            R"({"level":1.5,"extractor":"marching"})",
            R"({"level":1.5,"extractor":"tetra","unmasked_guide":true})",
            R"({"level":1.5,"sheet_lock":{"surface_side":"top"}})",
            R"({"level":1.5,"sheet_lock":{"pixel_max_stretch":1.01}})",
            R"({"level":1.5,"sheet_lock":{"anti_fold_min_cos":1.0}})",
            R"({"level":1.5,"sheet_lock":{"mesh_max_stretch":1.01}})",
            R"({"level":1.5,"flattening":"lscm","fibre_align":{"align_weight":0.1}})",
            R"({"level":1.5,"flattening":"fibre-slim","fibre_align":{"solver":"bogus"}})",
            R"({"level":1.5,"flattening":"lscm","seed":"mvc"})",
            R"({"level":1.5,"flattening":"slim","seed":"bogus"})",
            R"({"level":1.5,"flattening":"slim","seed":"existing"})",
            R"({"level":1.5,"flattening":"cuda-slim"})",
            R"({"level":1.5,"flattening":"lscm","cudss":"0000000000000000000000000000000000000000000000000000000000000000"})",
            R"({"level":1.5,"flattening":"lscm","iterations":10})",
            R"({"level":1.5,"flattening":"slim","iterations":0})",
            R"({"level":1.5,"flattening":"cuda-slim","cudss":"nothex"})",
            R"({"level":1.5,"flattening":"cuda-slim","cudss":"0000000000000000000000000000000000000000000000000000000000000000"})",
            R"({"level":1.5,"surface_cuda":"nothex"})",
            R"({"level":1.5,"surface_cuda":"0000000000000000000000000000000000000000000000000000000000000000"})",
            R"({"level":1.5,"surface_precision":"fp16"})",
            R"({"level":1.5,"tiff_compression_level":0})",
            R"({"level":1.5,"tiff_compression_level":10})",
            R"({"level":1.5,"recover_cut":{"head":true,"tolerance_um":0.5}})",
            R"({"flattening":"lscm"})",
        }) rejects([&] { mk_obs(std::string(R"(,"surface":)") + bad_surf); });
        rejects([&] { mk_obs(R"(,"ct":"ct.npy","surface":{"level":1.5,"offsets_um":[]})"); });
        rejects([&] { mk(R"("schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"lin",)"
                         R"("grid":{"shape_zyx":[4,6,8]},"mesh":"sq.obj","surface":{"level":1})"); });
        rejects([&] { mk(R"("schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"lin",)"
                         R"("grid":{"shape_zyx":[4,6,8]},"mesh":"sq.obj","solver":{"rtol":1e-6})"); });
    }

    // 5) parse_tiles error branches + prior_grid.
    {
        const std::string tile_base =
            R"("schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"lin",)"
            R"("grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,6,8]})";
        auto r_pg = mk(tile_base + R"(,"merge":{"join":"coarse","overlap":0,"prior":"f.npy",)"
                                   R"("prior_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},)"
                                   R"("coarse_sigma_mm":0.5,"tiles":[{"lo":[0,0,0],"field":"f.npy"}]})");
        check(r_pg.join == "coarse", "parse_tiles coarse + prior_grid");
        for (const char* bad_m : {
            R"({"overlap":0,"tiles":[]})",
            R"({"overlap":0,"tiles":[{"lo":[0,0,0]}]})",
            R"({"join":"bogus","overlap":0,"tiles":[{"lo":[0,0,0],"field":"f.npy"}]})",
            R"({"join":"none","overlap":0,"coarse_sigma_mm":0.5,"tiles":[{"lo":[0,0,0],"field":"f.npy"}]})",
            R"({"join":"none","overlap":0,"align_signs":true,"tiles":[{"lo":[0,0,0],"field":"f.npy"}]})",
            R"({"join":"coarse","overlap":0,"tiles":[{"lo":[0,0,0],"field":"f.npy"}]})",
            R"({"join":"none","overlap":0,"prior_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},"tiles":[{"lo":[0,0,0],"field":"f.npy"}]})",
        }) rejects([&] { mk(tile_base + R"(,"merge":)" + bad_m); });
    }

    // 6) winding, presence, lasagna, ct_pitch, prob_peaks, prediction_receipt, map_grid, ct_grid, observe().
    {
        const std::string g_base =
            R"("schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"lin",)"
            R"("grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,6,8]})";
        // Presence + observe()
        auto r_pres = mk(g_base + R"(,"presence":{"probability":"prob.npy","validity":"m.npy"})");
        check(observe(r_pres).target.shape == std::vector<std::size_t>({4, 6, 8, 3}), "observe(presence)");
        rejects([&] { mk(g_base + R"(,"presence":{"validity":"m.npy"})"); });

        // Lasagna + observe()
        auto r_las = mk(g_base + R"(,"lasagna":{"grad_mag":"gmag.npy","nx":"nx.npy","ny":"ny.npy",)"
                                 R"("cos":"cos.npy","validity":"m.npy","encode_scale":1.0,"grad_mag_factor":1.0})");
        check(observe(r_las).target.shape == std::vector<std::size_t>({4, 6, 8, 3}), "observe(lasagna)");
        rejects([&] { mk(g_base + R"(,"lasagna":{"grad_mag":"gmag.npy","nx":"nx.npy","ny":"ny.npy","cos":"cos.npy","encode_scale":1,"grad_mag_factor":1})"); });

        // Winding + prob_peaks + inpaint_target_passes + unobserved_weight + confidence_weights + observe()
        auto r_wp = mk(g_base + R"(,"winding":{"probability":"prob.npy","normal":"norm.npy","phase":"phase.npy","sign":-1,"confidence_weights":true},)"
                                R"("unobserved_weight":0.05,"inpaint_target_passes":1,"prob_peaks":true)");
        check(observe(r_wp).target.shape == std::vector<std::size_t>({4, 6, 8, 3}), "observe(winding + prob_peaks)");
        // Winding + ct_pitch (without and with ct_grid) + observe()
        auto r_cp = mk(g_base + R"(,"winding":{"probability":"prob.npy","normal":"norm.npy","phase":"phase.npy"},)"
                                R"("ct_pitch":{"ct":"ct.npy","ct_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]}})");
        check(observe(r_cp).target.shape == std::vector<std::size_t>({4, 6, 8, 3}), "observe(winding + ct_pitch)");
        // Winding tiles + winding_robust_sync + observe()
        auto r_wt = mk(g_base + R"(,"winding_tiles":[{"probability":"prob.npy","normal":"norm.npy","phase":"phase.npy","lo":[0,0,0]}],)"
                                R"("winding_robust_sync":true,"winding_confidence_weights":true)");
        check(observe(r_wt).target.shape == std::vector<std::size_t>({4, 6, 8, 3}), "observe(winding_tiles)");

        // Winding option errors
        rejects([&] { mk(g_base + R"(,"winding":{"probability":"prob.npy","normal":"norm.npy","phase":"phase.npy","sign":2})"); });
        rejects([&] { mk(g_base + R"(,"winding":{"probability":"prob.npy","normal":"norm.npy","phase":"phase.npy","confidence_weights":true},"winding_confidence_weights":true)"); });
        rejects([&] { mk_obs(R"(,"winding_confidence_weights":true)"); });
        rejects([&] { mk_obs(R"(,"winding_robust_sync":true)"); });
        rejects([&] { mk_obs(R"(,"unobserved_weight":0.5)"); });
        rejects([&] { mk(g_base + R"(,"winding":{"probability":"prob.npy","normal":"norm.npy","phase":"phase.npy"},"unobserved_weight":2.0)"); });
        rejects([&] { mk_obs(R"(,"inpaint_target_passes":1)"); });
        rejects([&] { mk(g_base + R"(,"winding":{"probability":"prob.npy","normal":"norm.npy","phase":"phase.npy"},"inpaint_target_passes":100)"); });
        rejects([&] { mk_obs(R"(,"ct_pitch":{"ct":"ct.npy"})"); });
        rejects([&] { mk_obs(R"(,"prob_peaks":true)"); });
        rejects([&] { mk(g_base + R"(,"winding":{"probability":"prob.npy","normal":"norm.npy","phase":"phase.npy"},"ct_pitch":{"ct":"ct.npy"},"prob_peaks":true)"); });

        // prediction_receipt validation (valid sd2 & valid winding-surface + mismatch)
        auto pfile = [&](const std::string& nm) {
            return R"({"path":)" + quote_json(nm) + R"(,"sha256":)" + quote_json(file_hash(rdir / nm)) + "}";
        };
        const std::string hex64(64, 'b');
        const std::string grid_str = R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,6,8]})";
        {
            std::ofstream rf(rdir / "pred_sd2.json");
            rf << R"({"schema":"sprezzatura-predictions-v1","frame":"lab","calibration":"lin","sheet_step":1,)"
               << R"("device":"cpu","grid":)" << grid_str
               << R"(,"provider_sha256":")" << hex64 << R"(","checkpoint_sha256":")" << hex64
               << R"(","source_recipe_sha256":")" << hex64 << R"(","ct_sha256":")" << file_hash(rdir / "ct.npy")
               << R"(","model":"sd2","predictions":{"presence.npy":")" << file_hash(rdir / "prob.npy") << R"("}})";
        }
        (void)mk(g_base + R"(,"presence":{"probability":)" + pfile("prob.npy") +
                 R"(},"prediction_receipt":)" + pfile("pred_sd2.json"));
        {
            std::ofstream rf(rdir / "pred_ws.json");
            rf << R"({"schema":"sprezzatura-predictions-v1","frame":"lab","calibration":"lin","sheet_step":1,)"
               << R"("device":"cpu","grid":)" << grid_str
               << R"(,"provider_sha256":")" << hex64 << R"(","checkpoint_sha256":")" << hex64
               << R"(","source_recipe_sha256":")" << hex64 << R"(","ct_sha256":")" << file_hash(rdir / "ct.npy")
               << R"(","model":"winding-surface","predictions":{"normal_xyz.npy":")" << file_hash(rdir / "norm.npy")
               << R"(","phase.npy":")" << file_hash(rdir / "phase.npy")
               << R"(","surface_prob.npy":")" << file_hash(rdir / "prob.npy") << R"("}})";
        }
        (void)mk(g_base + R"(,"winding":{"probability":)" + pfile("prob.npy") +
                 R"(,"normal":)" + pfile("norm.npy") + R"(,"phase":)" + pfile("phase.npy") +
                 R"(},"prediction_receipt":)" + pfile("pred_ws.json"));
        rejects([&] { mk_obs(R"(,"prediction_receipt":)" + pfile("pred_sd2.json")); });
        rejects([&] { mk(g_base + R"(,"presence":{"probability":)" + pfile("prob.npy") +
                         R"(},"prediction_receipt":"pred_sd2.json")"); });

        // map_grid valid + observe() resampling + out-of-bounds rejection.
        auto r_mg = mk(R"("schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"lin",)"
                       R"("grid":{"origin_xyz":[1,1,1],"spacing_xyz":[1,1,1],"shape_zyx":[4,4,4]},)"
                       R"("map_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,10]},)"
                       R"("ct":"big_ct.npy")");
        Array ms;
        check(observe(r_mg, &ms).target.shape == std::vector<std::size_t>({4, 4, 4, 3}) &&
              ms.shape == std::vector<std::size_t>({6, 8, 10}), "observe(map_grid)");
        rejects([&] { mk(R"("schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"lin",)"
                         R"("grid":{"origin_xyz":[-5,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,4,4]},)"
                         R"("map_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,10]},)"
                         R"("ct":"big_ct.npy")"); });
        rejects([&] { mk_obs(R"(,"map_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[4,6,8]})"); });

        // ct_grid valid & invalid.
        (void)mk_obs(R"(,"ct":"big_ct.npy","ct_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},"surface":{"level":1})");
        rejects([&] { mk(g_base + R"(,"ct":"ct.npy","ct_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})"); });
    }

    // 7) constraints_for: constraints NPZ, lower NPZ, pairs, pair_weight, initial, fibre_pairs errors, qual options.
    {
        auto r_c = mk_obs(R"(,"constraints":"constraints.npz","lower":"lower.npz","pairs":"pairs_i.npy","pair_weight":2.0,)"
                          R"("initial":"f.npy","solver":{"method":"relations"})");
        const auto c = constraints_for(r_c, m);
        check(!c.indptr.data.empty() && !c.lower_indptr.data.empty() && !c.pairs.data.empty() &&
              !c.initial.data.empty(), "constraints_for NPZ + lower + pairs + initial");
        auto r_bad_cb = mk_obs(R"(,"constraints":"constraints_bad_bool.npz")");
        rejects([&] { (void)constraints_for(r_bad_cb, m); });
        auto r_bad_ld = mk_obs(R"(,"lower":"lower_bad_dtype.npz","solver":{"method":"relations"})");
        rejects([&] { (void)constraints_for(r_bad_ld, m); });
        auto r_bad_pf = mk_obs(R"(,"pairs":"pairs_f.npy")");
        rejects([&] { (void)constraints_for(r_bad_pf, m); });
        rejects([&] { mk_obs(R"(,"pair_weight":2.0)"); });
        rejects([&] { mk_obs(R"(,"pairs":"pairs_i.npy","pair_weight":-1.0)"); });
        rejects([&] { mk_obs(R"(,"fibres":{"fibre_pairs":"ct.npy","spacing_um":[1,1,1],"min_weight":2.0})"); });
        rejects([&] { mk_obs(R"(,"fibres":{"fibre_pairs":"ct.npy","spacing_um":[1,1,1],"lags":[]})"); });
        rejects([&] { mk_obs(R"(,"fibres":{"fibre_pairs":"ct.npy","spacing_um":[1,1,1],"lags":[2],"lag_scales":[1.0]})"); });
        rejects([&] { mk_obs(R"(,"fibres":{"fibre_pairs":"ct.npy","spacing_um":[1,1,1],"winding_cuts":true})"); });
        rejects([&] { mk_obs(R"(,"fibres":{"fibre_pairs":"ct.npy","spacing_um":[1,1,1],"cut_phase_turns":0.3})"); });
        rejects([&] { mk_obs(R"(,"fibres":{"qual":"prob.npy","layout":"BAD"})"); });
        rejects([&] { mk_obs(R"(,"fibres":{"qual":"prob.npy","downsample":3})"); });
    }

    // 8) directory_hash symlink rejection.
    {
        const Path sdir = rdir / "symdir";
        fs::create_directory(sdir);
        fs::create_symlink(rdir / "ct.npy", sdir / "link.npy");
        rejects([&] { (void)artifact_hash(sdir); });
    }
}

void pipeline_coverage_cases(const Path& base) {
    const Path pdir = base / "pipe_cov";
    fs::create_directory(pdir);
    Array ct{{6, 8, 16}, std::vector<double>(6 * 8 * 16, 0.0)};
    Array f{{6, 8, 16}, std::vector<double>(6 * 8 * 16, 0.0)};
    Array m{{6, 8, 16}, std::vector<double>(6 * 8 * 16, 1.0)};
    for (std::size_t z = 0; z < 6; ++z)
        for (std::size_t y = 0; y < 8; ++y)
            for (std::size_t x = 0; x < 16; ++x) {
                const std::size_t i = (z * 8 + y) * 16 + x;
                ct.data[i] = (x % 4 < 2) ? 255.0 : 0.0;
                f.data[i] = 0.5 * double(x);
            }
    save_array(pdir / "ct.npy", ct, "|u1");
    save_array(pdir / "f.npy", f, "<f8");
    save_array(pdir / "m.npy", m, "|b1");
    {
        std::ofstream obj(pdir / "sq.obj");
        obj << "v 1 1 1\nv 5 1 1\nv 5 5 1\nv 1 5 1\n"
            << "vt 0 0\nvt 4 0\nvt 4 4\nvt 0 4\n"
            << "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n";
    }
    RunOptions opt;
    opt.binary_sha256 = std::string(64, 'e');

    // 1) Imported field (non-slab) + lscm with explicit width/height + tiff_compression_level=2.
    {
        auto r = read_recipe(parse_json(R"({
            "schema":"sprezzatura-native-v1","frame":"lab","calibration":"lin","sheet_step":1,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,16]},
            "field":"f.npy","mask":"m.npy","ct":"ct.npy",
            "surface":{"level":3.5,"width":8,"height":6,"offsets_um":[0],"tiff_compression_level":2}
        })"), pdir);
        check(parse_json(plan(r)).at("solver").is_null(), "non-solve plan solver is null");
        opt.output = pdir / "imp_wh";
        const auto res = parse_json(run(r, opt));
        check(res.at("status").str() == "COMPLETE", "imported field width/height complete");
        check(parse_json(wf::flow::status(opt.output)).at("status").str() == "COMPLETE", "status complete");
        // Streamed verification chunk on non-solve route must throw VerificationRefused.
        rejects([&] { (void)verify(opt, 4); });
        // Test tifxyz resampling route using cropped CT (hits r.tifxyz + r.ct.read() + directory confirm_sources).
        auto r_tx = read_recipe(parse_json(R"({
            "schema":"sprezzatura-native-v1","frame":"lab","calibration":"lin","sheet_step":1,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,16]},
            "tifxyz":"imp_wh/render/data/tifxyz",
            "ct":{"path":"ct.npy","lo":[0,0,0],"hi":[6,8,16]},
            "surface":{"offsets_um":[0],"tiff_compression_level":1}
        })"), pdir);
        opt.output = pdir / "tifxyz_resample";
        const auto rtx = parse_json(run(r_tx, opt));
        check(rtx.at("status").str() == "COMPLETE" && rtx.at("last_stage").str() == "render",
              "tifxyz resample with cropped CT");
    }

    // 2) Mesh input with flattening="existing", slim seed="existing", and fibre-slim (recomputing vertex normals).
    {
        auto r_ex = read_recipe(parse_json(R"({
            "schema":"sprezzatura-native-v1","frame":"lab","calibration":"lin","sheet_step":1,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,16]},
            "mesh":"sq.obj","surface":{"flattening":"existing","pitch_um":1}
        })"), pdir);
        opt.output = pdir / "mesh_existing";
        check(parse_json(run(r_ex, opt)).at("status").str() == "COMPLETE", "mesh existing flattening");

        auto r_se = read_recipe(parse_json(R"({
            "schema":"sprezzatura-native-v1","frame":"lab","calibration":"lin","sheet_step":1,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,16]},
            "mesh":"sq.obj","surface":{"flattening":"slim","seed":"existing","pitch_um":1,"iterations":5}
        })"), pdir);
        opt.output = pdir / "mesh_slim_existing";
        check(parse_json(run(r_se, opt)).at("status").str() == "COMPLETE", "mesh slim existing seed");

        auto r_fs = read_recipe(parse_json(R"({
            "schema":"sprezzatura-native-v1","frame":"lab","calibration":"lin","sheet_step":1,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,16]},
            "mesh":"sq.obj","surface":{"flattening":"fibre-slim","pitch_um":1}
        })"), pdir);
        opt.output = pdir / "mesh_fibre_slim";
        check(parse_json(run(r_fs, opt)).at("status").str() == "COMPLETE", "mesh fibre-slim");
    }

    // 3) surface-nets + sheet_lock (with pixel_lock=true & cropped CT) + fibre-slim + resume stale cleanup.
    {
        auto r_sn = read_recipe(parse_json(R"({
            "schema":"sprezzatura-native-v1","frame":"lab","calibration":"lin","sheet_step":1,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,16]},
            "field":"f.npy","mask":"m.npy",
            "ct":{"path":"ct.npy","lo":[0,0,0],"hi":[6,8,16]},
            "surface":{"level":3.5,"extractor":"surface-nets","unmasked_guide":true,"flattening":"fibre-slim",
                       "pitch_um":1,"offsets_um":[0],"jump_guard_turns":1.0,
                       "sheet_lock":{"enabled":true,"pixel_lock":true,"max_shift_sheets":0.1}}
        })"), pdir);
        opt.output = pdir / "sn_pixel_lock";
        opt.until = "mesh";
        const auto r1 = parse_json(run(r_sn, opt));
        check(r1.at("status").str() == "PAUSED" && r1.at("last_stage").str() == "mesh", "sn paused at mesh");
        check(parse_json(wf::flow::status(opt.output)).at("status").str() == "PAUSED", "status paused");
        // Create a stale .flow-XXXXXX directory so resume() cleans it up.
        fs::create_directory(opt.output / ".flow-123456");
        opt.until.clear();
        const auto r2 = parse_json(resume(opt));
        check(r2.at("status").str() == "COMPLETE" && !fs::exists(opt.output / ".flow-123456"),
              "sn resume cleaned stale staging & finished pixel_lock");
    }

    // 4) Non-convergent resident PCG (maxiter=1 -> iteration_limit), huge reserve_bytes, and validation errors.
    {
        auto r_lim = read_recipe(parse_json(R"({
            "schema":"sprezzatura-native-v1","frame":"lab","calibration":"lin","sheet_step":1,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,16]},
            "ct":"ct.npy","solver":{"method":"pcg","maxiter":1,"rtol":1e-14}
        })"), pdir);
        opt.output = pdir / "pcg_fail";
        rejects([&] { (void)run(r_lim, opt); });

        auto r_res = read_recipe(parse_json(R"({
            "schema":"sprezzatura-native-v1","frame":"lab","calibration":"lin","sheet_step":1,
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[6,8,16]},
            "ct":"ct.npy","solver":{"reserve_bytes":1000000000000000}
        })"), pdir);
        opt.output = pdir / "reserve_fail";
        rejects([&] { (void)run(r_res, opt); });

        // Invalid until / iterations on resident / output inside input directory.
        RunOptions bad = opt;
        bad.until = "render";
        bad.output = pdir / "bad_until";
        rejects([&] { (void)run(r_lim, bad); });
        bad.until.clear();
        bad.iterations = 5;
        bad.output = pdir / "bad_iter";
        rejects([&] { (void)run(r_lim, bad); });
    }
}
} // namespace

int main() try {
    Scratch scratch;
    json_cases();
    run_cases(scratch.dir);
    calibrated_tiles(scratch.dir);
    masked_qual(scratch.dir);
    full_scroll_guards(scratch.dir);
    recipe_coverage_cases(scratch.dir);
    pipeline_coverage_cases(scratch.dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
