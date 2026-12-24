#include "wf/pipeline.hpp"
#include "wf/arrays.hpp"
#include "wf/render.hpp"
#include "wf/sheets.hpp"
#include "wf/volume.hpp"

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
} // namespace

int main() try {
    Scratch scratch;
    json_cases();
    run_cases(scratch.dir);
    calibrated_tiles(scratch.dir);
    masked_qual(scratch.dir);
    full_scroll_guards(scratch.dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
