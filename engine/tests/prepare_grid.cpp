#include "wf/prepare_grid.hpp"
#include "wf/arrays.hpp"
#include "wf/observations.hpp"
#include "wf/prediction.hpp"
#include "wf/sweeps.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <zlib.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;

void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<class F> void reject(F f,std::string_view expected={}) {
    try { f(); }
    catch (const std::exception& e) {
        if (std::string_view(e.what()).find(expected)==std::string_view::npos) throw;
        return;
    }
    throw std::runtime_error("accepted invalid preparation");
}

struct Scratch {
    Path dir;
    Scratch() {
        auto name=(fs::temp_directory_path()/"grid-prepare-XXXXXX").string();
        check(mkdtemp(name.data()),"cannot create test directory");
        dir=name;
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir,ec);
    }
};
const Geometry geo{{10,20,-5},{2,3,4}};
constexpr std::size_t nx=65,count=3*5*nx;
Array scalar(double val) {return Array{{3,5,nx},std::vector<double>(count,val)};}
const std::string prefix=R"({"schema":"sprezzatura-native-v1","frame":"synthetic",
 "sheet_step":2,"calibration":"anisotropic",
 "grid":{"shape_zyx":[3,5,65],"origin_xyz":[10,20,-5],"spacing_xyz":[2,3,4]},
 "solver":{"chunk":128,"rtol":1e-8},)";

Path recipe(const Path& dir,const std::string& key,const std::string& spec) {
    const auto path=dir/(key+".json");
    auto text=prefix;
    std::ofstream(path)<<text<<spec<<"}";
    return path;
}

void compare(const Path& output,const Observations& expected) {
    const auto root=output/"complete";
    const auto solve=read_json(root/"solve.json");
    auto same=[&](const char* key,const Array& expected) {
        const auto& spec=solve.at("observations").at(key);
        const auto path=root/spec.at("path").str();
        check(file_hash(path)==spec.at("sha256").str(),"product digest mismatch");
        auto grid=load_array(path);
        check(grid.shape==expected.shape && grid.data==expected.data,key);
    };
    same("target",expected.target);
    same("weights",expected.weights);
    same("observed",expected.mask);
}

// Small stored NPZ with two linked rows and an absolute observation.
void grouped(const Path& root,double width,double target=1.5,bool csr=false,double group=6) {
    auto le=[](std::size_t value,int bytes) {
        std::string out;
        for (int i=0;i<bytes;++i,value>>=8) out+=static_cast<char>(value&255);
        return out;
    };
    std::string body,directory;
    auto add=[&](std::string name,const Array& a,bool integer=false) {
        name+=".npy";
        const auto tmp=root/"part.npy";
        save_array(tmp,a,integer ? "<i8" : "<f8");
        std::ifstream in(tmp,std::ios::binary);
        std::string data(std::istreambuf_iterator<char>(in),{});
        in.close();
        fs::remove(tmp);
        const auto digest=crc32(0,reinterpret_cast<const Bytef*>(data.data()),static_cast<uInt>(data.size()));
        const auto fields=le(20,2)+le(0,8)+le(digest,4)+le(data.size(),4)+le(data.size(),4)+
                          le(name.size(),2)+le(0,2);
        directory+=le(0x02014b50,4)+le(20,2)+fields+le(0,10)+le(body.size(),4)+name;
        body+=le(0x04034b50,4)+fields+name+data;
    };
    std::vector<std::size_t> shape{3};
    if (csr) add("indptr_v1",{{4},{0,1,2,3}},true);
    else shape.push_back(1);
    add("nodes",{shape,{0,973,128}},true);
    add("coefficients",{shape,{1,1,1}});
    add("groups",{{3},{group,group,-1}},true);
    add("shape_zyx",{{3},{3,5,width}},true);
    add("weights",{{3},{1,2,3}});
    add("targets",{{3},{0,-1,target}});
    std::ofstream(root/"rows.npz",std::ios::binary)
        <<body<<directory<<le(0x06054b50,4)<<le(0,4)<<le(csr?7:6,2)<<le(csr?7:6,2)
        <<le(directory.size(),4)<<le(body.size(),4)<<le(0,2);
}

void external(const Path& root,RunOptions op) {
    auto fixed=scalar(std::numeric_limits<double>::quiet_NaN());
    fixed.data.back()=2.75;
    save_array(root/"fixed.npy",fixed);
    save_array(root/"initial.npy",scalar(1));
    save_array(root/"prior.npy",scalar(2));
    save_array(root/"penalty.npy",scalar(.5));
    save_array(root/"penalty0.npy",{{},{.5}});
    save_array(root/"negative.npy",{{},{-1}});
    save_array(root/"pairs.npy",{{2,2},{0,974,65,127}},"<i8");
    save_array(root/"float_pairs.npy",{{1,2},{0,1}});
    const auto robust=recipe(root,"robust",R"("ct":"ct.npy","constraints":"rows.npz")");
    auto document=read_json(robust).object();
    document["solver"]=parse_json(R"({"robust_delta":1})");
    std::ofstream(robust)<<Json(document).dump();
    grouped(root,nx,1.5,true,0);
    op.output=root/"robust-grouped";
    reject([&]{scroll_prepare(robust,op);});
    check(!fs::exists(op.output/"complete"),"published grouped Huber recipe");
    grouped(root,nx,1.5,true,-1);
    op.output=root/"robust-absolute";
    check(parse_json(scroll_prepare(robust,op)).at("status").str()=="COMPLETE","rejected absolute Huber rows");
    grouped(root,nx);
    const std::string spec=R"("ct":"ct.npy","fixed":"fixed.npy","initial":"initial.npy",
        "pairs":"pairs.npy","pair_weight":1.75,"constraints":"rows.npz","reference":"prior.npy",
        "reference_weight":{"path":"penalty.npy","sha256":)"+quote_json(file_hash(root/"penalty.npy"))+"}";
    const auto config=recipe(root,"external",spec);
    op.output=root/"external-grid";
    auto run=[&]{return parse_json(scroll_prepare(config,op));};
    op.stop=[&]{return fs::exists(op.output/"block-0");};
    check(run().at("status").str()=="PAUSED","missing interruption");
    op.stop={};
    // Same configuration and file bytes, different canonical identity.
    fs::rename(root/"initial.npy",root/"other.npy");
    fs::create_symlink("other.npy",root/"initial.npy");
    reject(run);
    fs::remove(root/"initial.npy");
    fs::rename(root/"other.npy",root/"initial.npy");
    fs::rename(root/"prior.npy",root/"backup.npy");
    save_array(root/"prior.npy",scalar(9));
    reject(run);
    fs::rename(root/"backup.npy",root/"prior.npy");
    check(run().at("status").str()=="COMPLETE","could not resume with original terms");
    const auto input=read_json(op.output/"PREPARE.json").at("inputs");
    const auto solution=op.output/"complete/solve.json";
    const auto output=read_json(solution);
    const auto request=read_json(config);
    for (auto key:{"fixed","initial","pairs","constraints","reference","reference_weight"}) {
        const auto& src=request.at(key);
        const auto path=fs::canonical(root/(src.is_string()?src:src.at("path")).str());
        const auto& descriptor=output.at(key);
        check(input.at(key).dump()==descriptor.dump() && descriptor.at("path").str()==path.string() &&
              descriptor.at("sha256").str()==file_hash(path),"external term not pinned");
    }
    check(output.at("pair_weight").number()==1.75,"pair weight changed");
    auto solve=op;
    solve.output=root/"external-solve";
    const auto result=parse_json(scroll_solve(solution,solve));
    check(result.at("global_converged").boolean() && result.at("max_anchor_error").number()==0 &&
          result.at("free_nodes").size_value()==count-1 && !result.at("implicit_gauge").boolean(),
          "constraint forwarding changed solve");
    const auto field=load_array(solve.output/result.at("field").str());
    check(field.data.back()==2.75,"anchor lost");
    {
        auto alternate=request.object();
        auto solver=alternate.at("solver").object();
        auto prepare=op;
        prepare.output=root/"external-paged";
        auto spill=[&](const Json& value) {
            solver["spill_rows"]=value;
            alternate["solver"]=Json(solver);
            std::ofstream(root/"paged.json")<<Json(alternate).dump();
            scroll_prepare(root/"paged.json",prepare);
        };
        reject([&]{spill(parse_json("1"));});
        check(!fs::exists(prepare.output),"invalid row replay option created a workspace");
        spill(Json(true));
        auto paged=solve;
        paged.output=root/"external-paged-solve";
        const auto replay=parse_json(scroll_solve(prepare.output/"complete/solve.json",paged));
        check(replay.at("spill_rows").boolean() &&
              replay.at("field_sha256").str()==result.at("field_sha256").str(),
              "row replay request lost or prepared field changed");
    }
    grouped(root,nx-1);
    reject(run);
    op.output=root/"invalid-grid";
    reject(run);
    check(!fs::exists(op.output),"published mismatched constraint lattice");
    grouped(root,nx);
    op.output=root/"external-grid";
    check(run().at("status").str()=="COMPLETE","failed to replay original archive");
    grouped(root,nx,2.5);
    reject(run);
    reject([&]{scroll_solve(solution,solve);});
    const auto with_scalar=recipe(root,"scalar",R"("ct":"ct.npy","reference":"prior.npy",
                                                     "reference_weight":"penalty0.npy")");
    op.output=root/"scalar-grid";
    scroll_prepare(with_scalar,op);
    solve.output=root/"scalar-solve";
    check(parse_json(scroll_solve(op.output/"complete/solve.json",solve)).at("global_converged").boolean(),
          "scalar reference weight changed");
    for (const auto& extra:{R"("pairs":"float_pairs.npy")",R"("pairs":"fixed.npy")",
                           R"("reference":"prior.npy","reference_weight":"negative.npy")",
                           R"("reference":"prior.npy","reference_weight":"pairs.npy")",
                           R"("fixed":"penalty0.npy")",R"("initial":"pairs.npy")",
                           R"("reference":"pairs.npy","reference_weight":"penalty0.npy")",
                           R"("initial":{"path":"initial.npy","sha256":"bad"})"}) {
        op.output=root/"invalid-grid";
        const auto path=recipe(root,"invalid",std::string(R"("ct":"ct.npy",)")+extra);
        reject([&]{scroll_prepare(path,op);});
        check(!fs::exists(op.output),"published invalid external term");
    }
}

void fibres(const Path& root,RunOptions op) {
    Array ct{{8,8,8},std::vector<double>(512,0)};
    for (std::size_t i=0;i<ct.data.size();++i) ct.data[i]=i%4<2 ? 255 : 0;
    save_array(root/"scan.npy",ct,"|u1");
    save_array(root/"support.npy",{{8,8,8},std::vector<double>(512,1)},"|b1");
    save_array(root/"first.npy",{{2,8,8,8},std::vector<double>(1024)});
    save_array(root/"last.npy",{{8,8,8,2},std::vector<double>(1024)});
    const auto file=root/"fibres.json";
    auto configure=[&](const std::string& options,int z=8,const std::string& extra="") {
        std::ofstream(file)<<R"({"schema":"sprezzatura-native-v1","frame":"test","sheet_step":1,
            "calibration":"unit","grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[)"
            <<z<<R"(,8,8]},"ct":"scan.npy","fibres":{)"<<options<<"}"<<extra<<"}";
    };
    auto run=[&]{return parse_json(scroll_prepare(file,op));};
    configure(R"("qual":{"path":"last.npy","sha256":)"+quote_json(file_hash(root/"last.npy"))+
              R"(},"support":"support.npy","weight":2.5,"downsample":4,"layout":"ZYX2")");
    op.output=root/"qual";
    const auto done=run();
    check(done.at("status").str()=="COMPLETE" && run().dump()==done.dump(),"Qual replay");
    const auto terms=read_json(op.output/"complete/solve.json").at("fibres");
    const auto pins=read_json(op.output/"PREPARE.json").at("inputs");
    check(terms.at("weight").number()==2.5 && terms.at("downsample").integer()==4 &&
          terms.at("layout").str()=="ZYX2","Qual controls changed");
    for (auto key:{"qual","support"}) {
        const auto path=fs::canonical(root/(std::string_view(key)=="qual"?"last.npy":"support.npy"));
        check(terms.at(key).dump()==pins.at(key).dump() && terms.at(key).at("path").str()==path.string() &&
              terms.at(key).at("sha256").str()==file_hash(path),"Qual input not pinned");
    }
    auto solver=op;
    solver.output=root/"qual-solve";
    const auto solution=scroll_solve(op.output/"complete/solve.json",solver);
    check(parse_json(solution).at("global_converged").boolean(),"Qual solve rejected prepared terms");
    fs::remove(root/"support.npy");
    save_array(root/"support.npy",{{8,8,8},std::vector<double>(512,0)},"|b1");
    reject(run);
    op.output=root/"qual-first";
    configure(R"("qual":"first.npy")");
    run();
    check(read_json(op.output/"complete/solve.json").at("fibres").object().size()==1,"Qual defaults");
    op.output=root/"qual-rejected";
    for (const auto& options:{R"("qual":"last.npy")",R"("qual":"first.npy","downsample":3)",
                              R"("qual":"first.npy","support":"scan.npy")",R"("qual":"first.npy","weight":0)",
                              R"("qual":"first.npy","layout":"auto")",R"("qual":"first.npy","unknown":1)"}) {
        configure(options);
        reject(run);
    }
    configure(R"("qual":"first.npy")",8,R"(,"constraints":"rows.npz")");
    reject(run,"choose explicit stencils or Qual fibres");
    configure(R"("qual":"first.npy")",262145);
    reject(run,"Qual probability shape mismatch");
    for (int z:{3,16777217}) {
        configure(R"("qual":"first.npy")",z);
        reject(run,"outside Qual tracing limits");
    }
    check(!fs::exists(op.output),"invalid Qual preparation left output");
}

void exercise(const Path& root) {
    auto ct=scalar(0);
    ct.dtype="|u1";
    for (std::size_t i=0;i<count;++i) ct.data[i]=(i%nx)%4<2 ? 255 : 0;
    save_array(root/"ct.npy",ct,"|u1");
    RunOptions op;
    op.output=root/"classic";
    op.binary_sha256=std::string(64,'a');
    external(root,op);
    fibres(root,op);
    const auto file=recipe(root,"ct",R"("ct":"ct.npy")");
    auto run=[&](){return parse_json(scroll_prepare(file,op));};
    op.stop=[&] { return fs::exists(op.output/"block-0"); };
    const auto halfway=run();
    check(halfway.at("prepared_blocks").integer()==1 && halfway.at("status").str()=="PAUSED" &&
          !fs::exists(op.output/"complete"),"partial output on interruption");
    op.stop={};
    std::ofstream(op.output/"STOP")<<"stop";
    check(run().at("status").str()=="PAUSED","ignored stop marker");
    fs::remove(op.output/"STOP");
    const auto complete=run();
    check(complete.at("status").str()=="COMPLETE" && run().dump()==complete.dump(),"seal replay");
    check(read_json(op.output/"PREPARE.json").at("threshold").number()==classical_threshold(ct),
          "wrong global CT threshold");
    compare(op.output,classical(ct,geo,2));
    const auto receipt=op.output/"complete/receipt.json";
    auto changed=complete.object();
    changed["observed_nodes"]=parse_json("1");
    std::ofstream(receipt)<<Json(std::move(changed)).dump()<<'\n';
    reject(run);
    std::ofstream(receipt)<<complete.dump()<<'\n';
    op.binary_sha256[0]='b';
    reject(run);
    op.binary_sha256[0]='a';
    std::ofstream(op.output/"complete/weights.npy",std::ios::app)<<"broken";
    reject(run);

    auto p=scalar(0),valid=scalar(1);
    valid.dtype="|b1";
    valid.data[62]=0;
    for (std::size_t i=0;i<count;++i) p.data[i]=ct.data[i]/510.;
    save_array(root/"p.npy",p);
    save_array(root/"valid.npy",valid,"|b1");
    const auto presence=recipe(root,"presence",
        R"("presence":{"probability":"p.npy","validity":"valid.npy"})");
    op.output=root/"presence";
    scroll_prepare(presence,op);
    compare(op.output,from_presence(p,geo,2,valid));

    auto phase=scalar(0),prob=scalar(.85);
    Array normal{{3,5,nx,3},std::vector<double>(3*count)};
    for (std::size_t i=0;i<count;++i) {
        auto x=i%nx;
        phase.data[i]=.125*x-.3*(i/nx%5)+.0001*std::cos(i*2.);
        normal.data[3*i]=i%2 ? -1 : 1;
        normal.data[3*i+1]=.01*i;
        if (i%11==3) prob.data[i]=.05;
        if (x==64) normal.data[3*i]=normal.data[3*i+1]=0;
    }
    save_array(root/"normal.npy",normal);
    save_array(root/"prob.npy",prob);
    save_array(root/"phase.npy",phase);
    const std::string spec=R"("winding":{"probability":"prob.npy","normal":"normal.npy",
                                       "phase":"phase.npy","sign":-1})";
    const auto wf=recipe(root,"winding",spec);
    op.output=root/"winding";
    auto run_w=[&]{return parse_json(scroll_prepare(wf,op));};
    const auto winding_receipt=run_w();
    check(winding_receipt.at("status").str()=="COMPLETE","empty winding");
    const auto forwarded=op.output/"complete/solve.json";
    check(winding_receipt.at("solve_sha256").str()==file_hash(forwarded) &&
          read_json(forwarded).at("solver").dump()==read_json(wf).at("solver").dump(),
          "prepared solver controls or recipe digest changed");
    compare(op.output,winding(prob,normal,phase,geo,2,-1));

    // Continuous confidence weights: disk scroll_prepare must match resident winding() and winding_tiles().
    op.output=root/"winding-conf";
    const auto wf_conf=recipe(root,"winding_conf",
        R"("winding":{"probability":"prob.npy","normal":"normal.npy","phase":"phase.npy","sign":-1,"confidence_weights":true})");
    check(parse_json(scroll_prepare(wf_conf,op)).at("status").str()=="COMPLETE","winding confidence prepare");
    check(read_json(op.output/"PREPARE.json").at("confidence_weights").boolean(),"missing confidence_weights flag");
    compare(op.output,winding(prob,normal,phase,geo,2,-1,true));

    // Masked harmonic target inpainting: streaming 3-plane diffusion must match resident inpaint_target() bit-for-bit.
    op.output=root/"winding-inpaint";
    const auto wf_inp=recipe(root,"winding_inpaint",
        R"("winding":{"probability":"prob.npy","normal":"normal.npy","phase":"phase.npy","sign":-1,"confidence_weights":true},"inpaint_target_passes":4)");
    check(parse_json(scroll_prepare(wf_inp,op)).at("status").str()=="COMPLETE","winding inpaint prepare");
    check(read_json(op.output/"PREPARE.json").at("inpaint_target_passes").size_value()==4,"missing inpaint_target_passes");
    {
        auto expected=winding(prob,normal,phase,geo,2,-1,true);
        inpaint_target(expected,4);
        compare(op.output,expected);
    }

    // CT-guided local pitch correction + inpainting: streaming scroll_prepare must match resident bit-for-bit
    // on a nontrivial X-oriented fixture where probes_valid > 0 and target actually changes.
    {
        check(!read_json(op.output/"PREPARE.json").has("ct_pitch"),
              "PREPARE.json must omit ct_pitch when unset");
        constexpr double tau=6.283185307179586476925286766559;
        // Field grid [3,5,65] at origin (10,20,-5), spacing_xyz=(2,3,4) -> X spans [10, 138] um.
        // X-only phase with dphase/dx = 0.04375 turns/um (0.70x of true CT pitch 16 um -> 0.0625 turns/um).
        Array p_x=scalar(0.85), ph_x=scalar(0.0);
        Array n_x{{3,5,nx,3},std::vector<double>(3*count,0.0)};
        for (std::size_t z=0;z<3;++z)
            for (std::size_t y=0;y<5;++y)
                for (std::size_t x=0;x<nx;++x) {
                    const std::size_t i=(z*5+y)*nx+x;
                    ph_x.data[i]=0.04375*static_cast<double>(x)*2.0;
                    n_x.data[3*i]=1.0;
                    if (x>=30 && x<=34) p_x.data[i]=0.05; // interior gap to exercise inpaint after ct_pitch
                }
        save_array(root/"prob_x.npy",p_x);
        save_array(root/"normal_x.npy",n_x);
        save_array(root/"phase_x.npy",ph_x);

        Array ct_fine{{6,10,130},std::vector<double>(6*10*130,0.)};
        for (std::size_t z=0;z<6;++z)
            for (std::size_t y=0;y<10;++y)
                for (std::size_t x=0;x<130;++x) {
                    const double px=10.0+static_cast<double>(x)*1.0;
                    ct_fine.data[(z*10+y)*130+x]=128.0+100.0*std::cos(tau*px/16.0);
                }
        save_array(root/"ct_pitch_src.npy",ct_fine);
        const Geometry ct_fine_geo{{10,20,-5},{1,1.5,2}};
        const auto wf_cp=recipe(root,"winding_ct_pitch",
            R"("winding":{"probability":"prob_x.npy","normal":"normal_x.npy","phase":"phase_x.npy","sign":1,"confidence_weights":true},)"
            R"("ct_pitch":{"ct":"ct_pitch_src.npy","ct_grid":{"origin_xyz":[10,20,-5],"spacing_xyz":[1,1.5,2]},)"
            R"("min_pitch_um":8,"max_pitch_um":30,"window_um":70,"probe_spacing_um":8,"smooth_passes":2},"inpaint_target_passes":4)");
        op.output=root/"winding-ct-pitch";
        check(parse_json(scroll_prepare(wf_cp,op)).at("status").str()=="COMPLETE","winding ct_pitch prepare");
        const auto cp_pin=read_json(op.output/"PREPARE.json").at("ct_pitch").at("ct");
        const auto cp_path=fs::canonical(root/"ct_pitch_src.npy");
        check(cp_pin.at("path").str()==cp_path.string() && cp_pin.at("sha256").str()==file_hash(cp_path),
              "ct_pitch CT not pinned in PREPARE.json");
        CtPitchOptions cpo;
        cpo.min_pitch_um=8;
        cpo.max_pitch_um=30;
        cpo.window_um=70;
        cpo.probe_spacing_um=8;
        cpo.smooth_passes=2;
        auto unscaled=winding(p_x,n_x,ph_x,geo,2,1,true);
        inpaint_target(unscaled,4);
        auto expected=winding(p_x,n_x,ph_x,geo,2,1,true);
        const auto rep=correct_target_pitch_from_ct(expected,geo,2,ct_fine,ct_fine_geo,cpo);
        check(rep.probes_valid>0,"winding_ct_pitch streaming fixture produced zero valid probes");
        check(std::abs(rep.median_pitch_um-16.0)<=0.5,"winding_ct_pitch pitch mismatch");
        check(expected.target.data!=unscaled.target.data,"winding_ct_pitch did not modify target");
        inpaint_target(expected,4);
        check(expected.target.data!=unscaled.target.data,"winding_ct_pitch lost effect after inpaint");
        compare(op.output,expected);

        // Tamper with ct_pitch CT file and verify resume is rejected.
        std::ofstream(root/"ct_pitch_src.npy",std::ios::app)<<"x";
        reject([&]{scroll_prepare(wf_cp,op);});
        fs::remove(root/"ct_pitch_src.npy");
        fs::remove(root/"prob_x.npy");
        fs::remove(root/"normal_x.npy");
        fs::remove(root/"phase_x.npy");
    }

    // 1D surface_prob peak-density scaling + inpainting: streaming must match resident observe() bit-for-bit.
    {
        constexpr double tau=6.283185307179586476925286766559;
        const std::size_t pz=6, py=8, px=96;
        const Geometry pgeo{{0,0,0},{19.2,19.2,19.2}};
        const std::size_t pn=pz*py*px;
        Array pp{{pz,py,px},std::vector<double>(pn,0.0)};
        Array pph=pp;
        Array pnrm{{pz,py,px,3},std::vector<double>(pn*3,0.0)};
        const double period_nodes=6.0;
        const double under_rate=0.80/(period_nodes*19.2);
        for (std::size_t z=0;z<pz;++z)
            for (std::size_t y=0;y<py;++y)
                for (std::size_t x=0;x<px;++x) {
                    const std::size_t i=(z*py+y)*px+x;
                    const double wave=0.5+0.5*std::cos(tau*static_cast<double>(x)/period_nodes);
                    pp.data[i]=0.85*std::pow(wave,4.0);
                    pph.data[i]=under_rate*static_cast<double>(x)*19.2;
                    pnrm.data[3*i]=1.0;
                }
        save_array(root/"pp_prob.npy",pp);
        save_array(root/"pp_norm.npy",pnrm);
        save_array(root/"pp_phase.npy",pph);
        const std::string pp_json=
            R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":1,)"
            R"("grid":{"shape_zyx":[6,8,96],"origin_xyz":[0,0,0],"spacing_xyz":[19.2,19.2,19.2]},)"
            R"("winding":{"probability":"pp_prob.npy","normal":"pp_norm.npy","phase":"pp_phase.npy","sign":1,"confidence_weights":true},)"
            R"("prob_peaks":true,"inpaint_target_passes":4,)"
            R"("solver":{"method":"schwarz","chunk":32,"rtol":1e-8}})";
        const auto pp_path=root/"winding_prob_peaks.json";
        std::ofstream(pp_path)<<pp_json;
        op.output=root/"winding-prob-peaks";
        check(parse_json(scroll_prepare(pp_path,op)).at("status").str()=="COMPLETE","winding prob_peaks prepare");
        check(read_json(op.output/"PREPARE.json").has("prob_peaks"),"PREPARE.json must record prob_peaks");
        const auto rec_pp=read_recipe(parse_json(pp_json),root);
        const auto res_pp=observe(rec_pp);
        auto unscaled=winding(pp,pnrm,pph,pgeo,1.0,1,true);
        inpaint_target(unscaled,4);
        check(res_pp.target.data!=unscaled.target.data,"prob_peaks did not modify target");
        compare(op.output,res_pp);

        // Reject combining prob_peaks with ct_pitch, false bool, or non-winding route.
        auto bad_out=op;
        bad_out.output=root/"bad-pp";
        for (const char* bad_cfg:{
                 R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":1,"grid":{"shape_zyx":[6,8,96],"origin_xyz":[0,0,0],"spacing_xyz":[19.2,19.2,19.2]},"winding":{"probability":"pp_prob.npy","normal":"pp_norm.npy","phase":"pp_phase.npy"},"prob_peaks":false})",
                 R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":1,"grid":{"shape_zyx":[6,8,96],"origin_xyz":[0,0,0],"spacing_xyz":[19.2,19.2,19.2]},"winding":{"probability":"pp_prob.npy","normal":"pp_norm.npy","phase":"pp_phase.npy"},"prob_peaks":true,"ct_pitch":{"ct":"pp_prob.npy"}})",
                 R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":1,"grid":{"shape_zyx":[6,8,96],"origin_xyz":[0,0,0],"spacing_xyz":[19.2,19.2,19.2]},"ct":"pp_prob.npy","prob_peaks":true})"}) {
            std::ofstream(root/"bad_pp.json")<<bad_cfg;
            reject([&]{scroll_prepare(root/"bad_pp.json",bad_out);});
            reject([&]{(void)read_recipe(parse_json(bad_cfg),root);});
        }
        fs::remove(root/"bad_pp.json");
        fs::remove(root/"pp_prob.npy");
        fs::remove(root/"pp_norm.npy");
        fs::remove(root/"pp_phase.npy");
        fs::remove(pp_path);
    }

    // Sparse air tile parity: manifest with "air": true (no .npz) must match dense zero-tile bit-for-bit.
    {
        const auto sdir=root/"sparse-tiles";
        fs::create_directory(sdir);
        auto make_red=[&](const std::string& name,std::size_t w,bool air_tile) {
            Array tp{{3,5,w},std::vector<double>(3*5*w,air_tile ? 0.0 : 0.85)}, tph=tp;
            Array tn{{3,5,w,3},std::vector<double>(3*5*w*3,0.0)};
            Array tg{{3,5,w,3},std::vector<double>(3*5*w*3,0.0)};
            Array tf{{3,5,w},std::vector<double>(3*5*w,0.0)};
            const Shape full_sh{3,5,w};
            for (std::size_t z=0;z<3;++z)
                for (std::size_t y=0;y<5;++y)
                    for (std::size_t x=0;x<w;++x) {
                        const std::size_t k=(z*5+y)*w+x;
                        if (!air_tile) {
                            tph.data[k]=0.125*static_cast<double>(x);
                            tn.data[3*k]=1.0;
                            tg.data[3*k]=0.125;
                        }
                        double fw=1.0;
                        const std::size_t coords[3]{z,y,x};
                        for (int d=0;d<3;++d) {
                            const double span=std::clamp(static_cast<double>(full_sh[d])/4.0,1.0,16.0);
                            const double edge=0.5+static_cast<double>(std::min(coords[d],full_sh[d]-1-coords[d]));
                            fw*=std::clamp(edge/span,1.e-3,1.0);
                        }
                        tf.data[k]=static_cast<float>(fw);
                    }
            auto le=[](std::size_t value,int bytes) {
                std::string out;
                for (int i=0;i<bytes;++i,value>>=8) out+=static_cast<char>(value&255);
                return out;
            };
            std::string body,dir_bytes;
            auto add=[&](std::string member,const Array& arr,const std::string& dt) {
                member+=".npy";
                const auto tmp=sdir/"tmp.npy";
                save_array(tmp,arr,dt);
                std::ifstream in(tmp,std::ios::binary);
                std::string bytes(std::istreambuf_iterator<char>(in),{});
                in.close();
                fs::remove(tmp);
                const auto crc=crc32(0,reinterpret_cast<const Bytef*>(bytes.data()),static_cast<uInt>(bytes.size()));
                const auto hdr=le(20,2)+le(0,8)+le(crc,4)+le(bytes.size(),4)+le(bytes.size(),4)+le(member.size(),2)+le(0,2);
                dir_bytes+=le(0x02014b50,4)+le(20,2)+hdr+le(0,10)+le(body.size(),4)+member;
                body+=le(0x04034b50,4)+hdr+member+bytes;
            };
            add("surface_prob",tp,"<f4");
            add("normal_xyz",tn,"<f4");
            add("phase",tph,"<f4");
            add("grad_phi_xyz",tg,"<f8");
            add("feather",tf,"<f4");
            std::ofstream(sdir/name,std::ios::binary)
                <<body<<dir_bytes<<le(0x06054b50,4)<<le(0,4)<<le(5,2)<<le(5,2)<<le(dir_bytes.size(),4)<<le(body.size(),4)<<le(0,2);
        };
        make_red("live.npz",40,false);
        make_red("air_dense.npz",37,true);
        const std::string live_sha=file_hash(sdir/"live.npz");
        const std::string air_sha=file_hash(sdir/"air_dense.npz");
        std::ofstream(sdir/"dense.json")
            <<R"({"schema":"winding-tiles-v1","frame":"synthetic","voxel_um":2,"spacing_xyz":[2,3,4],"tile_signs":[1,1],"tiles":[)"
            <<R"({"id":"t0","path":"live.npz","sha256":)"<<quote_json(live_sha)
            <<R"(,"origin_xyz":[10,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t1","path":"air_dense.npz","sha256":)"<<quote_json(air_sha)
            <<R"(,"origin_xyz":[66,20,-5],"shape_zyx":[3,5,37]}]})";
        std::ofstream(sdir/"sparse.json")
            <<R"({"schema":"winding-tiles-v1","frame":"synthetic","voxel_um":2,"spacing_xyz":[2,3,4],"tile_signs":[1,1],"tiles":[)"
            <<R"({"id":"t0","path":"live.npz","sha256":)"<<quote_json(live_sha)
            <<R"(,"origin_xyz":[10,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t1","path":"missing_air.npz","sha256":"","air":true)"
            <<R"(,"origin_xyz":[66,20,-5],"shape_zyx":[3,5,37]}]})";
        const auto d_rec_txt=R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":2,)"
                             R"("grid":{"shape_zyx":[3,5,65],"origin_xyz":[10,20,-5],"spacing_xyz":[2,3,4]},)"
                             R"("winding_manifest":"sparse-tiles/dense.json"})";
        const auto s_rec_txt=R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":2,)"
                             R"("grid":{"shape_zyx":[3,5,65],"origin_xyz":[10,20,-5],"spacing_xyz":[2,3,4]},)"
                             R"("winding_manifest":"sparse-tiles/sparse.json"})";
        const auto obs_dense=observe(read_recipe(parse_json(d_rec_txt),root));
        const auto obs_sparse=observe(read_recipe(parse_json(s_rec_txt),root));
        check(obs_dense.target.data==obs_sparse.target.data &&
              obs_dense.weights.data==obs_sparse.weights.data &&
              obs_dense.mask.data==obs_sparse.mask.data,"sparse air resident parity failed");
        const auto sp_path=root/"sparse_prep.json";
        std::ofstream(sp_path)<<s_rec_txt;
        op.output=root/"sparse-prepare";
        check(parse_json(scroll_prepare(sp_path,op)).at("status").str()=="COMPLETE","sparse air prepare");
        compare(op.output,obs_dense);
        fs::remove(sp_path);
        // Cropped overlapping air tile (full width 40, cropped width 37) and 1-node-thick cropped air tile.
        make_red("air_crop.npz",40,true);
        const std::string air_crop_sha=file_hash(sdir/"air_crop.npz");
        std::ofstream(sdir/"dense_crop_ov.json")
            <<R"({"schema":"winding-tiles-v1","frame":"synthetic","voxel_um":2,"spacing_xyz":[2,3,4],"tile_signs":[1,1],"tiles":[)"
            <<R"({"id":"t0","path":"live.npz","sha256":)"<<quote_json(live_sha)
            <<R"(,"origin_xyz":[10,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t1","path":"air_crop.npz","sha256":)"<<quote_json(air_crop_sha)
            <<R"(,"origin_xyz":[66,20,-5],"shape_zyx":[3,5,40]}]})";
        std::ofstream(sdir/"sparse_crop_ov.json")
            <<R"({"schema":"winding-tiles-v1","frame":"synthetic","voxel_um":2,"spacing_xyz":[2,3,4],"tile_signs":[1,1],"tiles":[)"
            <<R"({"id":"t0","path":"live.npz","sha256":)"<<quote_json(live_sha)
            <<R"(,"origin_xyz":[10,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t1","path":"missing_air.npz","sha256":"","air":true)"
            <<R"(,"origin_xyz":[66,20,-5],"shape_zyx":[3,5,40]}]})";
        const auto d_ov_txt=R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":2,)"
                            R"("grid":{"shape_zyx":[3,5,65],"origin_xyz":[10,20,-5],"spacing_xyz":[2,3,4]},)"
                            R"("winding_manifest":"sparse-tiles/dense_crop_ov.json"})";
        const auto s_ov_txt=R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":2,)"
                            R"("grid":{"shape_zyx":[3,5,65],"origin_xyz":[10,20,-5],"spacing_xyz":[2,3,4]},)"
                            R"("winding_manifest":"sparse-tiles/sparse_crop_ov.json"})";
        const auto obs_dense_ov=observe(read_recipe(parse_json(d_ov_txt),root));
        const auto obs_sparse_ov=observe(read_recipe(parse_json(s_ov_txt),root));
        check(obs_dense_ov.target.data==obs_sparse_ov.target.data &&
              obs_dense_ov.weights.data==obs_sparse_ov.weights.data &&
              obs_dense_ov.mask.data==obs_sparse_ov.mask.data,"cropped sparse air resident parity failed");
        const auto ov_path=root/"sparse_ov_prep.json";
        std::ofstream(ov_path)<<s_ov_txt;
        op.output=root/"sparse-ov-prepare";
        check(parse_json(scroll_prepare(ov_path,op)).at("status").str()=="COMPLETE","cropped sparse air prepare");
        compare(op.output,obs_dense_ov);
        fs::remove(ov_path);
        // 1-node-thick cropped air tile (origin x=138 -> offset 64 on [3,5,65], cropped width 1).
        std::ofstream(sdir/"dense_crop.json")
            <<R"({"schema":"winding-tiles-v1","frame":"synthetic","voxel_um":2,"spacing_xyz":[2,3,4],"tile_signs":[1,1,1],"tiles":[)"
            <<R"({"id":"t0","path":"live.npz","sha256":)"<<quote_json(live_sha)
            <<R"(,"origin_xyz":[10,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t1","path":"live.npz","sha256":)"<<quote_json(live_sha)
            <<R"(,"origin_xyz":[58,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t2","path":"air_crop.npz","sha256":)"<<quote_json(air_crop_sha)
            <<R"(,"origin_xyz":[138,20,-5],"shape_zyx":[3,5,40]}]})";
        std::ofstream(sdir/"sparse_crop.json")
            <<R"({"schema":"winding-tiles-v1","frame":"synthetic","voxel_um":2,"spacing_xyz":[2,3,4],"tile_signs":[1,1,1],"tiles":[)"
            <<R"({"id":"t0","path":"live.npz","sha256":)"<<quote_json(live_sha)
            <<R"(,"origin_xyz":[10,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t1","path":"live.npz","sha256":)"<<quote_json(live_sha)
            <<R"(,"origin_xyz":[58,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t2","path":"missing_air.npz","sha256":"","air":true)"
            <<R"(,"origin_xyz":[138,20,-5],"shape_zyx":[3,5,40]}]})";
        const auto d_1_txt=R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":2,)"
                           R"("grid":{"shape_zyx":[3,5,65],"origin_xyz":[10,20,-5],"spacing_xyz":[2,3,4]},)"
                           R"("winding_manifest":"sparse-tiles/dense_crop.json"})";
        const auto s_1_txt=R"({"schema":"sprezzatura-native-v1","frame":"synthetic","calibration":"unit","sheet_step":2,)"
                           R"("grid":{"shape_zyx":[3,5,65],"origin_xyz":[10,20,-5],"spacing_xyz":[2,3,4]},)"
                           R"("winding_manifest":"sparse-tiles/sparse_crop.json"})";
        const auto obs_dense_1=observe(read_recipe(parse_json(d_1_txt),root));
        const auto obs_sparse_1=observe(read_recipe(parse_json(s_1_txt),root));
        check(obs_dense_1.target.data==obs_sparse_1.target.data &&
              obs_dense_1.weights.data==obs_sparse_1.weights.data &&
              obs_dense_1.mask.data==obs_sparse_1.mask.data,"1-node-thick sparse air resident parity failed");
        const auto s1_path=root/"sparse_1_prep.json";
        std::ofstream(s1_path)<<s_1_txt;
        op.output=root/"sparse-1-prepare";
        check(parse_json(scroll_prepare(s1_path,op)).at("status").str()=="COMPLETE","1-node-thick sparse air prepare");
        compare(op.output,obs_dense_1);
        fs::remove(s1_path);
    }
    {
        // Overlapping 2-tile mosaic on the same [3,5,65] lattice with partial local cancellation.
        auto tile_dir=root/"tiles";
        fs::create_directory(tile_dir);
        auto make_npz=[&](const std::string& name,std::size_t w,bool flip_row1) {
            Array tp{{3,5,w},std::vector<double>(3*5*w,0.85)}, tph=tp;
            Array tn{{3,5,w,3},std::vector<double>(3*5*w*3,0.0)};
            const std::size_t x0=(name=="t0.npz") ? 0 : 28;
            for (std::size_t z=0;z<3;++z)
                for (std::size_t y=0;y<5;++y)
                    for (std::size_t x=0;x<w;++x) {
                        const std::size_t k=(z*5+y)*w+x;
                        const double v=0.125*double(x0+x)-0.3*double(y);
                        const bool flip=flip_row1 && y==1 && x<12;
                        tph.data[k]=flip ? (10.0-v) : v;
                        tn.data[3*k]=flip ? -1.0 : 1.0;
                        if (x%11==3) tp.data[k]=0.05;
                    }
            auto le=[](std::size_t value,int bytes) {
                std::string out;
                for (int i=0;i<bytes;++i,value>>=8) out+=static_cast<char>(value&255);
                return out;
            };
            std::string body,dir_bytes;
            auto add=[&](std::string member,const Array& arr) {
                member+=".npy";
                const auto tmp=tile_dir/"tmp.npy";
                save_array(tmp,arr);
                std::ifstream in(tmp,std::ios::binary);
                std::string bytes(std::istreambuf_iterator<char>(in),{});
                in.close();
                fs::remove(tmp);
                const auto crc=crc32(0,reinterpret_cast<const Bytef*>(bytes.data()),static_cast<uInt>(bytes.size()));
                const auto hdr=le(20,2)+le(0,8)+le(crc,4)+le(bytes.size(),4)+le(bytes.size(),4)+le(member.size(),2)+le(0,2);
                dir_bytes+=le(0x02014b50,4)+le(20,2)+hdr+le(0,10)+le(body.size(),4)+member;
                body+=le(0x04034b50,4)+hdr+member+bytes;
            };
            add("surface_prob",tp);
            add("normal_xyz",tn);
            add("phase",tph);
            std::ofstream(tile_dir/name,std::ios::binary)
                <<body<<dir_bytes<<le(0x06054b50,4)<<le(0,4)<<le(3,2)<<le(3,2)<<le(dir_bytes.size(),4)<<le(body.size(),4)<<le(0,2);
            return std::tuple{tp,tn,tph};
        };
        const auto [p0,n0,ph0]=make_npz("t0.npz",40,false);
        const auto [p1,n1,ph1]=make_npz("t1.npz",37,true);
        std::ofstream(tile_dir/"manifest.json")
            <<R"({"schema":"winding-tiles-v1","frame":"synthetic","voxel_um":2,"spacing_xyz":[2,3,4],"tiles":[)"
            <<R"({"id":"t0","path":"t0.npz","sha256":)"<<quote_json(file_hash(tile_dir/"t0.npz"))
            <<R"(,"origin_xyz":[10,20,-5],"shape_zyx":[3,5,40]},)"
            <<R"({"id":"t1","path":"t1.npz","sha256":)"<<quote_json(file_hash(tile_dir/"t1.npz"))
            <<R"(,"origin_xyz":[66,20,-5],"shape_zyx":[3,5,37]}]})";
        op.output=root/"mosaic-conf";
        const auto mf=recipe(root,"mosaic_conf",
            R"("winding_manifest":"tiles/manifest.json","winding_confidence_weights":true)");
        check(parse_json(scroll_prepare(mf,op)).at("status").str()=="COMPLETE","mosaic confidence prepare");
        const WindingTile expected_tiles[]{{p0,n0,ph0,{0,0,0}},{p1,n1,ph1,{0,0,28}}};
        compare(op.output,winding_tiles(expected_tiles,{3,5,nx},geo,2,nullptr,true));
    }

    auto solver=op;
    solver.output=root/"solved";
    op.output=root/"winding";
    const auto solve=scroll_solve(op.output/"complete/solve.json",solver);
    check(parse_json(solve).at("global_converged").boolean(),"generated recipe did not converge");

    std::fstream bad(op.output/"records.bin",std::ios::in|std::ios::out|std::ios::binary);
    bad.put('x');
    bad.close();
    reject(run_w);

    op.output=root/"terms";
    auto terms=recipe(root,"terms",spec+R"(,"initial":"phase.npy")");
    scroll_prepare(terms,op);
    auto pinned=read_json(op.output/"complete/solve.json").at("initial");
    check(pinned.at("path").str()==fs::canonical(root/"phase.npy").string() &&
          pinned.at("sha256").str()==file_hash(root/"phase.npy"),"external term changed");
    op.output=root/"rejected";
    auto document=read_json(wf).object();
    auto reject_solver=[&](const Json& settings) {
        document["solver"]=settings;
        std::ofstream(root/"bad.json")<<Json(document).dump();
        reject([&]{scroll_prepare(root/"bad.json",op);});
        check(!fs::exists(op.output),"invalid solver left preparation output");
    };
    for (auto bad:{R"({"device":["cuda:1","cuda:1"]})",R"({"workers":0})",
                   R"({"device":"cuda:0","workers":2})",R"({"robust_delta":0})",
                   R"({"dtype":"float32"})",R"({"halo":2})",R"({"local_rtol":0})",
                   R"({"preconditioner":"x"})",R"({"rtol":2})"})
        reject_solver(parse_json(bad));
    for (auto key:{"dtype","halo","chunk","local_maxiter","local_rtol","maxiter","preconditioner","rtol"})
        for (auto value:{"null","false"})
            reject_solver(parse_json("{"+quote_json(key)+":"+value+"}"));
    for (const auto& extra:{R"(,"ct":"ct.npy")",R"(,"surprise":1)",R"(,"threshold":1)",
                           R"(,"pair_weight":3)",R"(,"reference":"phase.npy")",
                           R"(,"inpaint_target_passes":65)",
                           R"(,"ct_pitch":{"ct":"prob.npy","min_pitch_um":20,"max_pitch_um":10})",
                           R"(,"ct_pitch":{"ct":"prob.npy","min_scale":1.2})",
                           R"(,"winding_confidence_weights":true,"winding":{"probability":"prob.npy","normal":"normal.npy","phase":"phase.npy","confidence_weights":true})"}) {
        auto spec_body = std::string_view(extra).find("\"winding\"") != std::string_view::npos
            ? std::string(extra + 1)
            : spec + extra;
        auto path=recipe(root,"bad",spec_body);
        reject([&]{scroll_prepare(path,op);});
        check(!fs::exists(op.output),"invalid recipe left output");
    }
    for (const auto& non_winding:{
             R"("ct":"ct.npy","inpaint_target_passes":4)",
             R"("ct":"ct.npy","ct_pitch":{"ct":"prob.npy"})"}) {
        auto path=recipe(root,"bad_nw",non_winding);
        reject([&]{scroll_prepare(path,op);});
        check(!fs::exists(op.output),"non-winding recipe accepted winding-only option");
    }
    save_array(root/"zero.npy",scalar(0));
    const auto empty=recipe(root,"zeros",R"("winding":{"probability":"zero.npy",
                                                "normal":"normal.npy","phase":"phase.npy"})");
    reject([&]{scroll_prepare(empty,op);});
    check(!fs::exists(op.output/"complete"),"accepted empty support");
    std::ofstream(root/"phase.npy",std::ios::app)<<"broken";
    op.output=root/"terms";
    reject([&]{scroll_prepare(terms,op);});
}
} // namespace

int main() try {
    Scratch tmp;
    exercise(tmp.dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
