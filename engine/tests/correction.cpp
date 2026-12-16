#include "wf/arrays.hpp"
#include "wf/correction.hpp"
#include "wf/json.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace wf::flow;
namespace fs=std::filesystem;

namespace {
void check(bool ok,const char* why) {
    if(!ok) throw std::runtime_error(why);
}

// Frozen reference from field_correction.fit, score and load with NumPy
// PCG64(0), 100 chain bootstrap replicates and one deliberately slipped fibre.
void robust_reference(const Path& root) {
    Array field{{17,17,17},{}},chains{{512,4},{}};
    for(int z=0;z<=16;++z) for(int y=0;y<=16;++y) for(int x=0;x<=16;++x) {
        double drift=.045*z+.004*(x-8)*(z-8)+.001*(y-8)*(z-8);
        if(x==4 && y==5) drift+=.9*((z>8)-(z<8));
        field.data.push_back(x+drift);
    }
    for(int i=0;i<256;++i) for(double z:{0.,16.})
        chains.data.insert(chains.data.end(),{double(i),double(1+i/16),double(1+i%16),z});
    save_array(root/"drift.npy",field);
    save_array(root/"lines.npy",chains);
    std::ofstream(root/"robust.json")<<R"({"field":"drift.npy","chains":"lines.npy",
        "origin_xyz_um":[0,0,0],"spacing_xyz_um":[1,1,1],"sheet_step":1,"h":1,"umbilicus":[[0,0,0],[0,0,16]],
        "model":"lattice","lattice_spacing_um":8,"support_weight":0.1,
        "fibre_step_um":1,"fibre_r_min_um":0.1,"lags_um":[1,2,4],"decision_lag_um":2,"bootstrap":100})";
    correct_field(root/"robust.json",root/"robust");
    auto report=read_json(root/"robust/SATISFACTION.json");
    auto& fit=report.at("fit");
    auto& score=report.at("decision");
    check(fit.at("iterations").size_value()==4 && fit.at("outside_delta").size_value()==16,
          "robust iterations or outlier count changed");
    check(std::abs(fit.at("max_gradient").number()-.08383969636788112)<1e-8,"wrong lattice slope");
    check(std::abs(score.at("median_after").number()-.0026204122595334667)<1e-8,"wrong held-out median");
    auto& ci=score.at("ci95").array();
    check(std::abs(ci[0].number()+.10341325106625476)<1e-8 &&
          std::abs(ci[1].number()+.08316142593188361)<1e-8,"wrong bootstrap across whole fibres");
}

// The axis follows (3,0,4), so theta is constant on each line. The field
// changes by 1/4 sheet per step. Piece offsets leave just one observed
// direction. The ridge solution must have zero orthogonal component.
void oblique_parallel(const Path& root) {
    Array field{{17,17,17},{}},chains{{50,4},{}};
    for(int z=0;z<=16;++z) for(int y=0;y<=16;++y) for(int x=0;x<=16;++x)
        field.data.push_back(y+z/16.);
    for(int i=0;i<25;++i) for(int t:{0,4})
        chains.data.insert(chains.data.end(),{2.*i,1.+i/11+3*t,1.+i%11,4.*t});
    save_array(root/"oblique.npy",field);
    save_array(root/"parallel.npy",chains);
    std::ofstream(root/"parallel.json")<<R"({"field":"oblique.npy","chains":"parallel.npy",
        "origin_xyz_um":[0,0,0],"spacing_xyz_um":[1,1,1],"sheet_step":1,"h":1,
        "umbilicus":[[0,0,0],[12,0,16]],"model":"affine","fibre_step_um":5,"fibre_r_min_um":0.1})";
    correct_field(root/"parallel.json",root/"parallel");
    const auto manifest=read_json(root/"parallel/CORRECTION.json");
    const auto& gradient=manifest.at("model").at("gradient").array();
    const auto fit=read_json(root/"parallel/SATISFACTION.json").at("fit");
    check(fit.at("affine_rank").size_value()==1,"oblique lines must have one observed direction");
    // Use physical units. Within a line sum((t-2)^2) = 10. The ridge
    // also includes the between-line spread of the unprojected design.
    double mass=0;
    for(int i=0;i<25;++i) for(int t=0;t<5;++t) {
        const auto x=1.+i/11+3*t, y=1.+i%11, z=4.*t;
        mass+=std::pow(x-7.68,2)+std::pow(y-5.52,2)+std::pow(z-8.,2);
    }
    const double coefficient=-.25*250/(25*250+1e-9*mass/3);
    for(int d=0;d<3;++d)
        check(std::abs(gradient[d].number()-Vec{3,0,4}[d]*coefficient)<1e-12,
              "parallel lines produced a spurious transverse affine slope");
}

void exercise(const Path& root) {
    Array field{{9,9,9},{}},chains{{128,5},{}};
    for(int z=0;z<=8;++z) for(int y=0;y<=8;++y) for(int x=0;x<=8;++x)
        field.data.push_back(x+.05*z);
    for(int i=0;i<64;++i) for(double z:{0.,8.})
        chains.data.insert(chains.data.end(),{double(i),double(1+i/8),double(1+i%8),z,1.+double(i/2%2)});
    save_array(root/"field.npy",field);
    save_array(root/"chains.npy",chains);
    const auto sha=file_hash(root/"field.npy");
    auto request=[&](const std::string& extra) {
        std::ofstream file(root/"input.json");
        file<<R"({"field":"field.npy","origin_xyz_um":[0,0,0],"spacing_xyz_um":[1,1,1],
            "sheet_step":1,"h":1,"umbilicus":[[0,0,0],[0,0,8]],
            "settings":{"fibre_step_um":1,"fibre_r_min_um":0.1,"bootstrap":32,
            "decision_lag_um":2,"lags_um":[1,2,4]},)"<<extra<<"}";
        file.close();
        check(bool(file),"failed to create correction fixture");
    };
    auto call=[&](const std::string& path){return parse_json(correct_field(root/"input.json",root/path));};
    auto reject=[&](const std::string& extra) {
        request(extra);
        bool failed=false;
        try {call("rejected");} catch(const std::exception&) {failed=true;}
        check(failed && !fs::exists(root/"rejected"),"accepted an invalid correction");
    };
    request(R"("chains":"chains.npy","model":"affine","apply":true)");
    auto affine=call("affine");
    check(affine.at("status").str()=="GAIN" && !affine.at("physical_acceptance").boolean(),"missing held-out gain");
    check(affine.at("decision").at("chains").size_value()==32,"wrong parity split");
    check(affine.at("decision").at("ci95").array()[1].number()<-.09999,"wrong held-out interval");
    auto manifest=read_json(root/"affine/CORRECTION.json");
    check(manifest.at("binding").at("field").at("sha256").str()==sha,"unbound field");
    check(std::abs(manifest.at("model").at("gradient").array()[2].number()+.05)<1e-8,"wrong fitted slope");
    auto result=load_array(root/"affine/corrected.npy");
    check(result.shape==field.shape,"wrong corrected shape");
    for(std::size_t i=0;i<result.data.size();++i)
        check(std::abs(result.data[i]-(i%9+.2))<1e-8,"bad global correction");
    check(call("replay").dump()==affine.dump(),"correction replay changed");
    bool collision=false;
    try {call("affine");} catch(const std::exception&) {collision=true;}
    check(collision && manifest.dump()==read_json(root/"affine/CORRECTION.json").dump(),"overwrote published sidecar");

    request(R"("chains":"chains.npy","lattice_spacing_um":8,"support_weight":1,"smoothness":0.1,"apply":true)");
    check(call("lattice").at("status").str()=="GAIN","lattice did not reduce drift");
    auto support=load_array(root/"lattice/support.npy");
    check(support.data==std::vector<double>(8,1.),"lattice support mismatch");
    check(load_array(root/"lattice/c.npy").data.size()==8,"incorrect lattice payload");
    auto report=read_json(root/"lattice/SATISFACTION.json");
    check(report.at("fit").at("supported_cells").size_value()==1,"wrong cell count");

    // Hold out too few chains. A diagnostic alone must never apply by default.
    request(R"("chains":"chains.npy","model":"affine","family":"V","hv_offset_um":1)");
    check(call("small").at("status").str()=="NO_GAIN","too few chains for gain");
    check(!fs::exists(root/"small/corrected.npy"),"applied a diagnostic");
    reject(R"("chains":"chains.npy","model":"affine","family":"V","apply":true)");
    request(R"("chains":"chains.npy","model":"affine","family":"V","apply":true,"allow_no_gain":true)");
    check(call("diagnostic").at("status").str()=="NO_GAIN" && fs::exists(root/"diagnostic/corrected.npy"),
          "explicit diagnostic refused");
    reject(R"("chains":"chains.npy","model":"affine","family":"H","hv_offset_um":"auto")");
    reject(R"("chains":"chains.npy","model":"affine","gradient_cap":0.001)");
    reject(R"("chains":"chains.npy","lattice_spacing_um":8,"support_weight":500)");
    reject(R"("chains":"chains.npy","lattice_spacing_um":0.001)");
    reject(R"("chains":"chains.npy","fibre_step_um":10)");
    reject(R"("chains":"chains.npy","unexpected":0)");
    reject(R"("chains":{"path":"chains.npy","sha256":"wrong"},"model":"affine")");
    reject(R"("chains":"chains.npy","model":"affine","hv_offset_um":"auto","min_hv_pairs":100000)");
    reject(R"("chains":"chains.npy","mask":"chains.npy")");
    save_array(root/"empty.npy",Array{field.shape,std::vector<double>(field.data.size(),0)},"|b1");
    reject(R"("chains":"chains.npy","mask":"empty.npy")");

    // The angular term is constant along this radial half-plane. Train from
    // its single component and verify that patches never earn held-out gain.
    Grid grid;
    grid.xyz.shape=grid.normals.shape={5,5,3};
    grid.mask={{5,5},std::vector<double>(25,1.)};
    for(double z=2;z<=6;++z) for(double y=2;y<=6;++y) {
        grid.xyz.data.insert(grid.xyz.data.end(),{0.,y,z});
        grid.normals.data.insert(grid.normals.data.end(),{1.,0.,0.});
    }
    export_tifxyz(root/"patch",grid,Geometry{},field,{0.});
    request(R"("verified_patches":["patch"],"patch_erosion_cells":1,"patch_step_um":1,"model":"affine")");
    check(call("patchfit").at("status").str()=="NO_GAIN","patch leaked into hold-out");
    report=read_json(root/"patchfit/SATISFACTION.json");
    check(report.at("fit").at("affine_rank").size_value()==2,"incorrect planar patch rank");
    auto after=report.at("verified_patches").at("after");
    check(after.at("samples").size_value()==9 && after.at("span_median").number()<1e-7,"bad patch fit");
    check(file_hash(root/"field.npy")==sha,"input field modified");
}
} // namespace

namespace {
// Held-out chain 9 runs along z at x=2, y=2. The slipped field jumps by 0.9
// sheet there for z>4, which the dislocation audit must report. The clean
// affine field has no dislocation, and the audit stays absent unless requested.
void dislocation_audit(const Path& root) {
    Array clean{{9,9,9},{}},slip{{9,9,9},{}},chains{{128,4},{}};
    for(int z=0;z<=8;++z) for(int y=0;y<=8;++y) for(int x=0;x<=8;++x) {
        clean.data.push_back(x+.05*z);
        slip.data.push_back(x+.05*z+(x==2 && y==2 && z>4 ? .9 : 0.));
    }
    for(int i=0;i<64;++i) for(double z:{0.,8.})
        chains.data.insert(chains.data.end(),{double(i),double(1+i/8),double(1+i%8),z});
    save_array(root/"clean.npy",clean);
    save_array(root/"slip.npy",slip);
    save_array(root/"dchains.npy",chains);
    auto run=[&](const std::string& field,const std::string& extra,const std::string& out) {
        std::ofstream(root/"disloc.json")<<R"({"field":")"<<field<<R"(","chains":"dchains.npy",
            "origin_xyz_um":[0,0,0],"spacing_xyz_um":[1,1,1],"sheet_step":1,"h":1,"umbilicus":[[0,0,0],[0,0,8]],
            "model":"affine","fibre_step_um":1,"fibre_r_min_um":0.1,"bootstrap":32,
            "decision_lag_um":2,"lags_um":[1,2,4],"allow_no_gain":true)"<<extra<<"}";
        correct_field(root/"disloc.json",root/out);
        return read_json(root/out/"SATISFACTION.json");
    };
    check(!run("clean.npy","","plain").has("dislocations"),"dislocation audit is not opt-in");
    const auto none=run("clean.npy",R"(,"dislocation_span_sheets":0.45)","clean").at("dislocations");
    check(none.at("count").size_value()==0 && none.at("pieces").array().empty(),"clean field reported dislocations");
    const auto hit=run("slip.npy",R"(,"dislocation_span_sheets":0.45)","slipped").at("dislocations");
    check(hit.at("count").size_value()>=1 && hit.at("max_span_sheets").number()>=.45,"slip was not reported");
    const auto& first=hit.at("pieces").array().at(0);
    check(first.at("chain_id").size_value()==9 && first.at("span_sheets").number()>=.45,
          "dislocation list does not lead with the slipped fibre");
}
} // namespace

int main() {
    const Path root=fs::temp_directory_path()/("wf-correction-"+std::to_string(getpid()));
    if(!fs::create_directory(root)) return 1;
    try {exercise(root); robust_reference(root); oblique_parallel(root); dislocation_audit(root);}
    catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        fs::remove_all(root);
        return 1;
    }
    fs::remove_all(root);
    return 0;
}
