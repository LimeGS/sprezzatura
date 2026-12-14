#include "wf/arrays.hpp"
#include "wf/calibration.hpp"
#include "wf/turn.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
constexpr double tau=2*std::numbers::pi;
void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
struct Fixture {
    Path dir=fs::temp_directory_path()/("wf-calibration-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() { check(fs::create_directory(dir),"cannot create test directory"); }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(dir,ec);
    }

    static double cx(double z) { return 31.7+1.5*(z+1)/41; }
    static double cy(double z) { return 32.3-1.4*(z+1)/41; }

    // Tilt a field with 24 µm pitch. Bright CT pixels follow phase 0.35.
    void generate() {
        Array field{{40,64,64},{}},ct=field,inverse=field,mask=field;
        for (int z=0;z<40;++z) for (int y=0;y<64;++y) for (int x=0;x<64;++x) {
            double dx=x-cx(z),dy=y-cy(z),r=std::hypot(dx,dy);
            field.data.push_back(r/3);
            inverse.data.push_back(100-r/3);
            ct.data.push_back(100+50*std::cos(tau*(r/6-.35)-std::atan2(dy,dx)));
            mask.data.push_back(r<27 && r>=3);
        }
        save_array(dir/"field.npy",field);
        save_array(dir/"inverse.npy",inverse);
        save_array(dir/"ct.npy",ct);
        save_array(dir/"mask.npy",mask,"|u1");
        for (auto& w:field.data) w=10;
        save_array(dir/"flat.npy",field);
        for (int h:{1,-1}) {
            Array chains{{1200,4},{}};
            for (int i=0;i<6;++i) for (int k=0;k<200;++k) {
                double z=8+4*i,t=2.2*k/199;
                double r=6*(2+.3*i+h*t/tau);
                chains.data.insert(chains.data.end(),{double(i),4*(cx(z)+r*std::cos(t+.5*i)),
                    4*(cy(z)+r*std::sin(t+.5*i)),4*z});
            }
            save_array(dir/(h==1?"cw.npy":"acw.npy"),chains);
        }
        Array pairs{{400,5},{}};
        for (int i=0;i<4;++i) for (int label:{1,2}) for (int k=0;k<50;++k) {
            double z=8+4*i,t=.02*k,r=12+1.2*(label-1);
            pairs.data.insert(pairs.data.end(),{double(2*i+label),4*(cx(z)+r*std::cos(t)),
                4*(cy(z)+r*std::sin(t)),4*z,double(label)});
        }
        save_array(dir/"hv.npy",pairs);
    }

    Json run(std::string out,std::string extra,std::string field="field.npy") const {
        std::ofstream(dir/"in.json") << R"({"spacing_xyz_um":[4,4,4],"geometry_sheet_step":2,)"
            << R"("settings":{"slab_um":16,"smooth_um":32,"plane_stride":1,"min_core_nodes":20,)"
            << R"("fibre_step_um":2,"fibre_r_min_um":8,"ct_planes":4,"ct_window_um":80,)"
            << R"("min_pitch_um":8,"max_pitch_um":48,"hv_pair_radius_um":8},)"
            << R"("field":")" << field << '"' << extra << '}';
        auto report=parse_json(calibrate_spiral(dir/"in.json",dir/out));
        check(read_json(dir/out/"SPIRAL-CALIBRATION.json").dump()==report.dump(),"report mismatch");
        return report;
    }
    Json recipe(std::string out) const { return read_json(dir/out/"recipe.json"); }
    void reject(std::string extra,std::string field="field.npy") const {
        try {run("invalid",extra,field);}
        catch (const std::exception&) {
            check(!fs::exists(dir/"invalid"),"failed run published data");
            return;
        }
        throw std::runtime_error("invalid calibration accepted");
    }
};
} // namespace

int main() try {
    Fixture f;
    f.generate();
    Array sample{{22,4},{}};
    for (int i=10;i>=0;--i) for (int x:{0,1})
        sample.data.insert(sample.data.end(),{double(i),double(x),0,0});
    save_array(f.dir/"ranks.npy",sample);
    auto picked=read_chain_array(f.dir/"ranks.npy","all",4,42);
    check(picked.size()==4 && picked[0].id==0 && picked[1].id==4 &&
          picked[2].id==6 && picked[3].id==9,"AFV and array rank mismatch");
    const std::string ct=R"(,"ct":"ct.npy","chains":"cw.npy")";
    auto dry=f.run("dry",ct);
    auto safe=f.recipe("dry");
    check(!fs::exists(f.dir/"dry"/"turn.json") && !safe.has("phase") && !safe.has("h") && safe.at("sheet_step").number()==2,
        "automatic promotion without opt-in");
    check(dry.at("fibres").at("h").number()==1,"positive handedness");
    auto axis=safe.at("umbilicus").array();
    check(axis.size()==10 && dry.at("umbilicus").at("core").str()=="low W","missing low core");
    for (auto& row:axis) {
        auto& p=row.array();
        double z=p[2].number()/4;
        check(std::hypot(p[0].number()-4*f.cx(z),p[1].number()-4*f.cy(z))<1.2,"tilted axis error");
    }
    auto report=f.run("applied",ct+R"(,"apply_estimates":true)");
    auto recipe=f.recipe("applied");
    // Independent Python measurements for the same 40 x 64 x 64 field.
    check(report.at("fibres").at("w_per_turn").number()==1.9993,"fibre slope");
    auto ci=report.at("fibres").at("w_per_turn_ci95").array();
    check(ci[0].number()==1.9983 && ci[1].number()==2.0015,"bootstrap interval");
    check(report.at("sheet_step").at("source").str()=="ct_estimate" &&
        std::abs(recipe.at("sheet_step").number()-2.0336)<.00005,"CT pitch");
    check(recipe.at("h").number()==1 && std::abs(recipe.at("phase").number()-.289599)<.00001,
        "CT phasor");
    auto turn=parse_turn(read_json(f.dir/"applied"/"turn.json"));
    check(turn.h==1 && turn.phase==recipe.at("phase").number(),"surface.turn contract");
    auto opposite=f.run("opposite",R"(,"ct":"ct.npy","chains":"acw.npy","apply_estimates":true)");
    check(opposite.at("fibres").at("w_per_turn").number()==-1.9993 &&
        f.recipe("opposite").at("h").number()==-1 && !f.recipe("opposite").has("phase"),
        "wrong slope or low-coherence phase accepted");
    auto high=f.run("high",R"(,"orientation":{"spiral_outward_sense":"CW"})","inverse.npy");
    check(high.at("umbilicus").at("core").str()=="high W" && f.recipe("high").at("h").number()==-1,
        "inverted field orientation");
    auto corrected=f.run("corrected",R"(,"corrected_field":"inverse.npy","chains":"cw.npy","apply_estimates":true)");
    check(corrected.at("umbilicus").at("core").str()=="low W" && f.recipe("corrected").at("h").number()==-1,
        "use raw field for axis and corrected field for fibres");
    f.run("masked",R"(,"mask":"mask.npy")");
    check(f.recipe("masked").at("umbilicus").array().size()==10,"closed central cavity");
    auto hv=f.run("hv",R"(,"chains":"hv.npy","family":"HV","h":1,"apply_estimates":true)");
    check(hv.at("hv_offset").at("usable").boolean() &&
        std::abs(hv.at("hv_offset").at("offset_um_raw").number()-4.79927646550971)<1e-10 &&
        hv.at("hv_offset").at("pairs").number()==104 &&
        f.recipe("hv").at("hv_offset_sheets").number()==.200142,"H/V separation");
    f.run("explicit",ct+R"(,"h":-1,"sheet_step":3,"phase":0.6,"apply_estimates":true)");
    auto override=f.recipe("explicit");
    check(override.at("h").number()==-1 && override.at("sheet_step").number()==3 &&
          override.at("phase").number()==.6,"request precedence");
    f.reject("","flat.npy");
    f.reject(R"(,"h":-1,"orientation":{"spiral_outward_sense":"CW"})");
    f.reject(R"(,"umbilicus":[[1,2,3],[1,2,2]])");
    f.reject(R"(,"mask":"cw.npy")");
    f.reject(R"(,"sheet_step":0)");
    f.reject(R"(,"hv_offset_sheets":1)");
    f.reject(R"(,"phase":1)");
    f.reject(R"(,"unknown_key":0)");
    f.reject(R"(,"chains":"cw.npy","fibres_afv":"missing.afv")");
    try {f.run("applied","");}
    catch (const std::exception&) {
        check(f.recipe("applied").dump()==recipe.dump(),"changed previous publication");
        return 0;
    }
    throw std::runtime_error("overwrote calibration");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
