#include "wf/turn.hpp"
#include "wf/arrays.hpp"
#include "wf/spiral.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace wf::flow;
constexpr double tau = 2*std::numbers::pi;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class F> void rejects(F call) {
    try { call(); } catch (const std::exception&) { return; }
    throw std::runtime_error("incorrectly accepted invalid turn");
}

void mask_case(double offset, int h, const Path& dest = {}) {
    // Reference shape and tilted axis from test_seam_mask_localized_matches_reference.
    const Geometry g{{offset,offset,0},{1,1,1}};
    auto o = parse_turn(parse_json(R"({"umbilicus":[[30.2,29.7,-1],[32.8,33.4,25]],"h":1})"));
    o.h = h;
    Array raw{{16,24,24},std::vector<double>(16*24*24)};
    for (std::size_t i=0;i<raw.data.size();++i) raw.data[i] = i*0.125;
    const auto t = derive_turn_field(raw,{},g,2.5,o);
    for (std::size_t i=0;i<raw.data.size();++i) {
        const double z=i/576, x=offset+i%24, y=offset+(i/24)%24;
        const double cx=30.2+(z+1)*0.1, cy=29.7+(z+1)*(3.7/26.);
        const double x0=cx-0.05, band=1.5+1.85/26.;
        const bool invalid=(x>x0 && std::abs(y-cy)<band) || std::hypot(x-cx,y-cy)<1.5;
        check(t.mask.data[i]==!invalid,"incorrect seam or core exclusion");
        if (invalid) continue;
        double a=std::atan2(y-cy,x-cx)/tau;
        if (a<0) a+=1;
        check(std::abs(t.field.data[i]-(raw.data[i]/2.5-h*a))<1e-12,"wrong turn value");
    }
    if (!dest.empty()) {
        const auto prefix=std::to_string(int(offset))+"_"+std::to_string(h);
        save_array(dest/(prefix+"_mask.npy"),t.mask,"|b1");
        save_array(dest/(prefix+"_s.npy"),t.field);
    }
}

void anisotropic() {
    const Geometry g{{-4,-2,0},{2,1,2}};
    Array field{{2,5,5},std::vector<double>(50,4)};
    Array mask{field.shape,std::vector<double>(50,1)};
    mask.data[0]=0;
    field.data[0]=NAN;
    auto o=parse_turn(parse_json(R"({"umbilicus":[[0,0,0],[0,0,2]],"h":-1})"));
    auto t=derive_turn_field(field,mask,g,2,o);
    check(!t.mask.data[0],"missing node restored");
    check(!t.mask.data[11] && !t.mask.data[12],"anisotropic core");
    check(t.mask.data[10] && t.field.data[10]==2.5,"negative X phase");
    check(!t.mask.data[14] && t.mask.data[4],"wrong positive X cut");
    check(t.field.data[4]>2.75 && t.field.data[4]<3,"wrong fourth quadrant or handedness");
    rejects([&]{ derive_turn_field(field,{},g,2,o); });
    rejects([&]{ derive_turn_field(field,mask,g,0,o); });
    rejects([&]{ derive_turn_field(field,mask,{{},{1,0,1}},2,o); });
    mask.data[8]=0.5;
    rejects([&]{ derive_turn_field(field,mask,g,2,o); });
}

void levels() {
    const std::string basis=R"({"umbilicus":[[0,0,0],[0,0,1]],"h":1)";
    for (auto suffix:{R"(,"phase":1})",R"(,"phase":-1})",R"(,"hv_offset_sheets":1})",
                      R"(,"unexpected":1})",R"(,"surface_side":"recto"})",R"(,"surface_side":"x"})"})
        rejects([&]{ parse_turn(parse_json(basis+suffix)); });
    for (auto bad:{R"({"umbilicus":[[0,0,1],[0,0,1]],"h":1})",
                   R"({"umbilicus":[[0,0,0],[0,0,1]],"h":0})",
                   R"({"umbilicus":[[0,0,0],[0,0,1]],"h":4294967297})",
                   R"({"umbilicus":[[0,0,0],[0,1]],"h":1})"})
        rejects([&]{ parse_turn(parse_json(bad)); });
    auto o=parse_turn(parse_json(basis+"}"));
    check(turn_level(-2,o)==-1.5,"incorrect default level");
    o.phase=0.25;
    o.hv_offset_sheets=0.125;
    o.surface_side="recto";
    check(turn_level(1,o)==1.1875,"recto offset");
    o.surface_side="verso";
    check(turn_level(1,o)==1.3125,"verso offset");
    rejects([&]{ turn_level(-0.25,o); });
    rejects([&]{ turn_level(0x1p53,o); });
    o.h=0;
    rejects([&]{ turn_level(0,o); });
}

Array radial() {
    Array raw{{5,65,65},std::vector<double>(5*65*65)};
    for (std::size_t i=0;i<raw.data.size();++i)
        raw.data[i]=2*std::hypot(double(i%65)-32,double(i/65%65)-32)/5.5;
    return raw;
}

void cylinders() {
    const auto field=radial();
    auto o=parse_turn(parse_json(R"({"umbilicus":[[32,32,0],[32,32,4]],"h":1,"phase":0.37})"));
    SpiralOptions projection;
    projection.umbilicus=o.umbilicus;
    projection.columns=96;
    projection.rows=5;
    projection.smoothing_um=0;
    for (int h:{-1,1}) {
        o.h=h;
        for (int k:{2,3}) {
            auto mesh=extract_turn(field,{},{},2,k,o);
            for (const auto& face:mesh.faces) {
                double lo=tau,hi=0;
                for (auto id:face) {
                    auto p=mesh.vertices[id];
                    auto a=std::atan2(p[1]-32,p[0]-32);
                    if (a<0) a+=tau;
                    lo=std::min(lo,a);
                    hi=std::max(hi,a);
                    const double expected=5.5*(k+o.phase+h*a/tau);
                    check(std::abs(std::hypot(p[0]-32,p[1]-32)-expected)<0.05,"wrong vertex radius");
                }
                check(hi-lo<0.3,"face crosses branch cut");
            }
            const auto grid=spiral_grid(mesh,projection);
            std::size_t valid=0;
            for (std::size_t i=0;i<grid.mask.data.size();++i) {
                const auto col=i%96;
                if (col==0 || col==95) check(!grid.mask.data[i],"sealed open seam");
                if (!grid.mask.data[i]) continue;
                ++valid;
                const auto dx=grid.xyz.data[3*i]-32,dy=grid.xyz.data[3*i+1]-32;
                check(dx*grid.normals.data[3*i]+dy*grid.normals.data[3*i+1]>0,"expected outward normal");
                check(std::abs(std::hypot(dx,dy)-5.5*(k+o.phase+h*(col+0.5)/96))<0.06,
                      "wrong projected turn radius");
            }
            check(valid>390,"unexpected loss of cylindrical coverage");
        }
    }
    // A kink between all sampled half-slice positions can hide a moving cut.
    o.umbilicus={{32,32,0},{32,43,0.25},{32,32,0.5},{32,32,4}};
    rejects([&]{ extract_turn(field,{},{},2,2,o); });
}

void pairs(const Path& dest={}) {
    const auto field=radial();
    auto o=parse_turn(parse_json(R"({"umbilicus":[[32,32,0],[32,32,4]],"h":1,"phase":0.37})"));
    SpiralOptions p;
    p.umbilicus=o.umbilicus;
    p.rows=5;
    p.columns=256;
    p.smoothing_um=0;
    const auto project=[&](int k){return spiral_grid(extract_turn(field,{},{},2,k,o),p);};
    for (int h:{-1,1}) {
        o.h=h;
        const int k=h>0?3:2;
        const auto native_tail=project(k-h),native_head=project(k);
        auto tail=native_tail,head=native_head;
        const auto n=recover_turn_cut(tail,head,field,{},{},2,k,o,p,0.2);
        check(n>=2*p.rows,"missing recovered seam");
        if (!dest.empty()) {
            const auto prefix=std::to_string(h);
            save_array(dest/(prefix+"_tail_before.npy"),native_tail.xyz);
            save_array(dest/(prefix+"_head_before.npy"),native_head.xyz);
            save_array(dest/(prefix+"_tail_after.npy"),tail.xyz);
            save_array(dest/(prefix+"_head_after.npy"),head.xyz);
        }
        std::size_t count=0;
        for (int side:{0,1}) {
            const auto& native=side?native_head:native_tail;
            const auto& grid=side?head:tail;
            for (std::size_t i=0;i<p.rows*p.columns;++i) {
                const auto col=i%p.columns;
                if (col==0) check(grid.mask.data[i]==side,"invalid head fill");
                if (col==p.columns-1) check(grid.mask.data[i]==!side,"invalid tail fill");
                if (native.mask.data[i]) {
                    check(grid.mask.data[i]==1,"lost original support");
                    for (int d=0;d<3;++d)
                        check(grid.xyz.data[i*3+d]==native.xyz.data[i*3+d] &&
                              grid.normals.data[i*3+d]==native.normals.data[i*3+d],"overwrote original node");
                    continue;
                }
                if (!grid.mask.data[i]) continue;
                ++count;
                const auto dx=grid.xyz.data[i*3]-32,dy=grid.xyz.data[i*3+1]-32;
                const auto expected=5.5*(k+o.phase+h*((col+0.5)/p.columns-!side));
                check(std::abs(std::hypot(dx,dy)-expected)<0.05,"invalid recovered radius");
                check(grid.xyz.data[i*3+2]==i/p.columns && grid.normals.data[i*3]>0.9,
                      "invalid recovered Z or normal");
            }
        }
        check(count==n,"cut count mismatch");
        check(recover_turn_cut(tail,head,field,{},{},2,k,o,p,0.2)==0,"non-idempotent seam recovery");
        tail=native_tail;
        head=native_head;
        auto missing=Array{field.shape,std::vector<double>(field.data.size(),1)};
        for (std::size_t i=0;i<missing.data.size();++i)
            if (i/65%65==32 && i%65>=40) missing.data[i]=0;
        check(!recover_turn_cut(tail,head,field,missing,{},2,k,o,p,0.2),"bridged missing observation");
        auto doubled=field;
        for (std::size_t i=0;i<doubled.data.size();++i)
            if (i%65>=60) doubled.data[i]=0;
        check(!recover_turn_cut(tail,head,doubled,{},{},2,k,o,p,0.2),"ambiguous competing root");
        auto broken=native_tail;
        for (std::size_t i=0;i<broken.mask.data.size();++i) broken.xyz.data[i*3]+=2;
        check(!recover_turn_cut(broken,head,field,{},{},2,k,o,p,0.2),"ignored wrong flank");
        rejects([&]{ recover_turn_cut(tail,tail,field,{},{},2,k,o,p,0.2); });
        check(recover_turn_neighbors(tail,field,{},{},2,k-h,o,p,0.2,false,true)>0,"no successor");
        check(recover_turn_neighbors(head,field,{},{},2,k,o,p,0.2,true,false)>0,"no predecessor");
    }
}
void prism() {
    // A missing plane between two otherwise observed roots blocks the join.
    auto o=parse_turn(parse_json(R"({"umbilicus":[[0,11.2,0],[0,11.2,1]],"h":1,"phase":0})"));
    SpiralOptions p;
    p.umbilicus=o.umbilicus;
    p.rows=2;
    p.columns=256;
    Array field{{2,32,45},std::vector<double>(2*32*45)};
    Array mask{field.shape,std::vector<double>(field.data.size(),1)};
    Grid a{{{2,256,3},std::vector<double>(1536,NAN)},{{2,256,3},std::vector<double>(1536,NAN)},
           {{2,256},std::vector<double>(512)}};
    auto b=a;
    for (std::size_t z=0;z<2;++z) {
        const double r=z?32.5:14.5;
        for (std::size_t j=0;j<32;++j) for (std::size_t i=0;i<45;++i) {
            const auto n=(z*32+j)*45+i;
            field.data[n]=i-r+std::atan2(j-11.2,i)/tau;
            mask.data[n]=(i!=20);
        }
        for (int c=-12;c<12;++c) if (c<-2 || c>=2) {
            auto& target=c<0?a:b;
            const auto n=z*256+(c<0?256+c:c);
            target.mask.data[n]=1;
            target.xyz.data[n*3]=r;
            target.xyz.data[n*3+1]=11.2+r*std::tan((c+0.5)*tau/256);
            target.xyz.data[n*3+2]=z;
        }
    }
    check(!recover_turn_cut(a,b,field,mask,{},1,0,o,p,0.5),"bridged missing inter-row support");
    check(recover_turn_cut(a,b,field,{},{},1,0,o,p,0.5)==8,"missing observed inter-row support");
}
void fixture(const Path& to) {
    check(std::filesystem::create_directory(to),"expected a new directory");
    pairs(to);
    auto f=radial();
    save_array(to/"field.npy",f);
    for (std::size_t i=0;i<f.data.size();++i) f.data[i]=i%251;
    save_array(to/"ct.npy",f,"|u1");
    for (bool batch:{false,true}) {
        std::ofstream stream(to/(batch?"sheets.json":"recipe.json"));
        stream.exceptions(std::ios::failbit|std::ios::badbit);
        stream << R"({
  "schema":"sprezzatura-native-v1","frame":"synthetic/spiral",
  "calibration":"5.5 micrometre pitch, 2 field units per turn","sheet_step":2,
  "field":"field.npy","ct":"ct.npy",
  "grid":{"shape_zyx":[5,65,65],"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},
  "surface":{)" << (batch?R"("levels":[2,3])":R"("level":2)") << R"(,
    "turn":{"umbilicus":[[32,32,0],[32,32,4]],"h":1,"phase":0.37},
    "spiral":{"umbilicus":[[32,32,0],[32,32,4]],"columns":256,"rows":5,
      "z_start":0,"z_step":1,"smoothing_um":0},
    "offsets_um":[-1,0,1]}
}
)";
        stream.close();
    }
    for (double offset:{0.,16.}) for (int h:{-1,1}) mask_case(offset,h,to);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc==3 && std::string_view(argv[1])=="--fixture") {
        fixture(argv[2]);
        return 0;
    }
    check(argc==1,"usage: workflow_turn_test [--fixture NEW_DIR]");
    for (double offset:{0.,16.}) for (int h:{-1,1}) mask_case(offset,h);
    anisotropic();
    levels();
    cylinders();
    pairs();
    prism();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
