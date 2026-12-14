// SPDX-License-Identifier: Apache-2.0
#include "wf/traces.hpp"
#include "wf/correction.hpp"
#include "wf/pipeline.hpp"
#include "wf/arrays.hpp"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
using I=std::size_t;
using Values=std::vector<double>;
void check(bool ok,const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class F> void reject(F run) {
    try {run();} catch (const std::exception&) {return;}
    throw std::runtime_error("accepted invalid input");
}

void curves() {
    Array prob{{1,1,7},Values(7,1)},t{{1,1,7,3},Values(21)};
    for (I i=0;i<7;++i) t.data[3*i]=1;
    const Vec seeds[]{{0,0,3},{0,0,-1}};
    auto support=prob;
    auto run=[&]{return streamlines(prob,t,support,seeds,{{100,200,300},{2,3,4}});};
    auto result=run();
    check(result.size()==1 && result[0].size()==9,"streamline seed duplicated");
    for (I i=0;i<9;++i) check(result[0][i]==Vec{100+1.5*i,200,300},"wrong streamline step");
    support.data[5]=0;
    check(run().front().size()==6,"nearest support hole crossed");
    support.data[3]=0;
    check(run().empty(),"unsupported seed");
    t.data[0]=NAN;
    reject(run);
}

void density() {
    Array a{{13,14,15},Values(13*14*15)};
    for (I i=0;i<a.data.size();++i)
        a.data[i]=((i/210+i/15%14+i%15)%11<4)?255:0;
    // Frozen Torch CPU output from counted_density.density_normals.
    auto result=density_normals(a,6);
    check(result.density.shape==std::vector<I>{1,2,3} && result.support.data[5]==1 &&
          std::abs(result.density.data[5]-.14801241)<1e-6 &&
          std::abs(std::abs(result.normals.data[15])-.5780215)<1e-5,"oblique crossing count");
    Array sheet{{2,2,128},Values(512)};
    for (I i=0;i<512;++i) sheet.data[i]=i%16<8?255:0;
    auto periodic=density_normals(sheet,0);
    double sum=0;
    for (I i=40;i<88;++i) sum+=periodic.density.data[i];
    check(std::abs(sum/48-.0625)<.001,"planar density");
    result.normals.data[0]=.25;
    result.normals.data[1]=-.5;
    result.normals.data[2]=-.5;
    result.support.data[1]=0;
    result.density.data[0]=.125;
    auto channels=encode_density(result,1,256,1);
    check(channels[0].data[0]==16 && channels[1].data[0]==96 && channels[2].data[0]==192,
          "hemisphere encoding");
    for (auto& c:channels) check(!c.data[1],"encoded invalid node");
    reject([&]{density_normals(a,7);});
    a.data.front()=256;
    reject([&]{density_normals(a,0);});
}

void prior() {
    Array field{{5,5,5},Values(125)},observed{{5,5,5},Values(125,1)};
    Array fallback{{5,5,5},Values(125)},support=fallback;
    for (I i=0;i<125;++i) field.data[i]=10+i%5+2*(i/5%5)+3*(i/25);
    observed.data[0]=0;
    support.data[1]=1;
    auto p=prepare_prior(field,observed,{},fallback,support,{},3);
    check(p.anchor==Shape{0,0,1} && p.owned==std::vector<Shape>{{0,0,0}} &&
          p.fixed.data[1]==11 && std::isnan(p.fixed.data[2]) && p.fixed.data[124]==34,
          "wrong scoped fixed values");
    check(!p.valid.data[0] && std::isnan(p.sampled.data[0]) && p.initial.data[0]==16,
          "median fallback");
    check(p.defined.data[62] && p.gradient.data[186]==1 && p.gradient.data[187]==2 &&
          p.gradient.data[188]==3 && !p.defined.data[0],"prior gradient");
    support.data.assign(125,0);
    reject([&]{prepare_prior(field,observed,{},fallback,support,{},3);});
    Array normals{{1,1,1,3},{1,0,0}},one{{1,1,1},{1}};
    Array defined{{13,13,13},Values(2197,1)},g{{13,13,13,3},Values(3*2197)};
    for (I i=0;i<2197;++i) g.data[i*3]=-1;
    auto probe=[&](double cutoff) {
        return sheet_inconsistent(normals,one,one,one,g,defined,{1,1,1},cutoff,16).data[0];
    };
    check(probe(.95)==1 && probe(1)==0,"incorrect disagreement cutoff");
    defined.data.assign(2197,0);
    check(!probe(0),"undefined probes counted");
}

void lasagna() {
    auto core=[](Shape p){return Array{{8,32,32,32},Values(8*32768,double(p[2]))};};
    auto raw=lasagna_raw({2,2,33},{0,0,0},{2,2,33},1,core);
    check(raw.data[0]==0 && raw.data[1]==.5 && raw.data[32]==1,"Lasagna overlap");
    auto reduced=lasagna_raw({2,2,33},{0,0,0},{1,1,17},2,core);
    check(reduced.data[0]==.3125 && reduced.data.back()==.6875,"Lasagna mirror boundary");
    auto crop=lasagna_raw({2,2,33},{0,0,7},{1,1,17},2,core);
    for (I i=0;i<10;++i) check(crop.data[i]==reduced.data[i+7],"Lasagna seams");
    reject([&]{lasagna_raw({2,2,33},{},{1,1,1},3,core);});
}

void correction(const Path& dir) {
    Array field{{9,9,9},{}},chains{{128,5},{}};
    for (I i=0;i<729;++i) field.data.push_back(i%9+.05*(i/81));
    for (I i=0;i<64;++i) for (double z:{0.,8.})
        chains.data.insert(chains.data.end(),{double(i),double(1+i/8),double(1+i%8),z,1.+double(i/2%2)});
    save_array(dir/"field.npy",field);
    save_array(dir/"chains.npy",chains);
    const Vec points[]{{4,4,4},{4,4,8},{4,4,100}};
    const auto bound=parse_json(R"({"sheet_step":1,"h":1})").object();
    for (auto name:{"affine","lattice"}) {
        const auto root=dir/name;
        std::ofstream(dir/"input.json")<<R"({"field":"field.npy","origin_xyz_um":[0,0,0],
          "spacing_xyz_um":[1,1,1],"sheet_step":1,"h":1,"umbilicus":[[0,0,0],[0,0,8]],
          "chains":"chains.npy","apply":true,"lattice_spacing_um":8,"support_weight":1,
          "smoothness":0.1,"fibre_step_um":1,"fibre_r_min_um":0.1,"bootstrap":32,
          "decision_lag_um":2,"lags_um":[1,2,4],"model":")"<<name<<R"("})";
        correct_field(dir/"input.json",root);
        auto sampled=sample_correction(root,points,bound);
        auto corrected=load_array(root/"corrected.npy");
        check(sampled.supported==std::vector<bool>{true,true,false},"correction support");
        check(std::abs(sampled.values[0]-(corrected.data[364]-field.data[364]))<1e-12 &&
              sampled.values[1]==sampled.values[2],"invalid correction interpolation");
        reject([&]{sample_correction(root,points,parse_json(R"({"h":-1})").object());});
    }
    std::ofstream(dir/"lattice/c.npy",std::ios::app)<<'x';
    reject([&]{sample_correction(dir/"lattice",points,bound);});
}
} // namespace

int main() try {
    curves();
    density();
    prior();
    lasagna();
    auto pattern=(std::filesystem::temp_directory_path()/"traces-XXXXXX").string();
    check(::mkdtemp(pattern.data()),"failed to create scratch");
    try {correction(pattern);}
    catch (...) {std::filesystem::remove_all(pattern); throw;}
    std::filesystem::remove_all(pattern);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
