#include "wf/stitch.hpp"
#include "wf/mesh.hpp"
#include "wf/arrays.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<class F> void rejects(F call,const char* message) {
    try {
        call();
    } catch (const std::exception& e) {
        if (std::string_view(e.what()).find(message)!=std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error(std::string("expected rejection for ")+message);
}

void exercise(int h,const Path& dir) {
    const auto axis=std::vector<Vec>{{32,32,0},{32,32,4}};
    TurnOptions o{axis,h,0.37,"mid",{}};
    SpiralOptions p;
    p.umbilicus=axis;
    p.columns=256;
    p.rows=5;
    p.smoothing_um=0;
    Array field{{5,65,65},std::vector<double>(5*65*65)};
    for (std::size_t i=0;i<field.data.size();++i)
        field.data[i]=2*std::hypot(double(i%65)-32,double(i/65%65)-32)/5.5;
    auto project=[&](int k){return spiral_grid(extract_turn(field,{},{},2,k,o),p);};
    const auto a=project(2),b=project(3),c=project(4);
    const auto pair=stitch_turns({a,b},{2,3},field,{},{},2,o,p,0.2);
    check(pair.recovered_nodes==(h==1?40:60),"wrong support recovered");
    check(pair.seam_faces==8,"wrong number of seam faces");
    check(pair.grid.mask.shape==std::vector<std::size_t>{5,512},"wrong combined dimensions");
    for (std::size_t i=0;i<5;++i) {
        check(!pair.grid.mask.data[512*i] && !pair.grid.mask.data[512*i+511],"closed exterior seam");
        check(pair.grid.mask.data[512*i+255] && pair.grid.mask.data[512*i+256],"missed interior seam");
        for (std::size_t j=0;j<512;++j) {
            const auto& src=((j<256)==(h==1))?a:b;
            const auto n=i*256+j%256;
            if (!src.mask.data[n]) continue;
            const auto m=i*512+j;
            check(pair.grid.mask.data[m]==1,"lost original sample");
            for (int d=0;d<3;++d)
                check(pair.grid.xyz.data[3*m+d]==src.xyz.data[3*n+d] &&
                      pair.grid.normals.data[3*m+d]==src.normals.data[3*n+d],"modified original sample");
        }
    }
    const auto reversed=stitch_turns({b,a},{3,2},field,{},{},2,o,p,0.2);
    check(reversed.mesh.faces==pair.mesh.faces && reversed.mesh.vertices==pair.mesh.vertices,
          "direction changed output");
    const auto triple=stitch_turns({a,b,c},{2,3,4},field,{},{},2,o,p,0.2);
    check(triple.seam_faces==16 && triple.grid.mask.shape[1]==768,"missed second seam");

    if (!dir.empty()) {
        const auto prefix=dir/std::to_string(h);
        check(std::filesystem::create_directory(prefix),"directory already exists");
        write_obj(prefix/"mesh.obj",pair.mesh);
        const auto roundtrip=read_obj(prefix/"mesh.obj");
        check(roundtrip.faces==pair.mesh.faces && roundtrip.vertices==pair.mesh.vertices,"OBJ readback");
        save_array(prefix/"xyz.npy",pair.grid.xyz);
        save_array(prefix/"mask.npy",pair.grid.mask,"|b1");
    }
    auto broken=a;
    for (int k=0;k<3;++k) broken.normals.data[3*100+k]*=-1;
    auto attempt=[&](){ stitch_turns({broken,b},{2,3},field,{},{},2,o,p,0.2); };
    rejects(attempt,"invalid outward normal");
    broken=a;
    broken.mask.data[0]=1;
    rejects(attempt,"open projection");
    broken=a;
    broken.mask.shape[0]=4;
    rejects(attempt,"grid shape");
    broken=a;
    broken.mask.data[100]=0.5;
    rejects(attempt,"nonbinary");
    broken=a;
    for (int d=0;d<3;++d) broken.xyz.data[3*100+d]=a.xyz.data[3*102+d];
    rejects(attempt,"wrong projection column");
    broken=a;
    broken.xyz.data[3*100+2]+=0.2;
    rejects(attempt,"wrong projection row");
    broken=a;
    for (int k=0;k<2;++k) broken.xyz.data[3*100+k]=b.xyz.data[3*100+k];
    rejects(attempt,"cross or coincide");
    broken=a;
    broken.mask.data[256+101]=0;
    broken.mask.data[3*256+99]=0;
    rejects(attempt,"nonmanifold");
    broken=a;
    for (int j=0;j<5;++j) broken.mask.data[256*j+100]=0;
    rejects(attempt,"disconnected");
    rejects([&]{ stitch_turns({a,c},{2,4},field,{},{},2,o,p,0.2); },"consecutive");
    rejects([&]{ stitch_turns({a,b},{2,2},field,{},{},2,o,p,0.2); },"consecutive");
    auto missing=Array{field.shape,std::vector<double>(field.data.size(),1)};
    for (std::size_t i=0;i<field.data.size();++i)
        if (i/65%65==32 && i%65>=40) missing.data[i]=0;
    rejects([&]{ stitch_turns({a,b},{2,3},field,missing,{},2,o,p,0.2); },"no observed seam quad");
    std::fill(missing.data.begin()+65*65,missing.data.end(),1);
    const auto partial=stitch_turns({a,b},{2,3},field,missing,{},2,o,p,0.2);
    check(!partial.grid.mask.data[255] && !partial.grid.mask.data[256],"bridged unsupported row");
    check(partial.seam_faces>0 && partial.seam_faces<8,"lost supported seam or filled a hole");
}
} // namespace

int main(int argc,char** argv) try {
    Path dir;
    if (argc==3 && std::string_view(argv[1])=="--fixture") {
        dir=argv[2];
        check(std::filesystem::create_directory(dir),"expected a new directory");
    } else check(argc==1,"usage: workflow_stitch_test [--fixture NEW_DIR]");
    for (int h:{1,-1}) exercise(h,dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
