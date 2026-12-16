#include "wf/slabs.hpp"
#include "wf/mesh.hpp"
#include "wf/arrays.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
using Index=std::size_t;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid extraction succeeded");
}

struct Temporary {
    Path dir;
    Temporary() {
        auto pattern=(fs::temp_directory_path()/"wf-slabs-XXXXXX").string();
        check(mkdtemp(pattern.data()),"temporary directory");
        dir=pattern;
    }
    ~Temporary() {
        std::error_code ec;
        fs::remove_all(dir,ec);
    }
};

void same(const Mesh& native,const Mesh& slabbed) {
    check(!native.faces.empty() && native.vertices==slabbed.vertices,"weld or rounding mismatch");
    check(native.faces==slabbed.faces,"face order or orientation changed");
}

void planes(const Path& dir) {
    const auto w=dir/"plane.npy", m=dir/"mask.npy";
    const Geometry g{{20.25,-3.5,111.7},{0.8,1.125,0.37}};
    Array field{{9,7,12},{}}, mask{field.shape,{}};
    Array axis{field.shape,{}};
    for (Index z=0;z<9;++z)
        for (Index y=0;y<7;++y)
            for (Index x=0;x<12;++x) {
                field.data.push_back(x + y*0.2 + z*0.3);
                axis.data.push_back(x);
                mask.data.push_back(y!=2 && z!=4);
            }
    save_array(w,field);
    save_array(m,mask,"|b1");
    const auto exact=dir/"exact.npy";
    save_array(exact,axis,"|u1");
    const double iso=6.173;
    const auto a=extract_mesh(field,{},g,iso), b=extract_mesh(field,mask,g,iso);
    check(b.faces.size()<a.faces.size(),"expected split support");
    // The same output indices must be reused at every border. Exact vertex
    // hits and interpolated intersections use different lattice keys.
    for (Index slab:std::array<Index,6>{1,2,3,5,8,std::numeric_limits<Index>::max()}) {
        same(a,extract_slabs(w,{},g,iso,slab));
        same(b,extract_slabs(w,m,g,iso,slab));
        for (double level:{0.,3.,3.25}) {
            const auto plane=extract_slabs(exact,{},g,level,slab);
            same(extract_mesh(axis,{},g,level),plane);
            double area=0;
            for (auto f:plane.faces) {
                const auto& p=plane.vertices[f[0]];
                const auto& q=plane.vertices[f[1]];
                const auto& r=plane.vertices[f[2]];
                const double signed_area=((q[1]-p[1])*(r[2]-p[2])-(q[2]-p[2])*(r[1]-p[1]))/2;
                check(signed_area>0,"downhill orientation");
                area+=signed_area;
            }
            check(std::abs(area-6*8*g.spacing[1]*g.spacing[2])<1e-10,"incomplete or repeated cells");
        }
    }

    // The first and last slabs contain no crossings. A whole plane at
    // exactly the chosen level still appears only once.
    for (Index i=0;i<field.data.size();++i) field.data[i]=i/(7*12);
    const auto zfield=dir/"horizontal.npy";
    save_array(zfield,field);
    same(extract_mesh(field,{},g,4),extract_slabs(zfield,{},g,4,2));
    const auto invalid=dir/"invalid.npy", wrong=dir/"wrong.npy";
    mask.data.back()=0.5;
    save_array(invalid,mask);
    save_array(wrong,Array{{2,2,2},std::vector<double>(8,1)});
    reject([&]{ extract_slabs(w,{},g,iso,0); });
    reject([&]{ extract_slabs(w,{},g,30,1); });
    reject([&]{ extract_slabs(w,invalid,g,iso,2); });
    reject([&]{ extract_slabs(w,wrong,g,iso,1); });
    reject([&]{ extract_slabs(w,{},g,std::numeric_limits<double>::infinity(),1); });
}

void turns(const Path& dir) {
    const auto w=dir/"spiral.npy", m=dir/"spiral-support.npy";
    const Geometry g{{-24,-24,29.7},{1,1,0.37}};
    Array field{{7,49,49},{}}, mask{field.shape,{}};
    for (int z=0;z<7;++z)
        for (int y=-24;y<=24;++y)
            for (int x=-24;x<=24;++x) {
                field.data.push_back(2*std::hypot(x-0.05*z,y+0.02*z)/4.1);
                mask.data.push_back(y!=-6);
            }
    save_array(w,field);
    save_array(m,mask,"|b1");
    TurnOptions o;
    const double first=g.origin[2], last=first+6*g.spacing[2];
    o.umbilicus={{0,0,first},{0.3,-0.12,last}};
    o.phase=0.37;
    o.hv_offset_sheets=0.07;
    for (int h:{-1,1}) {
        o.h=h;
        o.surface_side=h>0?"verso":"recto";
        const auto full=extract_turn(field,{},g,2,2,o);
        const auto split=extract_turn(field,mask,g,2,2,o);
        check(split.faces.size()<full.faces.size(),"turn mask failed");
        for (Index depth:{1,2,4,7}) {
            same(full,extract_slabs(w,{},g,2,depth,2,o));
            same(split,extract_slabs(w,m,g,2,depth,2,o));
        }
    }
    reject([&]{ extract_slabs(w,m,g,0.5,1,2,o); });
    reject([&]{ extract_slabs(w,m,g,2,1,0,o); });
    // An axis bend between half-plane samples must still trip the cut guard.
    o.umbilicus={{0,0,first},{0,15,first+0.25*g.spacing[2]},{0,0,first+0.5*g.spacing[2]},{0,0,last}};
    reject([&]{ extract_slabs(w,{},g,2,1,2,o); });
}

void cuts(const Path& dir) {
    const auto w=dir/"cut.npy", m=dir/"cut-support.npy", gap=dir/"cut-gap.npy";
    Array field{{7,65,65},std::vector<double>(7*65*65)};
    Array mask{field.shape,std::vector<double>(field.data.size(),1)};
    for (Index i=0;i<field.data.size();++i)
        field.data[i]=2*std::hypot(double(i%65)-32,double(i/65%65)-32)/5.5;
    save_array(w,field);
    save_array(m,mask,"|b1");
    auto missing=mask;
    std::fill_n(missing.data.begin()+65*65+32*65+40,25,0.);
    save_array(gap,missing,"|b1");

    SpiralOptions p;
    p.umbilicus={{32,32,0},{32,32,6}};
    p.rows=5;
    p.z_start=1;  // A cropped projection starts on a nonzero global plane.
    p.columns=256;
    p.smoothing_um=0;
    for (int h:{-1,1}) {
        TurnOptions o{p.umbilicus,h,0.37,"mid",{}};
        auto project=[&](int k){return spiral_grid(extract_slabs(w,m,{},k,2,2,o),p);};
        const auto a=project(2),b=project(3);
        auto complete=stitch_turns({a,b},{2,3},field,mask,{},2,o,p,0.2);
        auto disk=stitch_turns({a,b},{2,3},w,m,{},2,o,p,0.2);
        same(complete.mesh,disk.mesh);
        check(disk.grid.mask.data==complete.grid.mask.data && disk.seam_faces==8 &&
              disk.recovered_nodes==complete.recovered_nodes,"stitch support mismatch");
        auto tail=h>0?a:b,head=h>0?b:a;
        auto local_tail=tail,local_head=head;
        const int k=h>0?3:2;
        const auto added=recover_turn_cut(tail,head,field,missing,{},2,k,o,p,0.2);
        check(added<complete.recovered_nodes && added>0,"partial recovery needed");
        check(added==recover_turn_cut(local_tail,local_head,w,gap,{},2,k,o,p,0.2),
              "disk recovery crossed a hole");
        check(local_tail.mask.data==tail.mask.data && local_head.mask.data==head.mask.data,
              "recovered the wrong rows");
        auto resident=a,from_disk=a;
        const auto expected=recover_turn_neighbors(resident,field,mask,{},2,2,o,p,0.2,true,true);
        const auto actual=recover_turn_neighbors(from_disk,w,m,{},2,2,o,p,0.2,true,true,1);
        check(expected && expected==actual && resident.mask.data==from_disk.mask.data,
              "neighbour recovery changed support");
        for (Index i=0;i<resident.mask.data.size();++i) if (resident.mask.data[i])
            for (Index j=3*i;j<3*i+3;++j)
                check(resident.xyz.data[j]==from_disk.xyz.data[j] &&
                      resident.normals.data[j]==from_disk.normals.data[j],"signed cut drift");
    }
}

// Optional large-input probe. Repeated Zarr chunks make a logical 64 Mi
// nodes + one plane without storing a production-size fixture in the repo.
void capacity(const Path& dir) {
    const auto file=dir/"large.zarr";
    fs::create_directory(file);
    std::ofstream(file/".zarray") <<
        R"({"zarr_format":2,"shape":[16385,64,64],"chunks":[64,64,64],)"
        R"("dtype":"|u1","order":"C","filters":null,"fill_value":0,"compressor":null})";
    std::ofstream(file/"0.0.0",std::ios::binary)<<std::string(64*64*64,0);
    for (int i=1;i<256;++i) fs::create_hard_link(file/"0.0.0",file/(std::to_string(i)+".0.0"));
    std::ofstream(file/"256.0.0",std::ios::binary)<<std::string(64*64*64,1);
    reject([&]{ load_array(file); });
    const auto mesh=extract_slabs(file,{},{},0.5,64);
    check(mesh.faces.size()==63*63*8,"expected one supported planar sheet");
    for (const auto& v:mesh.vertices) check(v[2]==16383.5,"lost global Z");
    std::cout<<"large-grid faces="<<mesh.faces.size()<<'\n';
}

void zarr(const Path& dir) {
    const auto file=dir/"test.zarr";
    fs::create_directory(file);
    std::ofstream(file/".zarray") << R"({"zarr_format":2,"shape":[6,3,4],"chunks":[2,3,4],)"
                                  R"("dtype":"|u1","order":"C","filters":null,"fill_value":0,"compressor":null})";
    for (int i=0;i<3;++i) {
        std::ofstream chunk(file/(std::to_string(i)+".0.0"),std::ios::binary);
        for (int j=0;j<24;++j) chunk.put(static_cast<char>(j%4));
    }
    const auto ref=extract_mesh(load_array(file),{},{},1.37);
    same(ref,extract_slabs(file,{},{},1.37,1));
    same(ref,extract_slabs(file,{},{},1.37,3));
    fs::resize_file(file/"2.0.0",2);
    reject([&]{ extract_slabs(file,{},{},1.37,2); });
}
void guards(const Path& dir) {
    const Geometry g{{0,0,0},{1,1,1}};
    Array field{{7,16,16},{}}, mask{{7,16,16},std::vector<double>(7*16*16,1.0)},
          target{{7,16,16,3},{}};
    for (int z=0;z<7;++z)
        for (int y=0;y<16;++y)
            for (int x=0;x<16;++x) {
                const bool jump=(z<=3 && y>=8 && x>=8);
                field.data.push_back(0.5*double(x)+(jump?5.0:0.0));
                const bool flip=(z>=2 && z<=4 && y<4 && x>=4 && x<=7);
                target.data.insert(target.data.end(),{flip?-1.0:1.0,0.0,0.0});
            }
    const auto fp=dir/"guard-f.npy", mp=dir/"guard-m.npy", tp=dir/"guard-t.npy";
    save_array(fp,field);
    save_array(mp,mask,"|b1");
    save_array(tp,target,"<f4");
    const auto tz=dir/"guard-t.zarr";
    fs::create_directory(tz);
    std::ofstream(tz/".zarray")<<R"({"zarr_format":2,"shape":[7,16,16,3],"chunks":[2,8,8,3],)"
                                <<R"("dtype":"<f8","order":"C","filters":null,"fill_value":0,"compressor":null})";
    for (int cz=0;cz<4;++cz) {
        const Index z0=static_cast<Index>(cz*2);
        for (int cy=0;cy<2;++cy) {
            const Index y0=static_cast<Index>(cy*8);
            for (int cx=0;cx<2;++cx) {
                const Index x0=static_cast<Index>(cx*8);
                std::ofstream out(tz/(std::to_string(cz)+"."+std::to_string(cy)+"."+std::to_string(cx)+".0"),
                                  std::ios::binary);
                for (Index dz=0;dz<2;++dz)
                    for (Index dy=0;dy<8;++dy)
                        for (Index dx=0;dx<8;++dx)
                            for (Index c=0;c<3;++c) {
                                double v=0.0;
                                if (z0+dz<7 && y0+dy<16 && x0+dx<16)
                                    v=target.data[(((z0+dz)*16+(y0+dy))*16+(x0+dx))*3+c];
                                out.write(reinterpret_cast<const char*>(&v),sizeof(double));
                            }
            }
        }
    }
    std::size_t res_cut=0;
    const auto guarded=guard_surface_cells(field,mask,g,2.0,target,0.5,&res_cut);
    check(res_cut>0,"expected resident slab fixture to excise nodes");
    const auto ref=extract_mesh(field,guarded,g,2.25);
    for (Index slab:std::array<Index,4>{1,2,3,6}) {
        std::size_t npy_cut=0;
        const auto m_npy=extract_slabs(fp,mp,g,2.25,slab,1.0,std::nullopt,{2.0,tp,0.5},&npy_cut);
        same(ref,m_npy);
        check(npy_cut==res_cut,"slab guard count mismatch");
    }
    std::size_t zarr_cut=0;
    same(ref,extract_slabs(fp,mp,g,2.25,2,1.0,std::nullopt,{2.0,tz,0.5},&zarr_cut));
    check(zarr_cut==res_cut,"zarr slab target guard count mismatch");

    Array sfield{{7,65,65},std::vector<double>(7*65*65)}, smask{sfield.shape,std::vector<double>(7*65*65,1.0)},
          starget{{7,65,65,3},std::vector<double>(3*7*65*65)};
    for (int z=0;z<7;++z)
        for (int y=0;y<65;++y)
            for (int x=0;x<65;++x) {
                const Index id=static_cast<Index>((z*65+y)*65+x);
                sfield.data[id]=2.0*std::hypot(double(x)-32.0,double(y)-32.0)/5.5;
                const double s=(z>=2 && z<=4 && y>=30 && y<=34 && x>=44 && x<=48) ? -1.0 : 1.0;
                starget.data[3*id]=s*(double(x)-32.0);
                starget.data[3*id+1]=s*(double(y)-32.0);
                starget.data[3*id+2]=0.0;
            }
    const auto sfp=dir/"sg-f.npy", smp=dir/"sg-m.npy", stp=dir/"sg-t.npy";
    save_array(sfp,sfield);
    save_array(smp,smask,"|b1");
    save_array(stp,starget,"<f4");
    SpiralOptions p;
    p.umbilicus={{32,32,0},{32,32,6}};
    p.rows=5;
    p.z_start=1;
    p.columns=256;
    p.smoothing_um=0;
    const TurnOptions o{p.umbilicus,1,0.37,"mid",{}};
    const SlabGuardOptions sguard{2.0,stp,0.5};
    const auto gm=guard_surface_cells(sfield,smask,g,2.0,starget,0.5);
    const auto ga=spiral_grid(extract_slabs(sfp,smp,g,2,2,2,o,sguard),p);
    const auto gb=spiral_grid(extract_slabs(sfp,smp,g,3,2,2,o,sguard),p);
    const auto s_res=stitch_turns({ga,gb},{2,3},sfield,gm,g,2,o,p,0.2);
    const auto s_disk=stitch_turns({ga,gb},{2,3},sfp,smp,g,2,o,p,0.2,sguard);
    same(s_res.mesh,s_disk.mesh);
    check(s_disk.grid.mask.data==s_res.grid.mask.data &&
          s_disk.recovered_nodes==s_res.recovered_nodes,"guarded stitch mismatch");
    auto r_res=ga, r_disk=ga;
    const auto n_res=recover_turn_neighbors(r_res,sfield,gm,g,2,2,o,p,0.2,true,true);
    const auto n_disk=recover_turn_neighbors(r_disk,sfp,smp,g,2,2,o,p,0.2,true,true,1,sguard);
    check(n_res==n_disk && r_res.mask.data==r_disk.mask.data,"guarded neighbor recovery mismatch");
    reject([&]{ extract_slabs(fp,mp,g,2.25,2,1.0,std::nullopt,{0.0,tp,-2.0}); });
    reject([&]{ extract_slabs(fp,mp,g,2.25,2,1.0,std::nullopt,{0.0,Path{},0.5}); });
}
} // namespace

int main(int argc,char** argv) try {
    Temporary tmp;
    if (argc==2 && std::string(argv[1])=="--capacity") {
        capacity(tmp.dir);
        return 0;
    }
    check(argc==1,"unknown argument");
    planes(tmp.dir);
    turns(tmp.dir);
    zarr(tmp.dir);
    cuts(tmp.dir);
    guards(tmp.dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
