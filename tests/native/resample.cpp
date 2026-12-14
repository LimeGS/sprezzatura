#include "wf/resample.hpp"
#include "wf/arrays.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
using namespace wf::flow;
using Index=std::size_t;
constexpr Geometry maps{{10.5,20.75,31},{2.5,3.75,5}};
constexpr Geometry grid{{11.75,22.625,33.5},{3.5,4.25,5.5}};
constexpr Shape src{4,5,6}, dst{3,4,4};
constexpr auto sampling=R"({
 "base_shape_zyx":[5,7,9],"origin_xyz":[10,20,30],"spacing_xyz":[2,3,4],
 "scaledown":{"grad_mag":0,"normals":1,"cos":1,"presence":1},"crops":[[0,0,0,9,7,5]]
})";

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}
void close(double a,double b,double tolerance=1.e-7) {
    check(std::abs(a-b)<=tolerance,"resampled map differs from reference");
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("accepted malformed map");
}
double sum(const Array& a) { return std::accumulate(a.data.begin(),a.data.end(),0.); }

struct Example {
    Array g{{5,7,9},std::vector<double>(315),"|u1"};
    Array nx{{3,4,5},std::vector<double>(60),"|u1"}, ny=nx, phase=nx, presence=nx;
    Array validity{{4,5,6},std::vector<double>(120,1),"|b1"};
    LasagnaSampling s=parse_lasagna_sampling(parse_json(sampling));

    Example() {
        for (Index i=1;i<g.data.size();++i) g.data[i]=i%173+10;
        for (Index i=0;i<nx.data.size();++i) {
            nx.data[i]=i%2 ? 0 : 251;
            ny.data[i]=i%21+116;
            phase.data[i]=(17*i)%256;
            presence.data[i]=255;
        }
        validity.data[49]=0;
        presence.data.back()=0;
    }

    void exercise(const Path& dir={}) {
        auto p=sample_lasagna_maps(g,nx,ny,phase,validity,s,src,maps,1000,2,presence);
        auto obs=sample_lasagna(g,nx,ny,phase,validity,s,src,maps,1,1000,2,presence);
        auto result=resample_observations(std::move(obs),maps,dst,grid);

        // Python 2.1.1 reference with _sample, physical_observations, oriented,
        // map_axes, Tiles.sample. Opposing X encodings straddle the same sheet.
        close(sum(p.support),116);
        close(sum(p.density),10.476364929229,1e-6);
        close(sum(p.normals),25.727854689176,2e-6);
        close(sum(p.surface_phase),57.022549003363,2e-6);
        close(p.normals.data[3],.9989764);
        close(p.normals.data[6],-.9987147);
        close(sum(result.mask),37);
        close(sum(result.weights),37.010999762104,2e-6);
        close(sum(result.target),3.749269984021,1e-6);
        close(result.target.data[3],.07505869);
        close(result.target.data[4],.00042568);
        close(result.target.data[5],.00448202);
        check(!result.mask.data[0] && !result.mask.data[8],"lost mask hole");
        for (Index i=0;i<result.mask.data.size();++i)
            if (!result.mask.data[i]) {
                check(result.weights.data[i]==1.e-3f,"unsupported weight");
                for (Index d=0;d<3;++d) check(!result.target.data[3*i+d],"unsupported target");
            }
        if (!dir.empty()) {
            check(std::filesystem::create_directory(dir),"choose a new fixture directory");
            save_array(dir/"grad.npy",g,g.dtype);
            save_array(dir/"nx.npy",nx,nx.dtype);
            save_array(dir/"ny.npy",ny,ny.dtype);
            save_array(dir/"cos.npy",phase,phase.dtype);
            save_array(dir/"presence.npy",presence,presence.dtype);
            save_array(dir/"validity.npy",validity,validity.dtype);
            save_array(dir/"density.npy",p.density,p.density.dtype);
            save_array(dir/"normals.npy",p.normals,p.normals.dtype);
            save_array(dir/"support.npy",p.support,p.support.dtype);
            save_array(dir/"surface_phase.npy",p.surface_phase,p.surface_phase.dtype);
            save_array(dir/"oriented_target.npy",result.target,result.target.dtype);
            save_array(dir/"oriented_weights.npy",result.weights,result.weights.dtype);
            save_array(dir/"oriented_support.npy",result.mask,result.mask.dtype);
            std::ofstream out(dir/"recipe.json");
            out.exceptions(std::ios::failbit|std::ios::badbit);
            out<<R"({"schema":"sprezzatura-native-v1","frame":"synthetic/lasagna",
 "calibration":"calibrated synthetic channels","sheet_step":1,
 "grid":{"shape_zyx":[3,4,4],"origin_xyz":[11.75,22.625,33.5],"spacing_xyz":[3.5,4.25,5.5]},
 "map_grid":{"shape_zyx":[4,5,6],"origin_xyz":[10.5,20.75,31],"spacing_xyz":[2.5,3.75,5]},
 "lasagna":{"grad_mag":"grad.npy","nx":"nx.npy","ny":"ny.npy","cos":"cos.npy",
 "validity":"validity.npy","presence":"presence.npy","encode_scale":1000,
 "grad_mag_factor":2,"sampling":)"<<sampling<<"}}\n";
            out.close();
        }
    }

    void invalid() {
        auto sample=[&] { return sample_lasagna_maps(g,nx,ny,phase,validity,s,src,maps,1000,2,presence); };
        reject([&] { sample_lasagna_maps(g,nx,ny,phase,validity,s,src,maps,1000,2); });
        s.presence.reset();
        reject(sample);
        s.presence=1;
        s.cos=0;
        reject(sample);
        s.cos=1;
        s.crops[0][3]=7;
        auto cropped=sample();
        check(sum(cropped.support)<116 && !cropped.support.data[5],"uncovered interpolation corner");
        s.crops[0][3]=6;
        reject(sample);
        s.crops[0][3]=10;
        reject(sample);
        s.crops.clear();
        s.normals=31;
        reject(sample);
        s.normals=1;
        nx.data[0]=256;
        reject(sample);
        nx.data[0]=128;
        phase.data[0]=std::numeric_limits<double>::quiet_NaN();
        reject(sample);
        phase.data[0]=0;
        validity.data[0]=2;
        reject(sample);
        validity.data[0]=1;
        s.base.origin[1]=50;
        reject(sample);
        auto params=parse_json(sampling).object();
        params["ignored"]=Json(true);
        reject([&] { parse_lasagna_sampling(Json(params)); });
        params.erase("ignored");
        params["crops"]=parse_json("[[0,0,0,2,2,-1]]");
        reject([&] { parse_lasagna_sampling(Json(params)); });
    }
};

void interpolate() {
    // Calibrated field samples at x = 0, 1.5, 3 and y,z = 0, 1.
    Array mask{{2,2,4},std::vector<double>(16,1),"|b1"};
    Array weight{{2,2,4},std::vector<double>(16,1),"<f4"};
    Array target{{2,2,4,3},std::vector<double>(48),"<f4"};
    Array qual{{2,2,2,4},std::vector<double>(32),"<f4"};
    for (Index i=0;i<16;++i) {
        target.data[3*i]=i;
        qual.data[i]=i/16.;
        qual.data[16+i]=1-i/16.;
    }
    mask.data[1]=0;
    const Geometry a{{-1,9,3},{8.64,2,5}}, b{{-1,9,3},{12.96,2,5}};
    const Shape shape{2,2,3};
    auto output=resample_observations({target,weight,mask},a,shape,b);
    check(output.mask.data[0] && !output.mask.data[1] && output.mask.data[2],
          "zero weight corner counted against support");
    close(output.target.data[3*4],5.5);
    const auto aligned=resample_qual(qual,a,shape,b);
    check(aligned.shape==std::vector<Index>{2,2,2,3},"Qual layout");
    close(aligned.data[4],5.5/16);
    close(aligned.data[12+4],1-5.5/16);
    auto bad=b;
    bad.origin[0]-=.5;
    reject([&] { resample_qual(qual,a,shape,bad); });
    bad.spacing[1]=0;
    reject([&] { resample_observations({target,weight,mask},a,shape,bad); });
    qual.data.back()=1.1;
    reject([&] { resample_qual(qual,a,shape,b); });
    weight.data[1]=-1;
    reject([&] { resample_observations({target,weight,mask},a,shape,b); });
    weight.data[1]=1;
    std::fill(mask.data.begin(),mask.data.end(),0.);
    reject([&] { resample_observations({target,weight,mask},a,shape,b); });
    mask.data[0]=1;
    target.data.pop_back();
    reject([&] { resample_observations({target,weight,mask},a,shape,b); });
}
} // namespace

int main(int argc,char** argv) try {
    check(argc==1 || (argc==3 && std::string_view(argv[1])=="--fixture"),
          "usage: workflow_resample_test [--fixture NEW_DIR]");
    Example{}.exercise(argc==1 ? Path{} : Path(argv[2]));
    Example{}.invalid();
    interpolate();
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
