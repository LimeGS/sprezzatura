#include "wf/resample.hpp"
#include "wf/observations.hpp"
#include "arrays_detail.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wf::flow {
namespace {
using Index = std::size_t;
using Crop = std::array<Index,6>;
using Dims = std::vector<Index>;
constexpr double tolerance = 1e-8;

void require(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
void keys(const Json& obj, std::initializer_list<std::string_view> allowed) {
    for (const auto& [key, value] : obj.object())
        require(std::find(allowed.begin(),allowed.end(),key)!=allowed.end(),
                "unknown prediction sampling key");
}
void validate(const Geometry& grid) {
    for (Index d=0; d<3; ++d)
        require(std::isfinite(grid.origin[d]) && std::isfinite(grid.spacing[d]) && grid.spacing[d]>0,
                "expected finite lattice with positive spacing");
}
Index volume(Shape shape, Index channels) {
    for (auto n:shape) require(n>=2,"expected nontrivial prediction grid");
    return arrays::product(shape,arrays::resident_values()/channels);
}
Dims dims(Shape shape) { return {shape[0],shape[1],shape[2]}; }
void mask_check(const Array& mask, Shape shape, Index n) {
    require(mask.dtype.ends_with("b1") && mask.shape==dims(shape) && mask.data.size()==n,
            "expected a matching boolean mask");
    for (auto x:mask.data) require(x==0 || x==1,"invalid mask");
}
void validate(const LasagnaSampling& s) {
    validate(s.base);
    for (auto n:s.base_shape_zyx)
        require(n>0 && n<9007199254740992ULL,"invalid Lasagna base extent");
    for (auto level:{s.grad_mag,s.normals,s.cos,s.presence.value_or(0)})
        require(level<=30,"invalid Lasagna scaledown");
    for (const auto& crop:s.crops)
        for (Index d=0;d<3;++d)
            require(crop[d]<s.base_shape_zyx[2-d] && crop[d+3]>0 &&
                    crop[d+3]<=s.base_shape_zyx[2-d]-crop[d],"crop outside Lasagna base");
}

// Coordinate generation follows map_axes for oriented predictions and
// CalibratedLasagnaInput for raw channels, including their rounding order.
using Axes = std::array<std::vector<double>,3>;
Axes axes(Shape source, const Geometry& source_grid, Shape shape, const Geometry& grid,
          bool lasagna=false) {
    validate(source_grid);
    validate(grid);
    Axes result;
    for (Index i=0;i<3;++i) {
        const auto d=2-i;
        const auto last=double(source[i]-1);
        auto& axis=result[i];
        axis.reserve(shape[i]);
        for (Index k=0;k<shape[i];++k) {
            const double step=k*grid.spacing[d];
            const double point=(lasagna ? grid.origin[d]+step-source_grid.origin[d] :
                                          grid.origin[d]-source_grid.origin[d]+step)
                               / source_grid.spacing[d];
            require(std::isfinite(point) && point>=-tolerance && point<=last+tolerance,
                    "sampling lattice outside prediction coverage");
            axis.push_back(std::clamp(point,0.,last));
        }
    }
    return result;
}

struct Point {
    Index lower{};
    double fraction{};
    bool inside{};
};
struct Stencils {
    Shape shape{};
    std::array<std::vector<Point>,3> points;
    Index scale=1;
    explicit Stencils(Shape base,const Axes& a,Index level=0,bool snap=false):scale(Index{1}<<level) {
        for (Index d=0;d<3;++d) {
            shape[d]=1+(base[d]-1)/scale;
            const double last=shape[d]-1;
            points[d].reserve(a[d].size());
            for (double x:a[d]) {
                x/=scale;
                if (snap && std::abs(x-std::round(x))<tolerance) x=std::round(x);
                const auto clipped=std::clamp(x,0.,last);
                const auto lower=static_cast<Index>(clipped);
                points[d].push_back({lower,clipped-lower,x>=0 && x<=last});
            }
        }
    }

    // A zero-weight corner is never fetched or counted against support.
    template<class F>
    bool sample(Index z,Index y,Index x,std::span<const Crop> crops,F add) const {
        const auto& a=points[0][z];
        const auto& b=points[1][y];
        const auto& c=points[2][x];
        bool supported=a.inside && b.inside && c.inside;
        for (Index k=0;k<8;++k) {
            const auto w=(k&4 ? a.fraction : 1-a.fraction) *
                         (k&2 ? b.fraction : 1-b.fraction) *
                         (k&1 ? c.fraction : 1-c.fraction);
            if (w==0) continue;
            const Index i=a.lower+(k>>2), j=b.lower+((k>>1)&1), l=c.lower+(k&1);
            if (!crops.empty()) {
                const auto covered=[&](const Crop& box) {
                    return l*scale>=box[0] && j*scale>=box[1] && i*scale>=box[2] &&
                           l*scale<box[0]+box[3] && j*scale<box[1]+box[4] && i*scale<box[2]+box[5];
                };
                supported &= std::any_of(crops.begin(),crops.end(),covered);
            }
            supported &= add((i*shape[1]+j)*shape[2]+l,w,k==0);
        }
        return supported;
    }

    void check_array(const Array& a,bool gradient=false) const {
        require(!a.dtype.ends_with("b1") && a.shape==dims(shape) &&
                a.data.size()==arrays::product(shape,arrays::resident_values()),"Lasagna scaledown shape mismatch");
        for (auto v:a.data)
            require(v>=0 && std::isfinite(v) && (gradient || v<=255),"invalid Lasagna product");
    }
};

template<class F> void each(Shape shape,F fn) {
    Index out=0;
    for (Index z=0;z<shape[0];++z)
        for (Index y=0;y<shape[1];++y)
            for (Index x=0;x<shape[2];++x) fn(out++,z,y,x);
}

void accumulate(double& sum,double term,bool fp32) {
    const auto value=sum+term;
    require(std::isfinite(value) && (!fp32 || std::abs(value)<=std::numeric_limits<float>::max()),
            "prediction interpolation overflow");
    sum=fp32 ? static_cast<float>(value) : value;
}
} // namespace

Observations resample_observations(Observations src,const Geometry& source_grid,
                                   Shape shape,const Geometry& grid) {
    require(src.mask.shape.size()==3,"expected ZYX observations");
    const Shape input{src.mask.shape[0],src.mask.shape[1],src.mask.shape[2]};
    const auto n=volume(input,3), m=volume(shape,3);
    mask_check(src.mask,input,n);
    require(src.weights.shape==dims(input) && src.weights.data.size()==n &&
            src.target.shape==Dims{input[0],input[1],input[2],3} && src.target.data.size()==n*3,
            "observation sampling shape mismatch");
    for (double v:src.target.data) require(std::isfinite(v),"invalid observation target");
    for (double v:src.weights.data) require(v>0 && std::isfinite(v),"invalid observation weight");
    const Stencils stencil(input,axes(input,source_grid,shape,grid));
    const bool target32=!src.target.dtype.ends_with("f8"), weight32=!src.weights.dtype.ends_with("f8");
    Observations result{{{shape[0],shape[1],shape[2],3},std::vector<double>(3*m),target32?"<f4":"<f8"},
                        {dims(shape),std::vector<double>(m),weight32?"<f4":"<f8"},
                        {dims(shape),std::vector<double>(m),"|b1"}};
    each(shape,[&](Index out,Index z,Index y,Index x) {
        auto valid=stencil.sample(z,y,x,{},[&](Index i,double w,bool) {
            for (Index d=0;d<3;++d)
                accumulate(result.target.data[3*out+d],src.target.data[3*i+d]*w,target32);
            accumulate(result.weights.data[out],src.weights.data[i]*w,weight32);
            return src.mask.data[i]!=0;
        });
        result.mask.data[out]=valid;
        if (!valid) {
            std::fill_n(result.target.data.begin()+3*out,3,0.);
            result.weights.data[out]=weight32 ? 1.e-3f : 1.e-3;
        } else {
            require(result.weights.data[out]>0,"resampled weight underflow");
        }
    });
    require(std::any_of(result.mask.data.begin(),result.mask.data.end(),[](double v){return v!=0;}),
            "resampling removed all observed nodes");
    return result;
}

Array resample_qual(Array channels,const Geometry& source_grid,Shape shape,const Geometry& grid) {
    channels=qual_channels(std::move(channels),"2ZYX");
    const Shape input{channels.shape[1],channels.shape[2],channels.shape[3]};
    const auto n=volume(input,2), m=volume(shape,2);
    const Stencils stencil(input,axes(input,source_grid,shape,grid));
    const bool fp32=!channels.dtype.ends_with("f8");
    Array result{{2,shape[0],shape[1],shape[2]},std::vector<double>(2*m),fp32?"<f4":"<f8"};
    each(shape,[&](Index out,Index z,Index y,Index x) {
        stencil.sample(z,y,x,{},[&](Index i,double w,bool) {
            for (Index c=0;c<2;++c) accumulate(result.data[c*m+out],channels.data[c*n+i]*w,fp32);
            return true;
        });
    });
    for (auto& v:result.data) v=std::clamp(v,0.,1.);
    return result;
}

LasagnaSampling parse_lasagna_sampling(const Json& spec) {
    keys(spec,{"base_shape_zyx","origin_xyz","spacing_xyz","scaledown","crops"});
    LasagnaSampling s;
    for (auto name:{"base_shape_zyx","origin_xyz","spacing_xyz"})
        require(spec.at(name).array().size()==3,"expected Lasagna geometry triple");
    for (Index i=0;i<3;++i) {
        s.base_shape_zyx[i]=spec.at("base_shape_zyx").array()[i].size_value();
        s.base.origin[i]=spec.at("origin_xyz").array()[i].number();
        s.base.spacing[i]=spec.at("spacing_xyz").array()[i].number();
    }
    const auto& levels=spec.at("scaledown");
    keys(levels,{"grad_mag","normals","cos","presence"});
    s.grad_mag=levels.at("grad_mag").size_value();
    s.normals=levels.at("normals").size_value();
    s.cos=levels.at("cos").size_value();
    if (levels.has("presence")) s.presence=levels.at("presence").size_value();
    if (spec.has("crops")) for (const auto& box:spec.at("crops").array()) {
        require(box.array().size()==6,"expected crop XYZ and size");
        Crop crop{};
        for (Index d=0;d<6;++d) crop[d]=box.array()[d].size_value();
        s.crops.push_back(crop);
    }
    validate(s);
    return s;
}

LasagnaMaps sample_lasagna_maps(const Array& grad_mag,const Array& nx,const Array& ny,
                                const Array& cos,const Array& validity,const LasagnaSampling& s,
                                Shape shape,const Geometry& grid,double encode_scale,
                                double grad_mag_factor,const Array& presence) {
    validate(s);
    const auto n=volume(shape,3);
    mask_check(validity,shape,n);
    require(encode_scale>0 && grad_mag_factor>0 && std::isfinite(encode_scale) &&
            std::isfinite(grad_mag_factor),"invalid Lasagna calibration");
    const double scale=grad_mag_factor/encode_scale;
    require(scale>0 && std::isfinite(scale),"unrepresentable Lasagna calibration");
    auto a=axes(s.base_shape_zyx,s.base,shape,grid,true);
    if (!s.crops.empty()) {
        const auto contains=[&](const Crop& crop) {
            for (Index d=0;d<3;++d)
                if (a[2-d].front()<crop[d]-tolerance || a[2-d].back()>=double(crop[d]+crop[d+3]))
                    return false;
            return true;
        };
        require(std::any_of(s.crops.begin(),s.crops.end(),contains),
                "expected one declared Lasagna crop covering observation ROI");
    }
    const Stencils gradients(s.base_shape_zyx,a,s.grad_mag,true), normals(s.base_shape_zyx,a,s.normals,true),
                   phase(s.base_shape_zyx,a,s.cos,true);
    gradients.check_array(grad_mag,true);
    normals.check_array(nx);
    normals.check_array(ny);
    phase.check_array(cos);
    std::optional<Stencils> material;
    if (s.presence) {
        material.emplace(s.base_shape_zyx,a,*s.presence,true);
        material->check_array(presence);
    } else require(presence.shape.empty() && presence.data.empty(),"missing presence scaledown");

    auto scalar=[&]{ return Array{dims(shape),std::vector<double>(n),"<f4"}; };
    LasagnaMaps out{scalar(),{{shape[0],shape[1],shape[2],3},std::vector<double>(3*n),"<f4"},
                    {dims(shape),std::vector<double>(n),"|b1"},scalar()};
    each(shape,[&](Index dst,Index z,Index y,Index x) {
        if (!validity.data[dst]) return;
        double g=0,c=0;
        if (!gradients.sample(z,y,x,s.crops,[&](Index i,double w,bool) {
            g+=grad_mag.data[i]*w;
            return grad_mag.data[i]>0;
        })) return;
        if (material && !material->sample(z,y,x,s.crops,[&](Index i,double,bool) {
            return presence.data[i]>0;
        })) return;
        if (!phase.sample(z,y,x,s.crops,[&](Index i,double w,bool) {
            c+=cos.data[i]*w;
            return true;
        })) return;
        // Unsigned normals must agree with the lower corner before averaging.
        // Decode each node in FP32, then perform interpolation in FP64.
        Vec v{};
        std::array<float,3> reference{};
        if (!normals.sample(z,y,x,s.crops,[&](Index i,double w,bool first) {
            auto u=lasagna_direction(nx.data[i],ny.data[i]);
            if (first) reference=u;
            if (u[0]*reference[0]+u[1]*reference[1]+u[2]*reference[2]<0) w=-w;
            for (Index d=0;d<3;++d) v[d]+=u[d]*w;
            return true;
        })) return;
        const auto length=[](const Vec& u){return std::sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);};
        const double norm=std::max(length(v),1.e-12);
        for (Index d=0;d<3;++d) v[d]=(v[d]/norm)/s.base.spacing[d];
        const double magnitude=length(v);
        const double density=g*scale*magnitude;
        require(std::isfinite(density) && density<=std::numeric_limits<float>::max() &&
                (!density || static_cast<float>(density)>0),"Lasagna density outside FP32 range");
        if (!(density>0 && magnitude>0)) return;
        out.support.data[dst]=1;
        out.surface_phase.data[dst]=static_cast<float>(c)/255.f;
        out.density.data[dst]=static_cast<float>(density);
        for (Index d=0;d<3;++d)
            out.normals.data[dst*3+d]=static_cast<float>(v[d]/std::max(magnitude,1.e-12));
    });
    return out;
}

Observations sample_lasagna(const Array& grad_mag,const Array& nx,const Array& ny,
                            const Array& cos,const Array& validity,const LasagnaSampling& s,
                            Shape shape,const Geometry& grid,double sheet_step,
                            double encode_scale,double grad_mag_factor,const Array& presence) {
    auto maps=sample_lasagna_maps(grad_mag,nx,ny,cos,validity,s,shape,grid,
                                 encode_scale,grad_mag_factor,presence);
    return orient_maps({std::move(maps.normals),std::move(maps.density),std::move(maps.support)},
                       grid,sheet_step);
}
} // namespace wf::flow
