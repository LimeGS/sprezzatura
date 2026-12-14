// SPDX-License-Identifier: Apache-2.0
#include "wf/traces.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

#include <stdexcept>

namespace wf::flow {
namespace {
using I=std::size_t;
using Values=std::vector<double>;
void check(bool cond,const char* msg) {
    if (!cond) throw std::invalid_argument(msg);
}
bool finite(double x) { return std::isfinite(x); }
bool positive(double x) { return finite(x) && x>0; }
bool valid(Vec p) { return std::all_of(p.begin(),p.end(),finite); }
double norm(Vec p) { return std::hypot(p[0],p[1],p[2]); }
double dot(Vec a,Vec b) { return std::inner_product(a.begin(),a.end(),b.begin(),0.); }
Vec cross(Vec a,Vec b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
void geometry(const Geometry& g) {
    check(valid(g.origin) && std::all_of(g.spacing.begin(),g.spacing.end(),positive),"invalid grid");
}
I count(Shape shape) {
    I n=1;
    for (auto k:shape) {
        check(k && k<=Values().max_size()/n,"invalid shape");
        n*=k;
    }
    return n;
}
Shape scalar(const Array& a) {
    check(a.shape.size()==3,"expected 3D scalar array");
    Shape s{a.shape[0],a.shape[1],a.shape[2]};
    check(a.data.size()==count(s),"inconsistent scalar array");
    return s;
}
void mask(const Array& a,Shape shape) {
    check(scalar(a)==shape && std::all_of(a.data.begin(),a.data.end(),[](double x){
        return x==0 || x==1;
    }),"invalid mask");
}
void vectors(const Array& a,Shape s) {
    check(a.shape==std::vector<I>{s[0],s[1],s[2],3} && a.data.size()==3*count(s) &&
          std::all_of(a.data.begin(),a.data.end(),finite),"invalid vector array");
}
Vec vector_at(const Array& a,I i) {
    return {a.data[3*i],a.data[3*i+1],a.data[3*i+2]};
}
Array zeros(Shape s,bool vector=false) {
    Array out{{s.begin(),s.end()},Values(count(s)*(vector?3:1))};
    if (vector) out.shape.push_back(3);
    return out;
}
Shape point(I i,Shape s) {return {i/s[2]/s[1],i/s[2]%s[1],i%s[2]};}
I flat(Shape p,Shape s) {return (p[0]*s[1]+p[1])*s[2]+p[2];}

// Visit all eight corners, including zero-weight corners for support tests.
// A singleton dimension repeats its only sample.
template<class F>
bool corners(Vec p,Shape s,F visit) {
    Shape base{};
    for (I d=0;d<3;++d) {
        if (!(p[d]>=0 && p[d]<=double(s[d]-1))) return false;
        base[d]=std::min(I(p[d]),s[d]>1?s[d]-2:0);
        p[d]-=base[d];
    }
    for (I j=0;j<8;++j) {
        auto q=base;
        double w=1;
        for (I d=0;d<3;++d) {
            if (j&(4>>d)) {
                if (s[d]>1) ++q[d];
                w*=p[d];
            } else w*=1-p[d];
        }
        visit(flat(q,s),w);
    }
    return true;
}
} // namespace

std::vector<std::vector<Vec>> streamlines(const Array& presence,const Array& tangents,
        const Array& support,std::span<const Vec> seeds,const Geometry& grid,
        double threshold,I max_steps) {
    const auto shape=scalar(presence);
    geometry(grid);
    mask(support,shape);
    vectors(tangents,shape);
    check(threshold>=0 && threshold<=1 && max_steps && max_steps<=1U<<20 &&
          std::all_of(presence.data.begin(),presence.data.end(),[](double x){return x>=0 && x<=1;}),
          "invalid streamline inputs");
    std::vector<std::vector<Vec>> out;
    for (Vec seed:seeds) {
        check(valid(seed),"invalid seed");
        std::vector<Vec> curve;
        for (int sign:{-1,1}) {
            Vec p=seed,previous{};
            for (I i=0;i<max_steps;++i) {
                Vec t{};
                double prob=0;
                if (!corners(p,shape,[&](I node,double w) {
                    prob+=presence.data[node]*w;
                    for (I d=0;d<3;++d) t[d]+=tangents.data[3*node+2-d]*w;
                }) || prob<threshold) break;
                Shape nearest{};
                for (I d=0;d<3;++d) nearest[d]=std::min(shape[d]-1,I(p[d]+.5));
                if (!support.data[flat(nearest,shape)]) break;
                for (I d=0;d<3;++d) t[d]/=grid.spacing[2-d];
                auto length=norm(t);
                check(finite(length),"streamline direction overflow");
                if (length<1e-6) break;
                if (i ? dot(t,previous)<0 : sign<0) length=-length;
                for (auto& c:t) c/=length;
                if (i && dot(t,previous)<.5) break;
                Vec xyz;
                for (I d=0;d<3;++d) {
                    xyz[2-d]=grid.origin[2-d]+grid.spacing[2-d]*p[d];
                    p[d]+=.75*t[d];
                }
                check(valid(xyz),"streamline coordinate overflow");
                curve.push_back(xyz);
                previous=t;
            }
            if (sign<0 && !curve.empty()) {
                std::reverse(curve.begin(),curve.end());
                curve.pop_back();
            }
        }
        if (curve.size()>=4) out.push_back(std::move(curve));
    }
    return out;
}

namespace {
// Half-sample symmetric extension and the four-sigma support of the
// historical separable filter. Correlate the positive derivative taps.
Values gaussian(Values input,Shape s,int sigma,int derivative=-1) {
    const int radius=4*sigma;
    Values kernel(2*radius+1),output(input.size());
    for (int i=-radius;i<=radius;++i) kernel[i+radius]=std::exp(-.5*i*i/(sigma*sigma));
    const auto total=std::accumulate(kernel.begin(),kernel.end(),0.);
    I stride=input.size();
    for (int d=0;d<3;++d) {
        stride/=s[d];
        std::fill(output.begin(),output.end(),0.);
        for (int i=-radius;i<=radius;++i) {
            const float w=float(kernel[i+radius]/total*(d==derivative ? double(i)/(sigma*sigma) : 1.));
            const auto width=std::int64_t(s[d]);
            for (I base=0;base<input.size();base+=s[d]*stride)
                for (I k=0;k<s[d];++k) {
                    auto index=(std::int64_t(k)+i)%(2*width);
                    if (index<0) index+=2*width;
                    if (index>=width) index=2*width-1-index;
                    const I left=base+k*stride,right=base+I(index)*stride;
                    for (I j=0;j<stride;++j)
                        output[left+j]=float(output[left+j]+input[right+j]*w);
                }
        }
        input.swap(output);
    }
    return input;
}

// Return the principal director of a coherent PSD tensor in index order.
Vec director(double a,double b,double c,double d,double e,double f) {
    const auto scale=a+d+f;
    if (!(scale>0)) return {};
    a/=scale; b/=scale; c/=scale; d/=scale; e/=scale; f/=scale;
    const double q=(a+d+f)/3;
    const double x=a-q,y=d-q,z=f-q;
    const double p=std::sqrt((x*x+y*y+z*z+2*(b*b+c*c+e*e))/6);
    if (p<1e-15) return {};
    const double det=x*y*z+2*b*c*e-x*e*e-y*c*c-z*b*b;
    const double angle=std::acos(std::clamp(det/(2*p*p*p),-1.,1.))/3;
    const double upper=q+2*p*std::cos(angle);
    const double lower=q+2*p*std::cos(angle+2*std::numbers::pi/3);
    const double middle=3*q-upper-lower;
    if ((upper-middle)*scale<=.3*std::max(upper*scale,1e-12)) return {};
    const Vec r{a-upper,b,c},s{b,d-upper,e},t{c,e,f-upper};
    Vec v=cross(r,s);
    for (auto w:{cross(r,t),cross(s,t)}) if (dot(w,w)>dot(v,v)) v=w;
    const double length=norm(v);
    if (!length) return {};
    for (auto& value:v) value/=length;
    return v;
}
} // namespace

CountedDensity density_normals(const Array& cosine,I halo) {
    const Shape s=scalar(cosine);
    Shape extent{};
    for (I d=0;d<3;++d) {
        check(halo<=(s[d]-1)/2,"empty counted-density core");
        extent[d]=s[d]-2*halo;
    }
    const auto n=cosine.data.size();
    Values material(n);
    for (I i=0;i<n;++i) {
        auto x=cosine.data[i];
        check(x>=0 && x<=255 && std::trunc(x)==x,"expected byte-valued cosine");
        material[i]=x>127;
    }
    std::vector<Vec> normals(n);
    Values coherent(n),crossings(n);
    {
        std::array<Values,3> gradient;
        for (int d=0;d<3;++d) gradient[d]=gaussian(material,s,1,d);
        std::array<Values,6> tensor;
        I axis=0;
        for (I u=0;u<3;++u) for (I v=u;v<3;++v) {
            Values product(n);
            for (I i=0;i<n;++i) product[i]=float(gradient[u][i]*gradient[v][i]);
            tensor[axis++]=gaussian(std::move(product),s,2);
        }
        const auto near=gaussian(material,s,2);
        for (I i=0;i<n;++i) if (near[i]>.02) {
            normals[i]=director(tensor[0][i],tensor[1][i],tensor[2][i],
                                tensor[3][i],tensor[4][i],tensor[5][i]);
            coherent[i]=norm(normals[i])>0;
        }
    }
    for (I i=0;i<n;++i) if (coherent[i]) {
        auto center=point(i,s);
        for (double sign:{-1.,1.}) {
            Vec p;
            for (I d=0;d<3;++d)
                p[d]=std::clamp(center[d]+sign*normals[i][d],0.,double(s[d]-1));
            double sample=0;
            corners(p,s,[&](I j,double w){sample+=w*material[j];});
            crossings[i]+=.25*std::abs(material[i]-sample);
        }
    }
    auto density=gaussian(std::move(crossings),s,6);
    auto weight=gaussian(std::move(coherent),s,6);
    CountedDensity out{zeros(extent),zeros(extent,true),zeros(extent)};
    out.support.dtype="|b1";
    for (I j=0;j<out.support.data.size();++j) {
        auto p=point(j,extent);
        for (auto& a:p) a+=halo;
        auto i=flat(p,s);
        if (weight[i]<=.2) continue;
        out.support.data[j]=1;
        out.density.data[j]=density[i];
        for (I d=0;d<3;++d) out.normals.data[3*j+d]=normals[i][2-d];
    }
    return out;
}

std::array<Array,3> encode_density(const CountedDensity& maps,unsigned scaledown,
                                  double encode_scale,double factor) {
    const auto shape=scalar(maps.density);
    mask(maps.support,shape);
    vectors(maps.normals,shape);
    check(scaledown<=63 && positive(encode_scale) && positive(factor),"invalid density encoding");
    const auto scale=encode_scale/std::ldexp(factor,int(scaledown));
    check(positive(scale),"invalid density scale");
    std::array<Array,3> out{zeros(shape),zeros(shape),zeros(shape)};
    for (auto& a:out) a.dtype="|u1";
    for (I i=0;i<maps.density.data.size();++i) {
        const double x=maps.density.data[i];
        check(finite(x) && x>=0,"invalid density");
        if (!maps.support.data[i]) continue;
        out[0].data[i]=std::clamp(std::nearbyint(x*scale),1.,255.);
        auto normal=vector_at(maps.normals,i);
        for (I k=0;k<2;++k)
            out[k+1].data[i]=std::clamp(std::nearbyint(normal[k]*(normal[2]<0?-127:127)+128),0.,255.);
    }
    return out;
}

PriorGrid prepare_prior(const Array& prior,const Array& observed,const Geometry& source,
        const Array& fallback,const Array& support,const Geometry& destination,
        I chunk,std::span<const Shape> order) {
    geometry(source);
    geometry(destination);
    const auto s=scalar(prior),t=scalar(fallback);
    mask(observed,s);
    mask(support,t);
    check(chunk && std::all_of(fallback.data.begin(),fallback.data.end(),finite),
          "invalid prior initialization");
    Shape chunks{};
    for (I d=0;d<3;++d) chunks[d]=1+(t[d]-1)/chunk;
    const I total=count(chunks);
    check(order.empty() || order.size()==total,"incomplete chunk order");
    auto sample=[&](Vec xyz,bool stored) {
        Vec p;
        for (I d=0;d<3;++d) p[2-d]=(xyz[d]-source.origin[d])/source.spacing[d];
        bool ok=true;
        double value=0;
        if (!corners(p,s,[&](I j,double w){
            ok&=(stored || observed.data[j]) && finite(prior.data[j]);
            value+=w*prior.data[j];
        }) || !ok || !finite(value)) return std::numeric_limits<double>::quiet_NaN();
        return value;
    };
    PriorGrid result{zeros(t),zeros(t),zeros(t,true),zeros(t),fallback,zeros(t),{},{}};
    result.initial.dtype="<f8";
    result.valid.dtype=result.defined.dtype="|b1";
    std::vector<bool> visited(total);
    bool anchored=false;
    for (I rank=0;rank<total;++rank) {
        auto key=order.empty()?point(rank,chunks):order[rank];
        Shape lo{},extent{};
        for (I d=0;d<3;++d) {
            check(key[d]<chunks[d],"invalid prior chunk");
            lo[d]=key[d]*chunk;
            extent[d]=std::min(chunk,t[d]-lo[d]);
        }
        auto id=flat(key,chunks);
        check(!visited[id],"repeated prior chunk");
        visited[id]=true;
        auto at=[&](I k) {
            auto p=point(k,extent);
            for (I d=0;d<3;++d) p[d]+=lo[d];
            return flat(p,t);
        };
        const auto n=count(extent);
        bool owned=false;
        Values offsets;
        for (I k=0;k<n;++k) {
            auto i=at(k);
            owned|=support.data[i]!=0;
            auto p=point(i,t);
            Vec xyz;
            for (I d=0;d<3;++d)
                xyz[d]=destination.origin[d]+destination.spacing[d]*p[2-d];
            check(valid(xyz),"prior coordinate overflow");
            const auto value=sample(xyz,false);
            result.sampled.data[i]=value;
            if (finite(value)) {
                result.valid.data[i]=1;
                offsets.push_back(value-fallback.data[i]);
                check(finite(offsets.back()),"prior offset overflow");
            }
            Vec gradient;
            for (I d=0;d<3;++d) {
                auto a=xyz,b=xyz;
                a[d]-=source.spacing[d];
                b[d]+=source.spacing[d];
                gradient[d]=.5*(sample(b,true)-sample(a,true))/source.spacing[d];
            }
            if (valid(gradient)) {
                result.defined.data[i]=1;
                std::copy(gradient.begin(),gradient.end(),result.gradient.data.begin()+3*i);
            }
        }
        if (owned) result.owned.push_back(key);
        double shift=0;
        if (!offsets.empty()) {
            std::sort(offsets.begin(),offsets.end());
            shift=std::midpoint(offsets[(offsets.size()-1)/2],offsets[offsets.size()/2]);
        }
        for (I k=0;k<n;++k) {
            const auto i=at(k);
            auto start=result.valid.data[i] ? result.sampled.data[i] : fallback.data[i]+shift;
            check(finite(start),"prior initialization overflow");
            result.initial.data[i]=start;
            result.fixed.data[i]=owned ? std::numeric_limits<double>::quiet_NaN() : start;
            if (owned && !anchored && result.valid.data[i]) {
                result.anchor=point(i,t);
                result.fixed.data[i]=start;
                anchored=true;
            }
        }
    }
    check(anchored,"no supported prior anchor in owned chunks");
    return result;
}

Array sheet_inconsistent(const Array& normals,const Array& density,const Array& along,
        const Array& candidates,const Array& gradient,const Array& defined,Vec spacing,
        double max_disagreement,I min_probes) {
    geometry(Geometry{{},spacing});
    const auto shape=scalar(density),grown=scalar(defined);
    check(scalar(along)==shape && max_disagreement>=0 && max_disagreement<=1 &&
          min_probes<=16,"invalid orientation settings");
    mask(candidates,shape);
    mask(defined,grown);
    vectors(normals,shape);
    vectors(gradient,grown);
    Shape margin{};
    const double base=std::accumulate(spacing.begin(),spacing.end(),0.)/3;
    for (I d=0;d<3;++d) {
        auto m=std::ceil(6*base/spacing[2-d]-1e-9);
        check(m>=0 && m<=double(grown[d])/2 && grown[d]-2*I(m)==shape[d],
              "wrong prior gradient margin");
        margin[d]=I(m);
    }
    Array out=zeros(shape);
    out.dtype="|b1";
    for (I i=0;i<out.data.size();++i) {
        const auto rho=density.data[i],direction=along.data[i];
        check(finite(rho) && rho>=0 && finite(direction),"invalid orientation samples");
        if (!candidates.data[i]) continue;
        auto normal=vector_at(normals,i),unit=normal;
        const auto mag=norm(unit);
        check(positive(mag),"zero candidate director");
        for (auto& v:unit) v/=mag;
        I axis=0;
        for (I d=1;d<3;++d) if (std::abs(unit[d])<std::abs(unit[axis])) axis=d;
        Vec basis{};
        basis[axis]=1;
        auto u=cross(unit,basis);
        const auto length=norm(u);
        for (auto& v:u) v/=length;
        const auto v=cross(unit,u);
        I counted=0,against=0;
        for (double radius:{3*base,6*base}) for (I k=0;k<8;++k) {
            const auto angle=k*std::numbers::pi/4;
            auto p=point(i,shape);
            for (I d=0;d<3;++d) {
                const double step=std::nearbyint(radius*(std::cos(angle)*u[d]+std::sin(angle)*v[d])/spacing[d]);
                check(std::abs(step)<=margin[2-d],"probe outside margin");
                p[2-d]=I(double(p[2-d]+margin[2-d])+step);
            }
            const auto j=flat(p,grown);
            if (!defined.data[j]) continue;
            auto g=vector_at(gradient,j);
            auto size=norm(g);
            const auto sign=dot(normal,g)/std::max(size,1e-300);
            check(finite(sign) && finite(size),"probe magnitude overflow");
            if (size>=.3*rho && std::abs(sign)>.15) {
                ++counted;
                against+=(sign>0)!=(direction>0);
            }
        }
        out.data[i]=counted>=min_probes && against>max_disagreement*counted;
    }
    return out;
}

namespace {
Vec xyz(const Json& value) {
    auto& a=value.array();
    check(a.size()==3,"expected XYZ triple");
    Vec v{a[0].number(),a[1].number(),a[2].number()};
    check(valid(v),"invalid XYZ triple");
    return v;
}
bool same(const Json& a,const Json& b) {
    if (a.is_number() && b.is_number() && std::abs(a.number())<0x1p53)
        return a.number()==b.number();
    if (a.is_object() && b.is_object()) {
        if (a.object().size()!=b.object().size()) return false;
        for (auto& [name,v]:a.object()) if (!b.has(name) || !same(v,b.at(name))) return false;
        return true;
    }
    if (a.is_array() && b.is_array())
        return std::equal(a.array().begin(),a.array().end(),b.array().begin(),b.array().end(),same);
    return a.dump()==b.dump();
}
} // namespace

CorrectionSamples sample_correction(const Path& directory,std::span<const Vec> points,
                                   const Json::Object& expected,bool allow_no_gain) {
    CorrectionSamples result;
    auto& manifest=result.manifest;
    const auto file=directory/"CORRECTION.json";
    const auto fingerprint=file_hash(file);
    manifest=read_json(file);
    check(manifest.at("schema").str()=="winding-field-correction-v1","unknown correction schema");
    auto content=manifest.object();
    content.erase("sha256");
    check(wf::sha256(Json(std::move(content)).dump())==manifest.at("sha256").str(),
          "invalid correction fingerprint");
    const auto& status=manifest.at("status").str();
    check(status=="GAIN" || (status=="NO_GAIN" && allow_no_gain),"unaccepted correction");
    const auto& bound=manifest.at("binding");
    check(bound.is_object(),"invalid correction binding");
    for (auto& [name,value]:expected) {
        Json want=value;
        if (name=="field") {
            auto data=value.object();
            data.erase("path");
            if (value.has("mask"))
                data["mask"]=Json(Json::Object{{"sha256",value.at("mask").at("sha256")}});
            want=Json(std::move(data));
        }
        check(bound.has(name) && same(bound.at(name),want),"mismatched correction binding");
    }
    if (manifest.has("corrected_sha256"))
        check(manifest.at("corrected_sha256").str()==file_hash(directory/"corrected.npy"),
              "corrected field checksum mismatch");
    const auto& model=manifest.at("model");
    const auto& kind=model.at("kind").str();
    check(std::all_of(points.begin(),points.end(),valid),"invalid correction point");
    if (kind=="affine") {
        const auto& box=model.at("support_box").array();
        check(model.object().size()==4 && box.size()==2,"invalid affine correction");
        auto a=xyz(box[0]),b=xyz(box[1]),ref=xyz(model.at("reference")),g=xyz(model.at("gradient"));
        for (I d=0;d<3;++d) check(a[d]<=b[d],"inverted affine box");
        for (Vec p:points) {
            bool inside=true;
            for (I d=0;d<3;++d) {
                inside&=p[d]>=a[d] && p[d]<=b[d];
                p[d]=std::clamp(p[d],a[d],b[d])-ref[d];
            }
            result.values.push_back(dot(g,p));
            result.supported.push_back(inside);
        }
    } else {
        check(kind=="lattice" && model.object().size()==5,"invalid lattice correction");
        auto origin=xyz(model.at("origin"));
        auto pitch=model.at("spacing").number();
        const auto& axes=model.at("shape_xyz").array();
        const auto& arrays=model.at("arrays");
        check(positive(pitch) && axes.size()==3 && arrays.object().size()==2,"invalid correction grid");
        // Lattice arrays store XYZ axes, unlike the ZYX field buffers.
        Shape shape{};
        for (I d=0;d<3;++d) {
            shape[d]=axes[d].size_value();
            check(shape[d]>=2,"degenerate correction grid");
        }
        auto load=[&](const std::string& key,const std::string& type) {
            const auto& spec=arrays.at(key);
            const auto path=directory/(key+".npy");
            const auto& hash=spec.at("sha256").str();
            check(spec.at("file").str()==key+".npy" && !std::filesystem::is_symlink(path) &&
                  std::filesystem::file_size(path)==spec.at("bytes").size_value() &&
                  hash==file_hash(path),"invalid correction payload");
            auto a=load_array(path);
            check(scalar(a)==shape && a.dtype==type &&
                  same(spec.at("shape"),model.at("shape_xyz")) &&
                  spec.at("dtype").str()==type &&
                  hash==file_hash(path),"correction descriptor mismatch");
            return a;
        };
        auto c=load("c","<f8"),support=load("support","|b1");
        mask(support,shape);
        check(std::all_of(c.data.begin(),c.data.end(),finite) &&
              std::find(support.data.begin(),support.data.end(),1.)!=support.data.end(),
              "invalid correction lattice");
        for (Vec p:points) {
            bool ok=true;
            for (I d=0;d<3;++d) {
                auto u=(p[d]-origin[d])/pitch;
                ok&=u>=0 && u<=shape[d]-1;
                p[d]=std::clamp(u,0.,double(shape[d]-1));
            }
            double value=0;
            corners(p,shape,[&](I j,double w){
                ok&=support.data[j]!=0;
                value+=c.data[j]*w;
            });
            result.values.push_back(value);
            result.supported.push_back(ok);
        }
    }
    check(fingerprint==file_hash(file),"correction manifest changed");
    check(std::all_of(result.values.begin(),result.values.end(),finite),"correction overflow");
    return result;
}

Array lasagna_raw(Shape shape,Shape lo,Shape hi,I factor,const std::function<Array(Shape)>& core) {
    check(core && factor && !(factor&(factor-1)) && factor<=(1U<<30),"invalid Lasagna factor");
    Shape size{};
    for (I d=0;d<3;++d) {
        check(shape[d]>=2 && shape[d]<=INT32_MAX && lo[d]<hi[d] &&
              hi[d]<=1+(shape[d]-1)/factor,"invalid Lasagna crop");
        size[d]=hi[d]-lo[d];
    }
    const auto n=count(size);
    check(n<=Values().max_size()/8,"excessive Lasagna window");
    if (factor==1) {
        Array out{{8,size[0],size[1],size[2]},Values(8*n),"<f4"};
        std::array<std::vector<I>,3> starts;
        for (I d=0;d<3;++d) {
            const I last=shape[d]>32 ? shape[d]-32 : 0;
            for (I i=lo[d]/32*32;i<last && i<hi[d];i+=32) starts[d].push_back(i);
            if (last<hi[d] && last+32>lo[d]) starts[d].push_back(last);
        }
        std::vector<unsigned> weights(n);
        for (I z:starts[0]) for (I y:starts[1]) for (I x:starts[2]) {
            auto block=core({z,y,x});
            check(block.shape==std::vector<I>{8,32,32,32} && block.data.size()==8*32768,
                  "invalid Lasagna core");
            for (I a=std::max(z,lo[0]);a<std::min(z+32,hi[0]);++a)
                for (I b=std::max(y,lo[1]);b<std::min(y+32,hi[1]);++b)
                    for (I c=std::max(x,lo[2]);c<std::min(x+32,hi[2]);++c) {
                        auto i=flat({a-lo[0],b-lo[1],c-lo[2]},size);
                        auto j=flat({a-z,b-y,c-x},{32,32,32});
                        ++weights[i];
                        for (I k=0;k<8;++k)
                            out.data[k*n+i]=float(out.data[k*n+i]+float(block.data[k*32768+j]));
                    }
        }
        for (I i=0;i<out.data.size();++i) {
            check(weights[i%n] && finite(out.data[i]),"missing or invalid Lasagna output");
            out.data[i]=float(out.data[i]/weights[i%n]);
        }
        return out;
    }
    // Reflect about the outermost sample, with a two-node halo on each
    // side. Compute only the parent box needed by this crop.
    Shape parent{},lower{},upper{};
    auto mirror=[&](I d,I index,int offset) {
        const std::int64_t last=(shape[d]-1)/(factor/2);
        if (!last) return I{};
        auto p=(2*std::int64_t(index)+offset)%(2*last);
        if (p<0) p+=2*last;
        return I(std::min(p,2*last-p));
    };
    for (I d=0;d<3;++d) {
        lower[d]=shape[d];
        for (I i=lo[d];i<hi[d];++i) for (int j=-2;j<=2;++j) {
            auto p=mirror(d,i,j);
            lower[d]=std::min(lower[d],p);
            upper[d]=std::max(upper[d],p+1);
        }
        parent[d]=upper[d]-lower[d];
    }
    auto buffer=lasagna_raw(shape,lower,upper,factor/2,core).data;
    constexpr int taps[]{1,4,6,4,1};
    for (I d=0;d<3;++d) {
        auto dest=parent;
        dest[d]=size[d];
        const auto a=count(parent),b=count(dest);
        Values next(8*b);
        for (I i=0;i<b;++i) {
            auto p=point(i,dest);
            const auto at=p[d]+lo[d];
            for (int j=-2;j<=2;++j) {
                p[d]=mirror(d,at,j)-lower[d];
                auto source=flat(p,parent);
                for (I k=0;k<8;++k) next[k*b+i]+=taps[j+2]*buffer[k*a+source]/16;
            }
        }
        for (auto& x:next) x=float(x);
        parent=dest;
        buffer.swap(next);
    }
    return {{8,size[0],size[1],size[2]},std::move(buffer),"<f4"};
}
} // namespace wf::flow
