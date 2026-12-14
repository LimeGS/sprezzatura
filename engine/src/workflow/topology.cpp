#include "wf/topology.hpp"
#include "wf/arrays.hpp"
#include "wf/grid.hpp"
#include "wf/pipeline.hpp"
#include "wf/sampling.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace wf::flow::topology {
namespace {
using Index=std::size_t;
void require(bool ok,const char* what) {
    if (!ok) throw std::invalid_argument(what);
}
bool positive(double x) { return std::isfinite(x) && x>0; }
bool finite(Vec v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }
double norm(Vec v) { return std::hypot(v[0],v[1],v[2]); }
double dot(Vec a,Vec b) { return std::inner_product(a.begin(),a.end(),b.begin(),0.); }
void mask(Mask m,Index n) {
    require(m.empty() || (m.size()==n && std::all_of(m.begin(),m.end(),[](auto x){return x<=1;})),
            "expected matching boolean support");
}
Index volume(Shape shape) {
    Index size=1;
    for (auto d:shape) {
        require(d && d<=INT64_MAX/size,"invalid topology shape");
        size*=d;
    }
    return size;
}
Shape validate(const Array& p,const Array& n,Vec spacing,Mask support) {
    require(p.shape.size()==3,"expected ZYX probability");
    Shape shape{p.shape[0],p.shape[1],p.shape[2]};
    const auto size=volume(shape);
    auto dims=p.shape;
    dims.push_back(3);
    require(p.data.size()==size && n.shape==dims && size<=SIZE_MAX/3 && n.data.size()==3*size &&
            std::all_of(p.data.begin(),p.data.end(),[](double x){return x>=0 && x<=1;}) &&
            std::all_of(n.data.begin(),n.data.end(),[](double x){return std::isfinite(x);}) &&
            std::all_of(spacing.begin(),spacing.end(),positive),"invalid topology observations");
    mask(support,size);
    return shape;
}
Vec director(const Array& n,Index i) {
    return {n.data[3*i],n.data[3*i+1],n.data[3*i+2]};
}
Shape unravel(Shape s,Index i) { return {i/s[2]/s[1],i/s[2]%s[1],i%s[2]}; }
Index flat(Shape s,Shape a) { return (a[0]*s[1]+a[1])*s[2]+a[2]; }

template<class Callback> void neighbours(Shape s,Shape a,Callback fn) {
    for (Index z=a[0]?a[0]-1:0;z<std::min(s[0],a[0]+2);++z)
        for (Index y=a[1]?a[1]-1:0;y<std::min(s[1],a[1]+2);++y)
            for (Index x=a[2]?a[2]-1:0;x<std::min(s[2],a[2]+2);++x)
                fn(Shape{z,y,x});
}

// At a neighbouring edge midpoint each differing axis contributes a factor 1/2.
double midpoint(const Array& p,Shape s,Shape a,Shape b) {
    Shape low{},high{};
    double weight=1;
    for (Index k=0;k<3;++k) {
        low[k]=std::min(a[k],b[k]);
        high[k]=std::max(a[k],b[k]);
        if (a[k]!=b[k]) weight*=.5;
    }
    double sum=0;
    for (Index z=low[0];z<=high[0];++z)
        for (Index y=low[1];y<=high[1];++y)
            for (Index x=low[2];x<=high[2];++x)
                sum+=p.data[flat(s,{z,y,x})]*weight;
    return sum;
}
} // namespace

std::vector<Label> chart_domains(Shape shape,std::span<const Label> labels,Mask observed) {
    const auto size=volume(shape);
    require(labels.size()==size,"invalid chart label count");
    mask(observed,size);
    std::vector<Label> result(labels.begin(),labels.end());
    for (Index i=0;i<size;++i) {
        if (!observed.empty() && !observed[i]) { result[i]=-1; continue; }
        if (labels[i]>=0) continue;
        Label claim=-1;
        bool conflict=false;
        neighbours(shape,unravel(shape,i),[&](Shape pos){
            const auto j=flat(shape,pos);
            if (labels[j]<0 || (!observed.empty() && !observed[j])) return;
            if (claim>=0 && claim!=labels[j]) conflict=true;
            claim=labels[j];
        });
        if (!conflict && claim>=0) result[i]=claim;
    }
    return result;
}

Charts geometry_charts(const Array& p,const Array& n,Vec spacing,Mask support,double patch) {
    const auto shape=validate(p,n,spacing,support);
    require(positive(patch),"invalid topology patch size");
    Charts out;
    out.patch_size_mm=patch;
    const auto size=p.data.size();
    std::vector<Label> parent(size,-1);
    std::vector<Vec> normals(size);
    for (Index i=0;i<size;++i) if (p.data[i]>=.8) {
        ++out.material_nodes;
        const auto d=director(n,i);
        const auto length=norm(d);
        require(std::isfinite(length),"director magnitude overflow");
        if ((!support.empty() && !support[i]) || length<=1e-6) continue;
        parent[i]=static_cast<Label>(i);
        ++out.eligible_nodes;
        for (Index k=0;k<3;++k) normals[i][k]=d[k]/length;
    }
    out.unresolved_material_nodes=out.material_nodes-out.eligible_nodes;
    auto root=[&](Label i) {
        while (parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; }
        return i;
    };
    for (Index i=0;i<size;++i) if (parent[i]>=0) {
        const auto a=unravel(shape,i);
        neighbours(shape,a,[&](Shape b){
            const auto j=flat(shape,b);
            if (j<=i || parent[j]<0) return;
            ++out.cut_edges;
            Vec direction{};
            for (Index k=0;k<3;++k) {
                const double x=a[2-k],y=b[2-k];
                const double u=x*spacing[k]/patch,v=y*spacing[k]/patch;
                require(std::isfinite(u) && std::isfinite(v),"invalid topology patch coordinates");
                if (std::floor(u)!=std::floor(v)) return;
                direction[k]=(y-x)*spacing[k];
            }
            const auto distance=norm(direction);
            require(positive(distance),"invalid topology separation");
            for (auto& x:direction) x/=distance;
            if (std::abs(dot(normals[i],direction))>.26 || std::abs(dot(normals[j],direction))>.26 ||
                std::abs(dot(normals[i],normals[j]))<.8 || midpoint(p,shape,a,b)<.8) return;
            --out.cut_edges;
            ++out.candidate_edges;
            const auto u=root(i),v=root(j);
            parent[std::max(u,v)]=std::min(u,v);
        });
    }
    // Number components by their first C-order node, as in the historical graph.
    std::vector<Label> labels(size,-1);
    for (Index i=0;i<size;++i) if (parent[i]>=0) {
        const Index rep=root(i);
        if (rep==i) labels[i]=static_cast<Label>(out.chart_count++);
        else labels[i]=labels[rep];
    }
    out.domains=chart_domains(shape,labels,support);
    for (auto v:out.domains) out.interpolation_domain_nodes+=v>=0;
    out.interpolation_halo_nodes=out.interpolation_domain_nodes-out.eligible_nodes;
    return out;
}

std::vector<Pair> split_segments(std::span<const Vec> points,Mask valid,
                                 std::span<const Label> charts,Mask breaks) {
    const auto n=points.size();
    mask(valid,n);
    mask(breaks,n);
    require(charts.empty() || charts.size()==n,"bad segment metadata");
    std::vector<Pair> out;
    Index start=n;
    auto close=[&](Index i) {
        if (start<i && i-start>=2) out.push_back({start,i});
        start=n;
    };
    for (Index i=0;i<n;++i) {
        const bool good=finite(points[i]) && (valid.empty() || valid[i]) && (charts.empty() || charts[i]>=0);
        if (!good || (i && ((!breaks.empty() && breaks[i]) ||
                           (!charts.empty() && charts[i]!=charts[i-1])))) close(i);
        if (good && start==n) start=i;
    }
    close(n);
    return out;
}

Samples sample_segment(std::span<const Vec> points,double voxel,double pitch) {
    require(points.size()>=2 && positive(voxel) && positive(pitch) &&
            std::all_of(points.begin(),points.end(),finite),"invalid segment sampling");
    std::vector<double> arc(points.size());
    for (Index i=1;i<points.size();++i) {
        Vec delta{};
        for (Index k=0;k<3;++k) delta[k]=points[i][k]-points[i-1][k];
        arc[i]=arc[i-1]+voxel*norm(delta);
    }
    const double steps=std::ceil(arc.back()/pitch);
    require(positive(steps) && steps<0x1p53,"degenerate or excessive segment");
    const auto n=static_cast<Index>(steps);
    Samples out;
    out.points.resize(n+1);
    out.weights_mm.resize(n+1);
    Index j=1;
    double previous=0;
    for (Index i=0;i<=n;++i) {
        const auto s=i==n?arc.back():i*(arc.back()/steps);
        while (j<arc.size() && arc[j]<=s) ++j;
        if (j==arc.size()) out.points[i]=points.back();
        else for (Index k=0;k<3;++k) out.points[i][k]=std::lerp(points[j-1][k],points[j][k],
                                                                (s-arc[j-1])/(arc[j]-arc[j-1]));
        if (i) {
            out.weights_mm[i-1]+=(s-previous)*.5;
            out.weights_mm[i]=(s-previous)*.5;
        }
        previous=s;
    }
    return out;
}

std::map<Label,double> chart_offsets(std::span<const Transition> transitions,double tolerance) {
    require(tolerance>=0 && std::isfinite(tolerance),"invalid chart tolerance");
    std::map<Label,std::vector<std::pair<Label,double>>> edges;
    for (auto [a,b,d]:transitions) {
        require(std::isfinite(d),"bad chart transition");
        edges[a].emplace_back(b,d);
        edges[b].emplace_back(a,-d);
    }
    std::map<Label,double> offsets;
    for (const auto& [start,unused]:edges) {
        if (!offsets.emplace(start,0.).second) continue;
        std::vector<Label> queue{start};
        for (Index i=0;i<queue.size();++i) {
            const Label a=queue[i];
            for (auto [b,d]:edges.at(a)) {
                const double x=offsets.at(a)+d;
                require(std::isfinite(x),"chart offset overflow");
                auto [it,added]=offsets.emplace(b,x);
                if (added) queue.push_back(b);
                else require(std::abs(it->second-x)<=tolerance,"contradictory chart transition cycle");
            }
        }
    }
    return offsets;
}

namespace {
// Minimum up to the nearest strictly taller sample in each direction.
// Equal-height summits share the full prominence search interval.
std::vector<double> baseline(std::span<const double> p,bool reverse) {
    std::vector<double> floor(p.size());
    std::vector<Index> stack;
    for (Index j=0;j<p.size();++j) {
        const Index i=reverse?p.size()-1-j:j;
        floor[i]=p[i];
        while (!stack.empty() && p[stack.back()]<=p[i]) {
            floor[i]=std::min(floor[i],floor[stack.back()]);
            stack.pop_back();
        }
        stack.push_back(i);
    }
    return floor;
}

// Reproduce the unsorted PCG64 choice order, including the final shuffle
// on sparse selections. The AFV reader instead sorts its sampled ranks.
void choose(std::vector<Index>& candidates,Index limit,std::uint64_t seed) {
    const auto n=candidates.size();
    if (n<=limit) return;
    Pcg64 rng(seed);
    if (n>10000 && limit>n/50) {
        for (Index i=n;i>n-limit;--i) std::swap(candidates[i-1],candidates[rng.below(i)]);
        candidates.erase(candidates.begin(),candidates.end()-limit);
        return;
    }
    std::unordered_set<Index> used;
    std::vector<Index> result;
    for (Index i=n-limit;i<n;++i) {
        auto index=rng.below(i+1);
        if (!used.insert(index).second) { index=i; used.insert(i); }
        result.push_back(candidates[index]);
    }
    for (Index i=limit;i>1;--i) std::swap(result[i-1],result[rng.below(i)]);
    candidates.swap(result);
}
} // namespace

Profiles profile_relations(std::span<const double> x,std::span<const double> probability,
                           double low,double high) {
    require(x.size()>=3 && x.size()==probability.size() && positive(low) &&
            std::isfinite(high) && high>=low,"invalid profile");
    constexpr double slack=8*std::numeric_limits<double>::epsilon();
    Profiles out;
    std::vector<double> p(x.size(),-1);
    for (Index i=0;i<x.size();++i) {
        require(std::isfinite(x[i]) && (!i || x[i]>x[i-1]),"invalid profile offsets");
        const auto v=probability[i];
        if (!std::isfinite(v)) continue;
        require(v>=-slack && v<=1+slack,"probability outside [0,1]");
        p[i]=std::clamp(v,0.,1.);
        out.roundoff_clipped+=v!=p[i];
    }
    const auto left=baseline(p,false),right=baseline(p,true);
    Index previous=0;
    for (Index i=1;i+1<p.size();++i) {
        if (p[i]<.8 || p[i-1]>=p[i]) continue;
        const auto start=i;
        while (i+1<p.size() && p[i+1]==p[i]) ++i;
        if (i+1==p.size() || p[i+1]>=p[i]) continue;
        const auto peak=start+(i-start)/2;
        if (p[peak]-std::max(left[peak],right[peak])<.3) continue;
        if (previous) {
            const auto gap=x[peak]-x[previous];
            require(std::isfinite(gap),"profile gap overflow");
            Index trough=0;
            bool known=true;
            for (Index k=previous+1;k<peak;++k) {
                if (p[k]<0) known=false;
                else if (p[k]<.2) ++trough;
            }
            if (known && trough>=2 && gap>=low && gap<=high) out.accepted.push_back({previous,peak});
            else out.ambiguous.push_back({{previous,peak},gap});
        }
        previous=peak;
    }
    return out;
}

Inventory build_transversal_inventory(const Array& p,const Array& n,Vec origin,Vec spacing,
        double voxel,const Array* reference,Index limit,std::uint64_t seed,Mask support,
        std::optional<double> step) {
    const auto shape=validate(p,n,spacing,support);
    require(finite(origin) && positive(voxel) && *std::min_element(shape.begin(),shape.end())>=2,
            "invalid transversal grid");
    require(!reference || (reference->shape==p.shape && reference->data.size()==p.data.size()),
            "invalid transversal reference");
    const PhysicalGrid grid{shape,origin,spacing};
    for (Index k=0;k<3;++k) {
        const double last=origin[k]+spacing[k]*(shape[2-k]-1);
        require(std::isfinite(last) && last>origin[k],"unrepresentable transversal grid");
    }
    std::vector<Index> candidates;
    for (Index i=0;i<p.data.size();++i)
        if (p.data[i]>.8 && (support.empty() || support[i])) candidates.push_back(i);
    choose(candidates,limit,seed);
    Inventory out;
    out.sampled_profiles=candidates.size();
    out.seed=seed;
    const auto pitch=step.value_or(*std::min_element(spacing.begin(),spacing.end())*voxel);
    require(positive(pitch),"invalid transversal pitch");
    out.profile_step_mm=pitch;
    const auto length=std::ceil((.3500001+.35)/pitch);
    require(length>=3 && length<=1048576,"transversal needs 3 to 1048576 samples");
    std::vector<double> offsets(static_cast<Index>(length)),values(offsets.size());
    // Match the effective step used by arange from a nonzero starting point.
    for (Index i=0;i<offsets.size();++i) offsets[i]=-.35+i*((-.35+pitch)+.35);
    std::vector<Vec> points(offsets.size());
    auto sample=[&](const Array& field,Vec xyz) {
        constexpr double unknown=std::numeric_limits<double>::quiet_NaN();
        auto stencil=grid.point_stencil(xyz);
        if (!stencil) return unknown;
        double value=0;
        for (auto [index,w]:*stencil) if (w) {
            if (!support.empty() && !support[index]) return unknown;
            value+=field.data[index]*w;
        }
        return value;
    };
    for (Index i:candidates) {
        auto normal=director(n,i);
        const auto magnitude=norm(normal);
        require(std::isfinite(magnitude),"director magnitude overflow");
        if (magnitude<1e-6) continue;
        const auto zyx=unravel(shape,i);
        Vec center{};
        for (Index k=0;k<3;++k) {
            center[k]=origin[k]+zyx[2-k]*spacing[k];
            normal[k]/=magnitude;
        }
        for (Index j=0;j<offsets.size();++j) {
            for (Index k=0;k<3;++k) points[j][k]=center[k]+offsets[j]/voxel*normal[k];
            values[j]=sample(p,points[j]);
        }
        const auto profile=profile_relations(offsets,values);
        out.ambiguous_profiles+=profile.ambiguous.size();
        for (auto [a,b]:profile.accepted) {
            if (!reference) { ++out.unresolved_order; continue; }
            const double u=sample(*reference,points[a]),v=sample(*reference,points[b]);
            if (!std::isfinite(u) || !std::isfinite(v) || std::abs(v-u)<1e-6) {
                ++out.unresolved_order;
                continue;
            }
            out.relations.push_back({points[u<v?a:b],points[u<v?b:a],offsets[b]-offsets[a],i});
        }
    }
    return out;
}
} // namespace wf::flow::topology

namespace wf::flow {
namespace {
using Object=Json::Object;
template<class T> Json number(T value) {
    char buf[64];
    auto [end,ec]=std::to_chars(buf,buf+sizeof buf,value);
    topology::require(ec==std::errc{} && std::isfinite(value),"invalid topology number");
    return Json(Json::Number{std::string(buf,end)});
}
Json triple(Vec a) { return Json(Json::List{number(a[0]),number(a[1]),number(a[2])}); }
Vec xyz(const Json& x) {
    const auto& a=x.array();
    topology::require(a.size()==3,"expected XYZ vector");
    return {a[0].number(),a[1].number(),a[2].number()};
}
} // namespace

std::string field_topology(const Path& config,const Path& output) {
    using namespace topology;
    namespace fs=std::filesystem;
    const auto hash=file_hash(config);
    const auto request=read_json(config);
    require(request.at("schema").str()=="sprezzatura-field-topology-v1","unsupported topology schema");
    for (const auto& [name,value]:request.object())
        require(name=="schema" || name=="probability" || name=="directors" || name=="support" ||
                name=="origin_xyz" || name=="spacing_xyz" || name=="voxel_mm" || name=="reference" ||
                name=="patch_size_mm" || name=="max_profiles" || name=="seed" ||
                name=="profile_step_mm","unknown field-topology option");
    const auto dest=fs::absolute(output);
    require(dest.has_filename() && !fs::exists(fs::symlink_status(dest)),"choose a new topology directory");
    std::map<std::string,Path> paths;
    Object digests;
    auto read=[&](const std::string& name) {
        const auto& path=request.at(name).str();
        require(!path.empty() && path.find('\0')==std::string::npos,"invalid topology input path");
        paths[name]=fs::canonical(config.parent_path()/path);
        if (fs::is_directory(paths[name])) {
            const auto rel=fs::canonical(dest.parent_path()).lexically_relative(paths[name]);
            require(!rel.empty() && *rel.begin()=="..","output inside topology input");
        }
        digests[name]=Json(artifact_hash(paths[name]));
        return load_array(paths[name]);
    };
    const auto p=read("probability"),n=read("directors");
    std::vector<std::uint8_t> support;
    if (request.has("support")) {
        auto a=read("support");
        require(a.shape==p.shape,"incorrect topology support shape");
        for (double v:a.data) {
            require(v==0 || v==1,"nonbinary topology support");
            support.push_back(static_cast<std::uint8_t>(v));
        }
    }
    std::optional<Array> reference;
    if (request.has("reference")) reference=read("reference");
    const auto origin=xyz(request.at("origin_xyz")),spacing=xyz(request.at("spacing_xyz"));
    const auto voxel=request.at("voxel_mm").number();
    Vec h=spacing;
    for (auto& v:h) v*=voxel;
    const auto charts=geometry_charts(p,n,h,support,
        request.has("patch_size_mm")?request.at("patch_size_mm").number():5.);
    std::optional<double> pitch;
    if (request.has("profile_step_mm")) pitch=request.at("profile_step_mm").number();
    const auto profiles=build_transversal_inventory(p,n,origin,spacing,voxel,
        reference?&*reference:nullptr,request.has("max_profiles")?request.at("max_profiles").size_value():2000,
        request.has("seed")?request.at("seed").size_value():20261012,support,pitch);
    transaction::Staging stage(dest.parent_path());
    const auto chart_path=stage.path()/"charts.npy";
    save_array(chart_path,{p.shape,std::vector<double>(charts.domains.begin(),charts.domains.end())},"<i8");
    Json::List rows;
    for (const auto& r:profiles.relations) {
        rows.emplace_back(Object{{"a_xyz",triple(r.a_xyz)},{"b_xyz",triple(r.b_xyz)},
            {"source_profile_node",number(r.source_profile_node)},{"physical_gap_mm",number(r.physical_gap_mm)},
            {"min_difference_sheets",number(r.min_difference_sheets)},{"authority",Json(std::string(r.authority))},
            {"order_authority",Json(std::string(r.order_authority))}});
    }
    Json region(Object{{"chart_count",number(charts.chart_count)},{"material_nodes",number(charts.material_nodes)},
        {"unresolved_material_nodes",number(charts.unresolved_material_nodes)},{"eligible_nodes",number(charts.eligible_nodes)},
        {"interpolation_domain_nodes",number(charts.interpolation_domain_nodes)},
        {"interpolation_halo_nodes",number(charts.interpolation_halo_nodes)},{"candidate_edges",number(charts.candidate_edges)},
        {"cut_edges",number(charts.cut_edges)},{"patch_size_mm",number(charts.patch_size_mm)},
        {"authority",Json(std::string(charts.authority))},
        {"limitation",Json(std::string("Local charts do not establish winding transitions."))}});
    Json inventory(Object{{"sampled_profiles",number(profiles.sampled_profiles)},
        {"ambiguous_profiles",number(profiles.ambiguous_profiles)},{"unresolved_order",number(profiles.unresolved_order)},
        {"seed",number(profiles.seed)},{"profile_step_mm",number(profiles.profile_step_mm)},
        {"scope",Json(std::string(profiles.scope))},{"relations",Json(std::move(rows))},
        {"limitation",Json(std::string("Predicted gaps cannot certify physical layers."))}});
    const auto report=Json(Object{{"schema",Json(std::string("sprezzatura-field-topology-result-v1"))},
        {"config_sha256",Json(hash)},{"inputs_sha256",Json(digests)},{"charts_sha256",Json(file_hash(chart_path))},
        {"charts",std::move(region)},{"transversals",std::move(inventory)},{"physical_acceptance",Json(false)}}).dump();
    transaction::save_json(stage.path()/"TOPOLOGY.json",report);
    require(file_hash(config)==hash,"topology config changed");
    for (const auto& [name,path]:paths)
        require(artifact_hash(path)==digests.at(name).str(),"topology input changed");
    stage.publish(dest);
    return report;
}
} // namespace wf::flow
