#include "wf/arrival.hpp"
#include "wf/arrays.hpp"
#include "wf/grid.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <queue>
#include <set>
#include <sstream>

namespace wf::flow {
namespace {
using transaction::require;
using Id = std::int64_t;
using Index = std::size_t;
using Values = std::vector<double>;
using Dims = std::vector<Index>;

Index volume(const Dims& dims) {
    require(dims.size()==3, "need a ZYX volume");
    Index size=1;
    for (Index d : dims) {
        require(d && d <= std::numeric_limits<std::int32_t>::max()/size, "invalid arrival volume size");
        size*=d;
    }
    return size;
}

void mask(const Array& a, const Dims& shape) {
    require(a.shape==shape && a.data.size()==volume(shape) && a.dtype=="|b1", "expected a boolean ZYX mask");
    for (double v : a.data) require(v==0 || v==1, "invalid mask value");
}

struct Charts {
    std::map<Id,double> offsets;
    std::set<std::pair<Id,Id>> allowed;
    explicit Charts(const Json& transitions) {
        std::map<Id,std::vector<std::pair<Id,double>>> graph;
        for (const auto& row : transitions.array()) {
            const auto& v=row.array();
            require(v.size()==3,"expected [source, destination, offset]");
            const auto a=v[0].integer(), b=v[1].integer();
            const auto delta=v[2].number();
            graph[a].emplace_back(b,delta);
            graph[b].emplace_back(a,-delta);
            allowed.emplace(a,b);
            allowed.emplace(b,a);
        }
        for (const auto& entry : graph) {
            const auto root=entry.first;
            if (!offsets.emplace(root,0).second) continue;
            std::queue<Id> pending;
            pending.push(root);
            while (!pending.empty()) {
                const auto a=pending.front();
                pending.pop();
                for (const auto& [b,d] : graph.at(a)) {
                    const double value=offsets.at(a)+d;
                    require(std::isfinite(value),"chart potential overflow");
                    auto [it,inserted]=offsets.emplace(b,value);
                    if (inserted) pending.push(b);
                    else require(std::abs(it->second-value)<=1e-8,"contradictory chart transition cycle");
                }
            }
        }
    }
};

double dot(Vec a, Vec b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
Vec cross(Vec a, Vec b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
bool by_magnitude(double a,double b) { return std::abs(a)<std::abs(b); }

// One contiguous record per node. Keep byte accounting independent of
// ray struct padding, including the identity of the supported node.
struct Node {
    std::uint64_t id;
    std::array<std::array<std::int32_t,8>,32> nodes;
    std::array<std::array<float,8>,32> weights;
    std::array<double,32> costs, denominators;
    std::array<bool,32> usable;
};
static_assert(sizeof(Node)==2600);

// Preserve the eight-term reduction order of the reference.
using Corners = std::array<double,8>;
double sum8(const Corners& c) {
    return ((c[0]+c[1])+(c[2]+c[3]))+((c[4]+c[5])+(c[6]+c[7]));
}

struct Metric {
    PhysicalGrid grid;
    std::vector<Vec> normals;
    std::vector<Id> labels;
    Values parallel, perpendicular;
    Charts charts;

    void ray(Node& node, Index r, Vec center, Vec delta) const {
        double length=std::sqrt(dot(delta,delta));
        require(length>0 && std::isfinite(length),"invalid ray length");
        Vec unit=delta;
        for (auto& c : unit) c/=length;
        const Id source=labels[node.id];
        double cost=0, self=0;
        for (int step=1;step<=4;++step) {
            auto xyz=center;
            for (Index a=0;a<3;++a) xyz[a]+=0.25*step*delta[a];
            auto sample=grid.point_stencil(xyz);
            if (!sample) return;
            Corners projections{}, tangential{}, normal{};
            for (Index k=0;k<8;++k) {
                const auto [i,w]=(*sample)[k];
                if (!w) continue;
                const auto target=labels[i];
                if (target<0 || (target!=source && !charts.allowed.contains({source,target}))) return;
                const auto p=dot(normals[i],unit);
                projections[k]=w*(p*p);
                tangential[k]=w*parallel[i];
                normal[k]=w*perpendicular[i];
                if (step==4) {
                    if (i==node.id) self=w;
                    else {
                        node.nodes[r][k]=static_cast<std::int32_t>(i);
                        node.weights[r][k]=static_cast<float>(w);
                    }
                }
            }
            const auto projection=std::clamp(sum8(projections),0.,1.);
            const double cp=sum8(tangential), cn=sum8(normal);
            cost+=length/4*std::sqrt(cp*cp*(1-projection)+cn*cn*projection);
        }
        require(cost>0 && std::isfinite(cost),"invalid integrated arrival cost");
        node.usable[r]=self<1-1e-6;
        node.costs[r]=cost;
        node.denominators[r]=1-self;
    }

    void build(Node& node, Index i) const {
        node.id=i;
        const auto& h=grid.spacing;
        const auto [nz,ny,nx]=grid.shape;
        Vec center{(i%nx)*h[0],(i/nx%ny)*h[1],(i/nx/ny)*h[2]};
        const Vec n=normals[i];
        Vec axis{};
        axis[std::min_element(n.begin(),n.end(),by_magnitude)-n.begin()]=1;
        Vec t=cross(n,axis);
        const double norm=std::sqrt(dot(t,t));
        for (auto& c : t) c/=norm;
        const Vec b=cross(n,t);
        const double step=*std::min_element(h.begin(),h.end());
        Index r=0;
        for (int u=-1;u<=1;++u) for (int v=-1;v<=1;++v) for (int w=-1;w<=1;++w) {
            if (!u && !v && !w) continue;
            const double divisor=std::sqrt(u*u+v*v+w*w);
            Vec delta;
            for (Index a=0;a<3;++a) delta[a]=(u*t[a]+v*b[a]+w*n[a])*step/divisor;
            ray(node,r++,center,delta);
        }
        for (Index a=0;a<3;++a) for (int sign : {-1,1}) {
            Vec delta{};
            delta[a]=sign*h[a];
            ray(node,r++,center,delta);
        }
    }
};

double update(const Node& node,const Values& field) {
    double best=field[node.id];
    for (Index r=0;r<32;++r) {
        if (!node.usable[r]) continue;
        Corners terms{};
        for (Index k=0;k<8;++k) {
            const double w=node.weights[r][k];
            if (w) terms[k]=w*field[node.nodes[r][k]];
        }
        best=std::min(best,(sum8(terms)+node.costs[r])/node.denominators[r]);
    }
    return best;
}

struct Inputs {
    Path base, output;
    Array load(const std::string& name) const {
        namespace fs=std::filesystem;
        require(!name.empty() && name.find('\0')==std::string::npos,"invalid arrival input path");
        const auto path=base/name;
        require(!fs::is_symlink(fs::symlink_status(path)),"symbolic link input");
        const auto source=fs::canonical(path);
        const auto relative=output.lexically_relative(source);
        require(!relative.empty() && *relative.begin()=="..","arrival output overlaps input");
        return load_array(source);
    }
};

// Broadcast trailing singleton dimensions of a cost array to the seed grid.
Values costs(const Json& cfg,const Inputs& inputs,const std::string& key,const Dims& dims,double fallback) {
    const Index count=volume(dims);
    if (!cfg.has(key) || cfg.at(key).is_number()) {
        const double cost=cfg.has(key)?cfg.at(key).number():fallback;
        require(cost>0,"arrival costs must be positive");
        return Values(count,cost);
    }
    const auto a=inputs.load(cfg.at(key).str());
    require(a.shape.size()<=3,"cost rank exceeds three");
    std::array<Index,3> shape{1,1,1};
    for (Index j=0;j<a.shape.size();++j) shape[3-a.shape.size()+j]=a.shape[j];
    for (Index j=0;j<3;++j) require(shape[j]==1 || shape[j]==dims[j],"cost shape mismatch");
    for (double v : a.data) require(v>0 && std::isfinite(v),"invalid arrival cost");
    Values result(count);
    for (Index i=0;i<count;++i) {
        const auto z=i/dims[2]/dims[1], y=i/dims[2]%dims[1], x=i%dims[2];
        result[i]=a.data[(z%shape[0]*shape[1]+y%shape[1])*shape[2]+x%shape[2]];
    }
    return result;
}
} // namespace

Array exterior_seeds(const Array& material,const Array& air,const Array* verified) {
    mask(material,air.shape);
    mask(air,air.shape);
    if (verified) mask(*verified,air.shape);
    const auto nx=air.shape[2], ny=air.shape[1], plane=nx*ny;
    Array seeds{air.shape,Values(air.data.size()),"|b1"};
    std::queue<Index> pending;
    auto visit=[&](Index i){
        if (air.data[i] && !seeds.data[i]) {
            seeds.data[i]=1;
            pending.push(i);
        }
    };
    for (Index i=0;i<air.data.size();++i) {
        require(!material.data[i] || !air.data[i],"material overlaps observed air");
        if (verified) seeds.data[i]=air.data[i] && verified->data[i];
        else if (i%nx==0 || i%nx+1==nx || i/nx%ny==0 || i/nx%ny+1==ny) visit(i);
    }
    while (!pending.empty()) {
        const auto i=pending.front();
        pending.pop();
        if (i%nx) visit(i-1);
        if (i%nx+1<nx) visit(i+1);
        if (i/nx%ny) visit(i-nx);
        if (i/nx%ny+1<ny) visit(i+nx);
        if (i>=plane) visit(i-plane);
        if (i+plane<air.data.size()) visit(i+plane);
    }
    return seeds;
}

std::string solve_arrival(const Path& recipe,const Path& output) {
    const auto started=std::chrono::steady_clock::now();
    namespace fs=std::filesystem;
    require(output.has_filename() && output.native().find('\0')==std::string::npos,
            "expected named arrival output");
    const auto destination=fs::canonical(fs::absolute(output).parent_path())/output.filename();
    require(!fs::exists(fs::symlink_status(destination)),"arrival output already exists");
    const auto cfg=read_json(recipe);
    const Inputs inputs{recipe.parent_path(),destination};
    static const std::set<std::string> keys{
        "directors","spacing_xyz","seeds","material","observed_air","verified_exterior","support","charts",
        "transitions","c_parallel","c_perp","maxiter","tolerance","chunk","max_cache_bytes"
    };
    for (const auto& item : cfg.object())
        require(keys.contains(item.first),"unknown arrival option");
    auto read=[&](const char* key){ return inputs.load(cfg.at(key).str()); };
    auto size=[&](const char* key,Index fallback){ return cfg.has(key)?cfg.at(key).size_value():fallback; };
    const Index limit=size("maxiter",500),chunk=size("chunk",32768),budget=size("max_cache_bytes",256*1024*1024);
    const double tolerance=cfg.has("tolerance")?cfg.at("tolerance").number():1e-5;
    require(limit && chunk && tolerance>0,"invalid arrival iteration controls");
    Array seeds;
    if (cfg.has("seeds")) {
        require(!cfg.has("material") && !cfg.has("observed_air") && !cfg.has("verified_exterior"),
                "choose explicit seeds or exterior masks");
        seeds=read("seeds");
    } else {
        Array verified;
        if (cfg.has("verified_exterior")) verified=read("verified_exterior");
        seeds=exterior_seeds(read("material"),read("observed_air"),cfg.has("verified_exterior")?&verified:nullptr);
    }
    const auto& dims=seeds.shape;
    mask(seeds,dims);
    const Index count=volume(dims);
    const auto& spacing=cfg.at("spacing_xyz").array();
    require(spacing.size()==3,"expected XYZ spacing");
    PhysicalGrid grid{{dims[0],dims[1],dims[2]},{},{}};
    for (Index a=0;a<3;++a) {
        const double h=spacing[a].number();
        require(dims[2-a]>=2 && h>0 && std::isfinite(h*(dims[2-a]-1)),"invalid physical grid");
        grid.spacing[a]=h;
    }
    const Json transitions=cfg.has("transitions")?cfg.at("transitions"):Json(Json::List{});
    Metric metric{grid,std::vector<Vec>(count),std::vector<Id>(count),
                  costs(cfg,inputs,"c_parallel",dims,.002),costs(cfg,inputs,"c_perp",dims,1),Charts(transitions)};
    if (cfg.has("charts")) {
        const auto a=read("charts");
        require(a.shape==dims && (a.dtype.at(1)=='i' || a.dtype.at(1)=='u'),"expected integral chart labels");
        for (Index i=0;i<count;++i) {
            require(a.data[i]>=-0x1p63 && a.data[i]<0x1p63,"chart label exceeds int64");
            metric.labels[i]=static_cast<Id>(a.data[i]);
        }
    }
    if (cfg.has("support")) {
        const auto a=read("support");
        mask(a,dims);
        for (Index i=0;i<count;++i) if (!a.data[i]) metric.labels[i]=-1;
    }
    std::vector<Index> ids;
    Values field(count,std::numeric_limits<double>::infinity());
    bool seeded=false;
    {
        const auto a=read("directors");
        require(a.shape==Dims{dims[0],dims[1],dims[2],3},"expected directors [Z,Y,X,3]");
        for (Index i=0;i<count;++i) {
            auto& n=metric.normals[i];
            std::copy_n(a.data.begin()+3*i,3,n.begin());
            const double norm=std::sqrt(dot(n,n));
            require(std::isfinite(norm),"invalid director");
            if (seeds.data[i]) {
                require(metric.labels[i]>=0,"seed outside support");
                field[i]=0;
                seeded=true;
            }
            if (metric.labels[i]<0) continue;
            require(norm>=1e-8,"missing supported director");
            for (auto& v : n) v/=norm;
            if (*std::max_element(n.begin(),n.end(),by_magnitude)<0)
                for (auto& v : n) v=-v;
            ids.push_back(i);
        }
    }
    require(seeded,"arrival needs at least one seed");
    const Index blocks=1+(ids.size()-1)/chunk;
    std::map<Index,std::vector<Node>> cache;
    Index hits=0, builds=0, bytes=0, iterations=0;
    bool converged=false;
    double residual=0;
    Values next=field;
    while (iterations<limit && !converged) {
        bool changed=false;
        residual=0;
        for (Index start=0;start<ids.size();) {
            const Index length=std::min(chunk,ids.size()-start);
            auto it=cache.find(start);
            std::vector<Node> scratch;
            if (it==cache.end()) {
                ++builds;
                scratch.resize(length);
                for (Index j=0;j<length;++j) metric.build(scratch[j],ids[start+j]);
                if (!iterations && length<=(budget-bytes)/sizeof(Node)) {
                    bytes+=length*sizeof(Node);
                    it=cache.emplace(start,std::move(scratch)).first;
                }
            } else ++hits;
            const auto& block=it==cache.end()?scratch:it->second;
            for (const Node& node : block) {
                const Index i=node.id;
                next[i]=seeds.data[i]?0:update(node,field);
                if (std::isfinite(field[i])) residual=std::max(residual,field[i]-next[i]);
                else if (std::isfinite(next[i])) changed=true;
            }
            start+=length;
        }
        field.swap(next);
        ++iterations;
        converged=!changed && residual<=tolerance;
    }
    Index known=0;
    const auto& offsets=metric.charts.offsets;
    for (Index i=0;i<count;++i) {
        if (!std::isfinite(field[i])) {
            field[i]=std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        ++known;
        if (auto it=offsets.find(metric.labels[i]);it!=offsets.end()) field[i]-=it->second;
        require(std::isfinite(field[i]),"chart-local arrival overflow");
    }
    const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::ostringstream receipt;
    receipt<<std::setprecision(17)<<std::boolalpha
           <<R"({"schema":"wf-arrival-v1","converged":)"<<converged
           <<R"(,"iterations":)"<<iterations<<R"(,"bellman_update_residual":)"<<residual
           <<R"(,"tolerance":)"<<tolerance<<R"(,"known_nodes":)"<<known
           <<R"(,"unreachable_nodes":)"<<ids.size()-known<<R"(,"unknown_nodes":)"<<count-ids.size()
           <<R"(,"elapsed_s":)"<<elapsed<<R"(,"stencil_cache_bytes":)"<<bytes
           <<R"(,"stencils_rebuilt_per_iteration":)"<<(cache.size()<blocks)
           <<R"(,"stencil_cache_mode":)"<<quote_json(cache.empty()?"none":cache.size()==blocks?"full":"partial")
           <<R"(,"stencil_cache_blocks":)"<<cache.size()<<R"(,"stencil_cache_hits":)"<<hits
           <<R"(,"stencil_rebuilds":)"<<builds<<R"(,"transitions":)"<<transitions.dump()
           <<R"(,"discretization":"metric-integrated positive trilinear rays plus grid axes, self-coefficient eliminated")"
           <<R"(,"limitation":"Finite-stencil estimate under explicit chart hypotheses. Topology remains unverified.")"
           <<R"(,"chart_offsets":{)";
    for (auto it=offsets.begin();it!=offsets.end();++it) {
        if (it!=offsets.begin()) receipt<<',';
        receipt<<quote_json(std::to_string(it->first))<<':'<<it->second;
    }
    receipt<<"}}";
    transaction::Staging stage(destination.parent_path());
    save_array(stage.path()/"arrival.npy",Array{dims,std::move(field)},"<f4");
    transaction::save_json(stage.path()/"receipt.json",receipt.str());
    stage.publish(destination);
    return receipt.str();
}
}
