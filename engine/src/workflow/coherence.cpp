#include "wf/coherence.hpp"
#include "wf/consensus.hpp"
#include "wf/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>

namespace wf::flow {
namespace {
using Id=std::size_t;
using Label=std::int64_t;

void require(bool ok,const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
Id validate(const CoherenceGrid& g) {
    Id nodes=1;
    for (Id k=0;k<3;++k) {
        const auto d=g.grid.shape[2-k];
        const auto h=g.grid.spacing[k], o=g.grid.origin[k];
        require(d>=2 && d<=(Id{1}<<53)/nodes && std::isfinite(o) && h>0 &&
                std::isfinite(o+(d-1)*h),"invalid coherence grid");
        nodes*=d;
    }
    require((g.support.empty() || g.support.size()==nodes) &&
            (g.charts.empty() || g.charts.size()==nodes),"invalid support or chart dimensions");
    return nodes;
}
Label label(const CoherenceGrid& grid, Vec point) {
    const auto sample=grid.grid.point_stencil(point,grid.support);
    if (!sample) return -1;
    if (grid.charts.empty()) return 0;
    Label current=-1;
    for (auto [i,w] : *sample) {
        if (!w) continue;
        const auto next=grid.charts[i];
        if (next<0 || (current>=0 && current!=next)) return -1;
        current=next;
    }
    return current;
}

// Check the boundaries and interiors of all cells touched by an edge.
// Endpoints are validated before enumeration to bound work to the grid.
bool connected(Vec a, Vec b,const CoherenceGrid& grid) {
    const auto expected=label(grid,a);
    if (expected<0 || label(grid,b)!=expected) return false;
    Vec delta{};
    std::vector<double> fractions{0,1};
    for (Id k=0;k<3;++k) {
        a[k]=(a[k]-grid.grid.origin[k])/grid.grid.spacing[k];
        b[k]=(b[k]-grid.grid.origin[k])/grid.grid.spacing[k];
        delta[k]=b[k]-a[k];
        if (std::abs(delta[k])<1e-12) continue;
        for (Id plane=Id(std::floor(std::min(a[k],b[k])))+1;plane<std::max(a[k],b[k]);++plane)
            fractions.push_back(std::clamp((plane-a[k])/delta[k],0.,1.));
    }
    std::sort(fractions.begin(),fractions.end());
    auto check=[&](double f) {
        Vec xyz{};
        for (Id k=0;k<3;++k) xyz[k]=grid.grid.origin[k]+(a[k]+f*delta[k])*grid.grid.spacing[k];
        return label(grid,xyz)==expected;
    };
    for (Id j=1;j<fractions.size();++j) {
        if (!check(fractions[j-1]) || !check((fractions[j-1]+fractions[j])/2)) return false;
    }
    return check(1);
}

using Interval=std::pair<Id,Id>;
std::vector<Interval> split(std::span<const Vec> points,const CoherenceGrid& grid,
                            Id& lost,const std::vector<bool>& breaks={}) {
    require(breaks.empty() || breaks.size()==points.size(),"invalid fibre breaks");
    auto labels=observed_points(points,grid);
    auto edges=observed_edges(points,grid);
    std::vector<Interval> segments;
    Id start=0;
    for (Id i=0;i<points.size();++i) {
        bool valid=labels[i]>=0;
        if (!valid) ++lost;
        if (!valid || !edges[i] || (!breaks.empty() && breaks[i]) || (i && labels[i]!=labels[i-1])) {
            if (i-start>=2) segments.emplace_back(start,i);
            start=i+!valid;
        }
    }
    if (points.size()-start>=2) segments.emplace_back(start,points.size());
    return segments;
}

Vector lengths(std::span<const Vec> points,double voxel) {
    Vector s(points.size());
    for (Id i=1;i<points.size();++i) {
        double d=0;
        for (Id k=0;k<3;++k) {
            const double diff=points[i][k]-points[i-1][k];
            d+=diff*diff;
        }
        s[i]=s[i-1]+std::sqrt(d)*voxel;
        require(std::isfinite(s[i]),"arclength overflow");
    }
    return s;
}

struct Samples {
    std::vector<Vec> points;
    Vector mass;
};

Samples sample_segment(std::span<const Vec> points,double voxel,double pitch) {
    const auto s=lengths(points,voxel);
    if (s.back()==0) return {};
    const double count=std::ceil(s.back()/pitch);
    require(count>=1 && count<(Id{1}<<32),"invalid arclength sample count");
    const Id n=Id(count);
    Samples out{std::vector<Vec>(n+1),Vector(n+1)};
    Id i=0;
    double previous=0;
    for (Id j=0;j<=n;++j) {
        const double t=j==n?s.back():j*(s.back()/n);
        if (j) {
            out.mass[j-1]+=(t-previous)/2;
            out.mass[j]+=(t-previous)/2;
        }
        previous=t;
        while (i+1<s.size() && s[i+1]<=t) ++i;
        out.points[j]=points[i];
        if (s[i]==t) continue;
        for (Id k=0;k<3;++k) {
            const double slope=(points[i+1][k]-points[i][k])/(s[i+1]-s[i]);
            out.points[j][k]+=slope*(t-s[i]);
        }
    }
    return out;
}

Row observation(const CoherenceGrid& grid, Vec a, double weight, const Vec* b=nullptr,double target=0) {
    std::map<Id,double> entries;
    auto add=[&](Vec point,double sign) {
        auto sample=grid.grid.constraint_stencil(point,grid.support);
        require(sample.has_value(),"constraint outside support");
        for (auto [i,w] : *sample) if (w) entries[i]+=sign*w;
    };
    add(a,1);
    if (b) add(*b,-1);
    Row row{weight,target,{}};
    for (auto [i,w] : entries) if (w) row.terms.push_back({i,w});
    require(!row.terms.empty() || (b && a==*b),"indistinguishable constraint endpoints");
    return row;
}

Id nearest(Vec p,const PhysicalGrid& grid) {
    Id index=0;
    for (Id a=0;a<3;++a) {
        const auto k=2-a;
        const double q=std::nearbyint((p[k]-grid.origin[k])/grid.spacing[k]);
        require(q>=0 && q<grid.shape[a],"nodal endpoint outside grid");
        index=index*grid.shape[a]+Id(q);
    }
    return index;
}
} // namespace

std::vector<Label> observed_points(std::span<const Vec> points,const CoherenceGrid& grid) {
    validate(grid);
    std::vector<Label> result;
    result.reserve(points.size());
    for (auto p : points) result.push_back(label(grid,p));
    return result;
}
std::vector<bool> observed_edges(std::span<const Vec> points,const CoherenceGrid& grid) {
    validate(grid);
    std::vector<bool> good(points.size(),true);
    if (!grid.support.empty() || !grid.charts.empty())
        for (Id i=1;i<points.size();++i) good[i]=connected(points[i-1],points[i],grid);
    return good;
}

std::vector<NodePair> sample_arclength_pairs(std::span<const double> s,std::uint64_t fid) {
    const Id n=s.size();
    require(n<=(Id{1}<<32),"pair population exceeds int64");
    if (n==0) return {};
    require(s.front()==0 && std::isfinite(s.back()) && std::is_sorted(s.begin(),s.end()),
            "invalid cumulative distances");
    if (n==1) return {};
    const auto threshold=std::min(.3,s.back());
    std::vector<Id> low(n-1),ends(n-1);
    Id total=0;
    for (Id i=0;i+1<n;++i) {
        require(std::isfinite(s[i]),"nonfinite distance");
        Id lo=i+1, hi=n;
        while (lo<hi) {
            const Id mid=std::midpoint(lo,hi);
            if (s[mid]-s[i]>=threshold) hi=mid;
            else lo=mid+1;
        }
        low[i]=lo;
        total+=n-lo;
        ends[i]=total;
    }
    std::vector<Id> ranks;
    if (total>8) ranks=sample_ranks(total,8,fid);
    else for (Id i=0;i<total;++i) ranks.push_back(i);
    std::vector<NodePair> pairs;
    for (auto rank : ranks) {
        const Id i=std::upper_bound(ends.begin(),ends.end(),rank)-ends.begin();
        pairs.push_back({i,low[i]+rank-(i?ends[i-1]:0)});
    }
    return pairs;
}

CoherenceRows nodal_pair_constraints(std::span<const Vec> a,std::span<const Vec> b,
                                      const PhysicalGrid& grid,double weight) {
    require(a.size()==b.size() && weight>=0 && std::isfinite(weight),"invalid nodal pairs");
    CoherenceRows out;
    out.nodes=validate({grid});
    for (Id i=0;i<a.size();++i) {
        const auto x=nearest(a[i],grid),y=nearest(b[i],grid);
        Row row{weight,0,{}};
        if (x<y) row.terms={{x,1},{y,-1}};
        else if (x>y) row.terms={{y,-1},{x,1}};
        out.rows.push_back(std::move(row));
    }
    return out;
}

// Compact active columns before forming the diagonal. A trace never needs
// workspace proportional to the full CT grid.
double CoherenceRows::trace() const {
    auto compact=rows;
    std::map<Id,Id> index;
    for (auto& row : compact) for (auto& t : row.terms) {
        require(t.index<nodes,"constraint index outside grid");
        index.emplace(t.index,0);
    }
    Id n=0;
    for (auto& entry : index) entry.second=n++;
    for (auto& row : compact) for (auto& t : row.terms) t.index=index.at(t.index);
    const auto diagonal=ConsensusOperator(std::max<Id>(1,n),compact,groups).diagonal();
    const double total=std::accumulate(diagonal.begin(),diagonal.end(),0.);
    require(std::isfinite(total),"nonfinite constraint trace");
    return total;
}
TraceMatch match_trace(CoherenceRows& rows,double target) {
    const auto before=rows.trace();
    require(before>0 && std::isfinite(target) && target>=0,"invalid trace match");
    const double scale=target/before;
    require(std::isfinite(scale),"invalid trace scale");
    auto scaled=rows;
    for (auto& row : scaled.rows) row.weight*=scale;
    const auto after=scaled.trace();
    rows=std::move(scaled);
    return {before,after,scale};
}

CompiledFibres compile_fibres(std::span<const FibreTrace> fibres,const CoherenceGrid& grid,
                               double voxel,double pitch,double weight) {
    require(voxel>0 && pitch>0 && weight>=0 && std::isfinite(voxel) && std::isfinite(pitch) &&
            std::isfinite(weight),"invalid fibre sampling settings");
    CompiledFibres out;
    out.pair.nodes=out.consensus.nodes=validate(grid);
    auto& audit=out.audit;
    audit.pitch_mm=pitch;
    audit.pair_weight=weight;
    audit.max_sample_xyz.fill(-std::numeric_limits<double>::infinity());
    std::set<std::uint64_t> used_pairs;
    for (const auto& fibre : fibres) {
        const std::span<const Vec> input=fibre.points_xyz;
        bool used=false;
        for (auto [first,last] : split(input,grid,audit.unsupported_input_points,fibre.break_before)) {
            const auto samples=sample_segment(input.subspan(first,last-first),voxel,pitch);
            const std::span<const Vec> uniform=samples.points;
            for (auto [lo,hi] : split(uniform,grid,audit.unsupported_samples)) {
                used=true;
                for (Id i=lo;i<hi;++i) {
                    out.consensus.rows.push_back(observation(grid,uniform[i],samples.mass[i]));
                    out.consensus.groups.push_back(audit.segments);
                    for (Id k=0;k<3;++k)
                        audit.max_sample_xyz[k]=std::max(audit.max_sample_xyz[k],uniform[i][k]);
                }
                ++audit.segments;
                const auto run=uniform.subspan(lo,hi-lo);
                for (auto [i,j] : sample_arclength_pairs(lengths(run,voxel),fibre.fibre_id)) {
                    used_pairs.insert(fibre.fibre_id);
                    audit.a_xyz.push_back(run[i]);
                    audit.b_xyz.push_back(run[j]);
                    out.pair.rows.push_back(observation(grid,run[i],weight,&run[j]));
                }
            }
        }
        if (used) audit.fibre_ids.push_back(fibre.fibre_id);
        else ++audit.unusable_fibres;
    }
    require(!out.pair.rows.empty(),"no usable fibre observations");
    audit.pair_fibre_ids.assign(used_pairs.begin(),used_pairs.end());
    audit.pair_rows=out.pair.rows.size();
    audit.samples=out.consensus.rows.size();
    audit.trace_budget=nodal_pair_constraints(audit.a_xyz,audit.b_xyz,grid.grid,weight).trace();
    const double trace=out.pair.trace();
    if (trace>0 && audit.trace_budget>0) audit.pair_trace_normalization=match_trace(out.pair,audit.trace_budget);
    else audit.pair_trace_normalization={trace,trace,1};
    return out;
}

CoherenceRows compile_separation(std::span<const SeparationRelation> relations,const CoherenceGrid& grid,
                                 double step,double weight) {
    require(std::isfinite(step) && step>0 && std::isfinite(weight) && weight>=0,"invalid sheet scale or weight");
    CoherenceRows out;
    out.nodes=validate(grid);
    std::map<Vec,std::set<Vec>> successors;
    std::map<Vec,Id> incoming;
    for (const auto& relation : relations) {
        const auto& [a,b,margin,authority,order]=relation;
        const auto target=margin*step;
        require((authority=="prediction_geometry_not_physical_truth" || authority=="controlled_synthetic_truth") &&
                (order=="declared_reference_prior_not_truth" || order=="controlled_synthetic_truth") &&
                target>0 && std::isfinite(target),"invalid separation provenance or margin");
        require(label(grid,a)>=0 && label(grid,b)>=0,"unsupported separation endpoint");
        out.rows.push_back(observation(grid,b,weight,&a,target));
        incoming.try_emplace(a,0);
        if (successors[a].insert(b).second) ++incoming[b];
    }
    std::queue<Vec> pending;
    for (const auto& [p,count] : incoming) if (!count) pending.push(p);
    Id visited=0;
    while (!pending.empty()) {
        ++visited;
        for (const auto& b : successors[pending.front()]) if (!--incoming[b]) pending.push(b);
        pending.pop();
    }
    require(visited==incoming.size(),"contradictory separation order cycle");
    return out;
}

Constraints coherence_constraints(const CoherenceRows& observations,const CoherenceRows& lower) {
    require(!lower.nodes || !observations.nodes || lower.nodes==observations.nodes,"constraint grid mismatch");
    Constraints out;
    auto pack=[](const CoherenceRows& set,Array& nodes,Array& data,Array& weights,
                 Array& targets,Array& offsets,Array* groups) {
        require(set.groups.empty() || (groups && set.groups.size()==set.rows.size()),"invalid row groups");
        if (set.rows.empty()) return;
        offsets.data.push_back(0);
        for (const auto& row : set.rows) {
            require(row.weight>=0 && std::isfinite(row.weight) && std::isfinite(row.target),"invalid constraint row");
            Id next=0;
            for (auto [i,w] : row.terms) {
                require(i>=next && i<set.nodes && i<(Id{1}<<53) && std::isfinite(w),"invalid sparse term");
                next=i+1;
                nodes.data.push_back(i);
                data.data.push_back(w);
            }
            offsets.data.push_back(data.data.size());
            weights.data.push_back(row.weight);
            targets.data.push_back(row.target);
        }
        if (!set.groups.empty()) {
            for (auto id : set.groups) {
                require(id>=-1 && id<(Label{1}<<53),"invalid group");
                groups->data.push_back(id);
            }
            groups->shape={set.rows.size()};
        }
        nodes.shape=data.shape={data.data.size()};
        offsets.shape={offsets.data.size()};
        weights.shape=targets.shape={set.rows.size()};
    };
    pack(observations,out.nodes,out.coefficients,out.weights,out.targets,out.indptr,&out.groups);
    pack(lower,out.lower_nodes,out.lower_coefficients,out.lower_weights,out.lower_targets,out.lower_indptr,nullptr);
    return out;
}
}
