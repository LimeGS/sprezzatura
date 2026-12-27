#pragma once
// Search only the internal cuts of an already audited atlas. The physical
// turn numbers, source W, XYZ and calibrated phase stay in the +X convention.
#include "wf/render.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>
#include <vector>

namespace turn_cut {
using namespace wf::flow;
using Id=std::int64_t;
using Index=std::size_t;

struct Sample {
    Vec xyz{};
    Id turn=0;
    double degrees=NAN, support=0, stretch=NAN, residual=0;
    bool fixed=false, incident=false;

    bool valid() const { return std::isfinite(degrees); }
    // The label changes once as the signed cut moves from -180 to +180.
    int transition() const { return static_cast<int>(std::floor(degrees))+(degrees>=180 ? -359 : 1); }
};

inline Vec difference(Vec a,Vec b) {
    return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}
inline double length(Vec v) { return std::hypot(v[0],v[1],v[2]); }

struct Axis {
    Id first,last,h;
    double pitch;
    std::vector<Vec> points;
    explicit Axis(const Json& m):first(m.at("level").integer()),last(m.at("turn_end").integer()),
        h(m.at("turn").at("h").integer()),pitch(m.at("pitch_um").number()) {
        for (const auto& p:m.at("turn").at("umbilicus").array())
            points.push_back({p.array().at(0).number(),p.array().at(1).number(),p.array().at(2).number()});
        if (points.size()<2 || (h!=1 && h!=-1) || !(pitch>0)) throw std::runtime_error("Invalid cut geometry");
    }
    double angle_turns(Vec p) const {
        const auto hi=std::upper_bound(points.begin(),points.end(),p[2],[](double z,Vec c){return z<c[2];});
        auto c=hi==points.begin() ? points.front() : *(hi-1);
        if (hi!=points.begin() && hi!=points.end()) {
            const double t=(p[2]-c[2])/((*hi)[2]-c[2]);
            for (Index d:{0,1}) c[d]=std::lerp(c[d],(*hi)[d],t);
        }
        const double theta=std::atan2(p[1]-c[1],p[0]-c[0])/(2*std::numbers::pi);
        return theta<0 ? theta+1 : theta;
    }
    Sample sample(Id k,const Grid& grid,Index i) const {
        const Vec p{grid.xyz.data[3*i],grid.xyz.data[3*i+1],grid.xyz.data[3*i+2]};
        return {p,k,std::min(angle_turns(p)*360,std::nextafter(360.,0.))};
    }
    Id piece(const Sample& p,int angle) const {
        const auto shift=int(p.degrees>=180)-int(angle>=p.transition());
        return std::clamp(p.turn+h*shift,first,last);
    }
    double error(const Sample& l,const Sample& r) const {
        return std::abs(length(difference(r.xyz,l.xyz))/pitch-1);
    }
};

struct Edge {
    Index row;
    double support,bend,stretch,step;
    Id direction;
};
struct Metrics {
    Index count=0,observed=0,rows=0,gaps=0,bends=0;
    double support=0,bend=0,stretch=0,step=0,peak=0,score=0;
    Id direction=0;
    bool consistent=true;
};

inline Metrics measure(std::vector<Edge>& edges) {
    Metrics m;
    if (edges.empty()) return m;
    std::sort(edges.begin(),edges.end(),[](auto a,auto b){return a.row<b.row;});
    m.count=edges.size();
    m.direction=edges.front().direction;
    std::vector<double> bends,stretch,steps;
    Index prev=SIZE_MAX;
    for (const auto& e:edges) {
        m.consistent=m.consistent && e.direction==m.direction;
        if (e.row!=prev) ++m.rows;
        prev=e.row;
        m.observed+=e.support==1;
        m.support+=e.support;
        if (std::isfinite(e.bend)) bends.push_back(e.bend);
        if (std::isfinite(e.stretch)) stretch.push_back(e.stretch);
        steps.push_back(e.step);
        m.peak=std::max(m.peak,e.step);
    }
    m.gaps=edges.back().row-edges.front().row+1-m.rows;
    m.support/=m.count;
    auto p95=[](auto& x) {
        std::sort(x.begin(),x.end());
        return x[(x.size()*95-1)/100];
    };
    m.bends=bends.size();
    m.bend=bends.empty() ? 180 : p95(bends);
    m.stretch=stretch.empty() ? 0 : p95(stretch);
    m.step=p95(steps);
    m.score=.35*m.support+.25*double(m.observed)/m.count+.15/(1+m.bend/10)
           +.15/(1+m.stretch/.02)+.10/(1+m.step/.02);
    return m;
}

struct Span {
    Index start=SIZE_MAX,stop=0;
    void include(Span b) {
        start=std::min(start,b.start);
        stop=std::max(stop,b.stop);
    }
};

struct Trial {
    std::map<Id,Span> spans;
    Index common(Id k) const {
        if (!spans.contains(k) || !spans.contains(k+1)) return 0;
        const auto a=spans.at(k),b=spans.at(k+1);
        const auto start=std::max(a.start,b.start),stop=std::min(a.stop,b.stop);
        return stop>start ? stop-start : 0;
    }
    std::map<Id,std::vector<Edge>> edges;
    std::map<Id,Metrics> joins;
    bool valid=true;
    double score=0;

    void finish(const Axis& axis,const Trial* reference) {
        double sum=0,worst=1;
        Id direction=0;
        for (auto& [k,values]:edges) {
            const auto m=measure(values);
            joins.emplace(k,m);
            if (!direction) direction=m.direction;
            valid=valid && m.consistent && m.direction==direction && !m.gaps && m.rows==m.count &&
                  m.rows>=2 && 10*m.bends>=9*m.count && m.step<.02 && m.peak<.10;
            if (reference && reference->joins.contains(k)) {
                const auto& base=reference->joins.at(k);
                // Do not buy a high score by truncating a crossing or sacrificing another pair.
                if (reference->common(k)==base.rows && m.rows!=common(k)) valid=false;
                valid=valid && 10*m.rows>=9*base.rows && m.support>=base.support &&
                    m.observed*base.count>=base.observed*m.count && m.score>=base.score;
            }
            sum+=m.score;
            worst=std::min(worst,m.score);
        }
        edges.clear();
        const auto pairs=static_cast<Index>(axis.last-axis.first);
        if (joins.size()!=pairs) { valid=false; worst=0; }
        score=.5*(sum/pairs+worst);
    }
};

struct Search {
    Axis axis;
    Index width,height;
    bool automatic;
    std::map<int,Trial> trials;
    // A pixel contributes to one prefix and one suffix of the angular grid.
    // Combine their row extents once, avoiding a full raster pass per angle.
    struct Ranges { std::array<Span,361> prefix,suffix; };
    std::map<Id,Ranges> ranges;
    std::map<Index,Sample> rim;
    std::set<Index> pending;
    int selected=0;
    Index eligible=0;

    Search(const Json& m,bool optimize):axis(m),width(m.at("grid_shape").array()[1].size_value()),
        height(m.at("grid_shape").array()[0].size_value()),automatic(optimize) {
        for (int i=automatic ? -180 : 0;i<=(automatic ? 180 : 0);++i) trials.try_emplace(i);
    }

    // Evaluate only the angular intervals where the two labels differ.
    void edge(const Sample& l,const Sample& r,Index row,double limit,
              const Sample* before=nullptr,const Sample* after=nullptr) {
        const bool horizontal=before!=nullptr;
        const double delta=double(r.turn-l.turn)+axis.h*(r.degrees-l.degrees)/360;
        const bool safe=std::abs(delta)<.5 && std::max(l.residual,r.residual)<=limit &&
            std::isfinite(l.stretch) && std::isfinite(r.stretch) && (!horizontal || l.incident || r.incident);
        std::array<int,4> bounds{-180,l.transition(),r.transition(),181};
        if (bounds[2]<bounds[1]) std::swap(bounds[1],bounds[2]);
        for (Index b=1;b<bounds.size();++b) {
            const int start=automatic ? bounds[b-1] : 0, end=automatic ? bounds[b] : 1;
            if (!automatic && b!=1) break;
            if (start==end) continue;
            const Id from=axis.piece(l,start),to=axis.piece(r,start);
            if (from==to) continue;
            double bend=NAN;
            if (horizontal && before->valid() && after->valid()) {
                const auto u=difference(l.xyz,before->xyz),v=difference(after->xyz,r.xyz);
                const double den=length(u)*length(v);
                if (den>0) bend=std::acos(std::clamp((u[0]*v[0]+u[1]*v[1]+u[2]*v[2])/den,-1.,1.))
                                 *180/std::numbers::pi;
            }
            for (int a=start;a<end;++a) {
                auto& trial=trials.at(a);
                if (!safe || std::abs(to-from)!=1) trial.valid=false;
                if (!horizontal || (a==0 && !r.fixed) || std::abs(to-from)!=1) continue;
                trial.edges[std::min(from,to)].push_back({row,std::min(l.support,r.support),bend,
                    std::max(l.stretch,r.stretch),axis.error(l,r),to-from});
            }
        }
    }

    void tile(const Path& atlas,const Json& t,double tolerance) {
        const Path dir=t.at("tag").str();
        const auto grid=read_tifxyz(atlas/t.at("tifxyz").str());
        const auto owner=load_array(dir/"turn_index.npy"),support=load_array(dir/"support.npy"),
                   distortion=load_array(dir/"distortion.npy"),residual=load_array(dir/"field_error.npy"),
                   fixed=load_array(dir/"seam_error_px.npy");
        const auto x=t.at("col_range").array()[0].size_value(),y=t.at("row_range").array()[0].size_value();
        const auto dy=owner.shape.at(0),dx=owner.shape.at(1);
        for (const auto* a:{&support,&distortion,&residual,&fixed,&grid.mask})
            if (a->shape!=owner.shape) throw std::runtime_error("Cut map shape mismatch");
        if (x+dx>width || y+dy>height) throw std::runtime_error("Invalid tile placement");
        std::vector<Sample> prev(dx),line(dx);
        for (Index r=0;r<dy;++r) {
            const bool sharedRow=(y && !r) || (r+1==dy && y+dy<height);
            for (Index c=0;c<dx;++c) {
                const auto i=r*dx+c,key=(r+y)*width+x+c;
                auto& p=line[c];
                p=Sample{};
                const double v=owner.data[i];
                if (bool(grid.mask.data[i])!=std::isfinite(v)) throw std::runtime_error("Cut mask mismatch");
                if (!std::isfinite(v)) continue;
                if (v<axis.first || v>axis.last || v!=std::round(v)) throw std::runtime_error("Invalid cut label");
                p=axis.sample(static_cast<Id>(v),grid,i);
                p.support=support.data[i];
                p.stretch=distortion.data[i];
                p.residual=residual.data[i];
                p.fixed=std::isfinite(fixed.data[i]);
                p.incident=(r && grid.mask.data[i-dx]) || (r+1<dy && grid.mask.data[i+dx]);
                const Span row{r+y,r+y+1};
                if (automatic) {
                    const auto next=static_cast<Index>(p.transition()+180);
                    ranges[axis.piece(p,-180)].prefix[next-1].include(row);
                    ranges[axis.piece(p,180)].suffix[next].include(row);
                } else trials.at(0).spans[p.turn].include(row);
                if (r && prev[c].valid() && (!x || c)) edge(prev[c],p,r+y,tolerance);
                // The halo stores two extra samples for crossing tangents. Merge
                // endpoint maxima over both tiles before ranking a boundary.
                if (sharedRow || (x && c<3) || (x+dx<width && c+3>=dx)) {
                    auto [it,fresh]=rim.emplace(key,p);
                    if (!fresh) {
                        auto& q=it->second;
                        if (q.turn!=p.turn || q.xyz!=p.xyz || q.support!=p.support)
                            throw std::runtime_error("Inconsistent cut halo");
                        q.stretch=std::fmax(q.stretch,p.stretch);
                        q.incident|=p.incident;
                        // Native +X measurements belong to the upper/left tile.
                        if (!(y && !r) && !(x && !c)) q.fixed=p.fixed;
                    }
                }
            }
            for (Index c=1;c<dx;++c) {
                if (!line[c-1].valid() || !line[c].valid()) continue;
                if (sharedRow || (x && c==1) || (x+dx<width && c+1==dx)) {
                    pending.insert((r+y)*width+x+c);
                    continue;
                }
                const Sample empty;
                edge(line[c-1],line[c],r+y,tolerance,c>=2 ? &line[c-2] : &empty,
                     c+1<dx ? &line[c+1] : &empty);
            }
            line.swap(prev);
        }
    }

    void finish(double tolerance) {
        const Sample empty;
        for (auto i:pending)
            edge(rim.at(i-1),rim.at(i),i/width,tolerance,
                 i%width>=2 && rim.contains(i-2) ? &rim.at(i-2) : &empty,
                 i%width+1<width && rim.contains(i+1) ? &rim.at(i+1) : &empty);
        pending.clear();
        rim.clear();
        for (const auto& [k,range]:ranges) {
            Span left,right;
            for (int i=0;i<=360;++i) {
                left.include(range.prefix[360-i]);
                right.include(range.suffix[i]);
                trials.at(180-i).spans[k].include(left);
                trials.at(i-180).spans[k].include(right);
            }
        }
        ranges.clear();
        auto& base=trials.at(0);
        base.finish(axis,nullptr);
        for (auto& [angle,candidate]:trials) {
            if (angle) candidate.finish(axis,&base);
            if (!candidate.valid) continue;
            ++eligible;
            if (!angle || (base.valid && candidate.score<base.score+.01)) continue;
            const auto& best=trials.at(selected);
            if ((!selected && !base.valid) || candidate.score>best.score ||
                (candidate.score==best.score && std::abs(angle)<std::abs(selected))) selected=angle;
        }
    }
};
} // namespace turn_cut
