#include "wf/query_checks.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace wf::flow {
namespace {
using Id=std::size_t;
constexpr double infinity=std::numeric_limits<double>::infinity();
void require(bool condition,const char* message) {
    if (!condition) throw std::invalid_argument(message);
}
bool finite(Vec p) {
    return std::ranges::all_of(p,[](double v){return std::isfinite(v);});
}
bool zero(Interval x) {return x.low==0 && x.high==0;}
Interval outward(double low,double high) {
    double a=std::nextafter(low,-infinity),b=std::nextafter(high,infinity);
    if (!std::isfinite(a) || !std::isfinite(b)) throw std::overflow_error("unbounded segment enclosure");
    return {a,b};
}
Interval add(Interval a,Interval b) {
    if (zero(a)) return b;
    if (zero(b)) return a;
    return outward(a.low+b.low,a.high+b.high);
}
Interval sub(Interval a,Interval b) {
    if (a.low==a.high && b.low==b.high && a.low==b.low) return {0,0};
    return add(a,{-b.high,-b.low});
}
Interval mul(Interval a,Interval b) {
    if (zero(a) || zero(b)) return {0,0};
    std::array<double,4> p{a.low*b.low,a.low*b.high,a.high*b.low,a.high*b.high};
    auto [low,high]=std::minmax_element(p.begin(),p.end());
    return outward(*low,*high);
}

Id volume(Shape shape) {
    Id count=1;
    for (auto n:shape) {
        require(n>=2 && n<=std::numeric_limits<Id>::max()/count,"invalid query volume shape");
        count*=n;
    }
    return count;
}
void check_payload(const Array& a,Shape s,Id channels,bool optional=false) {
    if (optional && a.shape.empty() && a.data.empty()) return;
    auto n=volume(s);
    require(a.shape.size()==(channels==1?3:4) && std::equal(s.begin(),s.end(),a.shape.begin()),
            "invalid winding payload dimensions");
    if (channels!=1) {
        require(a.shape.back() && (!channels || channels==a.shape.back()),"wrong tile channel count");
        channels=a.shape.back();
    }
    require(a.data.size()%n==0 && a.data.size()/n==channels,"invalid tile payload size");
    for (auto x:a.data) require(std::isfinite(x),"nonfinite tile value");
}
} // namespace

Interval segment_value_interval(const std::array<double,8>& values,
                                const std::array<Interval,3>& a,
                                const std::array<Interval,3>& b,double t,double level) {
    require(t>=0 && t<=1 && std::isfinite(level),"invalid segment position or level");
    volatile double tiny=std::numeric_limits<double>::min();
    require(std::numeric_limits<double>::is_iec559 && std::fegetround()==FE_TONEAREST &&
            (tiny/2)*2==tiny,"unsupported interval arithmetic");
    std::array<Interval,8> work;
    for (Id i=0;i<8;++i) {
        require(std::isfinite(values[i]),"invalid cell value");
        work[i]=sub({values[i],values[i]},{level,level});
    }
    // Pair adjacent X corners first, then Y, then Z. Exact endpoints
    // select their corner directly and avoid widening on the other side.
    Id size=8;
    for (int d=2;d>=0;--d) {
        for (auto e:{a[d],b[d]})
            require(e.low>=0 && e.low<=e.high && e.high<=1,"segment leaves unit cell");
        auto p=add(a[d],mul({t,t},sub(b[d],a[d])));
        p.low=std::max(0.,p.low);
        p.high=std::min(1.,p.high);
        const auto other=sub({1,1},p);
        size/=2;
        for (Id i=0;i<size;++i) {
            if (zero(p)) work[i]=work[2*i];
            else if (zero(other)) work[i]=work[2*i+1];
            else work[i]=add(mul(work[2*i],other),mul(work[2*i+1],p));
        }
    }
    return work[0];
}

ProjectionPrecheck precheck_projection(const Array& field,const Array& mask,
        const Geometry& g,const Grid& guide,Id stride,double level,
        Id tile_pixels,const std::function<bool()>& stop) {
    require(tile_pixels==128 || tile_pixels==256,"invalid projection window size");
    require(field.shape.size()==3 && stride && std::isfinite(level),"invalid projection parameters");
    auto count=volume({field.shape[0],field.shape[1],field.shape[2]});
    require(field.data.size()==count && ((mask.shape.empty() && mask.data.empty()) ||
        (mask.shape==field.shape && mask.data.size()==count)),"invalid projection field");
    require(guide.mask.shape.size()==2,"expected a two-dimensional guide");
    const auto h=guide.mask.shape[0],w=guide.mask.shape[1],n=guide.mask.data.size();
    require(h>=2 && w>=2 && n%w==0 && n/w==h && n<=std::numeric_limits<Id>::max()/3 &&
            guide.xyz.shape==std::vector<Id>{h,w,3} && guide.normals.shape==guide.xyz.shape &&
            guide.xyz.data.size()==n*3 && guide.normals.data.size()==n*3,"invalid guide dimensions");
    Vec upper{};
    for (Id d=0;d<3;++d) {
        upper[d]=g.origin[d]+(field.shape[2-d]-1)*g.spacing[d];
        require(g.spacing[d]>0 && std::isfinite(upper[d]),"invalid projection geometry");
    }
    ProjectionPrecheck check;
    check.radius_um=2.0*stride*std::hypot(g.spacing[0],g.spacing[1],g.spacing[2]);
    check.tolerance_um=*std::min_element(g.spacing.begin(),g.spacing.end())/1000;
    require(check.radius_um>0 && std::isfinite(check.radius_um) && check.tolerance_um>0,
            "unrepresentable projection radius or tolerance");
    auto triple=[](const Array& array,Id i)->Vec {
        return {array.data[3*i],array.data[3*i+1],array.data[3*i+2]};
    };
    auto poll=[&]{if (stop && stop()) throw std::runtime_error("projection precheck stopped");};
    // A max heap of (distance, row-major pixel) retains at most 64 rays.
    using Rank=std::pair<double,Id>;
    std::priority_queue<Rank> best;
    for (Id y=0;y<h;y+=tile_pixels) for (Id x=0;x<w;x+=tile_pixels) {
        poll();
        ++check.uv_windows;
        for (Id r=y;r<std::min(h,y+tile_pixels);++r)
        for (Id c=x;c<std::min(w,x+tile_pixels);++c) {
            const auto i=r*w+c;
            if (guide.mask.data[i]==0) continue;
            require(guide.mask.data[i]==1,"expected binary guide visibility");
            ++check.visible_nodes;
            const auto p=triple(guide.xyz,i),v=triple(guide.normals,i);
            double norm=std::hypot(v[0],v[1],v[2]);
            require(finite(p) && norm>0 && std::isfinite(norm),"invalid visible guide sample");
            double exit=infinity;
            for (Id d=0;d<3;++d) {
                const double speed=std::abs(v[d]/norm);
                if (speed>1e-15) exit=std::min(exit,std::min(p[d]-g.origin[d],upper[d]-p[d])/speed);
            }
            Rank rank{exit,i};
            if (best.size()==64 && best.top()<=rank) continue;
            if (best.size()==64) best.pop();
            best.push(rank);
        }
    }
    std::vector<Rank> ranks(best.size());
    for (Id i=best.size();i>0;--i) {ranks[i-1]=best.top();best.pop();}
    check.selected_nodes=ranks.size();
    for (Id i=0;i<ranks.size() && !check.failure;i+=8) {
        poll();
        for (Id j=i;j<std::min(i+8,ranks.size());++j) {
            auto [distance,index]=ranks[j];
            auto p=triple(guide.xyz,index),v=triple(guide.normals,index);
            auto result=guide_ray_roots(field,mask,g,p,v,-check.radius_um,check.radius_um,
                                        check.tolerance_um,level);
            if (result.status!="UNIQUE" && !check.failure) check.failure=j;
            check.samples.push_back({index/w,index%w,distance,p,v,std::move(result)});
        }
    }
    return check;
}

WindingQueryIndex::WindingQueryIndex(std::span<const TileRegion> regions)
    :regions_(regions.begin(),regions.end()),order_(regions.size()) {
    for (const auto& tile:regions) {
        require(tile.sign==1 || tile.sign==-1,"expected a signed winding tile");
        (void)volume(tile.shape_zyx);
        auto g=tile.geometry;
        Box box{g.origin,g.origin};
        for (Id d=0;d<3;++d) {
            require(g.spacing[d]>0,"invalid winding tile spacing");
            box.high[d]+=(tile.shape_zyx[2-d]-1)*g.spacing[d];
        }
        require(finite(box.low) && finite(box.high),"invalid winding tile bounds");
        boxes_.push_back(box);
    }
    std::iota(order_.begin(),order_.end(),0);
    if (!regions.empty()) build(0,regions.size());
}

Id WindingQueryIndex::build(Id begin,Id end) {
    auto bounds=boxes_[order_[begin]];
    for (Id i=begin+1;i<end;++i) for (Id d=0;d<3;++d) {
        const auto& b=boxes_[order_[i]];
        bounds.low[d]=std::min(bounds.low[d],b.low[d]);
        bounds.high[d]=std::max(bounds.high[d],b.high[d]);
    }
    auto id=nodes_.size();
    nodes_.push_back({bounds,begin,end});
    if (end-begin>8) {
        Id axis=0;
        for (Id d=1;d<3;++d)
            if (bounds.high[d]-bounds.low[d]>bounds.high[axis]-bounds.low[axis]) axis=d;
        const auto mid=std::midpoint(begin,end);
        auto center=[&](Id i){return std::midpoint(boxes_[i].low[axis],boxes_[i].high[axis]);};
        std::nth_element(order_.begin()+begin,order_.begin()+mid,order_.begin()+end,
                         [&](Id i,Id j){return center(i)<center(j);});
        nodes_[id].left=build(begin,mid);
        nodes_[id].right=build(mid,end);
    }
    return id;
}

std::vector<Id> WindingQueryIndex::query_box(Vec lo,Vec hi) const {
    std::vector<Id> found;
    if (nodes_.empty() || !finite(lo) || !finite(hi)) return found;
    for (Id d=0;d<3;++d) require(lo[d]<=hi[d],"inverted tile query box");
    auto intersects=[&](const Box& b) {
        for (Id d=0;d<3;++d)
            if (b.high[d]<lo[d]-1e-9 || b.low[d]>hi[d]+1e-9) return false;
        return true;
    };
    auto visit=[&](auto& self,Id id)->void {
        const auto& node=nodes_[id];
        if (!intersects(node.box)) return;
        if (node.left) {
            self(self,node.left);
            self(self,node.right);
        } else for (Id i=node.begin;i<node.end;++i) {
            auto index=order_[i];
            if (intersects(boxes_[index])) found.push_back(index);
        }
    };
    visit(visit,0);
    std::sort(found.begin(),found.end());
    return found;
}

std::vector<TileMatch> WindingQueryIndex::query_points(
        std::span<const Vec> points,const std::function<TilePayload(Id)>& load) const {
    Vec lo{infinity,infinity,infinity},hi{-infinity,-infinity,-infinity};
    for (auto p:points) if (finite(p)) for (Id d=0;d<3;++d) {
        lo[d]=std::min(lo[d],p[d]);
        hi[d]=std::max(hi[d],p[d]);
    }
    std::vector<TileMatch> out;
    for (auto i:query_box(lo,hi)) {
        require(bool(load),"missing tile reader");
        auto data=load(i);
        const auto& region=regions_[i];
        auto shape=region.shape_zyx;
        check_payload(data.probability,shape,1);
        check_payload(data.phase,shape,1);
        check_payload(data.normal_xyz,shape,3);
        check_payload(data.gradient_xyz,shape,3,true);
        check_payload(data.embedding,shape,0,true);
        check_payload(data.feather,shape,1,true);
        if (region.sign<0)
            for (auto* array:{&data.normal_xyz,&data.phase,&data.gradient_xyz})
                for (auto& v:array->data) v=-v;
        out.push_back({i,region,std::move(data)});
    }
    return out;
}
} // namespace wf::flow
