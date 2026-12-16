// SPDX-License-Identifier: Apache-2.0
#include "trace_metrics.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace f9trace {
namespace {

using wf::flow::Json;
constexpr double pitch = 9.0;
constexpr double spacing = 0.5;
constexpr double cos45 = std::numbers::sqrt2 / 2;
constexpr double cos30 = std::numbers::sqrt3 / 2;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr std::size_t none = std::numeric_limits<std::size_t>::max();

double component(Point p, int axis) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }
Point operator-(Point p, Point q) { return {p.x-q.x,p.y-q.y,p.z-q.z}; }
Point operator+(Point p, Point q) { return {p.x+q.x,p.y+q.y,p.z+q.z}; }
Point operator*(Point p, double s) { return {p.x*s,p.y*s,p.z*s}; }
double dot(Point p, Point q) { return p.x*q.x+p.y*q.y+p.z*q.z; }
double square(Point p) { return dot(p,p); }
double distance(Point p, Point q) { return std::sqrt(square(p-q)); }

Json number(double value) {
    if (!std::isfinite(value)) throw std::invalid_argument("nonfinite metric");
    char buf[64];
    const auto r = std::to_chars(buf,buf+sizeof buf,value);
    if (r.ec != std::errc{}) throw std::runtime_error("metric rendering");
    return Json(Json::Number{std::string(buf,r.ptr)});
}
Json count(std::size_t n) { return Json(Json::Number{std::to_string(n)}); }
Json ratio(double numerator, double denominator) {
    return denominator > 0 ? number(numerator/denominator) : Json();
}
Json quotient(std::size_t n, std::size_t d) {
    return ratio(static_cast<double>(n),static_cast<double>(d));
}

void validate(const Curve& c, bool human) {
    if (c.family != 1 && c.family != 2 && !(human && c.family == 255))
        throw std::invalid_argument("invalid trace family");
    if (human && c.parent <= 0) throw std::invalid_argument("invalid tree ID");
    if (c.points.size()<2) throw std::invalid_argument("incomplete path");
    bool moving = false;
    for (Point p : c.points) {
        for (double x : {p.x,p.y,p.z}) {
            if (!std::isfinite(x) || std::abs(x)>1e6)
                throw std::invalid_argument("invalid trace coordinate");
        }
        moving |= distance(p,c.points.front()) > 0;
    }
    if (!moving) throw std::invalid_argument("degenerate path");
}

struct Segment {
    std::size_t path, end;
    Point a,b;
    double arc, length;
};

template<class Visit> void segments(const Curve& c, std::size_t id, Visit visit) {
    double arc = 0;
    for (std::size_t i=1; i<c.points.size(); ++i) {
        const Point a=c.points[i-1], b=c.points[i];
        const double length=distance(a,b);
        if (length>0) visit(Segment{id,i,a,b,arc,length});
        arc += length;
    }
}

// Midpoint quadrature. Segment lengths, rather than counts of annotation
// points, set the weights. Each edge is integrated separately at a bend.
template<class Visit> void samples(const Segment& s, Visit visit) {
    const auto n = std::max<std::size_t>(1,static_cast<std::size_t>(std::ceil(s.length/spacing)));
    const double ds = s.length/static_cast<double>(n);
    const Point tangent=(s.b-s.a)*(1/s.length);
    for (std::size_t i=0; i<n; ++i)
        visit(s.a+tangent*((static_cast<double>(i)+.5)*ds), tangent, ds);
}

struct Box {
    Point lo{infinity,infinity,infinity}, hi{-infinity,-infinity,-infinity};
    void add(Point p) {
        lo={std::min(lo.x,p.x), std::min(lo.y,p.y), std::min(lo.z,p.z)};
        hi={std::max(hi.x,p.x), std::max(hi.y,p.y), std::max(hi.z,p.z)};
    }
    double bound(Point p) const {
        Point closest{std::clamp(p.x,lo.x,hi.x),std::clamp(p.y,lo.y,hi.y),std::clamp(p.z,lo.z,hi.z)};
        return square(p-closest);
    }
};

struct Hit {
    std::size_t id=none;
    double d2=infinity, cosine=0, arc=0;
    bool better(const Hit& other) const {
        if (d2!=other.d2) return d2<other.d2;
        if (std::abs(cosine)!=std::abs(other.cosine)) return std::abs(cosine)>std::abs(other.cosine);
        return arc<other.arc;
    }
};

// Visit all projections inside radius and the exact nearest projection
// outside it. Bounds enclose complete segments, including long sparse edges.
class Tree {
    struct Node {
        Box box;
        std::size_t start,stop,left=none,right=none;
    };
    std::vector<Segment> edges;
    std::vector<Node> nodes;
    std::size_t build(std::size_t start, std::size_t stop) {
        Box box;
        for (std::size_t i=start; i<stop; ++i) {
            box.add(edges[i].a);
            box.add(edges[i].b);
        }
        const std::size_t id=nodes.size();
        nodes.push_back({box,start,stop});
        if (stop-start>12) {
            const Point w=box.hi-box.lo;
            const int axis = w.x>=w.y && w.x>=w.z ? 0 : w.y>=w.z ? 1 : 2;
            const auto mid = start+(stop-start)/2;
            std::nth_element(edges.data()+start,edges.data()+mid,edges.data()+stop,
                [axis](const Segment& a, const Segment& b) {
                    return component(a.a+a.b,axis)<component(b.a+b.b,axis);
                });
            nodes[id].left=build(start,mid);
            nodes[id].right=build(mid,stop);
        }
        return id;
    }

    template<class Visitor>
    void query(std::size_t node, Point p, Point t, double r2, Hit& nearest, Visitor& visit) const {
        const Node& n=nodes[node];
        if (n.left!=none) {
            auto a=n.left,b=n.right;
            double da=nodes[a].box.bound(p), db=nodes[b].box.bound(p);
            if (da>db) { std::swap(a,b); std::swap(da,db); }
            if (da<=std::max(r2,nearest.d2)) query(a,p,t,r2,nearest,visit);
            if (db<=std::max(r2,nearest.d2)) query(b,p,t,r2,nearest,visit);
            return;
        }
        for (auto i=n.start; i<n.stop; ++i) {
            const auto& e=edges[i];
            const Point u=(e.b-e.a)*(1/e.length);
            const double s=std::clamp(dot(p-e.a,u),0.,e.length);
            const double d2=square(p-(e.a+u*s));
            if (d2>std::max(r2,nearest.d2)) continue;
            const Hit h{e.path,d2,std::clamp(dot(t,u),-1.,1.),e.arc+s};
            if (h.better(nearest)) nearest=h;
            if (d2<=r2) visit(h,e);
        }
    }
public:
    Tree(const std::vector<Curve>& curves, int family) {
        for (std::size_t i=0; i<curves.size(); ++i)
            if (curves[i].family==family)
                segments(curves[i],i,[this](const Segment& s){edges.push_back(s);});
        if (!edges.empty()) build(0,edges.size());
    }
    template<class Visitor>
    Hit near(Point p, Point t, double radius, Visitor visit) const {
        Hit best;
        if (!edges.empty()) query(0,p,t,radius*radius,best,visit);
        return best;
    }
    Hit nearest(Point p, Point t) const {
        return near(p,t,0.,[](const Hit&, const Segment&){});
    }
    Hit within(Point p, Point t, double radius) const {
        Hit best{none,radius*radius};
        auto ignore=[](const Hit&, const Segment&){};
        if (!edges.empty()) query(0,p,t,0,best,ignore);
        return best;
    }
};

struct Totals {
    std::size_t runs=0,paths=0,fragments=0,recovered=0,fragmented=0;
    std::size_t crossings=0,passed=0,eligible=0,merges=0;
    double length=0,predicted=0,matched=0,longest=0,angle=0;
    double forward=0,capped=0,reverse=0,near_truth=0;

    Json report() const {
        const bool symmetric = length>0 && predicted>0 && std::isfinite(forward) && std::isfinite(reverse);
        const double f1_den = matched*predicted+near_truth*length;
        // Maxima are accumulated run by run, support sample by sample.
        const double supported = std::min(longest,matched);
        return Json(Json::Object{
            {"truth_runs",count(runs)}, {"predicted_paths",count(paths)},
            {"truth_length_um",number(length*pitch)}, {"predicted_length_um",number(predicted*pitch)},
            {"matched_length_um",number(matched*pitch)}, {"skeleton_recall",ratio(matched,length)},
            {"longest_length_um",number(supported*pitch)}, {"longest_fraction",ratio(supported,length)},
            {"fragments",count(fragments)}, {"recovered_runs",count(recovered)},
            {"fragmented_runs",count(fragmented)}, {"fragmentation_rate",quotient(fragmented,recovered)},
            {"seam_crossings",count(crossings)}, {"seam_survived",count(passed)},
            {"seam_continuity",quotient(passed,crossings)},
            {"merge_eligible_paths",count(eligible)}, {"merge_evidence_paths",count(merges)},
            {"merge_evidence_rate",quotient(merges,eligible)},
            {"axial_deg",ratio(angle*180/std::numbers::pi,matched)},
            {"distance_um",std::isfinite(forward) ? ratio(forward*pitch,length) : Json()},
            {"capped_distance_um",ratio(capped*pitch,length)},
            {"reverse_distance_um",std::isfinite(reverse) ? ratio(reverse*pitch,predicted) : Json()},
            {"predicted_near_truth_um",number(near_truth*pitch)},
            {"observed_chamfer_um",symmetric ? number(.5*pitch*(forward/length+reverse/predicted)) : Json()},
            {"observed_centerline_f1",length>0 && predicted>0 ?
                number(f1_den>0 ? std::min(1.,2*matched*near_truth/f1_den) : 0.) : Json()},
            {"cldice",Json()}, {"background_fpr",Json()}
        });
    }
};

bool crosses(const Segment& s,const Curve& curve,int axis,double cut,Point& p) {
    const double a=component(s.a,axis), b=component(s.b,axis);
    if (a==cut) return false;
    // A path that only touches a plane, or ends exactly on it, cannot
    // establish continuity across a tile face. Count a crossing once.
    std::size_t i=s.end;
    while (i<curve.points.size() && component(curve.points[i],axis)==cut) ++i;
    if (i==curve.points.size() || (a<cut)==(component(curve.points[i],axis)<cut))
        return false;
    p=s.a+(s.b-s.a)*((cut-a)/(b-a));
    return true;
}

void seams_for(const Curve& run, const Segment& edge, const Tree& tree,
               const std::vector<Curve>& paths, double tolerance, const Seams& seams, Totals& out) {
    for (int axis=0; axis<3; ++axis) {
        for (double cut : seams[static_cast<std::size_t>(axis)]) {
            Point p;
            if (!crosses(edge,run,axis,cut,p)) continue;
            ++out.crossings;
            bool found=false;
            tree.near(p,(edge.b-edge.a)*(1/edge.length),tolerance,[&](Hit h,const Segment& candidate) {
                Point q;
                if (std::abs(h.cosine)>=cos45 && crosses(candidate,paths[candidate.path],axis,cut,q) && distance(p,q)<=tolerance)
                    found=true;
            });
            if (found) ++out.passed;
        }
    }
}

struct Track {
    Hit hit;
    double length;
    std::size_t fragments;
};

// Each simultaneous candidate has its own interval and optimal cover cost.
// Ties between adjacent fragments or duplicate predictions do not produce
// extra switches. Missed or direction-incompatible samples end all intervals.
void forward(const Curve& run,const Tree& tree,const std::vector<Curve>& paths,
             double tol,const Seams& seams,Totals& out) {
    ++out.runs;
    std::vector<Track> previous,current;
    double longest=0;
    std::size_t cost=0;
    segments(run,0,[&](const Segment& edge) {
        seams_for(run,edge,tree,paths,tol,seams,out);
        samples(edge,[&](Point p,Point t,double ds) {
            current.clear();
            const Hit best=tree.near(p,t,tol,[&](Hit h,const Segment&) {
                if (std::abs(h.cosine)<cos45) return;
                for (auto& state:current) {
                    if (state.hit.id==h.id) {
                        if (h.better(state.hit)) state.hit=h;
                        return;
                    }
                }
                current.push_back({h,ds,cost+1});
            });
            out.length+=ds;
            const double d=std::sqrt(best.d2);
            out.forward+=ds*d;
            out.capped+=ds*std::min(d,2*tol);
            if (d<=tol) {
                out.matched+=ds;
                out.angle+=ds*std::acos(std::abs(best.cosine));
            }
            if (!current.empty()) cost=none;
            for (auto& item:current) {
                const Hit h=item.hit;
                for (const auto& old:previous) {
                    if (h.id!=old.hit.id || h.cosine*old.hit.cosine<=0) continue;
                    const double advance=(h.arc-old.hit.arc)*(h.cosine<0 ? -1 : 1);
                    if (advance>=-spacing && advance<=3*spacing) {
                        item.length+=old.length;
                        item.fragments=std::min(item.fragments,old.fragments);
                    }
                    break;
                }
                cost=std::min(cost,item.fragments);
                longest=std::max(longest,item.length);
            }
            previous.swap(current);
        });
    });
    out.longest+=longest;
    out.fragments+=cost;
    out.recovered+=(cost>0);
    out.fragmented+=(cost>1);
}

// Reverse distances describe support in an incomplete annotation. A path
// requires two sustained, exclusive, incompatible spans to flag a possible
// family switch. A second ID alone never supplies negative supervision.
void backward(const Curve& path,const Tree& same,const Tree& opposite,
              const std::vector<Curve>& truth,double tol,Totals& out) {
    ++out.paths;
    const double radius=std::min(1.,tol);
    std::int64_t last=0;
    int last_family=0;
    double span=0;
    std::array<std::int64_t,3> seen{};
    bool merge=false;
    segments(path,0,[&](const Segment& edge) {
        samples(edge,[&](Point p,Point t,double ds) {
            out.predicted+=ds;
            const Hit a=same.nearest(p,t);
            const double d=std::sqrt(a.d2);
            out.reverse+=ds*d;
            if (d<=tol) out.near_truth+=ds;

            const Hit b=opposite.within(p,t,radius);
            const bool on_a=d<=radius && std::abs(a.cosine)>=cos30;
            const bool on_b=b.id!=none && std::abs(b.cosine)>=cos30;
            if (on_a==on_b) {
                span=0;
                return;
            }
            const Curve& run=truth[on_a ? a.id : b.id];
            if (last!=run.parent || last_family!=run.family) span=0;
            last=run.parent;
            last_family=run.family;
            span+=ds;
            if (span>=4.) {
                auto& slot=seen[static_cast<std::size_t>(last_family)];
                auto other=seen[static_cast<std::size_t>(3-last_family)];
                if (!slot) slot=last;
                else if (slot!=last) slot=-1;
                merge|=other!=0 && (other!=last || slot==-1);
            }
        });
    });
    out.eligible+=seen[1]!=0 || seen[2]!=0;
    out.merges+=merge;
}

Totals combine(Totals a,const Totals& b) {
    a.runs+=b.runs;
    a.paths+=b.paths;
    a.fragments+=b.fragments;
    a.recovered+=b.recovered;
    a.fragmented+=b.fragmented;
    a.crossings+=b.crossings;
    a.passed+=b.passed;
    a.eligible+=b.eligible;
    a.merges+=b.merges;
    a.length+=b.length;
    a.predicted+=b.predicted;
    a.matched+=b.matched;
    a.longest+=b.longest;
    a.angle+=b.angle;
    a.forward+=b.forward;
    a.capped+=b.capped;
    a.reverse+=b.reverse;
    a.near_truth+=b.near_truth;
    return a;
}
} // namespace

Json score(const std::vector<Curve>& truth,const std::vector<Curve>& prediction,
           double tolerance,const Seams& seams) {
    if (!(std::isfinite(tolerance) && tolerance>0 && tolerance<=1e6))
        throw std::invalid_argument("invalid trace tolerance");
    for (const auto& axis:seams) {
        double previous=-infinity;
        for (double x:axis) {
            if (!std::isfinite(x) || x<=previous)
                throw std::invalid_argument("seam planes must be sorted and distinct");
            previous=x;
        }
    }
    std::size_t unknown=0;
    for (const Curve& c:truth) {
        validate(c,true);
        unknown+=c.family==255;
    }
    for (const Curve& c:prediction) validate(c,false);
    Totals v,h;
    for (int family:{1,2}) {
        Tree paths(prediction,family);
        for (const Curve& c:truth)
            if (c.family==family) forward(c,paths,prediction,tolerance,seams,family==1 ? v : h);
    }
    if (!prediction.empty()) {
        Tree vertical(truth,1), horizontal(truth,2);
        for (const Curve& c:prediction) {
            if (c.family==1) backward(c,vertical,horizontal,truth,tolerance,v);
            else backward(c,horizontal,vertical,truth,tolerance,h);
        }
    }
    return Json(Json::Object{
        {"all",combine(v,h).report()}, {"v",v.report()}, {"h",h.report()},
        {"excluded_ambiguous_runs",count(unknown)}, {"tolerance_voxels",number(tolerance)},
        {"pitch_um",number(pitch)}, {"quadrature_max_voxels",number(spacing)},
        {"distance_cap_um",number(2*tolerance*pitch)}
    });
}
} // namespace f9trace
