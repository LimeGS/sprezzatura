#include "wf/slabs.hpp"
#include "slabs_detail.hpp"
#include "surface_pool.hpp"
#include "wf/mesh.hpp"
#include "wf/spiral.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace wf::flow {
namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(std::string("spiral turn: ") + why);
}

void validate(const TurnOptions& o) {
    check(o.h == -1 || o.h == 1, "h must be -1 or 1");
    check(o.phase >= 0 && o.phase < 1, "phase must be in [0,1)");
    check(o.surface_side == "mid" || o.surface_side == "recto" || o.surface_side == "verso",
          "unknown surface_side");
    check(o.surface_side == "mid" || o.hv_offset_sheets.has_value(), "missing hv_offset_sheets");
    if (o.hv_offset_sheets)
        check(std::abs(*o.hv_offset_sheets) < 1, "absolute HV offset must be less than one sheet");
    const auto& a = o.umbilicus;
    check(a.size() >= 2, "need two or more axis points");
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (const double x : a[i]) check(std::isfinite(x), "nonfinite axis");
        if (i == 0) continue;
        check(a[i-1][2] < a[i][2], "axis Z must increase");
        for (std::size_t k = 0; k < 3; ++k)
            check(std::isfinite(a[i][k] - a[i-1][k]), "overflow in axis increment");
    }
}

// Match numpy.interp at the ends and use the slope form in the interior.
// Half-slice samples are needed even at the edge of a cropped volume.
Vec centre(const std::vector<Vec>& axis, double z) {
    check(std::isfinite(z), "invalid slice position");
    if (z <= axis.front()[2]) return axis.front();
    if (z >= axis.back()[2]) return axis.back();
    auto it = std::upper_bound(axis.begin(), axis.end(), z,
                               [](double v, const Vec& a){ return v < a[2]; });
    const auto& a = *(it-1);
    const auto& b = *it;
    if (a[2] == z) return a;
    Vec c{0,0,z};
    for (std::size_t i = 0; i < 2; ++i) {
        c[i] = a[i] + (b[i] - a[i]) / (b[2] - a[2]) * (z - a[2]);
        check(std::isfinite(c[i]), "invalid interpolated axis");
    }
    return c;
}

// The historical mask samples the axis every half-slice. Guard against
// control points that double back between samples. A conforming tetrahedron
// belongs to exactly one Z slab, so use a conservative envelope per slab.
struct Envelope {
    double x_min, y_min, y_max;
    void include(const Vec& p) {
        x_min = std::min(x_min, p[0]);
        y_min = std::min(y_min, p[1]);
        y_max = std::max(y_max, p[1]);
    }
};

} // namespace

void slabs::guard_cut(const Mesh& mesh, const Geometry& g, std::size_t nz, const TurnOptions& o) {
    // Cache the most recent envelope only. Face order normally follows
    // ascending Z, but an exact endpoint may select a neighbouring slab.
    const auto& axis = o.umbilicus;
    Envelope e{};
    std::size_t previous = nz;
    for (const auto& f : mesh.faces) {
        const auto& a = mesh.vertices[f[0]];
        const auto& b = mesh.vertices[f[1]];
        const auto& c = mesh.vertices[f[2]];
        const double low = std::min({a[2], b[2], c[2]});
        const double high = std::max({a[2], b[2], c[2]});
        const double slab = std::floor(((low - g.origin[2]) + (high-low)/2) / g.spacing[2]);
        check(std::isfinite(slab) && slab >= 0 && slab < nz, "unresolved slab");
        const auto index = std::min(static_cast<std::size_t>(slab), nz-2);
        if (index != previous) {
            const double lo = g.origin[2] + index*g.spacing[2];
            const double hi = g.origin[2] + (index+1)*g.spacing[2];
            const auto p = centre(axis,lo);
            e = {p[0],p[1],p[1]};
            e.include(centre(axis,hi));
            auto it = std::upper_bound(axis.begin(),axis.end(),lo,
                                       [](double v,const Vec& a){return v<a[2];});
            while (it != axis.end() && (*it)[2] <= hi) e.include(*it++);
            previous = index;
        }
        check(std::max({a[0],b[0],c[0]}) < e.x_min ||
              std::min({a[1],b[1],c[1]}) > e.y_max ||
              std::max({a[1],b[1],c[1]}) < e.y_min,
              "ambiguous branch cut inside extraction cell");
    }
}
namespace {
void validate_lattice(const Shape& shape,const Geometry& g,std::size_t first_z=0) {
    for (std::size_t i=0;i<3;++i) {
        const auto n=shape[2-i];
        check(n>=2,"invalid field dimensions");
        const auto start=g.origin[i],delta=g.spacing[i];
        const auto offset=i==2 ? first_z : 0;
        const double end=start+(offset+n-1)*delta;
        check(delta>0 && std::isfinite(delta) && std::isfinite(start) && std::isfinite(end) &&
              start+delta>start && end>start+(offset+n-2)*delta,"invalid lattice geometry");
    }
}

Shape validate_field(const Array& field,const Array& mask,const Geometry& g,std::size_t first_z=0) {
    check(field.shape.size()==3,"expected a ZYX field");
    const Shape shape{field.shape[0],field.shape[1],field.shape[2]};
    validate_lattice(shape,g,first_z);
    std::size_t size=1;
    for (auto n:shape) {
        check(n<=field.data.size()/size,"invalid field dimensions");
        size*=n;
    }
    check(size==field.data.size(),"invalid field size");
    check((mask.shape.empty() && mask.data.empty()) ||
          (mask.shape==field.shape && mask.data.size()==size),"support does not match field");
    return shape;
}
} // namespace

TurnOptions parse_turn(const Json& j) {
    for (const auto& [key, value] : j.object()) {
        check(key == "umbilicus" || key == "h" || key == "phase" ||
              key == "surface_side" || key == "hv_offset_sheets", "unknown turn option");
    }
    TurnOptions o;
    const auto h = j.at("h").integer();
    check(h == -1 || h == 1, "h must be -1 or 1");
    o.h = static_cast<int>(h);
    if (j.has("phase")) o.phase = j.at("phase").number();
    if (j.has("surface_side")) o.surface_side = j.at("surface_side").str();
    if (j.has("hv_offset_sheets")) o.hv_offset_sheets = j.at("hv_offset_sheets").number();
    for (const auto& point : j.at("umbilicus").array()) {
        const auto& p = point.array();
        check(p.size() == 3, "expected axis sample in XYZ order");
        o.umbilicus.push_back({p[0].number(),p[1].number(),p[2].number()});
    }
    validate(o);
    return o;
}

double turn_level(double k, const TurnOptions& o) {
    validate(o);
    check(std::abs(k) < 0x1p52 && k == std::trunc(k), "expected an integer turn index");
    const double level = k + o.phase;
    double offset = 0;
    if (o.surface_side != "mid") {
        if (!o.hv_offset_sheets) throw std::invalid_argument("missing hv_offset_sheets");
        offset = (o.surface_side == "recto" ? -0.5 : 0.5) * *o.hv_offset_sheets;
    }
    check((o.phase == 0 || level > k) && level < k+1 && (offset == 0 || level+offset != level),
          "turn index loses phase or side offset");
    return level + offset;
}

TurnField derive_turn_field(Array field, Array mask, const Geometry& g, double step,
                            const TurnOptions& o) {
    return slabs::derive(std::move(field),std::move(mask),g,step,o,0);
}

TurnField slabs::derive(Array field, Array mask, const Geometry& g, double step,
                        const TurnOptions& o, std::size_t first_z) {
    validate(o);
    check(step > 0 && std::isfinite(step), "sheet_step must be finite and positive");
    const Shape shape = validate_field(field,mask,g,first_z);
    const std::size_t nz = shape[0], ny = shape[1], nx = shape[2];
    const std::size_t plane = ny * nx;
    const bool was_empty = mask.data.empty();
    if (was_empty) mask = {field.shape, std::vector<double>(field.data.size(), 1.0)};
    field.dtype = "<f8";
    mask.dtype = "|b1";
    const auto [dx,dy,dz] = g.spacing;
    const double core = 1.5 * std::max(dx,dy);
    check(std::isfinite(core), "invalid cut extent");
    constexpr double tau = 2 * std::numbers::pi;

    struct SliceCut {
        double b0 = 0, b1 = 0, x_min = 0, y_min = 0, y_max = 0;
    };
    std::vector<SliceCut> cuts(nz);
    for (std::size_t iz = 0; iz < nz; ++iz) {
        const double z = g.origin[2] + static_cast<double>(first_z + iz) * dz;
        const Vec a = centre(o.umbilicus, z - dz / 2);
        const Vec b = centre(o.umbilicus, z);
        const Vec c = centre(o.umbilicus, z + dz / 2);
        const double x_min = std::min({a[0], b[0], c[0]});
        const double y_min = std::min({a[1], b[1], c[1]}) - 1.5 * dy;
        const double y_max = std::max({a[1], b[1], c[1]}) + 1.5 * dy;
        check(std::isfinite(y_min) && std::isfinite(y_max), "invalid cut extent");
        cuts[iz] = {b[0], b[1], x_min, y_min, y_max};
    }

    const bool fast_core = core < 1e150;
    const double core_lo = core * (1.0 - 1e-12);
    const double core_hi = core * (1.0 + 1e-12);
    const double core2_lo = core_lo * core_lo;
    const double core2_hi = core_hi * core_hi;

    const std::size_t grain_z = std::max<std::size_t>(1, 32768 / std::max<std::size_t>(1, plane));
    detail::parallel_chunks(nz, grain_z, [&](std::size_t, std::size_t, std::size_t z_beg, std::size_t z_end) {
        for (std::size_t iz = z_beg; iz < z_end; ++iz) {
            const SliceCut sc = cuts[iz];
            std::size_t idx = iz * plane;
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = g.origin[1] + static_cast<double>(iy) * dy;
                const bool in_band = y > sc.y_min && y < sc.y_max;
                const double v = y - sc.b1;
                const bool v_fin = std::isfinite(v);
                for (std::size_t ix = 0; ix < nx; ++ix, ++idx) {
                    auto& valid = mask.data[idx];
                    auto& w = field.data[idx];
                    if (!was_empty && !valid) continue;
                    check((was_empty || valid == 1.0) && std::isfinite(w), "invalid support or observed value");
                    const double x = g.origin[0] + static_cast<double>(ix) * dx;
                    const double u = x - sc.b0;
                    check(std::isfinite(u) && v_fin, "overflow in radial coordinates");
                    bool cut = in_band && x > sc.x_min;
                    if (!cut) {
                        if (fast_core && std::abs(u) < 1e150 && std::abs(v) < 1e150) {
                            if (std::abs(u) < core && std::abs(v) < core) {
                                const double r2 = u * u + v * v;
                                if (r2 < core2_lo) cut = true;
                                else if (r2 <= core2_hi) cut = std::hypot(u, v) < core;
                            }
                        } else {
                            cut = std::hypot(u, v) < core;
                        }
                    }
                    if (cut) {
                        valid = 0;
                        continue;
                    }
                    double angle = std::atan2(v, u);
                    if (angle < 0) angle += tau;
                    w = w / step - o.h * angle / tau;
                    check(std::isfinite(w), "overflow in unwrapped field");
                }
            }
        }
    });
    return {std::move(field),std::move(mask)};
}

Mesh extract_turn(const Array& field, const Array& mask, const Geometry& g,
                  double step, double k, const TurnOptions& o) {
    const auto level = turn_level(k,o);
    auto source = derive_turn_field(field,mask,g,step,o);
    auto mesh = extract_mesh(source.field,source.mask,g,level);
    slabs::guard_cut(mesh,g,field.shape[0],o);
    return mesh;
}

Mesh slabs::extract_turn_move(Array field, Array mask, const Geometry& g,
                              double step, double k, const TurnOptions& o) {
    const auto level = turn_level(k, o);
    const std::size_t nz = field.shape.empty() ? 0 : field.shape[0];
    auto source = slabs::derive(std::move(field), std::move(mask), g, step, o, 0);
    auto mesh = extract_mesh(source.field, source.mask, g, level);
    slabs::guard_cut(mesh, g, nz, o);
    return mesh;
}
namespace {
constexpr double circle = 2 * std::numbers::pi;
struct Segment {
    Vec start, end;
    double lo, hi;
};

// One signed chart on the full positive X ray at the native Z plane.
// A missing or distant second crossing must not be treated as a cut.
struct Plane {
    std::size_t nx, ny;
    Vec origin, delta, axis;
    std::vector<double> values;
    bool blocked = false;

    double x(std::size_t i) const { return origin[0]+i*delta[0]; }
    double y(std::size_t j) const { return origin[1]+j*delta[1]; }
    double at(std::size_t i, std::size_t j) const { return values[j*nx+i]; }
    double theta(const Vec& p) const { return std::atan2(p[1]-axis[1], p[0]-axis[0]); }

    Plane(const Array& f,const Array& mask,const Geometry& g,std::size_t iz,
          double step,double level,const TurnOptions& o,double max_angle,std::size_t local_z)
        : nx(f.shape[2]), ny(f.shape[1]), origin(g.origin), delta(g.spacing),
          axis(centre(o.umbilicus,origin[2]+iz*delta[2])), values(nx*ny,NAN) {
        axis[2]=origin[2]+iz*delta[2];
        std::size_t first=0;
        while (first<nx && x(first)<=axis[0]) ++first;
        if (first==nx) { blocked=true; return; }
        for (std::size_t j=0;j<ny;++j) {
            for (std::size_t i=first;i<nx;++i) {
                const auto n=(local_z*ny+j)*nx+i;
                if (!mask.data.empty() && !mask.data[n]) continue;
                const auto s=f.data[n]/step-o.h*theta({x(i),y(j),axis[2]})/circle-level;
                check(std::isfinite(s),"invalid signed chart");
                values[j*nx+i]=s;
            }
            // Angular phase is singular in the axis-straddling cell.
            if (first && j) {
                const double reach=(x(first)-axis[0])*std::tan(max_angle);
                if (y(j)<axis[1]-reach || y(j-1)>axis[1]+reach) continue;
                double lo=INFINITY, hi=-INFINITY;
                bool observed=true;
                for (auto a:{j-1,j}) for (auto b:{first-1,first}) {
                    const auto n=(local_z*ny+a)*nx+b;
                    if (!mask.data.empty() && !mask.data[n]) observed=false;
                    const double v=f.data[n]/step-level;
                    lo=std::min(lo,v);
                    hi=std::max(hi,v);
                }
                if (observed && lo<=0.5 && hi>=-0.5) blocked=true;
            }
        }
    }

    // Marching squares on observed cells only. Reject contacts, saddles,
    // folds and disconnected segments in the angular interval of interest.
    bool trace(double left,double right,std::vector<Segment>& edges) const {
        const double low=std::tan(left), high=std::tan(right);
        for (std::size_t j=0;j<ny;++j) for (std::size_t i=0;i<nx;++i) {
            const double dx=x(i)+delta[0]-axis[0],dy=y(j)-axis[1];
            if (dx<=0 || dy<dx*low-delta[1] || dy>dx*high+delta[1]) continue;
            const double s=at(i,j);
            if (s==0 && (!i || i+1==nx || !((at(i-1,j)<0 && at(i+1,j)>0) ||
                                              (at(i-1,j)>0 && at(i+1,j)<0)))) return false;
            if (i+1==nx || j+1==ny || !std::isfinite(s)) continue;
            const double u=at(i+1,j), v=at(i,j+1), w=at(i+1,j+1);
            if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(w)) continue;
            std::array<Vec,4> pts{};
            std::size_t n=0;
            auto edge=[&](double a,double b,Vec p,Vec q) {
                if ((a>0)==(b>0)) return;
                const double t=-a/(b-a);
                for (int k=0;k<2;++k) p[k]=std::lerp(p[k],q[k],t);
                pts[n++]=p;
            };
            const Vec a{x(i),y(j),axis[2]}, b{x(i+1),y(j),axis[2]};
            const Vec c{x(i),y(j+1),axis[2]}, d{x(i+1),y(j+1),axis[2]};
            edge(s,u,a,b); edge(s,v,a,c); edge(u,w,b,d); edge(v,w,c,d);
            if (n>2) return false;
            if (!n || pts[0]==pts[1]) continue;
            auto t=theta(pts[0]),r=theta(pts[1]);
            if (r<t) { std::swap(t,r); std::swap(pts[0],pts[1]); }
            if (r<left || t>right) continue;
            if (t==r) return false;
            edges.push_back({pts[0],pts[1],t,r});
        }
        std::sort(edges.begin(),edges.end(),[](auto& a,auto& b){return a.lo<b.lo;});
        if (edges.empty() || edges.front().lo>left || edges.back().hi<right) return false;
        for (std::size_t j=1;j<edges.size();++j)
            if (edges[j-1].end!=edges[j].start) return false;
        return true;
    }
};

struct Node {
    Vec point{}, normal{};
    bool present=false, added=false;
};
using Row=std::vector<Node>;

void recover_row(Row& row,const Plane& plane,const SpiralOptions& p,double tolerance) {
    if (plane.blocked) return;
    const std::size_t width=row.size()/2;
    auto angle=[&](std::size_t j){ return (j+0.5-width)*(circle/p.columns); };
    auto a=width,b=width;
    while (a && !row[a-1].present) --a;
    while (b<row.size() && !row[b].present) ++b;
    if (a==b || a<4 || b+4>row.size()) return;
    std::vector<Segment> chain;
    if (!plane.trace(angle(a-4),angle(b+3),chain)) return;
    std::size_t k=0;
    for (std::size_t i=a-4;i<b+4;++i) {
        const auto t=angle(i);
        while (chain[k].hi<t) ++k;
        const auto& e=chain[k];
        Vec point{};
        for (int d=0;d<3;++d)
            point[d]=std::lerp(e.start[d],e.end[d],(t-e.lo)/(e.hi-e.lo));
        if (i<a || i>=b) {
            const auto& q=row[i].point;
            if (!row[i].present || std::hypot(q[0]-point[0],q[1]-point[1],q[2]-point[2])>tolerance) return;
        } else {
            const double r=std::hypot(point[0]-plane.axis[0],point[1]-plane.axis[1]);
            if (r<p.min_radius || r>p.max_radius) return;
            row[i].point=point;
        }
    }
    for (auto i=a;i<b;++i) row[i].present=row[i].added=true;
}

// Every new face must lie inside one observed, strictly monotone X bracket
// across both Z planes and all intervening Y nodes.
bool bracket(const Plane& u,const Plane& v,const Node& a,const Node& b,const Node& c,const Node& d) {
    double x0=INFINITY,y0=INFINITY,x1=-INFINITY,y1=-INFINITY;
    int count=0;
    for (auto n:{&a,&b,&c,&d}) if (n->present) {
        ++count;
        const auto& p=n->point;
        x0=std::min(x0,p[0]); y0=std::min(y0,p[1]);
        x1=std::max(x1,p[0]); y1=std::max(y1,p[1]);
    }
    if (count<3) return true;
    x0=std::floor((x0-u.origin[0])/u.delta[0]); y0=std::floor((y0-u.origin[1])/u.delta[1]);
    x1=std::ceil((x1-u.origin[0])/u.delta[0]); y1=std::ceil((y1-u.origin[1])/u.delta[1]);
    if (!(x0>=0 && y0>=0 && x1<u.nx && y1<u.ny)) return false;
    const auto low=static_cast<std::size_t>(y0),high=static_cast<std::size_t>(y1);
    for (double sign:{1.,-1.}) {
        auto bounds=[&](std::size_t i,double direction) {
            for (auto p:{&u,&v}) for (auto j=low;j<=high;++j)
                if (!(p->at(i,j)*sign*direction>0)) return false;
            return true;
        };
        std::size_t first=static_cast<std::size_t>(x0),last=static_cast<std::size_t>(x1);
        while (first && first+2>x0 && !bounds(first,-1)) --first;
        while (last+1<u.nx && last<x1+2 && !bounds(last,1)) ++last;
        if (!bounds(first,-1) || !bounds(last,1)) continue;
        for (auto p:{&u,&v}) for (auto j=low;j<=high;++j)
            for (auto i=first;i<last;++i)
                if (!(p->at(i,j)*sign < p->at(i+1,j)*sign)) return false;
        return true;
    }
    return false;
}

void assess(Row& a,Row& b,const Plane& u,const Plane& v,bool& bad_a,bool& bad_b) {
    for (std::size_t i=1;i<a.size();++i) {
        const bool x=a[i-1].added || a[i].added, y=b[i-1].added || b[i].added;
        if (!(x || y) || bracket(u,v,a[i-1],a[i],b[i-1],b[i])) continue;
        bad_a|=x;
        bad_b|=y;
    }
}

bool normals(Row& row,const Row* prev,const Row* next,const Vec& axis) {
    for (std::size_t i=1;i+1<row.size();++i) if (row[i].added) {
        const auto& p=row[i].point;
        const Vec& lower=prev && (*prev)[i].present ? (*prev)[i].point : p;
        const Vec& upper=next && (*next)[i].present ? (*next)[i].point : p;
        Vec t{},z{};
        for (int k=0;k<3;++k) {
            t[k]=row[i+1].point[k]-row[i-1].point[k];
            z[k]=upper[k]-lower[k];
        }
        auto& n=row[i].normal;
        n={t[1]*z[2]-t[2]*z[1],t[2]*z[0]-t[0]*z[2],t[0]*z[1]-t[1]*z[0]};
        const double length=std::hypot(n[0],n[1],n[2]);
        if (!(length>0 && std::isfinite(length))) return false;
        for (auto& value:n) value/=length;
        if (!(n[0]*(p[0]-axis[0])+n[1]*(p[1]-axis[1])>0)) return false;
    }
    return true;
}

void validate_grid(const Grid& grid,const SpiralOptions& p) {
    const auto h=p.rows,w=p.columns;
    check(grid.mask.shape==std::vector<std::size_t>{h,w} && grid.mask.data.size()==h*w &&
          grid.xyz.shape==std::vector<std::size_t>{h,w,3} && grid.xyz.data.size()==3*h*w &&
          grid.normals.shape==grid.xyz.shape && grid.normals.data.size()==3*h*w,"invalid cut grid");
}
} // namespace

void validate_cut_geometry(const Shape& shape,const Geometry& g,const TurnOptions& o,
                           const SpiralOptions& p) {
    validate_spiral(p);
    check(o.umbilicus==p.umbilicus && p.seam_radians==0,"expected the same positive X cut");
    const auto first=std::round((p.z_start-g.origin[2])/g.spacing[2]);
    check(first>=0 && first+p.rows<=shape[0] && p.z_step==g.spacing[2] &&
          g.origin[2]+first*g.spacing[2]==p.z_start,"expected consecutive native Z planes");
}

namespace {
void validate_samples(const Array& field,const Array& mask) {
    for (std::size_t i=0;i<field.data.size();++i) {
        const double valid=mask.data.empty()?1:mask.data[i];
        check(valid==0 || (valid==1 && std::isfinite(field.data[i])),"invalid support or observed value");
    }
}

template<class Read>
std::size_t recover(Grid& tail,Grid& head,const Shape& shape,
                    const Geometry& g,double step,double head_k,const TurnOptions& o,
                    const SpiralOptions& p,double tolerance_um,Read read) {
    const auto level=turn_level(head_k,o);
    check(&tail!=&head,"expected distinct turns");
    check(std::isfinite(tolerance_um) && tolerance_um>0,"invalid cut tolerance");
    check(step>0 && std::isfinite(step),"invalid sheet step");
    validate_grid(tail,p);
    validate_grid(head,p);
    const auto first_z=std::round((p.z_start-g.origin[2])/g.spacing[2]);
    validate_cut_geometry(shape,g,o,p);
    const auto first=static_cast<std::size_t>(first_z);
    const auto width=std::min(p.columns/4,std::max<std::size_t>(24,(24*p.columns+6399)/6400));
    if (width<4) return 0;
    const auto max_angle=(width-0.5)*circle/p.columns;
    std::vector<Row> rows(p.rows,Row(2*width));
    std::vector<unsigned char> bad(p.rows);
    std::optional<Plane> prev;
    auto index=[&](std::size_t row,std::size_t col){
        return row*p.columns+(col<width?p.columns+col-width:col-width);
    };
    for (std::size_t r=0;r<p.rows;++r) {
        Row& row=rows[r];
        for (std::size_t i=0;i<2*width;++i) {
            const auto& src=i<width?tail:head;
            const auto n=index(r,i);
            if (!src.mask.data[n]) continue;
            check(src.mask.data[n]==1,"invalid native mask");
            row[i].present=true;
            for (int d=0;d<3;++d) {
                row[i].point[d]=src.xyz.data[3*n+d];
                check(std::isfinite(row[i].point[d]),"invalid native point");
            }
        }
        auto current=read(first+r,level,max_angle);
        recover_row(row,current,p,tolerance_um);
        if (prev) {
            bool a=false,b=false;
            assess(rows[r-1],row,*prev,current,a,b);
            bad[r-1]|=a;
            bad[r]|=b;
        }
        prev=std::move(current);
    }
    std::size_t added=0;
    for (std::size_t r=0;r<p.rows;++r) {
        Row& row=rows[r];
        if (bad[r] || !normals(row,r&&!bad[r-1]?&rows[r-1]:nullptr,
                             r+1<p.rows&&!bad[r+1]?&rows[r+1]:nullptr,
                             centre(o.umbilicus,p.z_start+r*p.z_step))) continue;
        for (std::size_t i=0;i<2*width;++i) if (row[i].added) {
            auto& dst=i<width?tail:head;
            const auto n=index(r,i);
            dst.mask.data[n]=1;
            for (int d=0;d<3;++d) {
                dst.xyz.data[3*n+d]=row[i].point[d];
                dst.normals.data[3*n+d]=row[i].normal[d];
            }
            ++added;
        }
    }
    return added;
}

} // namespace

std::size_t recover_turn_cut(Grid& tail,Grid& head,const Array& field,const Array& mask,
                             const Geometry& g,double step,double head_k,const TurnOptions& o,
                             const SpiralOptions& p,double tolerance_um) {
    const auto shape=validate_field(field,mask,g);
    validate_samples(field,mask);
    return recover(tail,head,shape,g,step,head_k,o,p,tolerance_um,
        [&](std::size_t iz,double level,double angle) {
            return Plane(field,mask,g,iz,step,level,o,angle,iz);
        });
}

std::size_t recover_turn_cut(Grid& tail,Grid& head,const Path& field,const Path& mask,
                             const Geometry& g,double step,double head_k,const TurnOptions& o,
                             const SpiralOptions& p,double tolerance_um,const SlabGuardOptions& guard) {
    const slabs::Volume volume(field,mask,guard);
    validate_lattice(volume.size,g);
    return recover(tail,head,volume.size,g,step,head_k,o,p,tolerance_um,
        [&](std::size_t iz,double level,double angle) {
            auto row=volume.read_guarded(iz,iz+1,g,guard);
            validate_samples(row.field,row.mask);
            // The local slice has index zero. Use the original global plane
            // index for the physical coordinates and interpolated umbilicus.
            return Plane(row.field,row.mask,g,iz,step,level,o,angle,0);
        });
}

std::size_t recover_turn_neighbors(Grid& grid,const Array& field,const Array& mask,const Geometry& g,
                                   double step,double k,const TurnOptions& o,const SpiralOptions& p,
                                   double tolerance_um,bool recover_head,bool recover_tail) {
    const auto count=[&](){ return std::count(grid.mask.data.begin(),grid.mask.data.end(),1.); };
    const auto before=count();
    if (recover_head) {
        auto tail=spiral_grid(extract_turn(field,mask,g,step,k-o.h,o),p);
        recover_turn_cut(tail,grid,field,mask,g,step,k,o,p,tolerance_um);
    }
    if (recover_tail) {
        auto head=spiral_grid(extract_turn(field,mask,g,step,k+o.h,o),p);
        recover_turn_cut(grid,head,field,mask,g,step,k+o.h,o,p,tolerance_um);
    }
    return static_cast<std::size_t>(count()-before);
}
} // namespace wf::flow
