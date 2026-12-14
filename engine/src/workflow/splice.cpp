#include "wf/splice.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "transactions.hpp"
#include "turn_input.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <set>
#include <tuple>

namespace wf::flow {
namespace {
using namespace turn_input;
namespace fs=std::filesystem;
using Id=std::int64_t;
using Quad=std::array<Count,4>;
using Face=std::array<Count,3>;
constexpr double pi=std::numbers::pi;
constexpr double tau=2*pi;
constexpr Count missing=std::numeric_limits<Count>::max();

struct Recipe {
    Axis axis;
    double origin,pitch,distance,fraction;
    Id sign;
    Count blend,fill;
};

Vec point(const GridData& g,Count i) {
    return {g.points[3*i],g.points[3*i+1],g.points[3*i+2]};
}
void validate(GridData& g) {
    for (Count i=0;i<g.valid.size();++i)
        for (Count d=0;d<3;++d) {
            auto& x=g.points[3*i+d];
            if (!g.valid[i]) x=hole;
            else check(std::isfinite(x) && std::abs(x)<=1e12,"invalid supported XYZ");
        }
}
double distance(const Vec& a,const Vec& b) {
    double x=a[0]-b[0],y=a[1]-b[1],z=a[2]-b[2];
    return std::sqrt(x*x+y*y+z*z);
}
template<class F>
void quads(const GridData& g,F visit) {
    for (Count y=0;y+1<g.rows;++y)
        for (Count x=0;x+1<g.cols;++x) {
            auto i=y*g.cols+x;
            Quad q{i,i+1,i+1+g.cols,i+g.cols};
            if (std::all_of(q.begin(),q.end(),[&](Count j){return g.valid[j];})) visit(q);
        }
}
Face triangle(const GridData& g,const Quad& q,int second) {
    if (distance(point(g,q[1]),point(g,q[3]))<=distance(point(g,q[0]),point(g,q[2])))
        return second?Face{q[1],q[2],q[3]}:Face{q[0],q[1],q[3]};
    return second?Face{q[0],q[2],q[3]}:Face{q[0],q[1],q[2]};
}
std::optional<Vec> interpolate(const GridData& g,double row,double col) {
    row-=g.first;
    if (!(row>=0 && col>=0 && row<g.rows-1 && col<g.cols-1)) return {};
    Count r=Count(row),c=Count(col),i=r*g.cols+c;
    if (!g.valid[i] || !g.valid[i+1] || !g.valid[i+g.cols] || !g.valid[i+g.cols+1]) return {};
    auto line=[&](Count j,Count d) {
        auto a=g.points[3*j+d];
        return a+(g.points[3*(j+1)+d]-a)*(col-c);
    };
    Vec p;
    for (Count d=0;d<3;++d) p[d]=line(i,d)*(1-(row-r))+line(i+g.cols,d)*(row-r);
    return p;
}
struct Turn {
    GridData base;
    std::map<Count,Vec> hits;
};
using Turns=std::map<Id,Turn>;

// Only edges of complete quads connect patch vertices. A second path must
// reconstruct the same angle, including its integer number of rotations.
struct Patch {
    const GridData& grid;
    Values angle;
    std::vector<std::vector<Quad>> components;
    Count dropped=0;
    Patch(const GridData& g,const Axis& axis):grid(g),angle(g.valid.size(),hole) {
        Flags edges(angle.size());
        quads(g,[&](const Quad& q) {
            edges[q[0]]|=1|4; edges[q[1]]|=2|4;
            edges[q[2]]|=2|8; edges[q[3]]|=1|8;
        });
        Values raw(angle.size());
        for (Count i=0;i<raw.size();++i) if (edges[i]) {
            auto p=radial(axis,&g.points[3*i]);
            raw[i]=std::atan2(p[1],p[0]);
        }
        std::vector<Count> group(angle.size(),missing),queue;
        Flags clean;
        for (Count i=0;i<angle.size();++i) if (edges[i] && group[i]==missing) {
            auto id=clean.size();
            clean.push_back(1);
            angle[i]=raw[i];
            group[i]=id;
            queue.assign(1,i);
            for (Count j=0;j<queue.size();++j) {
                auto a=queue[j];
                auto connect=[&](Count b) {
                    double step=std::remainder(raw[b]-raw[a],tau);
                    if (std::abs(step)>.99*pi) return;
                    if (group[b]==missing) {
                        group[b]=id;
                        angle[b]=angle[a]+step;
                        queue.push_back(b);
                    } else if (std::abs(angle[b]-angle[a]-step)>1e-6) clean[id]=0;
                };
                if (edges[a]&8) connect(a-g.cols);
                if (edges[a]&2) connect(a-1);
                if (edges[a]&1) connect(a+1);
                if (edges[a]&4) connect(a+g.cols);
            }
            if (!clean[id]) ++dropped;
        }
        components.resize(clean.size());
        quads(g,[&](const Quad& q) {
            auto id=group[q[0]];
            if (clean[id] && group[q[1]]==id && group[q[2]]==id && group[q[3]]==id)
                components[id].push_back(q);
        });
    }
};

struct Centre {
    Vec p{};
    Id cycle;
    double col,row;
    Centre(const Recipe& recipe,const Patch& patch,const Quad& q,Count width) {
        double theta=0;
        for (auto i:q) {
            theta+=patch.angle[i]/4;
            for (Count d=0;d<3;++d) p[d]+=patch.grid.points[3*i+d]/4;
        }
        cycle=Id(std::floor(theta/tau));
        col=(theta-cycle*tau)/tau*width-.5;
        row=(p[2]-recipe.origin)/recipe.pitch;
    }
};

struct Budget {
    Count visits=1000000000, comparisons=1000000000;
};
struct Fit {
    Id base=0;
    Count overlap=0,matched=0;
    double median=0;
};
Fit match(const Recipe& r,const Turns& turns,const std::vector<Centre>& centres,Budget& budget) {
    std::set<Id> cycles,candidates;
    for (auto& c:centres) cycles.insert(c.cycle);
    for (auto& entry:turns)
        for (auto m:cycles) {
            candidates.insert(entry.first-r.sign*m);
            check(candidates.size()<=65536,"too many turn assignments");
        }
    check(candidates.size()<=budget.comparisons/centres.size(),"patch matching budget exceeded");
    budget.comparisons-=candidates.size()*centres.size();
    Fit best;
    Values errors;
    for (auto k:candidates) {
        errors.clear();
        Count matched=0;
        for (auto& c:centres) {
            Id t=k+r.sign*c.cycle;
            auto it=turns.find(t);
            if (it==turns.end()) continue;
            auto p=interpolate(it->second.base,c.row,c.col);
            if (!p) continue;
            auto delta=distance(*p,c.p);
            errors.push_back(delta);
            bool ok=delta<=r.distance;
            for (Id other:{t-1,t+1}) {
                auto adj=turns.find(other);
                if (adj==turns.end()) continue;
                auto neighbor=interpolate(adj->second.base,c.row,c.col);
                if (neighbor && delta>=.495*distance(*p,*neighbor)) ok=false;
            }
            if (ok) ++matched;
        }
        if (errors.empty()) continue;
        std::sort(errors.begin(),errors.end());
        auto med=quantile(errors,.5);
        if (!best.overlap || med<best.median || (med==best.median && errors.size()>best.overlap))
            best={k,errors.size(),matched,med};
    }
    return best;
}

struct Vertex { double x,y; Vec p; };
void raster(Turn& turn,Vertex a,Vertex b,Vertex c,Count& budget) {
    auto& g=turn.base;
    constexpr double eps=1e-9;
    const double det=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
    const auto [xmin,xmax]=std::minmax({a.x,b.x,c.x});
    const auto [ymin,ymax]=std::minmax({a.y,b.y,c.y});
    if (std::abs(det)<=1e-12 || xmax-xmin>g.cols*.5) return;
    auto interval=[](double lo,double hi,Count start,Count length) {
        auto end=double(start+length);
        auto low=std::clamp(std::ceil(lo-eps),double(start),end);
        auto high=std::clamp(std::floor(hi+eps)+1,low,end);
        return std::pair{Count(low),Count(high)};
    };
    auto [x0,x1]=interval(xmin,xmax,0,g.cols);
    auto [y0,y1]=interval(ymin,ymax,g.first,g.rows);
    auto cells=(x1-x0)*(y1-y0);
    check(cells<=budget,"patch raster budget exceeded");
    budget-=cells;
    for (Count y=y0;y<y1;++y) for (Count x=x0;x<x1;++x) {
        double u=((b.y-c.y)*(x-c.x)+(c.x-b.x)*(y-c.y))/det;
        double v=((c.y-a.y)*(x-c.x)+(a.x-c.x)*(y-c.y))/det;
        double w=1-u-v;
        if (std::min({u,v,w}) < -eps) continue;
        auto i=(y-g.first)*g.cols+x;
        Vec p;
        for (Count d=0;d<3;++d) p[d]=u*a.p[d]+v*b.p[d]+w*c.p[d];
        auto [it,fresh]=turn.hits.try_emplace(i,p);
        if (!fresh && g.valid[i] && distance(point(g,i),p)<distance(point(g,i),it->second))
            it->second=p;
    }
}

Json integrate(const Recipe& r,Turns& turns,const Patch& patch,Budget& budget) {
    Count accepted=0;
    List records;
    Count width=turns.begin()->second.base.cols;
    for (Count id=0;id<patch.components.size();++id) {
        const auto& group=patch.components[id];
        if (group.empty()) continue;
        std::vector<Centre> centres;
        centres.reserve(group.size());
        for (auto& q:group) centres.emplace_back(r,patch,q,width);
        auto choice=match(r,turns,centres,budget);
        double fraction=choice.overlap?double(choice.matched)/choice.overlap:0;
        bool keep=choice.overlap && fraction>=r.fraction;
        Object record{{"component",number(id)},{"quads",number(group.size())},
                      {"overlapping",number(choice.overlap)},{"accepted",Json(keep)}};
        if (choice.overlap) {
            record["k_base"]=number(choice.base);
            record["satisfied"]=number(choice.matched);
            record["satisfied_fraction"]=number(fraction,8);
            record["median_distance_um"]=number(choice.median,9);
        }
        records.emplace_back(std::move(record));
        if (!keep) continue;
        ++accepted;
        std::set<Id> cycles;
        for (auto& c:centres) cycles.insert(r.sign*c.cycle);
        // Stable order resolves equal distances to the base. A triangle can
        // also touch either neighbouring turn across the angular cut.
        for (auto offset:cycles) for (int pass:{0,1}) for (Count i=0;i<group.size();++i) {
            if (r.sign*centres[i].cycle!=offset) continue;
            auto face=triangle(patch.grid,group[i],pass);
            std::array<Vertex,3> vertices;
            for (Count j=0;j<3;++j) {
                auto p=point(patch.grid,face[j]);
                double x=(patch.angle[face[j]]-centres[i].cycle*tau)/tau*width-.5;
                vertices[j]={x,(p[2]-r.origin)/r.pitch,p};
            }
            for (int shift:{0,-1,1}) {
                auto it=turns.find(choice.base+offset+r.sign*shift);
                if (it==turns.end()) continue;
                auto [a,b,c]=vertices;
                for (auto p:{&a,&b,&c}) p->x-=shift*double(width);
                raster(it->second,a,b,c,budget.visits);
            }
        }
    }
    return Json(Object{{"accepted_components",number(accepted)},{"dropped_holonomy",number(patch.dropped)},
                      {"components",Json(std::move(records))}});
}

// Separable Euclidean distance transform. First retain the closest anchor
// in each column, then find the lower envelope of equal-curvature parabolas
// across a row. Ties prefer the smaller column, then the smaller row.
Values blend(Turn& turn,Count span) {
    auto& g=turn.base;
    Count n=g.valid.size(),w=g.cols;
    Values mask(n);
    std::vector<Count> source(n,missing);
    for (const auto& [i,p]:turn.hits) {
        mask[i]=255;
        if (g.valid[i]) source[i]=i;
    }
    if (span>1 && !turn.hits.empty()) {
        for (Count i=w;i<n;++i) if (source[i]==missing) source[i]=source[i-w];
        for (Count i=n-w;i-->0;) {
            if (source[i+w]!=missing && source[i+w]>=i &&
                (source[i]==missing || source[i+w]-i<i-source[i])) source[i]=source[i+w];
        }
        std::vector<Count> envelope(w);
        Values lower(w);
        for (Count y=0;y<g.rows;++y) {
            Count begin=y*w,size=0;
            auto cost=[&](Count x) {
                double dy=double(source[begin+x]/w)-y;
                return dy*dy;
            };
            for (Count x=0;x<w;++x) {
                if (source[begin+x]==missing) continue;
                double start=0;
                while (size) {
                    auto prev=envelope[size-1];
                    start=((cost(x)+double(x)*x)-(cost(prev)+double(prev)*prev))/(2.*(x-prev));
                    if (start>lower[size-1]) break;
                    --size;
                }
                lower[size]=size?start:-std::numeric_limits<double>::infinity();
                envelope[size++]=x;
            }
            if (!size) continue;
            Count k=0;
            for (Count x=0;x<w;++x) {
                auto i=begin+x;
                if (mask[i] || !g.valid[i]) continue;
                while (k+1<size && lower[k+1]<x) ++k;
                auto col=envelope[k],j=source[begin+col];
                double dx=double(x)-col,dist=std::sqrt(dx*dx+cost(col));
                if (dist>=span) continue;
                double weight=.5*(1+std::cos(pi*dist/span));
                auto p=turn.hits.at(j);
                for (Count d=0;d<3;++d) g.points[3*i+d]+=weight*(p[d]-g.points[3*j+d]);
                mask[i]=std::clamp(std::nearbyint(254*weight),1.,254.);
            }
        }
    }
    for (const auto& [i,p]:turn.hits) {
        for (Count d=0;d<3;++d) g.points[3*i+d]=p[d];
        g.valid[i]=1;
    }
    return mask;
}

// Port of spiral_sheets.grid_mesh. Leave the cut open. Reject fold cliffs
// relative to the two median edge lengths before the native topology audit.
Mesh surface(const GridData& g,const Axis& axis) {
    auto lengths=[&](const Quad& q) {
        auto edge=[&](Count i,Count j) {return distance(point(g,q[i]),point(g,q[j]));};
        return std::array{edge(0,1),edge(3,2),edge(0,3),edge(1,2)};
    };
    auto limit=[&](Count d) {
        Values values;
        quads(g,[&](const Quad& q) {
            auto e=lengths(q);
            values.push_back(e[d]);
            values.push_back(e[d+1]);
        });
        check(!values.empty(),"empty grid mesh");
        std::sort(values.begin(),values.end());
        return 5*std::max(1e-9,quantile(values,.5));
    };
    double dx=limit(0),dy=limit(2),sense=0;
    Mesh mesh;
    std::vector<Count> ids(g.valid.size(),missing);
    for (int pass:{0,1}) quads(g,[&](const Quad& q) {
        auto e=lengths(q);
        if (e[0]>dx || e[1]>dx || e[2]>dy || e[3]>dy) return;
        auto face=triangle(g,q,pass);
        auto a=point(g,face[0]),b=point(g,face[1]),c=point(g,face[2]);
        Vec mid;
        for (Count d=0;d<3;++d) mid[d]=(a[d]+b[d]+c[d])/3;
        auto radius=radial(axis,mid.data());
        sense+=radius[0]*((b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]))
             + radius[1]*((b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]));
        for (auto index:face) ids[index]=0;
        mesh.faces.push_back(face);
    });
    for (Count i=0;i<ids.size();++i) if (ids[i]!=missing) {
        ids[i]=mesh.vertices.size();
        mesh.vertices.push_back(point(g,i));
    }
    for (auto& f:mesh.faces) {
        for (auto& i:f) i=ids[i];
        if (sense<0) std::swap(f[1],f[2]);
    }
    return mesh;
}

// A four-connected interior component has a positive-definite Dirichlet
// Laplacian. Store the lower band and reuse one factorization for XYZ.
using Region=std::vector<Count>;
void harmonic(GridData& g,const Region& region,double vertical,double horizontal,Values& filled) {
    Count n=region.size(),w=g.cols,span=0,top=g.rows,left=w,bottom=0,right=0;
    std::vector<Vec> rhs(n);
    std::vector<std::array<Count,4>> links(n);
    Vec lo{},hi{};
    lo.fill(std::numeric_limits<double>::infinity());
    hi.fill(-std::numeric_limits<double>::infinity());
    for (Count j=0;j<n;++j) {
        auto i=region[j];
        top=std::min(top,i/w);bottom=std::max(bottom,i/w);
        left=std::min(left,i%w);right=std::max(right,i%w);
        links[j].fill(missing);
        Count used=0;
        for (Count other:{i-w,i+w,i-1,i+1}) {
            if (!g.valid[other]) {
                if (other<i) {
                    auto offset=Count(std::lower_bound(region.begin(),region.end(),other)-region.begin());
                    check(offset<j && region[offset]==other,"incomplete hole");
                    links[j][used++]=offset;
                    span=std::max(span,j-offset);
                }
                continue;
            }
            auto p=point(g,other);
            for (Count d=0;d<3;++d) {
                lo[d]=std::min(lo[d],p[d]);hi[d]=std::max(hi[d],p[d]);
                rhs[j][d]+=p[d];
            }
        }
    }
    if (vertical>=0 && horizontal>=0 &&
        distance(lo,hi)>4*((bottom-top+2)*vertical+(right-left+2)*horizontal)) return;
    Values band(n*(span+1));
    auto at=[&](Count i,Count j)->double& {return band[(span+1)*i+i-j];};
    for (Count i=0;i<n;++i) {
        for (auto j:links[i]) if (j!=missing) at(i,j)=-1;
        at(i,i)=4;
        Count begin=i>span?i-span:0;
        for (Count j=begin;j<=i;++j) {
            auto& x=at(i,j);
            for (Count k=begin;k<j;++k) x-=at(i,k)*at(j,k);
            if (i==j) {
                check(x>0 && std::isfinite(x),"invalid hole factor");
                x=std::sqrt(x);
            } else x/=at(j,j);
        }
        for (Count d=0;d<3;++d) {
            for (Count j=begin;j<i;++j) rhs[i][d]-=at(i,j)*rhs[j][d];
            rhs[i][d]/=at(i,i);
        }
    }
    for (Count i=n;i-->0;) {
        for (Count d=0;d<3;++d) {
            for (Count j=i+1;j<std::min(n,i+span+1);++j) rhs[i][d]-=at(j,i)*rhs[j][d];
            rhs[i][d]/=at(i,i);
            check(std::isfinite(rhs[i][d]),"nonfinite hole solution");
            g.points[3*region[i]+d]=rhs[i][d];
        }
        filled[region[i]]=1;
        g.valid[region[i]]=1;
    }
}
Values fill_holes(GridData& g,Count limit) {
    Count w=g.cols,n=g.valid.size();
    auto spacing=[&](Count step) {
        Values lengths;
        for (Count i=step;i<n;++i)
            if ((step!=1 || i%w) && g.valid[i] && g.valid[i-step])
                lengths.push_back(distance(point(g,i),point(g,i-step)));
        if (lengths.empty()) return -1.;
        std::sort(lengths.begin(),lengths.end());
        return std::max(1e-9,quantile(lengths,.5));
    };
    double vertical=spacing(w),horizontal=spacing(1);
    Values filled(n);
    Flags seen=g.valid;
    Region region;
    for (Count i=0;i<n;++i) if (!seen[i]) {
        seen[i]=1;
        region.assign(1,i);
        bool interior=true;
        for (Count j=0;j<region.size();++j) {
            auto v=region[j];
            auto visit=[&](Count neighbor) {
                if (!seen[neighbor]) {
                    seen[neighbor]=1;
                    region.push_back(neighbor);
                }
            };
            if (v>=w) visit(v-w); else interior=false;
            if (v+w<n) visit(v+w); else interior=false;
            if (v%w) visit(v-1); else interior=false;
            if (v%w+1<w) visit(v+1); else interior=false;
        }
        if (!interior || region.size()>limit) continue;
        std::sort(region.begin(),region.end());
        harmonic(g,region,vertical,horizontal,filled);
    }
    return filled;
}

Json publish(Turns& turns,const Recipe& r,bool mesh,const Path& dir,const Json& job) {
    List summaries,items;
    auto pin=[](const Path& path) {
        return Json(Object{{"path",Json(path.filename().string())},{"sha256",Json(file_hash(path))}});
    };
    for (auto& [k,t]:turns) {
        auto mask=blend(t,r.blend);
        auto& g=t.base;
        const auto name="turn_"+std::to_string(k);
        const auto xyz_path=dir/(name+"_xyz.npy"),valid_path=dir/(name+"_valid.npy");
        const auto mask_path=dir/(name+"_splice.npy");
        Count collar=std::count_if(mask.begin(),mask.end(),[](double x){return x>0 && x<255;});
        Object report{{"turn",number(k)},{"spliced_nodes",number(t.hits.size())},{"blended_nodes",number(collar)}};
        if (r.fill) {
            auto filled=fill_holes(g,r.fill);
            auto path=dir/(name+"_filled.npy");
            report["filled_nodes"]=number(std::count(filled.begin(),filled.end(),1.));
            save_array(path,{{g.rows,g.cols},std::move(filled)},"|u1");
            report["filled_mask"]=pin(path);
        }
        if (mesh) {
            auto obj=dir/(name+".obj");
            auto grid=surface(g,r.axis);
            write_obj(obj,grid);
            report["mesh"]=pin(obj);
            report["faces"]=number(grid.faces.size());
        }
        save_array(mask_path,{{g.rows,g.cols},std::move(mask)},"|u1");
        report["splice_mask"]=pin(mask_path);
        save_array(xyz_path,{{g.rows,g.cols,3},std::move(g.points)});
        save_array(valid_path,{{g.rows,g.cols},Values(g.valid.begin(),g.valid.end())},"|u1");
        Object item{{"turn",number(k)},{"xyz",pin(xyz_path)},{"mask",pin(valid_path)},{"first_row",number(g.first)}};
        if (!g.recovered.empty()) {
            auto path=dir/(name+"_recovered.npy");
            save_array(path,{{g.rows,g.cols},Values(g.recovered.begin(),g.recovered.end())},"|u1");
            item["recovered"]=pin(path);
        }
        summaries.emplace_back(std::move(report));
        items.emplace_back(std::move(item));
    }
    transaction::save_json(dir/"quality.json",Json(Object{
        {"schema",Json(std::string("sprezzatura-spiral-quality-v1"))},{"z_step_um",job.at("z_step_um")},
        {"umbilicus",job.at("umbilicus")},{"turns",Json(std::move(items))}}).dump());
    return Json(std::move(summaries));
}

Recipe settings(const Json& job) {
    keys(job,{"schema","umbilicus","h","z_origin_um","z_step_um","turns","patches","max_distance_um",
              "min_quad_fraction","blend_cells","write_mesh","fill_max_nodes"});
    check(job.at("schema").str()=="sprezzatura-splice-v1","invalid splice schema");
    Recipe r{};
    r.sign=job.at("h").integer();
    r.origin=job.at("z_origin_um").number();
    r.pitch=job.at("z_step_um").number();
    r.distance=job.has("max_distance_um")?job.at("max_distance_um").number():150;
    r.fraction=job.has("min_quad_fraction")?job.at("min_quad_fraction").number():.90;
    r.fill=job.has("fill_max_nodes")?job.at("fill_max_nodes").size_value():0;
    r.blend=job.has("blend_cells")?job.at("blend_cells").size_value():16;
    check((r.sign==1 || r.sign==-1) && std::abs(r.origin)<=1e12 && r.pitch>=1e-9 && r.pitch<=1e12 &&
          r.distance>=0 && std::isfinite(r.distance) && r.fraction>0 && r.fraction<=1 &&
          r.blend<=65536 && r.fill<=1024,"invalid splice geometry or thresholds");
    for (const auto& a:job.at("umbilicus").array()) {
        auto p=xyz(a);
        for (auto v:p) check(std::abs(v)<=1e12,"invalid axis");
        check(r.axis.empty() || p[2]>r.axis.back()[2],"non-increasing umbilicus");
        r.axis.push_back(p);
    }
    check(r.axis.size()>=2,"axis needs two samples");
    return r;
}
} // namespace

std::string splice_turns(const Path& config,const Path& output) {
    auto file=fs::canonical(config);
    auto dest=fs::canonical(fs::absolute(output).parent_path())/output.filename();
    check(dest.has_filename() && !fs::exists(fs::symlink_status(dest)),"expected a new splice directory");
    auto hash=file_hash(file);
    auto job=read_json(file);
    auto r=settings(job);
    auto& base=job.at("turns").array();
    auto& patches=job.at("patches").array();
    check(!base.empty() && base.size()<=1024 && (!patches.empty() || r.fill) && patches.size()<=65536,
          "invalid number of splice inputs");
    Inputs sources{file.parent_path(),dest,{}};
    Turns turns;
    Count limit=16777216;
    for (auto& src:base) {
        auto k=src.at("turn").integer();
        check(k>=-2147483647 && k<=2147483647 && !turns.contains(k),"invalid or duplicate turn");
        auto g=sources.read(src,int(k),r.pitch);
        check(g.cols>=3 && g.rows>=2 && (turns.empty() || g.cols==turns.begin()->second.base.cols),
              "invalid turn dimensions");
        check(g.valid.size()<=limit,"splice grid budget exceeded");
        limit-=g.valid.size();
        validate(g);
        if (!g.recovered.empty())
            for (Count i=0;i<g.valid.size();++i)
                check(!g.recovered[i] || g.valid[i],"recovery outside valid grid");
        turns.emplace(k,Turn{std::move(g),{}});
    }
    List reports;
    Budget budget;
    for (auto& src:patches) {
        if (src.has("tifxyz")) keys(src,{"tifxyz"});
        else keys(src,{"xyz","mask"});
        auto g=sources.read(src,0,r.pitch,true);
        check(g.rows>=2,"invalid patch height");
        validate(g);
        reports.emplace_back(integrate(r,turns,Patch(g,r.axis),budget));
    }
    transaction::Staging stage(dest.parent_path());
    auto summary=publish(turns,r,job.has("write_mesh") && job.at("write_mesh").boolean(),stage.path(),job);
    Object hashes;
    for (const auto& [path,digest]:sources.hashes) {
        check(artifact_hash(path)==digest,"splice input changed");
        hashes.emplace(path.string(),Json(digest));
    }
    check(file_hash(file)==hash,"splice recipe changed");
    auto result=Json(Object{{"schema",Json(std::string("sprezzatura-splice-result-v1"))},
         {"config_sha256",Json(hash)},{"sources",Json(std::move(hashes))},{"turns",std::move(summary)},
         {"patches",Json(std::move(reports))},{"quality_sha256",Json(file_hash(stage.path()/"quality.json"))},
         {"physical_acceptance",Json(false)}}).dump();
    check(result.size()<=16*1024*1024,"splice report too large");
    transaction::save_json(stage.path()/"SPLICE.json",result);
    stage.publish(dest);
    return result;
}
} // namespace wf::flow
