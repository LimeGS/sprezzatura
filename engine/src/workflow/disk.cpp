#include "wf/disk.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "wf/slim_cpu.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace wf::flow {
namespace {
using Index=std::size_t;
using Values=std::vector<double>;
using UV=std::array<double,2>;
void check(bool ok,const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
Vec diff(const Vec& a,const Vec& b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
double norm(const Vec& v) { return std::hypot(v[0],v[1],v[2]); }
struct Link {
    Index to;
    double weight;
};
using Rows=std::vector<std::vector<Link>>;
// Principal axes of the centered world coordinates. Resolve ties by
// original axis order, then align the chart with the area-weighted normal.
void project_pca(Mesh& mesh) {
    auto dot=[](Vec a,Vec b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];};
    auto cross=[](Vec a,Vec b)->Vec {
        return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
    };
    Vec mean{},normal{};
    const auto& v=mesh.vertices;
    for (auto x:v) for (Index k=0;k<3;++k) mean[k]+=x[k]/static_cast<double>(v.size());
    for (auto f:mesh.faces) {
        auto n=cross(diff(v[f[1]],v[f[0]]),diff(v[f[2]],v[f[0]]));
        for (Index k=0;k<3;++k) normal[k]+=n[k];
    }
    std::array<Vec,3> a{},axes{};
    for (auto p:v) {
        Vec x=diff(p,mean);
        for (Index i=0;i<3;++i) for (Index j=0;j<3;++j) a[i][j]+=x[i]*x[j];
    }
    for (Index i=0;i<3;++i) axes[i][i]=1;
    const double trace=a[0][0]+a[1][1]+a[2][2];
    check(trace>0 && std::isfinite(trace),"invalid covariance");
    for (int step=0;step<48;++step) {
        Index p=0,q=1;
        for (Index i=0;i<2;++i) if (std::abs(a[i][2])>std::abs(a[p][q])) {p=i;q=2;}
        if (std::abs(a[p][q])<=trace*1e-15) break;
        const auto t=0.5*std::atan2(2*a[p][q],a[p][p]-a[q][q]);
        const auto c=std::cos(t),s=std::sin(t);
        auto rotate=[&](double& x,double& y) {
            const double u=c*x+s*y;
            y=c*y-s*x;
            x=u;
        };
        for (Index i=0;i<3;++i) {
            rotate(a[p][i],a[q][i]);
            rotate(axes[p][i],axes[q][i]);
        }
        for (auto& row:a) rotate(row[p],row[q]);
    }
    std::array<Index,3> order{0,1,2};
    std::stable_sort(order.begin(),order.end(),[&](Index i,Index j){return a[i][i]>a[j][j];});
    Vec u=axes[order[0]],w=axes[order[1]];
    for (auto* axis:{&u,&w}) {
        auto largest=std::max_element(axis->begin(),axis->end(),
            [](double x,double y){return std::abs(x)<std::abs(y);});
        if (*largest<0) for (auto& x:*axis) x=-x;
    }
    if (dot(cross(u,w),normal)<0) for (auto& x:w) x=-x;
    mesh.uv.clear();
    for (auto p:v) mesh.uv.push_back({dot(diff(p,mean),u),dot(diff(p,mean),w)});
    auto low=mesh.uv.front();
    for (auto uv:mesh.uv) for (Index k:{0,1}) low[k]=std::min(low[k],uv[k]);
    for (auto& uv:mesh.uv) for (Index k:{0,1}) uv[k]-=low[k];
    check_chart(mesh,false);
}

// Stable tan(theta/2), including obtuse triangles. Add both incident
// half-angle contributions before normalizing each directed row.
Rows weights(const Mesh& mesh,bool uniform) {
    Rows rows(mesh.vertices.size());
    const auto& v=mesh.vertices;
    for (const auto& f:mesh.faces) for (Index k=0;k<3;++k) {
        const auto i=f[k], j=f[(k+1)%3], l=f[(k+2)%3];
        const auto a=diff(v[j],v[i]), b=diff(v[l],v[i]);
        const double la=norm(a), lb=norm(b);
        const double product=la*lb, dot=std::inner_product(a.begin(),a.end(),b.begin(),0.);
        const double cross=std::hypot(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]);
        const double half=dot>=0 ? cross/(product+dot) : (product-dot)/cross;
        rows[i].push_back({j,half/la});
        rows[i].push_back({l,half/lb});
    }
    for (auto& row:rows) {
        std::sort(row.begin(),row.end(),[](Link a,Link b) { return a.to<b.to; });
        Index count=0;
        for (auto link:row) {
            if (count && row[count-1].to==link.to) row[count-1].weight+=link.weight;
            else row[count++]=link;
        }
        row.resize(count);
        double total=0;
        for (auto& link:row) {
            if (uniform) link.weight=1;
            total+=link.weight;
        }
        for (auto& link:row) {
            link.weight/=total;
            check(link.weight>0 && std::isfinite(link.weight),"invalid disk weight");
        }
    }
    return rows;
}

double inner(const Values& a,const Values& b) {
    return static_cast<double>(std::inner_product(a.begin(),a.end(),b.begin(),0.L));
}

// The normalized mean-value operator is not symmetric. Solve each
// coordinate with BiCGSTAB. Recompute the true residual before acceptance.
void harmonic(Mesh& mesh,const Rows& rows,const std::vector<bool>& fixed,Index axis) {
    const Index n=rows.size();
    Values rhs(n),x(n),r(n),shadow(n),p(n),v(n),s(n),t(n);
    for (Index i=0;i<n;++i) if (!fixed[i]) {
        x[i]=mesh.uv[i][axis];
        for (auto [j,w]:rows[i]) if (fixed[j]) rhs[i]+=w*mesh.uv[j][axis];
    }
    auto apply=[&](const Values& input,Values& output) {
        for (Index i=0;i<n;++i) if (!fixed[i]) {
            double total=input[i];
            for (auto [j,w]:rows[i]) total-=w*input[j];
            output[i]=total;
        }
    };
    const double scale=inner(rhs,rhs);
    check(std::isfinite(scale),"invalid disk RHS");
    const double tolerance=scale*1e-22;
    if (scale==0) std::fill(x.begin(),x.end(),0);
    double previous=1,alpha=1,omega=1;
    bool restart=true;
    for (Index iteration=0;iteration<20000;++iteration) {
        if (restart || iteration%256==0) {
            apply(x,t);
            for (Index i=0;i<n;++i) r[i]=rhs[i]-t[i];
            if (inner(r,r)<=tolerance) {
                for (Index i=0;i<n;++i) if (!fixed[i]) mesh.uv[i][axis]=x[i];
                return;
            }
            shadow=r;
            p=r;
            restart=true;
        }
        const double rho=inner(shadow,r);
        if (!restart && rho!=0) {
            const double beta=(rho/previous)*(alpha/omega);
            for (Index i=0;i<n;++i) p[i]=r[i]+beta*(p[i]-omega*v[i]);
        }
        apply(p,v);
        const double denom=inner(shadow,v);
        if (rho==0 || denom==0) {
            // One Jacobi correction before restarting on an orthogonal shadow.
            for (Index i=0;i<n;++i) x[i]+=r[i];
            restart=true;
            continue;
        }
        alpha=rho/denom;
        for (Index i=0;i<n;++i) {
            s[i]=r[i]-alpha*v[i];
            x[i]+=alpha*p[i];
        }
        restart=true;
        if (inner(s,s)<=tolerance) continue;
        apply(s,t);
        const double tt=inner(t,t);
        check(tt>0 && std::isfinite(tt),"singular disk solve");
        omega=inner(t,s)/tt;
        if (omega==0) continue;
        for (Index i=0;i<n;++i) {
            x[i]+=omega*s[i];
            r[i]=s[i]-omega*t[i];
        }
        previous=rho;
        restart=inner(r,r)<=tolerance;
    }
    throw std::runtime_error("disk solve did not meet the true residual tolerance");
}

void initialize(Disk& disk,bool mvc) {
    auto& mesh=disk.mesh;
    const auto& ring=disk.boundary;
    const auto& v=mesh.vertices;
    std::vector<bool> fixed(v.size());
    mesh.uv.resize(v.size());
    Values length(ring.size()+1);
    for (Index i=0;i<ring.size();++i)
        length[i+1]=length[i]+norm(diff(v[ring[i]],v[ring[(i+1)%ring.size()]]));
    check(length.back()>0 && std::isfinite(length.back()),"invalid disk perimeter");
    for (Index i=0;i<ring.size();++i) {
        const double angle=2*std::numbers::pi*(length[i]/length.back());
        fixed[ring[i]]=true;
        mesh.uv[ring[i]]={std::cos(angle),std::sin(angle)};
    }
    {
        const auto rows=weights(mesh,true);
        for (Index axis:{0,1}) harmonic(mesh,rows,fixed,axis);
        double world=0,plane=0;
        UV low=mesh.uv.front();
        for (Index i=0;i<v.size();++i) {
            const auto& a=mesh.uv[i];
            for (Index k:{0,1}) low[k]=std::min(low[k],a[k]);
            for (const auto& link:rows[i]) if (i<link.to) {
                const auto& b=mesh.uv[link.to];
                world+=norm(diff(v[i],v[link.to]));
                plane+=std::hypot(a[0]-b[0],a[1]-b[1]);
            }
        }
        const double scale=world/plane;
        check(scale>0 && std::isfinite(scale),"invalid disk scale");
        for (auto& uv:mesh.uv) for (Index k:{0,1}) uv[k]=(uv[k]-low[k])*scale;
    }
    check_chart(mesh,false);
    if (mvc) {
        const auto rows=weights(mesh,false);
        for (Index axis:{0,1}) harmonic(mesh,rows,fixed,axis);
        check_chart(mesh,false);
    }
}
} // namespace

Disk prepare_disk(const Mesh& source,const std::string& method) {
    check(method=="pca" || method=="cut" || method=="tutte" || method=="mvc" || method=="arap","unknown disk method");
    auto disk=cut_component(source);
    if (method=="pca") project_pca(disk.mesh);
    else if (method!="cut") initialize(disk,method!="tutte");
    if (method=="arap") refine_arap(disk.mesh,disk.boundary);
    return disk;
}

std::string prepare_chart(const Path& config,const Path& output) {
    const auto hash=file_hash(config);
    const auto request=read_json(config);
    for (const auto& [k,value]:request.object())
        check(k=="schema" || k=="mesh" || k=="sha256" || k=="method","unknown chart option");
    check(request.at("schema").str()=="sprezzatura-chart-v1","unknown chart schema");
    const Path path=config.parent_path()/request.at("mesh").str();
    const auto digest=file_hash(path);
    if (request.has("sha256")) check(request.at("sha256").str()==digest,"mesh digest differs");
    const auto& method=request.at("method").str();
    const auto disk=prepare_disk(read_obj(path),method);
    transaction::Staging stage(output.parent_path());
    const auto& dir=stage.path();
    write_obj(dir/"mesh.obj",disk.mesh);
    save_array(dir/"parent.npy",{{disk.parent.size()},Values(disk.parent.begin(),disk.parent.end())},"<i8");
    save_array(dir/"boundary.npy",{{disk.boundary.size()},Values(disk.boundary.begin(),disk.boundary.end())},"<i8");
    const bool metric=method!="cut" && check_chart(disk.mesh,false);
    const auto text=Json(Json::Object{
        {"schema",Json(std::string("sprezzatura-chart-result-v1"))},{"method",Json(method)},
        {"source_sha256",Json(digest)},{"config_sha256",Json(hash)},
        {"mesh_sha256",Json(file_hash(dir/"mesh.obj"))},{"parent_sha256",Json(file_hash(dir/"parent.npy"))},
        {"boundary_sha256",Json(file_hash(dir/"boundary.npy"))},
        {"metric_pass",method=="cut"?Json{}:Json(metric)},{"physical_acceptance",Json(false)}
    }).dump();
    transaction::save_json(dir/"CHART.json",text);
    check(file_hash(config)==hash && file_hash(path)==digest,"chart inputs changed");
    stage.publish(output);
    return text;
}
} // namespace wf::flow
