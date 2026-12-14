#include "wf/sheet_checks.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "wf/chart_checkpoint.hpp"
#include "afv_detail.hpp"
#include "transactions.hpp"
#include <charconv>

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace wf::flow {
namespace {
using Index=std::size_t;
using Edge=SheetEdge;
using UV=SheetUV;
using Face=std::array<Index,3>;
namespace fs=std::filesystem;
void check(bool ok,const char* error) {
    if (!ok) throw std::invalid_argument(error);
}
template<class T> bool finite(const T& v) {
    return std::all_of(v.begin(),v.end(),[](auto x){return std::isfinite(x);});
}
template<class T> T sub(T a,const T& b) {
    for(Index i=0;i<a.size();++i) a[i]-=b[i];
    return a;
}
double det(UV x,UV y){return x[0]*y[1]-x[1]*y[0];}
double area2(Vec x,Vec y) {
    return std::hypot(x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]);
}
double dot(Vec x,Vec y){return std::inner_product(x.begin(),x.end(),y.begin(),0.);}
Edge ordered(Index a,Index b){return {std::min(a,b),std::max(a,b)};}
void indices(const Mesh& m) {
    check(!m.faces.empty() && m.uv.size()==m.vertices.size(),"missing UV or faces");
    for (auto& f:m.faces) for (auto i:f) check(i<m.uv.size(),"invalid sheet index");
    for (auto& v:m.vertices) check(finite(v),"invalid sheet vertex");
}
void axis(std::span<const Vec> cp) {
    check(cp.size()>=2,"insufficient centerline points");
    for (Index i=0;i<cp.size();++i)
        check(finite(cp[i]) && (!i || cp[i-1][2]<cp[i][2]),"invalid sheet centerline");
}
UV center(std::span<const Vec> cp,double z) {
    axis(cp);
    auto it=std::upper_bound(cp.begin(),cp.end(),z,[](double v,Vec q){return v<q[2];});
    if (it==cp.begin()) return {it->at(0),it->at(1)};
    if (it==cp.end()) return {cp.back()[0],cp.back()[1]};
    auto a=*(it-1),b=*it;
    double t=(z-a[2])/(b[2]-a[2]);
    return {std::lerp(a[0],b[0],t),std::lerp(a[1],b[1],t)};
}
} // namespace

SheetCalibration scale_uv_to_world(const Mesh& mesh) {
    indices(mesh);
    std::set<Face> seen;
    std::map<Edge,int> edges;
    for (auto f:mesh.faces) {
        auto a=mesh.vertices[f[0]],b=mesh.vertices[f[1]],c=mesh.vertices[f[2]];
        check(area2(sub(b,a),sub(c,a))>1e-12,"degenerate source face");
        for (Index i=0;i<3;++i) {
            auto x=f[i],y=f[(i+1)%3];
            auto [it,added]=edges.emplace(ordered(x,y),x<y?1:-1);
            if (!added) {
                check(it->second==(x<y?-1:1),"invalid sheet edge incidence");
                it->second=0;
            }
        }
        std::sort(f.begin(),f.end());
        check(seen.insert(f).second,"duplicate source face");
    }
    SheetCalibration out;
    out.mesh=mesh;
    out.unique_edges=edges.size();
    for (const auto& item:edges) {
        auto [a,b]=item.first;
        auto v=sub(mesh.vertices[b],mesh.vertices[a]);
        auto uv=sub(mesh.uv[b],mesh.uv[a]);
        double length=std::hypot(uv[0],uv[1]);
        check(length>0 && std::isfinite(length),"collapsed UV edge");
        out.xyz_edge_sum+=std::hypot(v[0],v[1],v[2]);
        out.uv_edge_sum+=length;
    }
    out.scale=out.xyz_edge_sum/out.uv_edge_sum;
    check(out.scale>0 && std::isfinite(out.scale),"invalid sheet calibration");
    auto& low=out.removed_origin;
    low=mesh.uv.front();
    for (auto uv:mesh.uv) {
        check(finite(uv),"invalid UV");
        for (int d=0;d<2;++d) low[d]=std::min(low[d],uv[d]);
    }
    for (auto& uv:out.mesh.uv) {
        for (int d=0;d<2;++d) uv[d]=(uv[d]-low[d])*out.scale;
        check(finite(uv),"nonfinite scaled UV");
    }
    return out;
}

SheetCalibration calibrate_sheet(const Mesh& mesh) {
    auto out=scale_uv_to_world(mesh);
    // Fit Z to centered, isotropically calibrated UV. Orthogonalize
    // the second column before solving the two-variable least squares.
    auto& uv=out.mesh.uv;
    std::array<long double,3> mean{};
    for (Index i=0;i<uv.size();++i) {
        for (int d=0;d<2;++d) mean[d]+=uv[i][d];
        mean[2]+=mesh.vertices[i][2];
    }
    for (auto& m:mean) m/=uv.size();
    long double xx=0,xy=0,xz=0,zz=0;
    for (Index i=0;i<uv.size();++i) {
        auto x=uv[i][0]-mean[0],y=uv[i][1]-mean[1],z=mesh.vertices[i][2]-mean[2];
        xx+=x*x;xy+=x*y;xz+=x*z;zz+=z*z;
    }
    check(xx>0 && zz>0,"no sheet Z orientation");
    long double yy=0,yz=0;
    for (Index i=0;i<uv.size();++i) {
        auto y=uv[i][1]-mean[1]-(uv[i][0]-mean[0])*xy/xx;
        yy+=y*y;yz+=y*(mesh.vertices[i][2]-mean[2]);
    }
    check(yy>0,"singular UV chart");
    auto b=yz/yy,a=(xz-b*xy)/xx;
    auto norm=std::hypot(a,b);
    check(std::isfinite(norm) && norm>1e-12,"no fitted Z direction");
    double dx=a/norm,dy=b/norm;
    out.z_direction={dx,dy};
    long double cov=0,var=0;
    for (Index i=0;i<uv.size();++i) {
        auto [x,y]=uv[i];
        uv[i]={x*dy-y*dx,x*dx+y*dy};
        check(finite(uv[i]),"nonfinite calibrated UV");
        auto v=uv[i][1]-(mean[0]*dx+mean[1]*dy);
        cov+=v*(mesh.vertices[i][2]-mean[2]);
        var+=v*v;
    }
    out.z_correlation=cov/std::sqrt(var*zz);
    check(std::isfinite(out.z_correlation),"invalid sheet Z correlation");
    return out;
}

SheetAnchor reference_anchor(const Mesh& mesh,std::span<const Vec> cp,double z) {
    indices(mesh);
    check(std::isfinite(z),"invalid anchor Z");
    auto origin=center(cp,z);
    std::set<Edge> edges;
    for (auto& f:mesh.faces) for (Index i=0;i<3;++i) edges.insert(ordered(f[i],f[(i+1)%3]));
    std::optional<SheetAnchor> best;
    double rank=0;
    for (auto [i,j]:edges) {
        auto a=mesh.vertices[i],b=mesh.vertices[j];
        if (a[2]==b[2] || z<std::min(a[2],b[2]) || z>std::max(a[2],b[2])) continue;
        SheetAnchor q;
        q.edge={i,j};
        q.weight=(z-a[2])/(b[2]-a[2]);
        for (int d=0;d<3;++d) q.xyz[d]=a[d]+q.weight*(b[d]-a[d]);
        for (int d=0;d<2;++d) q.uv[d]=mesh.uv[i][d]+q.weight*(mesh.uv[j][d]-mesh.uv[i][d]);
        check(finite(q.xyz) && finite(q.uv),"nonfinite anchor");
        q.angle=std::atan2(q.xyz[1]-origin[1],q.xyz[0]-origin[0]);
        auto score=std::nearbyint(std::abs(q.angle)*1e12);
        if (!best || score<rank || (score==rank && q.uv[0]<best->uv[0])) {
            best=q;
            rank=score;
        }
    }
    check(best.has_value(),"reference height outside nonhorizontal sheet edges");
    return *best;
}

SheetQuality sheet_quality(const Mesh& m) {
    indices(m);
    SheetQuality out;
    double total=0;
    std::vector<double> errors;
    for (auto [i,j,k]:m.faces) {
        auto a=sub(m.vertices[j],m.vertices[i]),b=sub(m.vertices[k],m.vertices[i]);
        auto u=sub(m.uv[j],m.uv[i]),v=sub(m.uv[k],m.uv[i]);
        auto d=det(u,v),area=.5*area2(a,b);
        total+=area;
        double high=0,low=0;
        if (d>0 && std::isfinite(d)) {
            Vec x{},y{};
            for (int l=0;l<3;++l) {
                x[l]=(v[1]*a[l]-u[1]*b[l])/d;
                y[l]=(u[0]*b[l]-v[0]*a[l])/d;
            }
            auto xx=dot(x,x),yy=dot(y,y);
            high=std::sqrt(.5*(xx+yy+std::hypot(xx-yy,2*dot(x,y))));
            if (high>0) low=area2(x,y)/high;
        }
        bool valid=low>0 && std::isfinite(high) && std::isfinite(low);
        double error=std::max(std::abs(high-1),std::abs(low-1));
        bool visible=valid && high<=2 && low>=.5 && high/low<=1.25;
        bool scientific=valid && error<=.02;
        out.display.push_back(visible);
        out.scientific.push_back(scientific);
        if (valid) errors.push_back(error); else out.invalid_fraction+=area;
        if (visible) out.display_fraction+=area;
        if (scientific) out.scientific_fraction+=area;
    }
    check(total>0 && std::isfinite(total),"invalid sheet area");
    out.display_fraction/=total;
    out.scientific_fraction/=total;
    out.invalid_fraction/=total;
    if (!errors.empty()) {
        std::sort(errors.begin(),errors.end());
        double at=.95*(errors.size()-1);
        auto i=Index(at);
        out.p95_metric_error=std::lerp(errors[i],errors[std::min(i+1,errors.size()-1)],at-i);
    }
    return out;
}

std::vector<SheetEdge> domain_edges(const Mesh& mesh,std::span<const unsigned char> eligible) {
    indices(mesh);
    check(eligible.size()==mesh.faces.size(),"invalid sheet eligibility");
    std::map<Edge,Index> counts;
    for (Index i=0;i<mesh.faces.size();++i) if (eligible[i]) {
        auto& f=mesh.faces[i];
        auto a=mesh.uv[f[0]],b=mesh.uv[f[1]],c=mesh.uv[f[2]];
        if (!finite(a) || !finite(b) || !finite(c) || !(det(sub(b,a),sub(c,a))>0)) continue;
        for (Index k=0;k<3;++k) ++counts[ordered(f[k],f[(k+1)%3])];
    }
    std::vector<Edge> result;
    for (auto [edge,n]:counts) if (n!=2) result.push_back(edge);
    return result;
}

namespace {
Path pinned_file(const Path& dir,const std::string& name) {
    Path file=dir;
    check(!name.empty() && name.find('\0')==std::string::npos && Path(name).is_relative(),
          "expected a relative sheet path");
    for (auto& p:Path(name)) {
        check(!p.empty() && p!="." && p!="..","invalid sheet payload");
        file/=p;
        check(!fs::is_symlink(file),"symlink in sheet payload");
    }
    check(fs::is_regular_file(file),"missing sheet payload");
    return file;
}
bool digest(const std::string& text) {
    return text.size()==64 && text.find_first_not_of("0123456789abcdef")==std::string::npos;
}
Index as_index(double x) {
    check(x>=0 && x<=0x1p53 && std::trunc(x)==x,"invalid source row or ID");
    return Index(x);
}
void integer_array(const Array& a) {
    check(a.dtype.find_first_of("iu")!=std::string::npos,"expected integer source IDs");
}
std::vector<Index> read_ids(const Path& file,const char* name,Index size) {
    auto a=load_npz(file,name);
    integer_array(a);
    check(a.shape==std::vector<Index>{size},"sheet ID length differs");
    std::vector<Index> result;
    result.reserve(size);
    for (auto x:a.data) result.push_back(as_index(x));
    return result;
}
SheetLevel read_level(const Path& file,bool principal) {
    SheetLevel out;
    auto& m=out.mesh;
    auto read=[&](const char* key,Index width,Index maximum) {
        auto a=load_npz(file,key);
        check(a.shape.size()==2 && a.shape[1]==width && a.shape[0]<=maximum,"invalid sheet array shape");
        return a;
    };
    {
        auto a=read("world",3,1000000);
        m.vertices.resize(a.shape[0]);
        for (Index i=0;i<m.vertices.size();++i) {
            std::copy_n(a.data.begin()+3*i,3,m.vertices[i].begin());
            check(finite(m.vertices[i]),"nonfinite prepared sheet");
        }
    }
    {
        auto a=read("faces",3,2000000);
        integer_array(a);
        m.faces.resize(a.shape[0]);
        for (Index i=0;i<m.faces.size();++i) for (Index j=0;j<3;++j) {
            auto v=as_index(a.data[3*i+j]);
            check(v<m.vertices.size(),"invalid prepared face");
            m.faces[i][j]=v;
        }
    }
    if (principal) {
        auto a=read("uv",2,m.vertices.size());
        check(a.shape[0]==m.vertices.size(),"missing prepared UV");
        m.uv.resize(m.vertices.size());
        for (Index i=0;i<m.uv.size();++i) m.uv[i]={a.data[2*i],a.data[2*i+1]};
    }
    out.vertex_ids=read_ids(file,"source_vertex_ids",m.vertices.size());
    out.face_ids=read_ids(file,"source_face_ids",m.faces.size());
    return out;
}
} // namespace

PreparedSheet load_prepared_sheet(const Path& dir,const std::string& expected) {
    check(fs::is_directory(fs::symlink_status(dir)),"sheet directory required");
    auto manifest=pinned_file(dir,"PREPARED.json");
    check(file_hash(manifest)==expected,"sheet manifest digest differs");
    auto record=read_json(manifest);
    auto& files=record.at("files");
    check(record.at("status").str()=="CONSTANT_W_INITIALIZED","incomplete prepared sheet");
    for (auto* key:{"initial-map.npz","disconnected-source.npz","inputmesh.obj","MESH.json"})
        check(files.has(key),"unbound prepared sheet payload");
    auto verify=[&] {
        check(file_hash(manifest)==expected,"prepared sheet changed");
        for (const auto& [name,hash]:files.object())
            check(file_hash(pinned_file(dir,name))==hash.str(),"prepared payload hash differs");
    };
    verify();
    PreparedSheet out;
    auto mesh=read_json(dir/"MESH.json");
    auto step=mesh.at("metadata").at("sheet_step").number();
    out.w=record.at("w").number();
    out.level=record.at("level_index").size_value();
    out.database_sha256=record.at("source_database_sha256").str();
    out.manifest_sha256=record.at("source_manifest_sha256").str();
    check(digest(out.manifest_sha256) && digest(out.database_sha256) && step>0 &&
          mesh.at("database_sha256").str()==out.database_sha256 &&
          mesh.at("metadata").dump()==record.at("source_geometry").dump(),"invalid prepared source identity");
    bool found=false;
    for (auto& level:mesh.at("levels").array()) if (level.at("id").size_value()==out.level) {
        check(!found && std::abs(level.at("level").number()/step-out.w)<=1e-10,"mismatched sheet W");
        found=true;
    }
    check(found,"missing sheet level");
    if (record.has("centerline")) {
        for (auto& p:record.at("centerline").array()) {
            auto& a=p.array();
            check(a.size()==3,"invalid centerline XYZ");
            out.centerline.push_back({a[0].number(),a[1].number(),a[2].number()});
        }
        axis(out.centerline);
    }
    auto data=dir/"initial-map.npz";
    out.principal=read_level(data,true);
    out.disconnected=read_level(dir/"disconnected-source.npz",false);
    auto& m=out.principal.mesh;
    out.vertex_rows=read_ids(data,"source_vertex_rows",m.vertices.size());
    out.face_rows=read_ids(data,"source_face_rows",m.faces.size());
    auto obj=read_obj(dir/"inputmesh.obj");
    check(m.vertices==obj.vertices && m.faces==obj.faces && m.uv==obj.uv,"prepared OBJ and map differ");
    check(record.at("principal_faces").size_value()==m.faces.size() &&
          record.at("disconnected_faces").size_value()==out.disconnected.mesh.faces.size() &&
          record.at("source_faces").size_value()==m.faces.size()+out.disconnected.mesh.faces.size(),
          "prepared face counts differ");
    verify();
    return out;
}

SheetCheck validate_sheet(const PreparedSheet& p,const SheetLevel& source,const Mesh& solved,double z) {
    const auto& original=source.mesh;
    check(source.vertex_ids.size()==original.vertices.size() && source.face_ids.size()==original.faces.size(),
          "source identity length differs");
    auto table=[](const std::vector<Index>& ids) {
        std::map<Index,Index> rows;
        for (Index i=0;i<ids.size();++i) check(rows.emplace(ids[i],i).second,"duplicate sheet source ID");
        return rows;
    };
    auto vertices=table(source.vertex_ids),faces=table(source.face_ids);
    std::vector<bool> used(original.faces.size());
    for (const auto* part:{&p.principal,&p.disconnected}) {
        auto& m=part->mesh;
        bool main=part==&p.principal;
        check(part->vertex_ids.size()==m.vertices.size() && part->face_ids.size()==m.faces.size() &&
              (!main || (p.vertex_rows.size()==m.vertices.size() && p.face_rows.size()==m.faces.size())),
              "invalid sheet provenance shape");
        std::vector<Index> rows;
        for (Index i=0;i<m.vertices.size();++i) {
            auto it=vertices.find(part->vertex_ids[i]);
            check(it!=vertices.end() && (!main || p.vertex_rows[i]==it->second) &&
                  original.vertices[it->second]==m.vertices[i] && finite(m.vertices[i]),"source vertex differs");
            rows.push_back(it->second);
        }
        for (Index i=0;i<m.faces.size();++i) {
            auto it=faces.find(part->face_ids[i]);
            check(it!=faces.end() && (!main || p.face_rows[i]==it->second) && !used[it->second],
                  "unknown or repeated source face");
            used[it->second]=true;
            for (int k=0;k<3;++k) {
                auto v=m.faces[i][k];
                check(v<rows.size() && rows[v]==original.faces[it->second][k],"source triangle differs");
            }
        }
    }
    check(std::all_of(used.begin(),used.end(),[](bool v){return v;}),"incomplete source face inventory");
    check(p.principal.mesh.vertices==solved.vertices && p.principal.mesh.faces==solved.faces,
          "sheet solve changed source geometry");
    SheetCheck out;
    out.calibration=calibrate_sheet(solved);
    auto& mesh=out.calibration.mesh;
    out.passes_native_metric=check_chart(mesh,false);
    out.quality=sheet_quality(mesh);
    check(out.quality.invalid_fraction==0 && out.quality.display_fraction>0,"invalid calibrated sheet");
    out.anchor=reference_anchor(mesh,p.centerline,z);
    return out;
}

namespace {
template<class Box> void extend(Box& a,const Box& b) {
    for (int d=0;d<2;++d) {
        a[d]=std::min(a[d],b[d]);
        a[d+2]=std::max(a[d+2],b[d+2]);
    }
}
} // namespace

SheetPixelBounds::Box SheetPixelBounds::leaf(Index i) const {
    if (narrow_.empty()) return wide_[i];
    const auto& b=narrow_[i];
    return {b[0],b[1],b[2],b[3]};
}
SheetPixelBounds::SheetPixelBounds(const Mesh& m,SheetUV start,double pitch,Index width,
                                   Index height,Index budget):width_(width),height_(height),count_(m.faces.size()) {
    indices(m);
    check(width && height && width<=UINT32_MAX && height<=UINT32_MAX &&
          pitch>0 && std::isfinite(pitch) && finite(start),"invalid pixel grid");
    bool narrow=std::max(width,height)<=65536;
    Index bytes=narrow?8:16;
    check(budget>=bytes && count_<=std::numeric_limits<Index>::max()/bytes,"invalid pixel box budget");
    group_=1+(count_-1)/(budget/bytes);
    Index size=1+(count_-1)/group_;
    if (narrow) narrow_.resize(size); else wide_.resize(size);
    for (Index i=0;i<count_;i+=group_) {
        Box box{UINT32_MAX,UINT32_MAX,0,0};
        for (Index j=i;j<std::min(i+group_,count_);++j) for (auto v:m.faces[j]) {
            auto uv=m.uv[v];
            check(finite(uv),"invalid sheet pixel UV");
            auto x=std::clamp((uv[0]-start[0])/pitch,0.,double(width-1));
            auto y=std::clamp((start[1]-uv[1])/pitch,0.,double(height-1));
            extend(box,Box{std::uint32_t(x),std::uint32_t(y),std::uint32_t(std::ceil(x)),std::uint32_t(std::ceil(y))});
        }
        auto k=i/group_;
        if (narrow) std::copy(box.begin(),box.end(),narrow_[k].begin()); else wide_[k]=box;
        if (k%256==0) blocks_.push_back(box); else extend(blocks_.back(),box);
    }
}

void SheetPixelBounds::batches(Index x,Index y,Index width,Index height,
                                const std::function<void(std::span<const Index>)>& emit) const {
    check(x<width_ && y<height_ && width>0 && height>0 && width<=width_-x && height<=height_-y && emit,
          "invalid sheet tile");
    auto hits=[&](const Box& b){return b[0]<x+width && b[1]<y+height && b[2]>=x && b[3]>=y;};
    std::vector<Index> batch;
    for (Index k=0;k<blocks_.size();++k) if (hits(blocks_[k])) {
        batch.clear();
        for (Index i=k*256;i<std::min((k+1)*256,narrow_.size()+wide_.size());++i)
            if (hits(leaf(i))) for (Index j=i*group_;j<std::min(count_,(i+1)*group_);++j) batch.push_back(j);
        if (!batch.empty()) emit(batch);
    }
}

SheetCoverage sheet_coverage(const Mesh& source,std::span<const Index> rows,
                             std::span<const Index> components) {
    check(rows.size()==components.size(),"expected one component ID per mapped face");
    SheetCoverage result;
    result.source_faces=source.faces.size();
    result.mapped_faces=rows.size();
    std::vector<bool> mapped(source.faces.size());
    for (auto i:rows) {
        check(i<mapped.size() && !mapped[i],"invalid or repeated mapped face");
        mapped[i]=true;
    }
    result.components=std::set<Index>(components.begin(),components.end()).size();
    for (Index i=0;i<source.faces.size();++i) {
        auto [a,b,c]=source.faces[i];
        auto p=source.vertices.at(a);
        double area=.5*area2(sub(source.vertices.at(b),p),sub(source.vertices.at(c),p));
        result.source_area+=area;
        if (mapped[i]) result.mapped_area+=area;
    }
    check(result.source_area>0 && std::isfinite(result.source_area),"invalid source area");
    result.coverage_fraction=result.mapped_area/result.source_area;
    return result;
}

Array sample_volume(const Path& path,const std::array<std::vector<Index>,3>& axes) {
    ArrayReader reader(path);
    auto& dimensions=reader.shape();
    auto& chunks=reader.chunks();
    check(dimensions.size()==3,"expected a three-dimensional volume");
    Index count=1;
    Array out;
    for (auto& a:axes) {
        check(!a.empty() && a.size()<=(64u<<20)/count,"invalid Cartesian sample shape");
        count*=a.size();
        out.shape.push_back(a.size());
    }
    struct Group {
        Index lo=std::numeric_limits<Index>::max(),hi=0;
        std::vector<Index> positions;
    };
    std::array<std::map<Index,Group>,3> groups;
    for (Index d=0;d<3;++d) {
        // Local NPY arrays have no storage chunks. Use small virtual
        // chunks to avoid materializing a large sparse bounding box.
        Index step=chunks.empty()?32:chunks.at(d);
        for (Index i=0;i<axes[d].size();++i) {
            auto v=axes[d][i];
            check(v<dimensions[d],"sample index outside volume");
            auto& g=groups[d][v/step];
            g.lo=std::min(g.lo,v);
            g.hi=std::max(g.hi,v+1);
            g.positions.push_back(i);
        }
    }
    out.data.resize(count);
    for (auto& z:groups[0]) for (auto& y:groups[1]) for (auto& x:groups[2]) {
        auto& a=z.second;
        auto& b=y.second;
        auto& c=x.second;
        auto tile=reader.crop({a.lo,b.lo,c.lo},{a.hi,b.hi,c.hi});
        out.dtype=tile.dtype;
        for (auto i:a.positions) for (auto j:b.positions) for (auto k:c.positions) {
            Index local=((axes[0][i]-a.lo)*tile.shape[1]+axes[1][j]-b.lo)*tile.shape[2]+axes[2][k]-c.lo;
            out.data[(i*out.shape[1]+j)*out.shape[2]+k]=tile.data[local];
        }
    }
    return out;
}

namespace {
struct Ledger {
    afv_detail::Database db;
    std::optional<afv_detail::Query> rows;
    std::string key,sha;
    bool active=false;
    explicit Ledger(const Path& file):db(afv_detail::open_database(fs::canonical(file))) {
        using afv_detail::Query;
        Query(db.get(),"PRAGMA query_only=ON").execute();
        Query(db.get(),"PRAGMA trusted_schema=OFF").execute();
        Query schema(db.get(),"SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks'");
        check(schema.next() && schema.text(0).starts_with("CREATE TABLE ") && !schema.next(),
              "expected a CT chunks table");
        rows.emplace(db.get(),"SELECT key,sha FROM chunks ORDER BY key COLLATE BINARY");
        advance();
    }
    void advance() {
        active=rows->next();
        if (!active) return;
        auto next=rows->text(0);
        sha=rows->text(1);
        check(next>key && next.find('\0')==std::string::npos && digest(sha),"invalid CT ledger");
        key=std::move(next);
    }
};
} // namespace

Json verify_level(const Path& level,const Json& identity,const Path& current) {
    check(fs::is_directory(fs::symlink_status(level)) && fs::is_regular_file(fs::symlink_status(current)),
          "expected a level directory and current CT ledger");
    auto manifest=pinned_file(level,"LEVEL.json"),old=pinned_file(level,"ct-used.sqlite");
    auto before=file_hash(manifest),old_hash=file_hash(old),current_hash=file_hash(current);
    const auto record=read_json(manifest);
    check(record.at("identity").dump()==identity.dump(),"matrix level identity changed");
    auto verify=[&] {
        afv_detail::checkpointed(old);
        afv_detail::checkpointed(current);
        check(file_hash(manifest)==before && file_hash(old)==old_hash && file_hash(current)==current_hash,
              "matrix verification inputs changed");
        for (const auto& [name,sha]:record.at("files").object())
            check(file_hash(pinned_file(level,name))==sha.str(),"matrix payload differs");
    };
    verify();
    Ledger source(old),fresh(current);
    while (source.active) {
        while (fresh.active && fresh.key<source.key) fresh.advance();
        check(fresh.active && fresh.key==source.key && fresh.sha==source.sha,"CT provenance lost");
        source.advance();
    }
    while (fresh.active) fresh.advance();
    verify();
    return record;
}

void verify_missing_ct(const Path& root,const Json& record) {
    check(fs::is_directory(fs::symlink_status(root)) && record.is_object(),"invalid local CT volume");
    if (!record.has("unavailable_ct_chunks")) return;
    for (auto& key:record.at("unavailable_ct_chunks").array()) {
        const Path name(key.str());
        check(!name.empty() && name.is_relative() && key.str().find('\0')==std::string::npos,
              "expected a relative CT chunk");
        Path path=root;
        for (auto& part:name) {
            check(part!=".." && part!="." && !part.empty(),"invalid CT chunk path");
            path/=part;
            if (path!=root/name) {
                auto status=fs::symlink_status(path);
                check(status.type()==fs::file_type::not_found || fs::is_directory(status),
                      "unsafe CT path component");
            }
        }
        check(fs::symlink_status(path).type()==fs::file_type::not_found,"CT availability changed");
    }
}

Json publish_checkpoint(const Path& root,const Path& original,const Mesh& solved,
                        const std::string& identity_sha256,const std::string& previous_latest_sha256,
                        Index iterations,double energy,bool converged) {
    check(iterations && iterations<=200 && energy>0 && std::isfinite(energy),"invalid chart progress");
    check(fs::is_directory(fs::symlink_status(root)) && fs::is_regular_file(fs::symlink_status(original)),
          "invalid chart publication paths");
    transaction::Lease lease(root,false);
    const auto id=pinned_file(root,"IDENTITY.json"),latest=root/"LATEST.json";
    check(file_hash(id)==identity_sha256,"chart identity changed");
    auto meta=read_json(id);
    auto verify=[&] {
        check(file_hash(id)==identity_sha256 && meta.at("energy").str()=="symmetric_dirichlet" &&
              file_hash(original)==meta.at("source_obj_sha256").str(),"invalid chart source");
        if (meta.has("import_sha256"))
            check(file_hash(pinned_file(root,"IMPORTED.json"))==meta.at("import_sha256").str(),
                  "chart import record changed");
        if (previous_latest_sha256.empty())
            check(!fs::exists(fs::symlink_status(latest)),"chart checkpoint already exists");
        else check(file_hash(pinned_file(root,"LATEST.json"))==previous_latest_sha256,
                   "stale chart checkpoint");
    };
    verify();
    if (!previous_latest_sha256.empty()) {
        auto previous=load_checkpoint(root,original,identity_sha256,previous_latest_sha256);
        check(previous.record.at("iterations").size_value()<iterations &&
              !previous.record.at("converged").boolean(),"chart checkpoint cannot advance");
    }
    auto input=read_obj(original);
    check(solved.vertices==input.vertices && solved.faces==input.faces,"checkpoint changed chart geometry");
    check_chart(solved,false);

    transaction::Staging batch(root);
    auto obj=batch.path()/"checkpoint.obj";
    write_obj(obj,solved);
    auto restored=read_obj(obj);
    check(restored.vertices==solved.vertices && restored.faces==solved.faces && restored.uv==solved.uv,
          "checkpoint OBJ changed on readback");
    auto sha=file_hash(obj);
    auto name="batch-"+std::to_string(iterations)+"-"+sha;
    char text[64];
    auto [end,ec]=std::to_chars(text,text+sizeof text,energy);
    check(ec==std::errc{},"invalid energy");
    Json record(Json::Object{{"identity",meta},{"iterations",Json(Json::Number{std::to_string(iterations)})},
        {"energy",Json(Json::Number{std::string(text,end)})},{"converged",Json(converged)},
        {"obj",Json(name+"/checkpoint.obj")},{"obj_sha256",Json(sha)},
        {"physical_acceptance",Json(false)},{"resume_kind",Json(std::string("existing_uv"))}});
    transaction::save_json(batch.path()/"CHECKPOINT.json",record.dump());
    auto dir=root/name;
    if (fs::exists(fs::symlink_status(dir))) {
        // An interrupted writer can have published the complete batch but
        // not yet moved its pointer. Reuse only the identical durable files.
        check(fs::is_directory(fs::symlink_status(dir)) &&
              file_hash(pinned_file(dir,"checkpoint.obj"))==sha &&
              read_json(pinned_file(dir,"CHECKPOINT.json")).dump()==record.dump(),
              "conflicting chart batch");
    } else batch.publish(dir);
    transaction::Staging next(root);
    transaction::save_json(next.path()/"LATEST.json",record.dump());
    verify();
    fs::rename(next.path()/"LATEST.json",latest);
    transaction::sync_path(root);
    return record;
}
} // namespace wf::flow
