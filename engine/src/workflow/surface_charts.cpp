#include "wf/surface_charts.hpp"
#include "wf/arrays.hpp"
#include "wf/disk.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "axes.hpp"
#include "transactions.hpp"
#include <map>
#include <numeric>
#include <set>

namespace wf::flow {
namespace {
using Index=std::size_t;
void need(bool ok,const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
Json number(Index n) {return Json(Json::Number{std::to_string(n)});}
// Use the same binary64 reduction order as the contiguous moment arrays
// in the reference. A one-ulp rotation can move a face across the median.
template<class Term>
double moment(Index start,Index size,const Term& term) {
    if (size>128) {
        const auto left=(size/16)*8;
        return moment(start,left,term)+moment(start+left,size-left,term);
    }
    std::array<double,8> lanes{};
    Index i=0;
    for (;i+8<=size;i+=8)
        for (Index k=0;k<8;++k) lanes[k]+=term(start+i+k);
    double sum=((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))
              +((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
    for (;i<size;++i) sum+=term(start+i);
    return sum;
}

std::pair<FaceList,FaceList> bisect(const Mesh& m,const FaceList& ids) {
    std::vector<Vec> centers;
    centers.reserve(ids.size());
    Vec mean{};
    for (auto id:ids) {
        Vec c{};
        const auto [a,b,d]=m.faces.at(id);
        for (Index i=0;i<3;++i) {
            const auto x=m.vertices.at(a)[i],y=m.vertices.at(b)[i],z=m.vertices.at(d)[i];
            const auto sum=x+y+z;
            // Keep the reference order for finite sums. A common offset
            // near DBL_MAX can overflow before division by three.
            c[i]=std::isfinite(sum) ? sum/3 : std::lerp(std::midpoint(x,y),z,1./3);
        }
        centers.push_back(c);
    }
    std::array<Index,3> varying{};
    Index dimensions=0;
    for (Index i=0;i<3;++i) {
        if (std::all_of(centers.begin(),centers.end(),[&](const Vec& c){return c[i]==centers.front()[i];}))
            continue;
        varying[dimensions++]=i;
        for (const auto& c:centers) mean[i]+=c[i];
        mean[i]/=static_cast<double>(ids.size());
        need(std::isfinite(mean[i]),"invalid centroid mean");
    }

    Vec axis{};
    const auto x=varying[0],y=varying[1];
    if (dimensions==3) axis=detail::principal_axes(centers,mean).first;
    else if (dimensions==2) {
        auto product=[&](Index a,Index b) {
            const auto term=[&](Index k) {
                return (centers[k][a]-mean[a])*(centers[k][b]-mean[b]);
            };
            double sum=0;
            constexpr Index block=8192;
            for (Index start=0;start<ids.size();start+=block)
                sum+=moment(start,std::min(block,ids.size()-start),term);
            need(std::isfinite(sum),"invalid centroid covariance");
            return sum;
        };
        const double difference=product(x,x)-product(y,y),cross=product(x,y);
        if (cross==0) axis[difference>=0?x:y]=1;
        else {
            const auto theta=0.5*std::atan2(2*cross,difference);
            axis[x]=std::cos(theta);
            axis[y]=std::sin(theta);
            if (std::abs(axis[y])>std::abs(axis[x]) && axis[y]<0) {
                axis[x]=-axis[x];
                axis[y]=-axis[y];
            }
        }
    } else axis[x]=1;
    std::vector<std::pair<double,Index>> projected;
    projected.reserve(ids.size());
    for (Index i=0;i<ids.size();++i) {
        const auto& c=centers[i];
        // Round the first product, then fuse only the second product and add.
        const double t=dimensions==2 ? std::fma(c[y],axis[y],c[x]*axis[x])
                                     : c[0]*axis[0]+c[1]*axis[1]+c[2]*axis[2];
        need(std::isfinite(t),"invalid centroid projection");
        projected.emplace_back(t,ids[i]);
    }
    std::sort(projected.begin(),projected.end());
    FaceList a,b;
    for (Index i=0;i<ids.size();++i) (i<ids.size()/2?a:b).push_back(projected[i].second);
    return {std::move(a),std::move(b)};
}
std::pair<Mesh,FaceList> build_part(const Mesh& m,const FaceList& g) {
    const Index nf=g.size();
    std::vector<Index> fan_parent(3*nf);
    std::iota(fan_parent.begin(),fan_parent.end(),Index{0});
    auto fan_root=[&](Index c) {
        while (fan_parent[c]!=c) { fan_parent[c]=fan_parent[fan_parent[c]]; c=fan_parent[c]; }
        return c;
    };
    auto fan_join=[&](Index a,Index b) {
        a=fan_root(a); b=fan_root(b);
        if (a!=b) fan_parent[std::max(a,b)]=std::min(a,b);
    };
    std::map<std::pair<Index,Index>,std::vector<Index>> edges;
    for (Index ti=0;ti<nf;++ti) {
        const auto& f=m.faces[g[ti]];
        for (Index j=0;j<3;++j)
            edges[std::minmax(f[j],f[(j+1)%3])].push_back(3*ti+j);
    }
    for (const auto& [_,slots]:edges) {
        if (slots.size()!=2) continue;
        const Index c0=slots[0], c1=slots[1];
        const auto& f0=m.faces[g[c0/3]];
        const auto& f1=m.faces[g[c1/3]];
        if (f0[c0%3]==f1[(c1+1)%3] && f0[(c0+1)%3]==f1[c1%3]) {
            fan_join(c0,3*(c1/3)+(c1+1)%3);
            fan_join(3*(c0/3)+(c0+1)%3,c1);
        }
    }
    std::map<std::pair<Index,Index>,Index> remap;
    for (Index ti=0;ti<nf;++ti) {
        const auto& f=m.faces[g[ti]];
        for (Index j=0;j<3;++j) remap.emplace(std::pair{f[j],fan_root(3*ti+j)},0);
    }
    Mesh part;
    FaceList original;
    part.vertices.reserve(remap.size());
    original.reserve(remap.size());
    for (auto& [key,local]:remap) {
        local=part.vertices.size();
        part.vertices.push_back(m.vertices[key.first]);
        original.push_back(key.first);
    }
    part.faces.reserve(nf);
    for (Index ti=0;ti<nf;++ti) {
        const auto& f=m.faces[g[ti]];
        part.faces.push_back({remap.at({f[0],fan_root(3*ti)}),
                              remap.at({f[1],fan_root(3*ti+1)}),
                              remap.at({f[2],fan_root(3*ti+2)})});
    }
    return {std::move(part),std::move(original)};
}
}
std::vector<FaceList> face_components(const Mesh& m,const FaceList& ids) {
    std::map<std::pair<Index,Index>,Index> owner;
    std::map<Index,Index> parent;
    auto root=[&](Index i) {
        while (parent.at(i)!=i) {parent.at(i)=parent.at(parent.at(i));i=parent.at(i);}
        return i;
    };
    for (auto id:ids) {
        need(parent.emplace(id,id).second,"duplicate source face");
        auto f=m.faces.at(id);
        for (Index k=0;k<3;++k) {
            auto a=f[k],b=f[(k+1)%3];
            need(a!=b && a<m.vertices.size() && b<m.vertices.size(),"invalid source edge");
            auto [it,fresh]=owner.emplace(std::minmax(a,b),id);
            if (!fresh) {
                auto i=root(it->second),j=root(id);
                parent.at(std::max(i,j))=std::min(i,j);
            }
        }
    }
    std::map<Index,FaceList> groups;
    for (auto id:ids) groups[root(id)].push_back(id);
    std::vector<FaceList> out;
    for (auto& [_,g]:groups) out.push_back(std::move(g));
    return out;
}

std::string split_charts(const Path& config,const Path& output) {
    const auto digest=file_hash(config);
    const auto q=read_json(config);
    for (const auto& [key,_]:q.object())
        need(key=="mesh" || key=="schema" || key=="max_faces" || key=="max_depth" ||
             key=="max_charts" || key=="max_stretch" || key=="min_chart_faces",
             "unknown chart split option");
    need(q.at("schema").str()=="sprezzatura-surface-charts-v1","invalid chart split schema");
    const auto limit=q.at("max_faces").size_value();
    const auto depth=q.has("max_depth")?q.at("max_depth").size_value():3;
    const auto count=q.has("max_charts")?q.at("max_charts").size_value():8;
    need(limit>0 && depth<=3 && count>0 && count<=8,"invalid chart limits");
    const bool filtering=q.has("max_stretch") || q.has("min_chart_faces");
    const double max_stretch=q.has("max_stretch")?q.at("max_stretch").number():0.0;
    if (q.has("max_stretch")) need(std::isfinite(max_stretch) && max_stretch>0,"invalid max_stretch");
    const Index min_faces=q.has("min_chart_faces")?q.at("min_chart_faces").size_value():1;
    if (q.has("min_chart_faces")) need(min_faces>=1,"invalid min_chart_faces");
    auto src=config.parent_path()/q.at("mesh").str();
    const auto hash=file_hash(src);
    auto m=read_obj(src);
    FaceList all(m.faces.size());
    std::iota(all.begin(),all.end(),Index{0});
    auto groups=face_components(m,all);
    Index excised_faces=0, dropped_faces=0;
    auto prune=[&](std::vector<FaceList>& list) {
        if (!filtering) return;
        std::vector<FaceList> kept;
        for (auto& g:list) {
            if (g.size()<min_faces) dropped_faces+=g.size();
            else kept.push_back(std::move(g));
        }
        list=std::move(kept);
    };
    prune(groups);
    need(!groups.empty() && groups.size()<=count,"too many source components");
    for (Index step=0;step<depth;++step) {
        std::vector<FaceList> next;
        for (auto& g:groups) {
            if (g.size()<=limit) next.push_back(std::move(g));
            else {
                const auto halves=bisect(m,g);
                for (auto half:{&halves.first,&halves.second}) {
                    auto comps=face_components(m,*half);
                    prune(comps);
                    for (auto& part:comps) next.push_back(std::move(part));
                }
            }
            need(next.size()<=count,"chart count exceeded");
        }
        groups=std::move(next);
    }
    if (max_stretch>0) {
        for (Index round=0;round<4;++round) {
            bool changed=false;
            std::vector<FaceList> next;
            for (const auto& g:groups) {
                auto [part,_]=build_part(m,g);
                auto disk=cut_component(part);
                const auto stretch=lscm_face_stretch(disk.mesh);
                FaceList kept;
                for (Index k=0;k<g.size();++k) {
                    if (stretch[k]>max_stretch) {
                        ++excised_faces;
                        changed=true;
                    } else kept.push_back(g[k]);
                }
                if (kept.size()==g.size()) next.push_back(g);
                else if (!kept.empty()) {
                    auto comps=face_components(m,kept);
                    prune(comps);
                    for (auto& c:comps) next.push_back(std::move(c));
                }
            }
            groups=std::move(next);
            if (!changed) break;
        }
        need(!groups.empty(),"no charts survived filtering");
        need(groups.size()<=count,"chart count exceeded");
    }
    transaction::Staging stage(std::filesystem::absolute(output).parent_path());
    Json::List charts;
    std::vector<bool> seen(m.faces.size());
    Index kept_faces=0;
    for (const auto& g:groups) {
        need(g.size()<=limit,"chart depth exceeded");
        for (auto id:g) {
            need(!seen[id],"duplicate source triangle");
            seen[id]=true;
            ++kept_faces;
        }
        auto [part,original]=build_part(m,g);
        auto disk=cut_component(part);
        for (auto& k:disk.parent) k=original.at(k);
        auto dir=stage.path()/std::to_string(charts.size());
        std::filesystem::create_directory(dir);
        write_obj(dir/"mesh.obj",disk.mesh);
        auto save=[&](const Path& path,const FaceList& v) {
            save_array(path,{{v.size()},std::vector<double>(v.begin(),v.end())},"<i8");
            return Json(file_hash(path));
        };
        charts.emplace_back(Json::Object{{"index",number(charts.size())},{"faces",number(g.size())},
            {"mesh_sha256",Json(file_hash(dir/"mesh.obj"))},{"faces_sha256",save(dir/"faces.npy",g)},
            {"vertices_sha256",save(dir/"vertices.npy",disk.parent)}});
        transaction::sync_path(dir);
    }
    if (filtering) need(kept_faces+excised_faces+dropped_faces==all.size(),"filtered face accounting mismatch");
    else need(std::find(seen.begin(),seen.end(),false)==seen.end(),"missing source triangle");
    Json::Object root_obj{{"schema",Json(std::string("sprezzatura-surface-charts-result-v1"))},
        {"source_sha256",Json(hash)},{"config_sha256",Json(digest)},{"source_faces",number(all.size())},
        {"charts",Json(std::move(charts))},{"physical_acceptance",Json(false)}};
    if (filtering) {
        root_obj.emplace("excised_faces",number(excised_faces));
        root_obj.emplace("dropped_faces",number(dropped_faces));
    }
    auto receipt=Json(std::move(root_obj)).dump();
    transaction::save_json(stage.path()/"CHARTS.json",receipt);
    need(file_hash(src)==hash && file_hash(config)==digest,"chart split inputs changed");
    stage.publish(output);
    return receipt;
}
}
