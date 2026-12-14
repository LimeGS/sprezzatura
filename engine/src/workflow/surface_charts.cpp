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
std::pair<FaceList,FaceList> bisect(const Mesh& m,const FaceList& ids) {
    std::vector<Vec> centers;
    Vec mean{};
    for (auto id:ids) {
        Vec c{};
        for (auto v:m.faces.at(id)) for (Index i=0;i<3;++i) c[i]+=m.vertices.at(v)[i]/3;
        for (Index i=0;i<3;++i) mean[i]+=c[i]/static_cast<double>(ids.size());
        centers.push_back(c);
    }
    auto u=detail::principal_axes(centers,mean).first;
    std::vector<std::pair<double,Index>> projected;
    for (Index i=0;i<ids.size();++i) {
        const auto& c=centers[i];
        double t=c[0]*u[0]+c[1]*u[1]+c[2]*u[2];
        need(std::isfinite(t),"invalid centroid projection");
        projected.emplace_back(t,ids[i]);
    }
    std::sort(projected.begin(),projected.end());
    FaceList a,b;
    for (Index i=0;i<ids.size();++i) (i<ids.size()/2?a:b).push_back(projected[i].second);
    return {std::move(a),std::move(b)};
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
        need(key=="mesh" || key=="schema" || key=="max_faces" || key=="max_depth" || key=="max_charts",
            "unknown chart split option");
    need(q.at("schema").str()=="sprezzatura-surface-charts-v1","invalid chart split schema");
    const auto limit=q.at("max_faces").size_value();
    const auto depth=q.has("max_depth")?q.at("max_depth").size_value():3;
    const auto count=q.has("max_charts")?q.at("max_charts").size_value():8;
    need(limit>0 && depth<=3 && count>0 && count<=8,"invalid chart limits");
    auto src=config.parent_path()/q.at("mesh").str();
    const auto hash=file_hash(src);
    auto m=read_obj(src);
    FaceList all(m.faces.size());
    std::iota(all.begin(),all.end(),Index{0});
    auto groups=face_components(m,all);
    need(!groups.empty() && groups.size()<=count,"too many source components");
    for (Index step=0;step<depth;++step) {
        std::vector<FaceList> next;
        for (auto& g:groups) {
            if (g.size()<=limit) next.push_back(std::move(g));
            else {
                const auto halves=bisect(m,g);
                for (auto half:{&halves.first,&halves.second})
                    for (auto& part:face_components(m,*half)) next.push_back(std::move(part));
            }
            need(next.size()<=count,"chart count exceeded");
        }
        groups=std::move(next);
    }
    transaction::Staging stage(std::filesystem::absolute(output).parent_path());
    Json::List charts;
    std::vector<bool> seen(m.faces.size());
    for (const auto& g:groups) {
        need(g.size()<=limit,"chart depth exceeded");
        Mesh part;
        std::map<Index,Index> remap;
        for (auto id:g) {
            need(!seen[id],"duplicate source triangle");
            seen[id]=true;
            for (auto k:m.faces[id]) remap.emplace(k,0);
        }
        FaceList original;
        for (auto& [k,i]:remap) {
            i=part.vertices.size();
            part.vertices.push_back(m.vertices[k]);
            original.push_back(k);
        }
        for (auto id:g) {
            auto f=m.faces[id];
            for (auto& k:f) k=remap.at(k);
            part.faces.push_back(f);
        }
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
    need(std::find(seen.begin(),seen.end(),false)==seen.end(),"missing source triangle");
    auto receipt=Json(Json::Object{{"schema",Json(std::string("sprezzatura-surface-charts-result-v1"))},
        {"source_sha256",Json(hash)},{"config_sha256",Json(digest)},{"source_faces",number(all.size())},
        {"charts",Json(std::move(charts))},{"physical_acceptance",Json(false)}}).dump();
    transaction::save_json(stage.path()/"CHARTS.json",receipt);
    need(file_hash(src)==hash && file_hash(config)==digest,"chart split inputs changed");
    stage.publish(output);
    return receipt;
}
}
