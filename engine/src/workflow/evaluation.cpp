#include "wf/evaluation.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <set>
#include <tuple>
#include <stdexcept>

namespace wf::flow {
namespace {
using List=Json::List;
using Object=Json::Object;
using Id=std::size_t;
void require(bool ok,const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
Json integer(Id n) { return Json(Json::Number{std::to_string(n)}); }
// Use the historical compact JSON float spelling for manifest hashes.
Json real(double x) {
    require(std::isfinite(x),"nonfinite split parameter");
    char buf[64];
    auto mode=std::abs(x)>=1e16 || (x!=0 && std::abs(x)<1e-4)
        ?std::chars_format::scientific:std::chars_format::fixed;
    const auto end=std::to_chars(buf,buf+sizeof(buf),x,mode);
    require(end.ec==std::errc{},"unrepresentable length");
    std::string s(buf,end.ptr);
    if (s.find_first_of(".e")==std::string::npos) s+=".0";
    return Json(Json::Number{s});
}
struct Family {
    List members;
    double longest=-1;
    Json maximum;
    Id bin=0;
    bool verified=true,forced=false,reserved=false;
    std::string hash,rank;
    Json split() const {return Json(std::string(reserved?"reserved":"train"));}
};
}
Json build_fibre_split(const Json& request) {
    for (const auto& [k,_]:request.object())
        require(k=="schema" || k=="records" || k=="calibration_ids" || k=="seed" ||
                k=="reserved_fraction" || k=="afv_sha256","unknown fibre split key");
    require(request.at("schema").str()=="sprezzatura-fibre-split-v1","unknown split schema");
    auto hash=request.at("afv_sha256").str();
    require(hash.size()==64 && hash.find_first_not_of("0123456789abcdef")==std::string::npos,
            "invalid AFV digest");
    auto seed=request.has("seed")?request.at("seed").integer():20261012;
    auto fraction=request.has("reserved_fraction")?request.at("reserved_fraction").number():0.2;
    require(fraction>0 && fraction<1,"invalid reserved fraction");
    std::set<Id> forced;
    for (const auto& id:request.at("calibration_ids").array()) forced.insert(id.size_value());
    std::map<Id,Id> parent;
    std::map<Id,double> lengths;
    std::map<Id,Json> original;
    std::set<Id> unknown;
    auto root=[&](Id i) {
        while (parent.at(i)!=i) i=parent.at(i)=parent.at(parent.at(i));
        return i;
    };
    std::map<std::pair<std::string,std::string>,Id> owner;
    for (const auto& row:request.at("records").array()) {
        require(row.object().size()==3,"unexpected record fields");
        auto id=row.at("fibre_id").size_value();
        require(parent.emplace(id,id).second,"duplicate fibre id");
        auto length=row.at("length_mm").number();
        require(length>=0 && std::isfinite(length),"invalid length");
        lengths[id]=length;
        const auto& value=row.at("length_mm");
        const auto token=value.dump();
        original[id]=token.find_first_of(".eE")==std::string::npos?
            (token=="-0"?integer(0):value):real(length);
        const auto& sources=row.at("source_lineage").array();
        if (sources.empty()) unknown.insert(id);
        for (const auto& source:sources) {
            const auto& pair=source.array();
            require(pair.size()==2 && !pair[0].str().empty() && !pair[1].str().empty(),"invalid lineage");
            auto [it,added]=owner.emplace(std::make_pair(pair[0].str(),pair[1].str()),id);
            if (!added) {
                auto a=root(it->second),b=root(id);
                parent.at(std::max(a,b))=std::min(a,b);
            }
        }
    }
    for (auto id:forced) require(parent.contains(id),"missing calibration id");
    std::map<Id,Family> families;
    for (auto [id,length]:lengths) {
        auto& f=families[root(id)];
        f.members.push_back(integer(id));
        if (length>f.longest) {f.longest=length; f.maximum=original.at(id);}
        f.verified&=!unknown.contains(id);
        f.forced|=forced.contains(id);
    }
    constexpr std::array cuts{1.5,3.5,7.5,15.,25.};
    std::array<std::vector<Family*>,6> eligible;
    std::map<std::string,Family*> sorted;
    for (auto& [_,f]:families) {
        f.hash=sha256(Json(f.members).dump());
        sorted.emplace(f.hash,&f);
        f.rank=sha256("["+std::to_string(seed)+","+quote_json(f.hash)+"]");
        f.bin=static_cast<Id>(std::upper_bound(cuts.begin(),cuts.end(),f.longest)-cuts.begin());
        if (f.verified && !f.forced) eligible[f.bin].push_back(&f);
    }
    for (auto& v:eligible) {
        std::sort(v.begin(),v.end(),[](auto a,auto b){return a->rank<b->rank;});
        auto n=static_cast<Id>(std::floor(static_cast<double>(v.size())*fraction+0.5));
        for (Id i=0;i<n;++i) v[i]->reserved=true;
    }
    List groups,fibres,strata;
    std::array<std::array<Id,4>,6> counts{};
    for (const auto& [key,f]:sorted) {
        auto& c=counts[f->bin];
        ++c[0]; c[1]+=f->reserved; c[2]+=f->members.size();
        if (f->reserved) c[3]+=f->members.size();
        groups.emplace_back(Object{{"group_id",Json(key)},{"fibre_ids",Json(f->members)},
            {"length_mm",f->maximum},{"stratum",integer(f->bin)},{"split",f->split()},
            {"lineage_verified",Json(f->verified)},{"forced_calibration",Json(f->forced)}});
    }
    for (auto [id,len]:lengths) {
        const auto& f=families.at(root(id));
        fibres.emplace_back(Object{{"fibre_id",integer(id)},{"length_mm",real(len)},
            {"group_id",Json(f.hash)},{"split",f.split()},{"lineage_verified",Json(f.verified)}});
    }
    for (Id i=0;i<counts.size();++i) {
        auto [g,r,f,s]=counts[i];
        strata.emplace_back(Object{{"stratum",integer(i)},{"groups",integer(g)},{"reserved_groups",integer(r)},
            {"fibres",integer(f)},{"reserved_fibres",integer(s)}});
    }
    Object result{{"schema",Json(std::string("lineage_length_split_v1"))},
        {"seed",Json(Json::Number{std::to_string(seed)})},{"reserved_fraction",real(fraction)},
        {"bins_mm",parse_json("[0,1.5,3.5,7.5,15,25,null]")},{"groups",Json(std::move(groups))},
        {"fibres",Json(std::move(fibres))},{"strata",Json(std::move(strata))},
        {"limitations",parse_json(R"(["Recorded lineage disjointness, not spatial or pretrained-model independence.","Missing lineage and calibration antecedents are train-only; grouped quota is not exact fibre quota."])")}};
    const auto digest=sha256(Json(result).dump());
    result.emplace("manifest_sha256",Json(digest));
    result.emplace("afv_sha256",Json(hash));
    return Json(std::move(result));
}
void validate_fibre_split(const Json& request,const Json& manifest) {
    require(build_fibre_split(request).dump()==manifest.dump(),"frozen split differs from replay");
}
std::string split_fibres(const Path& config,const Path& output) {
    const auto hash=file_hash(config);
    auto request=read_json(config);
    auto manifest=build_fibre_split(request);
    transaction::Staging stage(output.parent_path());
    const auto file=stage.path()/"split.json";
    transaction::save_json(file,manifest.dump());
    validate_fibre_split(request,read_json(file));
    require(file_hash(config)==hash,"split configuration changed");
    stage.publish(output);
    return Json(Object{{"manifest_sha256",manifest.at("manifest_sha256")},
        {"config_sha256",Json(hash)},{"afv_sha256",manifest.at("afv_sha256")}}).dump();
}
namespace {
using Name=std::string;
using Names=std::set<Name>;
Json strings(const Names& names) {
    List out;
    for (const auto& id:names) out.emplace_back(id);
    return Json(std::move(out));
}
Vec point(const Json& row) {
    const auto& v=row.array();
    require(v.size()==3,"expected XYZ");
    Vec p{v[0].number(),v[1].number(),v[2].number()};
    for (auto x:p) require(std::isfinite(x),"nonfinite XYZ");
    return p;
}
Json xyz(Vec v) {return Json(List{real(v[0]),real(v[1]),real(v[2])});}
struct Bounds {
    Name id;
    Vec lo,hi;
    void extend(Vec p) {
        for (Id k=0;k<3;++k) {lo[k]=std::min(lo[k],p[k]); hi[k]=std::max(hi[k],p[k]);}
    }
    bool overlaps(const Bounds& b,double buffer) const {
        for (Id i=0;i<3;++i)
            if (lo[i]-buffer>b.hi[i]+buffer || b.lo[i]-buffer>hi[i]+buffer) return false;
        return true;
    }
};
// Compact sorted JSON must use the same escaping as the historical digest.
Name ascii_json(const Json& value) {
    const auto s=value.dump();
    Name out;
    auto escape=[&](unsigned code) {
        out+="\\u";
        for (int n:{12,8,4,0}) out+="0123456789abcdef"[(code>>n)&15];
    };
    for (Id i=0;i<s.size();++i) {
        unsigned c=static_cast<unsigned char>(s[i]);
        if (c<127) {out+=s[i];continue;}
        if (c>=128) {
            const int extra=c<224?1:c<240?2:3;
            c&=static_cast<unsigned>(127>>(extra+1));
            for (int n=0;n<extra;++n) c=(c<<6)|(static_cast<unsigned char>(s.at(++i))&63u);
        }
        if (c>65535) {
            c-=65536;
            escape(0xd800+(c>>10));
            c=0xdc00+(c&1023);
        }
        escape(c);
    }
    return out;
}
}
Json build_split(const Json& q) {
    for (const auto& [key,_]:q.object())
        require(key=="schema" || key=="frame" || key=="collections" || key=="surface_ids" ||
            key=="buffer_voxels" || key=="min_z" || key=="development_boxes" ||
            key=="development_z_context" || key=="development_ids","unknown geometry split option");
    require(q.at("schema").str()=="sprezzatura-geometry-split-v1","invalid split schema");
    const auto& frame=q.at("frame");
    require(frame.str().find_first_not_of(" \t\n\r\v\f")!=Name::npos,"empty frame");
    const auto& collections=q.at("collections").object();
    const double buffer=q.has("buffer_voxels")?q.at("buffer_voxels").number():256.0;
    require(buffer>=0 && std::isfinite(buffer),"invalid split buffer");
    Json context,min_z;
    if (q.has("min_z") && !q.at("min_z").is_null()) min_z=real(q.at("min_z").number());
    if (q.has("development_z_context") && !q.at("development_z_context").is_null()) {
        const auto& z=q.at("development_z_context").array();
        require(z.size()==2 && z[0].number()<z[1].number(),"invalid development interval");
        context=Json(List{real(z[0].number()),real(z[1].number())});
    }
    Names dev;
    for (auto& value:q.at("development_ids").array()) {
        require(collections.contains(value.str()),"unknown development id");
        dev.insert(value.str());
    }
    std::map<Name,Names> surfaces;
    if (q.has("surface_ids")) for (auto& [id,values]:q.at("surface_ids").object()) {
        require(collections.contains(id),"unknown surface owner");
        for (auto& s:values.array()) {
            require(!s.str().empty(),"empty surface id");
            surfaces[id].insert(s.str());
        }
    }
    std::vector<Bounds> boxes;
    if (q.has("development_boxes")) for (const auto& box:q.at("development_boxes").array()) {
        Bounds b{box.at("id").str(),point(box.at("min_xyz")),point(box.at("max_xyz"))};
        require(!b.id.empty() && box.object().size()==3,"invalid development box");
        for (Id i=0;i<3;++i) require(b.lo[i]<=b.hi[i],"inverted box");
        boxes.push_back(b);
    }
    std::sort(boxes.begin(),boxes.end(),[](const auto& a,const auto& b) {
        return std::tie(a.id,a.lo,a.hi)<std::tie(b.id,b.lo,b.hi);
    });
    std::map<Name,Bounds> bounds;
    std::map<Name,Name> parent,owner;
    auto root=[&](Name id) {
        while (id!=parent.at(id)) {parent.at(id)=parent.at(parent.at(id)); id=parent.at(id);}
        return id;
    };
    auto unite=[&](const Name& x,const Name& y) {
        auto a=root(x),b=root(y);
        parent.at(std::max(a,b))=std::min(a,b);
    };
    std::map<Name,Object> entries;
    std::map<Name,List> reasons;
    Id comparisons=0;
    auto overlap=[&](const Bounds& a,const Bounds& b) {
        require(++comparisons<=50000000,"too many geometry comparisons");
        return a.overlaps(b,buffer);
    };
    for (const auto& [id,geometry]:collections) {
        const auto& pts=geometry.array();
        require(!id.empty() && !pts.empty(),"empty geometry or id");
        const auto first=point(pts[0]);
        Bounds b{id,first,first};
        for (const auto& p:pts) b.extend(point(p));
        parent[id]=id;
        for (auto& s:surfaces[id]) {
            auto [it,added]=owner.emplace(s,id);
            if (!added) unite(id,it->second);
        }
        for (const auto& [other,prev]:bounds) if (overlap(b,prev)) unite(id,other);
        bounds[id]=b;
        auto& why=reasons[id];
        if (dev.contains(id)) why.emplace_back(Name("explicit_development_id"));
        if (!context.is_null() && b.hi[2]>=context.array()[0].number() && b.lo[2]<context.array()[1].number())
            why.emplace_back(Name("declared_development_z_context"));
        if (!min_z.is_null() && b.lo[2]<min_z.number()) why.emplace_back(Name("below_min_z"));
        for (const auto& box:boxes)
            if (overlap(b,box) || id==box.id || surfaces[id].contains(box.id))
                why.emplace_back("development_box_or_surface:"+box.id);
        entries[id]={{"collection_id",Json(id)},{"min_xyz",xyz(b.lo)},{"max_xyz",xyz(b.hi)},
            {"points",integer(pts.size())},{"surface_ids",strings(surfaces[id])}};
    }
    std::map<Name,Names> members;
    for (const auto& [id,_]:collections) members[root(id)].insert(id);
    std::map<Name,Json> sorted;
    std::map<Name,Id> counts{{"validation",0},{"test",0},{"development",0}};
    for (const auto& [first,ids]:members) {
        auto b=bounds.at(first);
        auto hash=sha256(ascii_json(strings(ids)));
        Object why;
        Id count=0;
        for (const auto& id:ids) {
            b.extend(bounds.at(id).lo); b.extend(bounds.at(id).hi);
            count+=collections.at(id).array().size();
            if (!reasons[id].empty()) why[id]=Json(reasons[id]);
        }
        const Name split=!why.empty()?"development":
            Name("02468ace").find(hash.back())!=Name::npos?"validation":"test";
        ++counts[split];
        sorted[hash]=Json(Object{{"group_id",Json(hash)},{"split",Json(split)},{"collection_ids",strings(ids)},
            {"collection_count",integer(ids.size())},{"points",integer(count)},{"min_xyz",xyz(b.lo)},
            {"max_xyz",xyz(b.hi)},{"development_reasons",Json(why)}});
        for (const auto& id:ids) {
            entries[id]["group_id"]=Json(hash);
            entries[id]["split"]=Json(split);
        }
    }
    List all,groups,declared;
    Object per;
    for (auto& [_,row]:entries) all.emplace_back(std::move(row));
    for (auto& [_,row]:sorted) groups.push_back(std::move(row));
    for (auto& [id,n]:counts) per[id]=integer(n);
    for (auto& b:boxes) declared.emplace_back(Object{{"id",Json(b.id)},{"min_xyz",xyz(b.lo)},{"max_xyz",xyz(b.hi)}});
    Object m{{"schema_version",integer(1)},{"frame",frame},{"status",Json(Name("geometry_only_candidate_split"))},
        {"buffer_voxels",real(buffer)},{"min_z",min_z},{"development_z_context",context},
        {"development_ids",strings(dev)},{"development_boxes",Json(declared)},
        {"assignment",Json(Name("SHA-256(sorted collection IDs): even validation, odd test"))},
        {"collections",Json(std::move(all))},{"groups",Json(std::move(groups))},
        {"counts",Json(Object{{"collections",integer(collections.size())},{"groups",integer(members.size())},
            {"groups_per_split",Json(per)}})},{"blind_test_complete",Json(false)},
        {"limitations",parse_json(R"(["Single-scroll geometry cannot establish cross-scroll generalization.","Surface lineage completeness and pretrained-model overlap are not independently verified.","Sparse point bboxes omit unprovided surfaces, solver halos and inference context; supply those as geometry.","Hash allocation is deterministic, not label sealing or a guarantee of enough independent groups."])")}};
    auto digest=sha256(ascii_json(Json(m)));
    m.emplace("manifest_sha256",Json(digest));
    return Json(std::move(m));
}
std::string split_geometry(const Path& config,const Path& output) {
    const auto hash=file_hash(config);
    auto manifest=build_split(read_json(config));
    transaction::Staging stage(output.parent_path());
    auto file=stage.path()/"split.json";
    transaction::save_json(file,manifest.dump());
    require(read_json(file).dump()==manifest.dump() && file_hash(config)==hash,"split changed");
    stage.publish(output);
    return Json(Object{{"manifest_sha256",manifest.at("manifest_sha256")},{"config_sha256",Json(hash)}}).dump();
}
}
