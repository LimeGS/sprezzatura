#pragma once
#include "track_3d.hpp"

namespace hybrid {
using namespace track_3d;

inline bool allowed(double reason,unsigned bits) {
    return (reason==2 || reason==6 || reason==7 || reason==8) &&
           !(bits&(competing|between_bands|diverged|alternative));
}

// Grow only from shared observations. Recheck after pruning so a removed
// bridge can never leave a floating patch in the delivered raster.
inline std::vector<Index> connected(const Array& base,const Array& labels,
                                    const std::vector<bool>& roots,const std::vector<bool>& candidates) {
    std::vector<bool> seen=roots;
    std::vector<Index> queue;
    for (Index i=0;i<seen.size();++i) if (seen[i]) queue.push_back(i);
    const Index seeds=queue.size();
    for (Index a=0;a<queue.size();++a) {
        const auto i=queue[a];
        neighbors(i,base.shape[1],seen.size(),[&](Index j) {
            if (seen[j] || !candidates[j] || labels.data[j]!=labels.data[i]) return;
            seen[j]=true;
            queue.push_back(j);
        });
    }
    queue.erase(queue.begin(),queue.begin()+seeds);
    return queue;
}

inline void run(const Path& manifest,const Path& base,const Path& material,double limit) {
    check(limit==.02 || limit==.06,"Invalid hybrid limit");
    const auto m=read_json(manifest),a=read_json(base/"tracking.json"),b=read_json(material/"report.json");
    const auto hash=artifact_hash(manifest);
    const double floor=a.at("ct_floor").number();
    check(a.at("paired").boolean() && a.at("recovery_limit").number()==.02 &&
          a.at("manifest_sha256").str()==hash && b.at("manifest_sha256").str()==hash &&
          b.at("ct_floor").number()==floor,"Hybrid requires matching paired 2% and CT-first inputs");
    const Index rows=m.at("grid_shape").array().at(0).size_value();
    const Index cols=m.at("grid_shape").array().at(1).size_value();
    check(rows && cols && rows<=max_pixels/cols && rows<=16384,"Invalid hybrid crop");
    const Index n=rows*cols;
    for (auto name:{"ct","field","mask","fibres"}) {
        const auto& src=m.at(name);
        check(artifact_hash(src.at("path").str())==src.at("sha256").str(),"Hybrid source mismatch");
    }
    const turn_cut::Axis axis(m);
    const double pitch=axis.pitch,step=m.at("sheet_step").number(),phase=turn_level(0,parse_turn(m.at("turn")));
    const Volume ct(m.at("ct"),m.at("ct_grid")),field(m.at("field"),m.at("grid"));
    const Fibres hv(ct,m.at("fibres").at("path").str(),floor);
    std::vector<Vec> normals(n);
    auto [rays,covered,h,v]=read_guide(m,manifest,rows,cols,pitch,ct,hv,&normals);
    auto read=[&](const Path& path,bool xyz=false) {
        std::vector<Index> shape{rows,cols};
        if (xyz) shape.push_back(3);
        check(array_shape(path)==shape,"Mismatched hybrid input shape");
        return load_array(path);
    };
    const auto old=read(base/"track_code.npy"),flags=read(base/"track_flags.npy");
    const auto left=read(base/"track_left.npy"),right=read(base/"track_right.npy");
    auto flat=read(base/"track_flat_xyz_um.npy",true),image=read(base/"track_flat_ct.npy");
    const auto code=read(material/"material_code.npy"),labels=read(material/"material_component.npy");
    const auto target=read(material/"material_xyz_um.npy",true);
    auto at=[](const Array& x,Index i)->Vec {return {x.data[i*3],x.data[i*3+1],x.data[i*3+2]};};
    auto point=[&](Index i){return at(flat,i);};
    Array live=old,source{old.shape,std::vector<double>(n,0)},fraction{old.shape,std::vector<double>(n,NAN)};
    std::vector<double> winding(n,NAN);
    std::vector<bool> roots(n),eligible(n);
    Index baseline=0,proposed=0,possible=0;
    for (Index i=0;i<n;++i) {
        const auto& ray=rays[i];
        const Vec q=at(target,i);
        if (old.data[i]==1) {
            ++baseline;
            source.data[i]=1;
            winding[i]=field(point(i))/step;
            roots[i]=code.data[i]==1 && labels.data[i]>0 && length(difference(point(i),q))<=4*pitch &&
                     ct.material(point(i),q,floor) && same_layer(point(i),q,winding[i],field(q)/step,axis,phase);
            continue;
        }
        if (code.data[i]!=1) continue;
        ++proposed;
        const auto bits=static_cast<unsigned>(flags.data[i]);
        if (!allowed(old.data[i],bits) || !ray.valid || !(labels.data[i]>0) ||
            !(length(difference(ray.p,q))<=4*pitch) || !ct.material(ray.p,q,floor) ||
            !same_layer(ray.p,q,field(ray.p)/step,field(q)/step,axis,phase)) continue;
        auto arrival=[&](double d) {
            return !std::isfinite(d) || (std::abs(d)<=2 && ct.material(ray.p,ray.point(d),floor));
        };
        if (!arrival(left.data[i]) || !arrival(right.data[i])) continue;
        eligible[i]=true;
        ++possible;
    }
    check(baseline==a.at("tracked").size_value(),"Hybrid baseline count mismatch");
    const auto order=connected(old,labels,roots,eligible);
    // Search on the measured chord. Prefer the CT projection when the
    // neighboring metric permits it. Original XYZ and CT stay immutable.
    for (Index i:order) {
        auto& ray=rays[i];
        bool conflict=false;
        neighbors(i,cols,n,[&](Index j) {
            if (live.data[j]==1 && labels.data[j]>0 && labels.data[j]!=labels.data[i]) conflict=true;
        });
        if (conflict) continue;
        const auto delta=difference(at(target,i),ray.p);
        for (double f:{1.,.75,.5,.25,.125,.0625,0.}) {
            Vec p=ray.p;
            for (Index d=0;d<3;++d) p[d]+=f*delta[d];
            if (!same_turn(field,ray,p,axis,step,phase)) continue;
            const auto anchors=hv.anchor(ct,p,normals[i]);
            if (!anchors && (static_cast<unsigned>(flags.data[i])&unobserved)) continue;
            auto near=[&](double d) {
                return !std::isfinite(d) || (length(difference(ray.point(d),p))<=2*pitch &&
                                             ct.material(ray.point(d),p,floor));
            };
            if (!near(left.data[i]) || !near(right.data[i])) continue;
            std::copy(p.begin(),p.end(),flat.data.begin()+3*i);
            winding[i]=field(p)/step;
            if (!compatible_at(i,live,point,rays,winding,axis,phase,ct,floor,pitch,1+limit)) continue;
            live.data[i]=1;
            ray.anchors=anchors;
            fraction.data[i]=f;
            break;
        }
    }
    Index added=0;
    for (;;) {
        prune(live,rays,&old);
        Index count=0;
        for (Index i:order) {
            eligible[i]=live.data[i]==1;
            count+=eligible[i];
        }
        const auto reached=connected(old,labels,roots,eligible);
        added=reached.size();
        if (count==added) break;
        for (Index i:order) live.data[i]=old.data[i];
        for (Index i:reached) live.data[i]=1;
    }
    for (Index i=0;i<n;++i) {
        if (old.data[i]==1) {
            check(live.data[i]==1,"Hybrid lost a paired sample");
        } else if (live.data[i]==1) {
            source.data[i]=2;
            image.data[i]=ct(point(i));
        } else {
            live.data[i]=old.data[i];
            fraction.data[i]=NAN;
            std::fill_n(flat.data.begin()+3*i,3,NAN);
        }
    }
    save_distortion(flat,image,pitch);
    save_array("track_flat_xyz_um.npy",flat);
    save_array("track_flat_ct.npy",image,"<f4");
    save_array("track_code.npy",live,"|u1");
    save_array("source.npy",source,"|u1");
    save_array("fraction.npy",fraction,"<f4");
    std::cout<<Json(Json::Object{
        {"schema",Json(std::string("sprezzatura-hybrid-v1"))},{"physical_acceptance",Json(false)},
        {"manifest_sha256",Json(hash)},{"ct_floor",number(floor)},{"limit",number(limit)},
        {"covered",number(covered)},{"baseline",number(baseline)},{"proposed",number(proposed)},
        {"eligible",number(possible)},{"attached",number(order.size())},{"added",number(added)},
        {"retained",number(baseline+added)}}).dump()<<'\n';
}
} // namespace hybrid
