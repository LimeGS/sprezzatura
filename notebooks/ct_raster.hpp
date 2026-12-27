#pragma once
#include "ct_surfaces.hpp"

namespace ct_surfaces {
struct Match {
    Vec point{};
    double distance=INFINITY;
    Key id=0;
    bool conflict=false;
};

// Project onto a measured triangle. Do not interpolate across a cut
// or a missing edge. The existing atlas supplies only the query position.
inline Match project(Surface& s,Vec point) {
    const auto q=s.local(point);
    Match best;
    if (!(s.ct(point)>=s.floor)) return best;
    for (const auto& c:s.charts) {
        const int x=std::floor(q[c.u]),z=std::floor(q[2]);
        const Key p=s.find(c,x,z,q[c.v]);
        if (!s.supported(p)) continue;
        const Key id=s.root(p);
        const auto& a=s.nodes[p];
        const auto b=a.edge[1],d=a.edge[3];
        if (!b || !d) continue;
        const auto e=s.nodes[b].edge[3];
        if (!e || e!=s.nodes[d].edge[1]) continue;
        auto xyz=[&](int i,int j,Key k){return c.local(x+i,z+j,s.nodes[k].center);};
        const auto base=xyz(0,0,p),corner=xyz(1,1,e);
        if (!s.ct.material(s.physical(base),s.physical(corner),s.floor)) continue;
        const double u=q[c.u]-x,v=q[2]-z;
        const auto side=u>=v ? xyz(1,0,b) : xyz(0,1,d);
        Vec h=base;
        for (int k=0;k<3;++k)
            h[k]+=std::abs(u-v)*(side[k]-base[k])+std::min(u,v)*(corner[k]-base[k]);
        const auto candidate=s.physical(h);
        const auto distance=length(difference(h,q));
        if (distance>4 || !s.ct.material(point,candidate,s.floor)) continue;
        if (best.id && best.id!=id && length(difference(candidate,best.point))>s.pitch) best.conflict=true;
        if (distance<best.distance) {
            best.id=id;
            best.point=candidate;
            best.distance=distance;
        }
    }
    return best;
}

// Export the native chart samples with forward adjacency. A full square
// gives two triangles when its diagonal also stays inside the CT.
inline Index export_mesh(Surface& s) {
    std::vector<Key> ids(s.nodes.size());
    Key count=0;
    for (Key i=1;i<s.nodes.size();++i) if (s.supported(i)) ids[i]=++count;
    if (!count) return 0;
    Array mesh{{count,9},std::vector<double>(Index(count)*9)};
    for (auto& c:s.charts) for (Key p=0;p<c.w*c.h;++p)
        for (Key i=c.start[p];i<c.start[p+1];++i) if (ids[i]) {
            const auto& n=s.nodes[i];
            const auto x=p%c.w,z=p/c.w;
            const auto pt=s.physical(c.local(x,z,n.center));
            auto row=mesh.data.begin()+9*(ids[i]-1);
            std::copy(pt.begin(),pt.end(),row);
            row[3]=s.root(i); row[4]=c.u; row[8]=n.patch;
            const auto b=n.edge[1],d=n.edge[3],e=s.nodes[b].edge[3];
            row[5]=ids[b]; row[6]=ids[d];
            if (b && d && e && e==s.nodes[d].edge[1] &&
                s.ct.material(pt,s.physical(c.local(x+1,z+1,s.nodes[e].center)),s.floor))
                row[7]=ids[e];
        }
    save_array("material_mesh.npy",mesh,"<f8");
    return count;
}

inline void run(const Path& manifest,double minimum) {
    const auto m=read_json(manifest);
    for (const auto name:{"ct","fibres","field"}) {
        const auto& f=m.at(name);
        check(artifact_hash(f.at("path").str())==f.at("sha256").str(),"CT extraction input hash mismatch");
    }
    const auto rows=m.at("grid_shape").array().at(0).size_value();
    const auto cols=m.at("grid_shape").array().at(1).size_value();
    check(rows && cols && rows<=max_pixels/cols && rows<=16384,"Crop the atlas for CT extraction");
    check(std::isfinite(minimum) && minimum>=0,"Invalid CT minimum");
    const Volume ct(m.at("ct"),m.at("ct_grid"));
    const Fibres hv(ct,m.at("fibres").at("path").str(),minimum);
    Surface s(ct,hv,hv.floor);
    const auto samples=export_mesh(s);
    // Only now assign winding labels and register the measurement raster.
    const Volume field(m.at("field"),m.at("grid"));
    const turn_cut::Axis axis(m);
    const auto turn=parse_turn(m.at("turn"));
    const double step=m.at("sheet_step").number(),phase=turn_level(0,turn);
    const double pitch=axis.pitch;
    check(std::abs(pitch/s.pitch-1)<1e-6 && step>0,"Invalid CT raster scale");
    const Index n=rows*cols;
    Array code{{rows,cols},std::vector<double>(n,0)},labels=code,anchors=code;
    Array ct_image{code.shape,std::vector<double>(n,NAN)},risk=ct_image,winding=ct_image;
    Array xyz{{rows,cols,3},std::vector<double>(n*3,NAN)};
    std::vector<Ray> rays(n);
    std::vector<Vec> points(n);
    Index covered=0,mapped=0;
    for (const auto& tile:m.at("sheets").array()) {
        const auto dir=manifest.parent_path()/tile.at("tifxyz").str();
        check(artifact_hash(dir)==tile.at("sha256").str(),"CT extraction tile hash mismatch");
        const auto grid=read_tifxyz(dir);
        const Index y=tile.at("row_range").array().at(0).size_value();
        const Index x=tile.at("col_range").array().at(0).size_value();
        const auto w=grid.mask.shape.at(1);
        check(x<cols && y<rows && w<=cols-x && grid.mask.shape.at(0)<=rows-y,"Invalid CT extraction tile");
        for (Index j=0;j<grid.mask.data.size();++j) {
            if (!grid.mask.data[j] || (x && j%w==0) || (y && j/w==0)) continue;
            const Index i=(y+j/w)*cols+x+j%w;
            auto& ray=rays[i];
            Vec normal;
            for (int k=0;k<3;++k) {
                ray.p[k]=grid.xyz.data[3*j+k];
                normal[k]=grid.normals.data[3*j+k];
            }
            ++covered;
            ray.valid=true;
            const Match a=project(s,ray.p);
            if (!a.id || a.conflict) {code.data[i]=a.conflict ? 3 : 2;continue;}
            labels.data[i]=a.id;
            points[i]=a.point;
            ++mapped;
            if (!same_turn(field,ray,a.point,axis,step,phase)) {code.data[i]=5;continue;}
            winding.data[i]=field(a.point)/step;
            anchors.data[i]=ray.anchors=hv.anchor(ct,a.point,normal);
            code.data[i]=1;
        }
    }
    check(covered==m.at("covered_pixels").size_value(),"Incomplete CT comparison grid");
    auto limit=[&](Index i,Index j) {
        if (labels.data[i]!=labels.data[j]) return false;
        const auto delta=difference(points[i],points[j]);
        const double norm=length(delta)/pitch;
        return norm>1/1.10 && norm<1.10 && dot(delta,difference(rays[i].p,rays[j].p))>0 &&
            same_layer(points[i],points[j],winding.data[i],winding.data[j],axis,phase) &&
            ct.material(points[i],points[j],hv.floor);
    };
    const auto initial=code.data;
    for (Index i=0;i<n;++i) if (initial[i]==1) {
        neighbors(i,cols,n,[&](Index j) {
            if (j>i && initial[j]==1 && !limit(i,j)) code.data[i]=code.data[j]=6;
        });
        for (int dy:{-1,1}) for (int dx:{-1,1}) {
            if ((dy<0 ? i<cols : i+cols>=n) || (dx<0 ? !(i%cols) : i%cols+1==cols)) continue;
            const Index j=dx<0 ? i-1 : i+1,k=dy<0 ? i-cols : i+cols;
            if (initial[j]!=1 || initial[k]!=1) continue;
            if (!safe_face(difference(points[j],points[i]),difference(points[k],points[i]),
                           difference(rays[j].p,rays[i].p),difference(rays[k].p,rays[i].p),pitch) ||
                !same_layer(points[j],points[k],winding.data[j],winding.data[k],axis,phase) ||
                !ct.material(points[j],points[k],hv.floor)) code.data[i]=code.data[j]=code.data[k]=6;
        }
    }
    for (Index i=0;i<n;++i) if (code.data[i]==1 && !has_triangle(code,i)) code.data[i]=6;
    // Keep the independent projection and a stricter mask with local H/V
    // support and bidirectional paths for comparison to the older tracker.
    auto strict=code;
    const Array empty{code.shape,std::vector<double>(n,0)};
    prune(strict,rays,&empty);
    Index retained=0,local=0;
    for (Index i=0;i<n;++i) if (code.data[i]==1) {
        ++retained;
        local+=strict.data[i]==1;
        std::copy(points[i].begin(),points[i].end(),xyz.data.begin()+3*i);
        ct_image.data[i]=ct(points[i]);
        risk.data[i]=rays[i].anchors ? 0. : .5;
    }
    save_array("material_component.npy",labels,"<f8");
    save_array("material_local.npy",strict,"|u1");
    save_array("material_code.npy",code,"|u1");
    save_array("material_anchors.npy",anchors,"|u1");
    save_array("material_xyz_um.npy",xyz);
    save_array("material_ct.npy",ct_image,"<f4");
    const auto moved=flatten(xyz,ct_image,risk,rays,ct,hv.floor,field,axis,step,phase,&code,1.10);
    std::cout<<Json(Json::Object{
        {"schema",Json(std::string("sprezzatura-ct-surfaces-v1"))},
        {"manifest_sha256",Json(artifact_hash(manifest))},{"physical_acceptance",Json(false)},
        {"ct_floor",number(hv.floor)},{"samples",number(samples)},{"bridges",number(s.bridges)},
        {"covered",number(covered)},{"mapped",number(mapped)},{"retained",number(retained)},
        {"local",number(local)},{"moved",number(moved)}}).dump()<<'\n';
}
} // namespace ct_surfaces
