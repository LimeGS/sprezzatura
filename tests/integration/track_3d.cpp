// A guide halfway between two ribbons, with a single anchor at each end.
#include "ct_surfaces.hpp"
#include "hybrid.hpp"

int main() {
    using namespace track_3d;
    check(hybrid::allowed(6,weak) && !hybrid::allowed(9,0),"Hybrid reason filter");
    for (unsigned bit:{competing,between_bands,diverged,alternative})
        check(!hybrid::allowed(2,bit),"Hybrid bypassed an evidence veto");
    const Array labels{{1,6},{1,1,1,1,2,2}};
    const auto attached=hybrid::connected(labels,labels,{true,false,false,false,false,false},
                                         {false,true,true,true,true,true});
    check(attached==std::vector<Index>{1,2,3},"Hybrid crossed component labels");
    check(hybrid::connected(labels,labels,{true,false,false,false,false,false},
                            {false,true,false,true,true,true})==std::vector<Index>{1},"Hybrid crossed a hole");
    constexpr Index rows=3,cols=11;
    Array scan{{rows,9,cols},std::vector<double>(rows*9*cols,0)};
    for (Index z=0;z<rows;++z) for (Index x=0;x<cols;++x) {
        scan.data[(z*9+2)*cols+x]=120;
        scan.data[(z*9+6)*cols+x]=160;
    }
    save_array("ribbons.npy",scan);
    const auto source=parse_json(R"({"path":"ribbons.npy"})");
    const auto geometry=parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})");
    Volume ct(source,geometry);
    std::vector<Ray> rays(rows*cols);
    for (Index i=0;i<rays.size();++i) {
        const Index x=i%cols;
        const double y=std::min(4.,2.+double(std::min(x,cols-1-x)));
        rays[i]={{double(x),y,double(i/cols)},{0,1,0},0,true};
    }
    rays[0].anchors=1;
    rays.back().anchors=2;
    constexpr Index mid=cols+cols/2;
    auto sample=[&](bool reverse) {
        return sweep(rays,rows,cols,1,ct,80,140,reverse).data[mid];
    };
    check(sample(false)==-2 && sample(true)==-2,"Lost the dimmer continuous ribbon");
    for (Index x=cols-2;x<cols;++x) rays[2*cols+x].p[1]=6-double(cols-1-x);
    check(sample(false)==-2 && sample(true)==2,"Failed to separate incompatible anchors");
    Branches l{},r{};
    l[0]={1,-2}; l[1]={1.3,2};
    r[0]={1,-2}; r[1]={1.2,2};
    check(reconcile(l,r,ct,rays[mid],80).ambiguous,"Accepted two comparable layers");
    r[1].cost=5;
    check(!reconcile(l,r,ct,rays[mid],80).ambiguous,"Discarded a unique meeting");
    std::swap(r[0],r[1]);
    check(reconcile(l,r,ct,rays[mid],80).ambiguous,"Overrode a gap with a backup path");
    // Both leaders are on one slab but separated by four steps. Their
    // only common backup is beyond an air gap.
    auto slab=ct;
    for (Index y=1;y<=5;++y) slab.values.data[(1*9+y)*cols+cols/2]=120;
    slab.values.data[(1*9+6)*cols+cols/2]=0;
    slab.values.data[(1*9+8)*cols+cols/2]=120;
    l[0]={1,-3}; r[0]={1,1}; l[1]=r[1]={2,4};
    check(reconcile(l,r,slab,rays[mid],80).ambiguous,"Switched bands via common backup");
    std::array<double,states> arrivals;
    arrivals.fill(INFINITY);
    arrivals[radius]=2; arrivals[radius+1]=3; arrivals[radius+4]=4;
    const auto ranked=shortlist(arrivals.data());
    check(ranked[0].offset==0 && ranked[1].offset==4 && !std::isfinite(ranked[2].cost),
          "Duplicate offsets hid another layer");
    for (Index z=0;z<rows;++z) ct.values.data[(z*9+2)*cols+3]=0;
    check(!std::isfinite(sample(false)),"Crossed air or switched layers");
    Array code{{rows,cols},std::vector<double>(rows*cols,1)};
    retain_supported(code,rays);
    check(code.data[mid]==1,"Lost a component with both families");
    for (Index y=0;y<rows;++y) code.data[y*cols+3]=3;
    retain_supported(code,rays);
    check(code.data.front()==7 && code.data.back()==7,"Borrowed a fibre across an unresolved gap");
    // Endpoints and midpoint are bright, but the third voxel is dark.
    check(!ct.material({0,2,0},{4,2,0},80),"Missed an interior CT trough");
    code.data.assign(rows*cols,0);
    for (Index i=0;i<cols;++i) code.data[i]=1;
    rays[cols-3].anchors=2;
    prune(code,rays);
    check(code.data[cols-1]==8 && code.data[cols-3]==1 && code.data[0]==1,
          "Accepted a tail without a surviving anchor on its far side");
    // Exempt the column from the face test to isolate directed reach.
    std::vector<Ray> patch(3);
    patch[0].anchors=3;
    Array thin{{3,1},{1,1,1}};
    auto fixed=thin;
    prune(thin,patch,&fixed);
    check(thin.data[2]!=1,"Used a same-column anchor on both sides");
    const turn_cut::Axis axis(parse_json(R"({"level":0,"turn_end":2,"pitch_um":1,
        "turn":{"h":1,"umbilicus":[[0,0,0],[0,0,1]]}})"));
    check(same_layer({10,-.1,0},{10,.1,0},.998,1.002,axis,0),"Lost angular seam");
    check(!same_layer({10,0,0},{11,0,0},.49,.51,axis,0),"Crossed a layer boundary");
    // Five columns, with a three-pixel-wide interior island below a bridge.
    patch.assign(25,Ray{});
    patch[0].anchors=1;
    patch[4].anchors=2;
    fixed={{5,5},std::vector<double>(25,0)};
    auto live=fixed;
    for (Index k=0;k<25;++k) if (k<5 || (k%5>0 && k%5<4)) live.data[k]=1;
    auto original=live;
    prune(original,patch);
    prune(live,patch,&fixed);
    check(original.data[17]!=1 && live.data[17]==1,"Lost supported transverse route");
    for (Index j=0;j<5;++j) live.data[10+j]=0;
    prune(live,patch,&fixed);
    check(live.data[17]!=1,"Crossed a missing row");
    // A joint transition needs two material links and a stable separation.
    auto pair_ct=ct;
    pair_ct.values.data.assign(rows*9*cols,140);
    std::vector<Ray> pair_rays={{{1,4,1},{0,1,0},0,true},{{2,4,1},{0,1,0},0,true}};
    paired::Node first{0,{{-4,-2},{2,4}}},second=first;
    second.pixel=1;
    check(paired::transition(first,second,pair_rays,pair_ct,1,80),"Lost parallel bands");
    second.band[1]={-1,1};
    check(!paired::transition(first,second,pair_rays,pair_ct,1,80),"Accepted a separation jump");
    second.band[1]={2,4};
    pair_ct.values.data[(9+7)*cols+2]=0;
    check(!paired::transition(first,second,pair_rays,pair_ct,1,80),"Lost the second band");
    first.reach=paired::Node::seed;
    check(first.can_leave(1) && !first.from_flanks(),"Used one anchor for both flanks");
    first.reach|=1;
    check(!first.from_flanks(),"Missing second incoming pair");
    paired::Group mixed{15,3,0,10};
    check(mixed.supported() && !mixed.assigned(),"Mixed anchors selected a layer");
    Fibres::Sample p{{1,1,1},{1,0,0},1,2,0},q{{2,1,1},{1,0,0},1,2,1};
    paired::Votes va{},vb{};
    va[1]=&p;
    vb[1]=&q;
    check(paired::continuation(va,vb,pair_ct,80)==2,"Lost a continuous H fibre");
    q.line=3;
    check(!paired::continuation(va,vb,pair_ct,80),"Linked independent fibres");
    ct_surfaces::Sample run{1,3,9,{},6},near{2,4,10,{},7},far{3,10,16,{},13};
    check(ct_surfaces::Surface::consistent(run,near) && !ct_surfaces::Surface::consistent(run,far),
          "Incorrect CT run continuation");
    // Two bright layers and one narrow bridge. Neither the wick nor a
    // missing field can determine identity. Only the upper layer has V.
    constexpr Index size=17;
    Array material{{size,size,size},std::vector<double>(size*size*size,0)};
    for (Index z=0;z<size;++z) for (Index x=0;x<size;++x)
        for (Index y=0;y<size;++y) if ((y>=2 && y<=5) || (y>=10 && y<=13) || (z==8 && x==8))
            material.data[(z*size+y)*size+x]=140+double(x);
    save_array("material.npy",material);
    Volume physical(parse_json(R"({"path":"material.npy"})"),geometry);
    std::ofstream stream("train.bin",std::ios::binary);
    stream.write("SPZFIBR1",8);
    for (int line=0;line<12;++line) {
        const unsigned char family=line%2;
        const std::uint32_t count=13;
        stream.write(reinterpret_cast<const char*>(&family),1);
        stream.write(reinterpret_cast<const char*>(&count),4);
        for (int step=2;step<15;++step) {
            float point[]{float(family ? step : 4),float(family && line>6 ? 11 : 4),
                          float(family ? 4 : step)};
            stream.write(reinterpret_cast<const char*>(point),sizeof(point));
        }
    }
    stream.close();
    Fibres evidence(physical,"train.bin",80);
    ct_surfaces::Surface material_graph(physical,evidence,80);
    const auto& chart=material_graph.charts[0];
    auto layer=[&](int depth){return material_graph.find(chart,4,4,depth);};
    check(layer(4) && layer(11) && material_graph.root(layer(4))!=material_graph.root(layer(11)),
          "Single CT bridge merged two sheets");
    check(material_graph.supported(layer(4)) && !material_graph.supported(layer(11)),
          "Borrowed V evidence from a neighboring surface");
    const Vec a{1,0,0},b{0,1,0};
    check(safe_face(a,b,a,b,1) && !safe_face(a,{.4,1,0},a,b,1) && !safe_face(b,a,a,b,1),
          "Incorrect shear or orientation test");
}
