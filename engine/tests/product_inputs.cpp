#include "wf/product_inputs.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <zlib.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
using Dims=std::vector<std::size_t>;

void check(bool ok,const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class F> void reject(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid product input accepted");
}
struct Scratch {
    Path root;
    Scratch() {
        auto name=(fs::temp_directory_path()/"wf-products-XXXXXX").string();
        check(::mkdtemp(name.data()),"temporary directory");
        root=name;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(root,ec); }
};

void geometry() {
    auto g=input_geometry({100,130,200},{3,51,101},{14,8,9},3,{5,6,7});
    check(g.shape_zyx==Shape{31,40,41} && g.source_start_zyx==Shape{0,3,53} &&
          g.roi_offset_zyx==Shape{1,16,16} && g.spacing_xyz==Vec{5,6,7},"stride-aligned margins");
    auto end=input_geometry({22,22,22},{20,20,20},{1,1,1},3,{1,1,1});
    check(end.shape_zyx==Shape{7,7,7} && end.source_start_zyx==Shape{2,2,2},"final sampled voxel");
    reject([]{ input_geometry({22,22,22},{20,20,20},{2,1,1},3,{1,1,1}); });
    reject([]{ input_geometry({22,22,22},{0,0,0},{1,1,1},0,{1,1,1}); });
    const auto attrs=parse_json(R"({"multiscales":[{"axes":[{"name":"z","unit":"um"},
        {"name":"y","unit":"um"},{"name":"x","unit":"um"}],
        "datasets":[{"path":"1","coordinateTransformations":[
            {"type":"scale","scale":[6,4,2]},{"type":"translation","translation":[3,2,1]}]}],
        "coordinateTransformations":[{"type":"scale","scale":[2,2,2]}]}]})");
    const Geometry base{{2,4,6},{2,4,6}};
    check(check_ome(attrs,"1",2,base),"physical OME transform order");
    reject([&]{ check_ome(attrs,"1",2,{{1,2,3},base.spacing}); });
    reject([&]{ check_ome(attrs,"0",2,base); });
    reject([&]{ check_ome(attrs,"1",1,base); });
    const auto pixels=parse_json(R"({"multiscales":[{"axes":["z","y","x"],"datasets":[{"path":"0"}]}]})");
    check(check_ome(pixels,"0",1,base) && !check_ome(parse_json("{}"),"0",1,base),"pixel or absent metadata");
    reject([&]{ check_ome(parse_json(R"({"multiscales":[{},{}]})"),"1",1,base); });
}

void levels() {
    check(layer_offsets(5,1)==std::vector<double>{-2,-1,0,1,2},"round half to even");
    check(layer_offsets(3,1)==layer_offsets(4,1) && layer_offsets(0,3)==std::vector<double>{0},"centered slab");
    reject([]{ layer_offsets(-1,1); });
    reject([]{ layer_offsets(3,0); });
    reject([]{ layer_offsets(2048,1); });
    Array f{{1,2,2},{0,.25,3.5,NAN}}, support{f.shape,{1,1,1,0}}, weights{f.shape,{0,1,0,NAN}};
    auto result=select_levels(f,support,weights);
    check(result.levels==std::vector<double>{.25,1.25,2.25,3.25} && result.concentration==1,"weighted circular phase");
    f.data={.2,.3,.4,NAN};
    weights.data={0,0,0,0};
    auto mid=select_levels(f,support,weights);
    check(mid.levels.size()==1 && std::abs(mid.levels.front()-.3)<1e-14 && !mid.concentration,"midpoint");
    f.data={.2,.2,.2,NAN};
    reject([&]{select_levels(f,support,weights);});
    f.data[0]=5000;
    reject([&]{select_levels(f,support,weights);});
    const std::vector<double> descending{3,1};
    check(select_levels({},{},{},descending).levels==descending,"explicit levels");
}

void summaries() {
    Mesh mesh{{{0,0,0},{1,0,0},{1,1,0},{0,1,0},{2,0,0},{3,0,0}},
              {{0,1,2},{0,2,3},{2,4,5}},{}};
    auto s=summarize_mesh(mesh);
    check(s.vertices==6 && s.faces==3 && s.components==2 && s.boundary_edges==7 &&
          s.area_world2==1.5 && !s.nonmanifold_edges && !s.inconsistent_edges,"edge component accounting");
    mesh.faces.push_back(mesh.faces.front());
    s=summarize_mesh(mesh);
    check(s.duplicate_faces==1 && s.nonmanifold_edges==1 && s.inconsistent_edges==2,"nonmanifold edges");
    mesh.faces.push_back({4,5,6});
    reject([&]{summarize_mesh(mesh);});
}

void splines() {
    const Vec lo{},hi{4,2,2};
    const std::vector<Vec> points{{-2,1,1},{1,1,1},{1,1,1},{5,1,1},{6,1,1},{3,1,1}};
    const auto arc=curve_arclength(points,.5);
    check(arc==std::vector<double>{0,1.5,1.5,3.5,4,5.5},"scaled arclength");
    check(curve_arclength({})==std::vector<double>{0},"empty arclength");
    auto segments=spline_samples(points,lo,hi,1,5);
    check(segments.size()==3 && segments[1].size()==4 && segments[2].front()==Vec{4,1,1},
          "clipped segment boundaries");
    auto pairs=spline_pairs(points,lo,hi,1,5);
    check(pairs.size()==5 && pairs.front()[0]==Vec{0,1,1} && pairs.back()[1]==Vec{3,1,1},
          "ordered spline endpoints");
    // On the reference CPU a scalar dot product rounds the length to one.
    // The vectorized arclength reduction gives the next larger number.
    const Vec unit{0x1.6988267f70463p-3,0x1.bff48e53bd09bp-1,0x1.cdc88bab1674bp-2};
    const Vec sensitive[]{lo,unit};
    check(spline_pairs(sensitive,lo,hi,1,1).size()==1,"scalar norm at pitch");
    check(curve_arclength(sensitive).back()==std::nextafter(1.,2.),"axis reduction at pitch");
    check(spline_pairs({},lo,hi,1,0).empty(),"empty spline");
    reject([&]{ spline_pairs(points,lo,hi,1,4); });
    reject([&]{ spline_samples(points,lo,hi,0); });
    reject([&]{ spline_pairs(points,hi,lo,1); });
    reject([&]{ curve_arclength(points,INFINITY); });
    reject([&]{ spline_samples(std::array{lo,Vec{NAN,0,0}},lo,hi,1); });
    std::array<bool,45> mask;
    mask.fill(true);
    mask[22]=false;
    const Vec p[]={{0,1,1},{1,1,1},{3,1,1},{4,1,1}};
    check(supported_pieces(p,{3,3,5},mask)==std::vector<wf::NodePair>{{0,2},{2,4}},"support gap");
    check(supported_pieces(p,{3,3,5},mask,19).size()==2,"exact probe budget");
    reject([&]{ supported_pieces(p,{3,3,5},mask,18); });
    reject([&]{ supported_pieces(p,{3,3,4},mask); });
}

void catalog(const Path& root) {
    const std::vector<Vec> chain{{0,0,0},{2,0,0},{2,2,0}};
    auto p=chain_pairs(chain,2);
    check(p.size()==3 && p[1][0]==Vec{1,0,0} && p[1][1]==Vec{2,1,0},"arclength pairs");
    check(chain_pairs(chain,5).empty(),"short chain");
    reject([&]{ chain_pairs(chain,0); });
    save_array(root/"pairs.npy",Array{{3,2,3},{0,1,1,3,1,1, 2,1,1,67,1,1, 34,1,1,65,1,1}});
    save_array(root/"keys.npy",Array{{3},{0,1,2}},"<i8");
    save_array(root/"starts.npy",Array{{4},{0,2,3,5}},"<i8");
    save_array(root/"rows.npy",Array{{5},{0,1,2,1,2}},"<i8");
    const wf::PhysicalGrid grid{{3,3,96},{},{1,1,1}};
    auto publish=[&]{
        Json::Object hashes;
        for (auto name : {"pairs","keys","starts","rows"})
            hashes.emplace(name,Json(file_hash(root/(std::string(name)+".npy"))));
        std::ofstream(root/"PAIRS.json")<<R"({"count":3,"identity":{"shape_zyx":[3,3,96],
            "origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"bucket":32,"algorithm":"fibre-long-pairs-v1",
            "rule":"same-fibre-arclength-lag-v1"},"sha256":)"<<Json(hashes).dump()<<"}";
        return file_hash(root/"PAIRS.json");
    };
    const auto sha=publish();
    LongPairs data(root,grid,sha);
    auto ids=data.candidates({0,0,2},{2,2,10});
    check(ids==Dims{0,1} && data.read(ids)[1][1]==Vec{67,1,1},"catalog query");
    check(data.candidates({0,0,31},{2,2,32})==Dims{0,1,2},"adjacent buckets");
    check(data.candidates({0,0,94},{2,2,96})==Dims{1,2},"upper boundary");
    reject([&]{ LongPairs bad(root,grid,"invalid"); });
    reject([&]{ data.read(Dims{3}); });
    fs::remove(root/"rows.npy");
    save_array(root/"rows.npy",Array{{5},{0,1,1,1,2}},"<i8");
    reject([&]{ LongPairs stale(root,grid,sha); });
    reject([&]{ LongPairs wrong(root,grid,publish()); });
}

std::string little(std::size_t n,int bytes) {
    std::string s;
    for (int i=0;i<bytes;++i) {
        s+=char(n&255);
        n>>=8;
    }
    return s;
}

// Mirror the local ZIP64 headers in historical range pieces.
void traces(const Path& root) {
    auto dir=root/"piece-0000";
    fs::create_directory(dir);
    std::string local,central;
    auto add=[&](std::string name,Array a){
        save_array(dir/name,a,"<i8");
        std::ifstream in(dir/name,std::ios::binary);
        const std::string bytes{std::istreambuf_iterator<char>(in),{}};
        auto crc=crc32(0,reinterpret_cast<const Bytef*>(bytes.data()),bytes.size());
        auto common=little(45,2)+std::string(8,0)+little(crc,4);
        central+=little(0x02014b50,4)+little(45,2)+common+little(bytes.size(),4)+little(bytes.size(),4)
                 +little(name.size(),2)+std::string(12,0)+little(local.size(),4)+name;
        local+=little(0x04034b50,4)+common+std::string(8,char(255))+little(name.size(),2)
               +little(20,2)+name+little(1,2)+little(16,2)+little(bytes.size(),8)+little(bytes.size(),8)+bytes;
    };
    add("nodes_tick_z.npy",{{4,2},{-1,0,-1,1,0,0,0,1}});
    add("cells_tick_z_index.npy",{{2,3},{-1,0,0,-1,0,1}});
    add("faces.npy",{{2,3},{0,1,2,2,1,3}});
    std::ofstream(dir/"piece.npz",std::ios::binary)<<local<<central<<little(0x06054b50,4)<<little(0,4)
         <<little(3,2)<<little(3,2)<<little(central.size(),4)<<little(local.size(),4)<<little(0,2);
    std::ofstream(root/"PIECES.json")<<R"({"schema":"winding-range-pieces-v1","status":"PIECES_READY",
      "faces":{"owned":2,"with_overlap":2},"pieces":[{"name":"piece-0000","source":"piece-0000/piece.npz",
      "bundle":"piece-0000/mesh","ticks":[-1,0],"core_ticks":[-1,0],"z":[0,1],"faces":2,"vertices":4,
      "core_faces":2,"source_sha256":)"<<quote_json(file_hash(dir/"piece.npz"))<<"}]}";
    const auto digest=file_hash(root/"PIECES.json");
    const auto trace=piece_trace(root,"piece-0000",digest);
    check(trace.nodes_tick_z.data[0]==-1 && trace.cells_tick_z_index.data[5]==1,"trace rows");
    reject([&]{ piece_trace(root,"../bad",digest); });
    std::ofstream(dir/"piece.npz",std::ios::app)<<"!";
    reject([&]{ open_pieces(root,digest); });
}
}

int main() {
    try {
        Scratch dir;
        geometry();
        levels();
        summaries();
        splines();
        catalog(dir.root);
        traces(dir.root);
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
