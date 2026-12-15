#include "wf/orientation.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}
struct Scratch {
    Path root;
    Scratch() {
        auto pattern=(fs::temp_directory_path()/"orientation-XXXXXX").string();
        check(mkdtemp(pattern.data()),"cannot create scratch");
        root=pattern;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(root,ec); }
};

void orientation() {
    Array input{{2,3,2},{0,1,2,3,4,5,6,7,8,9,10,11},"<i4"};
    auto payload=orientation_metadata("CW",false,true);
    check(payload.at("sense_override").boolean() && payload.at("catalog_spiral_outward_sense").str()=="ACW",
          "missing sense override");
    auto layout=GridLayout::from_metadata(Json(Json::Object{{"grid_orientation",payload}}));
    auto flipped=layout.apply(input);
    check(flipped.data==std::vector<double>{10,11,8,9,6,7,4,5,2,3,0,1} && flipped.dtype=="<i4",
          "bad layout axes");
    check(layout.apply(flipped).data==input.data,"layout inverse");
    check(GridLayout::spiral().apply(input).data==input.data,"spiral order");
    auto plain=GridLayout::from_metadata(parse_json("{}"));
    check(!plain.reverse_columns && !plain.reverse_rows,"legacy order");
    auto fallback=GridLayout::from_metadata(parse_json(R"({"grid_orientation":{"spiral_outward_sense":"CW"}})"));
    check(fallback.reverse_columns && !fallback.reverse_rows,"catalog fallback");
    std::vector<ColumnRange> ranges{{1,3},{4,5}};
    check(layout.column_ranges(ranges,8)==std::vector<ColumnRange>{{3,4},{5,7}},"range reflection");
    reject([&]{layout.column_ranges(ranges,4);});
    reject([]{GridLayout::catalog("other",true);});
    reject([]{GridLayout::from_metadata(parse_json(R"({"grid_orientation":{"reverse_columns":3,"reverse_rows":false}})"));});
}

Mesh square() { return {{{0,0,0},{1,0,0},{0,1,0},{1,1,0}},{{0,1,2},{2,1,3}}, {}}; }
void atlas(const Path& dir) {
    Array xyz{{7,7,3},std::vector<double>(147,-1)};
    for (int i:{23,25}) {
        xyz.data[3*i]=i==23 ? 19 : 21;
        xyz.data[3*i+1]=xyz.data[3*i+2]=20;
    }
    auto seed=choose_human_seed(xyz,{},Shape{41,41,41});
    check(seed.row_column==ColumnRange{3,2} && seed.xyz==Vec{19,20,20},"row-major tie");
    check(std::accumulate(seed.excluded.data.begin(),seed.excluded.data.end(),0.)==25,"seed exclusion");
    reject([&]{choose_human_seed(xyz,{},Shape{30,30,30});});
    std::vector<std::string> dirs{"a","b"};
    std::vector<std::size_t> owners{0,1};
    check(save_cuts(square(),owners,dirs,dir/"cuts")==1,"missing atlas cut");
    auto cuts=read_json(dir/"cuts/CUTS.json");
    check(cuts.at("global_edges").dump()=="[[1,2]]" && cuts.at("chart_pairs").dump()=="[[1,0]]",
          "wrong cut order");
    owners[0]=2;
    reject([&]{save_cuts(square(),owners,dirs,dir/"bad");});
    check(!fs::exists(dir/"bad"),"partial cuts published");
}

void meshes(const Path& dir) {
    auto m=micrometre_mesh({square(),{{1,0,0},{1,2,3}},{{1,2,3}}},2);
    check(m.mesh.vertices[3]==Vec{2,2,0} && m.geometry.origin==Vec{2,0,0} &&
          m.geometry.spacing==Vec{2,4,6} && m.umbilicus[0]==Vec{2,4,6},"unit mismatch");
    auto keys=mesh_ct_chunks(m.mesh,{},Shape{5,5,5},Shape{2,2,2});
    check(keys==std::vector<Shape>{{0,0,0},{0,0,1},{0,1,0},{0,1,1}},"mesh CT chunk coverage");
    reject([&]{mesh_ct_chunks(m.mesh,{},Shape{5,5,5},Shape{2,0,2});});
    MeshStore store;
    Mesh a{{{0,0,0},{1,0,0},{0,1,0}},{{0,1,2}},{}};
    Mesh b{{{0,1,0},{1,0,0},{1,1,0}},{{0,1,2}},{}};
    std::vector<std::string> first{"a","b","c"},second{"c","b","d"};
    store.add(a,first);
    reject([&]{store.add(a,second);});
    store.add(b,second);
    auto output=dir/"mesh";
    auto hash=store.finish(output);
    check(read_obj(output/"mesh.obj").vertices==square().vertices,"lost lattice vertex");
    std::size_t n=0;
    stream_triangles(output,hash,1,[&](const Array& block){
        check(block.data.size()==9 && block.data[1]==double(n++),"triangle batch");
    });
    check(n==2,"lost triangle batch");
    reject([&]{
        stream_triangles(output,hash,2,[&](const Array&){
            std::ofstream(output/"0.npy",std::ios::app)<<"x";
        });
    });
    reject([&]{stream_triangles(output,hash,1,[](const Array&){});});
}

void ranges(const Path& dir) {
    Array field{{2,3,5},std::vector<double>(30)},mask=field;
    std::iota(field.data.begin(),field.data.end(),0.);
    for (std::size_t i=0;i<30;++i) mask.data[i]=i%5>=2;
    auto src=dir/"field.npy",valid=dir/"valid.npy",out=dir/"ranges";
    save_array(src,field);
    save_array(valid,mask,"|b1");
    auto digest=build_ranges(src,valid,{1,2,2},out);
    auto index=load_ranges(out,digest,src,valid);
    check(!index.tile_bounds({0,0,0},{2,3,2}),"expected empty support");
    check(index.tile_bounds({0,1,3},{2,3,5}).value()==std::array<double,2>{2,29},"wrong block union");
    check(index.tile_bounds({0,0,4},{1,1,5}).value()==std::array<double,2>{4,9},"partial final block");
    reject([&]{index.tile_bounds({0,0,4},{2,3,6});});
    reject([&]{load_ranges(out,digest,src,{});});
    std::ofstream(out/"ranges.npy",std::ios::app)<<"x";
    reject([&]{load_ranges(out,digest,src,valid);});
    std::ofstream(valid,std::ios::app)<<"x";
    reject([&]{index.validate_region(src,valid,{0,0,0},{2,3,5});});
}

void probabilities(const Path& dir) {
    std::vector<ProbabilityTile> tiles{
        {{0,0,1},{{1,1,2,2},{.25,.75,.125,.5}},{{1,1,2},{0,1}}},
        {{0,0,0},{{1,1,1,2},{1.,.25}},{{1,1,1},{1}}}};
    materialize_predictions(tiles,{1,1,3},dir/"maps");
    auto values=load_array(dir/"maps/probabilities.npy");
    check(values.shape==std::vector<std::size_t>{2,1,1,3} &&
          values.data==std::vector<double>{1,0,.125,.25,0,.5},"V/H support or order");
    tiles[0].probabilities.data[0]=NAN;
    reject([&]{materialize_predictions(tiles,{1,1,3},dir/"nan");});
    tiles[0].probabilities.data[0]=1.;
    tiles[0].offset_zyx[2]=0;
    reject([&]{materialize_predictions(tiles,{1,1,3},dir/"overlap");});
    tiles.pop_back();
    reject([&]{materialize_predictions(tiles,{1,1,3},dir/"missing");});
}

void site(const Path& root) {
    auto renders=root/"renders",out=root/"site";
    for (int i=0;i<2;++i) {
        auto level=renders/std::to_string(i),component=level/"sheet";
        fs::create_directories(component/"png");
        std::ofstream(level/"LEVEL.json")<<R"({"status":"COMPLETE","components":[{"path":"sheet","grid":{"level":)"
            <<(2-i)<<"}}]}";
        std::ofstream(component/"RENDER.json")<<R"({"grid":{"shape_yx":[1,1],"tile_pixels":1}})";
        std::string png="89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c020000000b"
                        "49444154789c6308f80f0001a20150f3a30bf20000000049454e44ae426082";
        std::ofstream file(component/"png/0-0.png",std::ios::binary);
        for (std::size_t j=0;j<png.size();j+=2) file.put(char(std::stoi(png.substr(j,2),nullptr,16)));
    }
    auto result=parse_json(scroll_site(renders,out,"<title>"));
    auto entries=read_json(out/"levels.json").array();
    check(result.at("levels").size_value()==2 && entries[0].at("w").number()==1,"scroll order");
    check(fs::exists(out/entries[0].at("dzi").str()),"missing DZI");
    std::ifstream html(out/"index.html");
    std::string text(std::istreambuf_iterator<char>{html},{});
    check(text.find("&lt;title&gt;")!=std::string::npos,"raw viewer title");
    std::ofstream(renders/"0/LEVEL.json")<<R"({"status":"COMPLETE","components":[{"path":"../1","grid":{"level":0}}]})";
    reject([&]{scroll_site(renders,root/"invalid","site");});
}
} // namespace

int main() {
    try {
        Scratch scratch;
        orientation();
        atlas(scratch.root);
        meshes(scratch.root);
        ranges(scratch.root);
        probabilities(scratch.root);
        site(scratch.root);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
