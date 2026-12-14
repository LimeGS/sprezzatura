#include "wf/field_inputs.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <zlib.h>

namespace {
using namespace wf::flow;
using namespace wf::flow::field_inputs;
using wf::PhysicalGrid;
namespace fs=std::filesystem;
using Object=Json::Object;

void expect(bool ok) { if (!ok) throw std::runtime_error("incorrect field input result"); }
template<class F> void reject(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid field input accepted");
}
void write(const Path& file,const std::string& data) {
    std::ofstream out(file,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<data;
}

void grids() {
    expect(declared_float64(1ULL<<54)==0x1p54);
    expect(declared_float64(INT64_MIN)==-0x1p63);
    expect(declared_float64(.25f)==.25);
    reject([] { declared_float64((1ULL<<54)+1); });
    reject([] { declared_float64(-9007199254740993LL); });
    reject([] { declared_float64(INFINITY); });
    if (std::numeric_limits<long double>::digits>53)
        reject([] { declared_float64(std::nextafter(1.L,2.L)); });
    const Vec spacing{1,2,3};
    Vec hi{4,6,6};
    for (int i=0;i<4;++i) hi[0]=std::nextafter(hi[0],INFINITY);
    const Shape shape{2,3,4};
    expect(grid_shape({},hi,spacing)==shape && grid_shape({},hi,spacing,shape)==shape);
    hi[0]=std::nextafter(hi[0],INFINITY);
    expect(grid_shape({},hi,spacing)==Shape{2,3,5});
    reject([&] { grid_shape({},hi,spacing,shape); });
    reject([&] { grid_shape({},hi,{0,2,3}); });
    PhysicalGrid grid{shape,{10,20,30},spacing};
    auto coarse=endpoint_grid(grid,2.5);
    expect(coarse.shape==Shape{3,3,3} && high_xyz(coarse)==high_xyz(grid));
    expect(high_xyz(grid)==Vec{13,24,33});
    reject([&] { endpoint_grid(grid,0); });
}

void probability() {
    const PhysicalGrid g{{2,2,2},{},{1,1,1}},centre{{1,1,1},{.5,.5,.5},{1,1,1}};
    const Array p{{2,2,2},{0,0,0,0,1,1,1,1}},one{{2,2,2},std::vector<double>(8,1)};
    expect(sample_surface_probability(p,g,centre,.5).data[0]==.25);
    reject([&] { sample_surface_probability(p,g,g,2); });
    const SurfaceTile tiles[]={{p,g,&one},{one,g,&one}};
    expect(sample_surface_probability(tiles,centre).data[0]==.75);
    reject([&] { sample_surface_probability(tiles,{{1,1,1},{2,0,0},{1,1,1}}); });
    auto coarse=centre;
    coarse.spacing={2,2,2};
    expect(sample_surface_probability(tiles,coarse).data[0]==.75);
    const VolumeChannel phase{p,g,"X"},surface{one,g,"X"};
    const Array zero{{2,2,2},std::vector<double>(8,0)};
    const VolumeChannel normals[]={{zero,g,"X"},{zero,g,"X"},{one,g,"X"}};
    const VolumeChannel emb[]={surface,phase};
    auto tile=tiles_from_volume_sources(g,surface,phase,normals,emb);
    expect(tile.phase.data==p.data && tile.probability.data==one.data && tile.feather.data==one.data);
    expect(tile.gradient_xyz.data.at(2)==1 && tile.normal_xyz.data.at(2)==1);
    expect(tile.embedding.data.at(0)==1 && std::abs(tile.embedding.data.at(9)-std::sqrt(.5))<1e-6);
    reject([&] { tiles_from_volume_sources(g,{one,g,"Y"},phase,normals); });
    const SurfaceTile natural[]={{p,g}};
    expect(sample_surface_probability(natural,g).data==p.data);
}

void audit(const Path& dir) {
    const auto line=dir/"line.json";
    write(line,R"({"control_points":[{"x":1,"y":2,"z":3},{"x":3,"y":4,"z":5}]})");
    auto dataset=parse_json(R"({"frame":"A","orientation":{"centerline":{"frame":"A","path":"line.json","sha256":")"+
        file_hash(line)+R"("}}})");
    expect(load_centerline_points(dataset,dir)==std::vector<Vec>{{1,2,3},{3,4,5}});
    expect(load_centerline_points(parse_json("{}"),dir).empty());
    write(line,"{}");
    reject([&] { load_centerline_points(dataset,dir); });
    auto afv=wf::sha256("afv"),split=wf::sha256("split");
    const std::uint64_t direct[]={9,2,2};
    auto descriptor=write_fibre_fit(dir/"parent.json",afv,split,direct);
    const Path parents[]={dir/"metadata.json"};
    write(parents[0],Json(Object{{"fibre_fit",descriptor}}).dump());
    const std::uint64_t more[]={3,9007199254740993ULL};
    auto fit=write_fibre_fit(dir/"fit.json",afv,split,more,parents);
    write(dir/"sub.json",Json(Object{{"fibre_fit",fit}}).dump());
    const auto evidence=read_fibre_fit(dir/"sub.json");
    expect(evidence && evidence->ids==std::vector<std::uint64_t>{2,3,9,9007199254740993ULL});
    expect(evidence->audit.at("parent_metadata_sha256").array().front().str()==file_hash(parents[0]));
    reject([&] { write_fibre_fit(dir/"fit.json",afv,split,more); });
    reject([&] { write_fibre_fit(dir/"other",afv,afv,more,parents); });
    write(dir/"parent.json","{}");
    reject([&] { write_fibre_fit(dir/"other",afv,split,more,parents); });
    expect(!fs::exists(dir/"other"));
}

void presence(const Path& dir,bool compressed) {
    const auto root=dir/(compressed?"compressed":"raw");
    fs::create_directories(root/"0/0");
    const auto block=root/"0/0/0",manifest=root/"presence.json",meta=root/".zarray";
    std::string content="12345678";
    if (compressed) {
        std::string bytes(100,'\0');
        uLongf n=bytes.size();
        expect(compress(reinterpret_cast<Bytef*>(bytes.data()),&n,
                        reinterpret_cast<const Bytef*>(content.data()),content.size())==Z_OK);
        content=bytes.substr(0,n);
    }
    write(block,content);
    write(meta,std::string(R"({"shape":[2,2,5],"chunks":[2,2,2],"zarr_format":2,"dtype":"|u1",
        "fill_value":0,"order":"C","dimension_separator":"/","filters":null,"compressor":)")+
        (compressed?R"({"id":"zlib"})":"null")+"}");
    write(manifest,R"({"schema":"winding-presence-v1","shape_zyx":[2,2,5],"metadata_sha256":")"+file_hash(meta)+
        R"(","coverage_zyx":[[[0,0,0],[2,2,4]]],"chunks":{"0/0/0":")"+file_hash(block)+R"("}})");
    const auto hash=file_hash(manifest);
    auto run=[&] { return read_presence(root,manifest,hash,{0,0,1},{2,2,4}); };
    const auto crop=run();
    expect(crop.values.data==std::vector<double>{50,0,0,52,0,0,54,0,0,56,0,0});
    expect(crop.receipts.at(fs::canonical(root)/"0/0/1")==
        wf::sha256("Zarr-v2-implicit-zero:"+hash+":"+file_hash(meta)+":0/0/1"));
    reject([&] { read_presence(root,manifest,hash,{0,0,3},{2,2,5}); });
    write(root/"0/0/1","00000000");
    reject(run);
    fs::remove(root/"0/0/1");
    fs::create_symlink("missing",root/"0/0/1");
    reject(run);
    fs::remove(root/"0/0/1");
    write(block,"broken");
    reject(run);
    write(block,content);
    write(meta,"{}");
    reject(run);
}

void archive(const Path& dir) {
    Quadratic q{4,{}};
    auto& c=q.rows;
    c.nodes={{4},{0,2,1,3},"<i8"};
    c.indptr={{3},{0,2,4},"<i8"};
    c.coefficients={{4},{1,-1,1,-1}};
    c.weights={{2},{2,3}};
    c.targets={{2},{0,1}};
    c.groups={{2},{-1,0},"<i8"};
    const auto digest=quadratic_digest(q);
    expect(digest=="949eb80c0cb857a420d86d283d4f9fab6db9e443c532681947e5da4c84601533");
    const auto file=dir/"q.npz";
    save_quadratic(file,q);
    expect(quadratic_digest(load_quadratic(file))==digest);
    reject([&] { save_quadratic(file,q); });
    c.indptr.data[1]=5;
    reject([&] { save_quadratic(dir/"invalid.npz",q); });
    expect(!fs::exists(dir/"invalid.npz"));
    c.indptr={};
    c.nodes.shape=c.coefficients.shape={2,2};
    c.nodes.data[1]=0;
    const auto stencil=dir/"stencils.npz";
    save_stencils(stencil,{1,2,2},c);
    expect(load_stencils(stencil,{1,2,2}).nodes.data==c.nodes.data);
    reject([&] { load_stencils(stencil,{2,1,2}); });
    reject([&] { save_stencils(stencil,{1,2,2},c); });
    reject([&] { load_quadratic(stencil); });
    c.nodes.data[0]=4;
    reject([&] { save_stencils(dir/"invalid.npz",{1,2,2},c); });
    expect(!fs::exists(dir/"invalid.npz"));
}
} // namespace

int main() try {
    grids();
    probability();
    auto tmp=(fs::temp_directory_path()/"wf-inputs-XXXXXX").string();
    expect(mkdtemp(tmp.data()));
    try {
        archive(tmp);
        audit(tmp);
        presence(tmp,false);
        presence(tmp,true);
    } catch (...) { fs::remove_all(tmp); throw; }
    fs::remove_all(tmp);
    std::cout<<"Field input checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
