#include "wf/surface_charts.hpp"
#include "wf/json.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include <algorithm>
#include <fstream>
#include <unistd.h>
using namespace wf::flow;
namespace fs=std::filesystem;
struct Temp {
    Path root=fs::temp_directory_path()/("wf-part-"+std::to_string(getpid()));
    Temp(){if (!fs::create_directory(root)) throw std::runtime_error("test path exists");}
    ~Temp(){std::error_code ec;fs::remove_all(root,ec);}
};
// Reproduce the planar median ties from the installed surface_atlas tests.
// Both source-face order and seam ownership are observable in the product.
void check_cut(const Path& dir, std::size_t n, const FaceList& lengths, const FaceList& singles, bool island=false) {
    Mesh m;
    const double offset=n==8 ? 0 : 4;
    for (std::size_t j=0;j<n;++j) for (std::size_t i=0;i<n;++i) {
        m.vertices.push_back({offset+i,3,offset+j});
        if (i+1==n || j+1==n || (n==9 && i>=3 && i<5 && j>=3 && j<5)) continue;
        const auto h=j*n+i;
        m.faces.push_back({h,h+1,h+n+1});
        m.faces.push_back({h,h+n+1,h+n});
    }
    if (n==9) {
        // The cell hole leaves its central vertex unreferenced.
        m.vertices.erase(m.vertices.begin()+40);
        for (auto& face:m.faces) for (auto& v:face) if (v>40) --v;
    }
    if (island) {
        const auto first=m.vertices.size();
        m.vertices.insert(m.vertices.end(),{{20,3,4},{24,3,4},{20,3,8}});
        m.faces.push_back({first,first+1,first+2});
    }
    fs::create_directory(dir);
    write_obj(dir/"source.obj",m);
    std::ofstream(dir/"split.json")<<R"({"schema":"sprezzatura-surface-charts-v1","mesh":"source.obj","max_depth":2,"max_faces":)"
                                    <<(n==8 ? 25 : 30)<<"}";
    const auto out=dir/"parts";
    split_charts(dir/"split.json",out);
    const auto receipt=read_json(out/"CHARTS.json");
    if (receipt.at("source_sha256").str()!=file_hash(dir/"source.obj") ||
        receipt.at("config_sha256").str()!=file_hash(dir/"split.json") ||
        receipt.at("source_faces").size_value()!=m.faces.size() || receipt.at("physical_acceptance").boolean())
        throw std::runtime_error("incorrect chart input receipt");
    if (receipt.has("excised_faces") || receipt.has("dropped_faces"))
        throw std::runtime_error("unexpected chart filter receipt fields");
    FaceList sizes,isolated;
    std::vector<bool> seen(m.faces.size());
    for (const auto& chart:receipt.at("charts").array()) {
        const auto path=out/std::to_string(sizes.size());
        const auto faces=load_array(path/"faces.npy");
        const auto vertices=load_array(path/"vertices.npy");
        const auto part=read_obj(path/"mesh.obj");
        if (chart.at("index").size_value()!=sizes.size() || faces.dtype!="<i8" || vertices.dtype!="<i8" ||
            chart.at("mesh_sha256").str()!=file_hash(path/"mesh.obj") ||
            chart.at("faces_sha256").str()!=file_hash(path/"faces.npy") ||
            chart.at("vertices_sha256").str()!=file_hash(path/"vertices.npy"))
            throw std::runtime_error("incorrect chart payload receipt");
        sizes.push_back(part.faces.size());
        if (faces.shape!=FaceList{part.faces.size()} || vertices.shape!=FaceList{part.vertices.size()}
            || chart.at("faces").size_value()!=part.faces.size()) throw std::runtime_error("chart size");
        for (std::size_t i=0;i<part.faces.size();++i) {
            const auto id=static_cast<std::size_t>(faces.data[i]);
            if (seen.at(id)) throw std::runtime_error("duplicate face");
            seen[id]=true;
            if (part.faces.size()==1) isolated.push_back(id);
            for (std::size_t k=0;k<3;++k) {
                const auto v=part.faces[i][k], source=m.faces[id][k];
                if (vertices.data.at(v)!=source || part.vertices.at(v)!=m.vertices[source])
                    throw std::runtime_error("chart vertex lost");
            }
        }
    }
    if (sizes!=lengths || isolated!=singles || std::find(seen.begin(),seen.end(),false)!=seen.end())
        throw std::runtime_error("centroid median tie");
}

void check_stretch_prune(const Path& dir) {
    fs::create_directory(dir);
    Mesh m;
    auto add_plane = [&](double x0) {
        const std::size_t base=m.vertices.size();
        for (int j=0;j<5;++j)
            for (int i=0;i<5;++i) m.vertices.push_back({x0+i,double(j),0.0});
        for (int j=0;j<4;++j)
            for (int i=0;i<4;++i) {
                const auto h=base+std::size_t(j*5+i);
                m.faces.push_back({h,h+1,h+6});
                m.faces.push_back({h,h+6,h+5});
            }
    };
    add_plane(0.0);   // 0..24; edge (4,1)->(4,2) is 9->14
    add_plane(5.0);   // 25..49; edge (5,2)->(5,1) is 35->30
    const std::size_t apex=m.vertices.size();
    m.vertices.push_back({4.5,1.5,6.0});
    // Localized steep 4-face tent bridge connecting 9..14 on left to 30..35 on right.
    m.faces.push_back({14,9,apex});
    m.faces.push_back({30,35,apex});
    m.faces.push_back({9,30,apex});
    m.faces.push_back({35,14,apex});
    // One disconnected single-face speck.
    const std::size_t iso=m.vertices.size();
    m.vertices.push_back({30.0,0.0,0.0});
    m.vertices.push_back({31.0,0.0,0.0});
    m.vertices.push_back({30.0,1.0,0.0});
    m.faces.push_back({iso,iso+1,iso+2});

    write_obj(dir/"bridged.obj",m);
    const auto cfg=dir/"split.json";
    std::ofstream(cfg)<<R"({"schema":"sprezzatura-surface-charts-v1","mesh":"bridged.obj",)"
                      <<R"("max_faces":128,"max_stretch":0.8,"min_chart_faces":4})";
    const auto out=dir/"parts";
    const auto rec=parse_json(split_charts(cfg,out));
    const auto& charts=rec.at("charts").array();
    const auto excised=rec.at("excised_faces").size_value();
    const auto dropped=rec.at("dropped_faces").size_value();
    if (charts.size()!=2 || excised==0 || dropped<1)
        throw std::runtime_error("bridge excision failed: "+rec.dump());
    std::size_t kept=0;
    for (std::size_t c=0;c<charts.size();++c) {
        kept+=charts[c].at("faces").size_value();
        auto part=read_obj(out/std::to_string(c)/"mesh.obj");
        flatten(part);
    }
    if (kept+excised+dropped!=m.faces.size()) throw std::runtime_error("filtered face sum");

    for (const auto* bad:{R"({"schema":"sprezzatura-surface-charts-v1","mesh":"bridged.obj","max_faces":64,"max_stretch":0})",
                          R"({"schema":"sprezzatura-surface-charts-v1","mesh":"bridged.obj","max_faces":64,"min_chart_faces":0})"}) {
        std::ofstream(dir/"bad.json")<<bad;
        bool threw=false;
        try { (void)split_charts(dir/"bad.json",dir/"bad_out"); }
        catch (const std::exception&) { threw=true; }
        if (!threw || fs::exists(dir/"bad_out")) throw std::runtime_error("accepted invalid chart filter");
    }
}

int main() {
    Mesh m;
    m.vertices.resize(6);
    m.faces={{0,1,2},{2,3,4},{1,5,2}};
    if (face_components(m,{0,1,2})!=std::vector<FaceList>{{0,2},{1}}) return 1;
    Temp temp;
    auto dir=temp.root;
    check_cut(dir/"square",8,{24,24,1,24,25},{85});
    check_cut(dir/"hole",9,{29,1,30,29,1,30},{14,105});
    check_cut(dir/"island",9,{29,1,30,29,1,30,1},{14,105,120},true);
    check_stretch_prune(dir/"stretch");
    // A large common coordinate cancels from the cut. Summing it directly
    // can overflow even when all distances and face areas are finite.
    std::ofstream(dir/"offset.obj")<<"v 0 1e308 0\nv 1 1e308 0\nv 1 1e308 1\nv 0 1e308 1\nf 1 2 3\nf 1 3 4\n";
    std::ofstream(dir/"offset.json")<<R"({"schema":"sprezzatura-surface-charts-v1","mesh":"offset.obj","max_faces":1})";
    if (parse_json(split_charts(dir/"offset.json",dir/"translated")).at("charts").array().size()!=2) return 5;
    std::ofstream(dir/"a.obj")<<"v 0 0 0\nv 2 0 0\nv 2 1 0\nv 0 1 0\nf 1 2 3\nf 1 3 4\n";
    auto input=dir/"q.json";
    std::ofstream(input)<<R"({"schema":"sprezzatura-surface-charts-v1","mesh":"a.obj","max_faces":1})";
    if (parse_json(split_charts(input,dir/"ok")).at("charts").array().size()!=2) return 2;
    std::ofstream(input)<<R"({"schema":"sprezzatura-surface-charts-v1","mesh":"a.obj","max_faces":1,"max_depth":0})";
    try {split_charts(input,dir/"bad");}
    catch (const std::invalid_argument&) {return fs::exists(dir/"bad")?3:0;}
    return 4;
}
