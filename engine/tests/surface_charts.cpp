#include "wf/surface_charts.hpp"
#include "wf/json.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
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
void check_cut(const Path& dir, std::size_t n, const FaceList& lengths, const FaceList& singles) {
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
    fs::create_directory(dir);
    write_obj(dir/"source.obj",m);
    std::ofstream(dir/"split.json")<<R"({"schema":"sprezzatura-surface-charts-v1","mesh":"source.obj","max_depth":2,"max_faces":)"
                                    <<(n==8 ? 25 : 30)<<"}";
    const auto out=dir/"parts";
    split_charts(dir/"split.json",out);
    const auto receipt=read_json(out/"CHARTS.json");
    FaceList sizes,isolated;
    std::vector<bool> seen(m.faces.size());
    for (const auto& chart:receipt.at("charts").array()) {
        const auto path=out/std::to_string(sizes.size());
        const auto faces=load_array(path/"faces.npy");
        const auto vertices=load_array(path/"vertices.npy");
        const auto part=read_obj(path/"mesh.obj");
        sizes.push_back(part.faces.size());
        if (faces.data.size()!=part.faces.size() || vertices.data.size()!=part.vertices.size()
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
int main() {
    Mesh m;
    m.vertices.resize(6);
    m.faces={{0,1,2},{2,3,4},{1,5,2}};
    if (face_components(m,{0,1,2})!=std::vector<FaceList>{{0,2},{1}}) return 1;
    Temp temp;
    auto dir=temp.root;
    check_cut(dir/"square",8,{24,24,1,24,25},{85});
    check_cut(dir/"hole",9,{29,1,30,29,1,30},{14,105});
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
