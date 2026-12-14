#include "wf/surface_charts.hpp"
#include "wf/json.hpp"
#include <fstream>
#include <unistd.h>
using namespace wf::flow;
namespace fs=std::filesystem;
struct Temp {
    Path root=fs::temp_directory_path()/("wf-part-"+std::to_string(getpid()));
    Temp(){if (!fs::create_directory(root)) throw std::runtime_error("test path exists");}
    ~Temp(){std::error_code ec;fs::remove_all(root,ec);}
};
int main() {
    Mesh m;
    m.vertices.resize(6);
    m.faces={{0,1,2},{2,3,4},{1,5,2}};
    if (face_components(m,{0,1,2})!=std::vector<FaceList>{{0,2},{1}}) return 1;
    Temp temp;
    auto dir=temp.root;
    std::ofstream(dir/"a.obj")<<"v 0 0 0\nv 2 0 0\nv 2 1 0\nv 0 1 0\nf 1 2 3\nf 1 3 4\n";
    auto input=dir/"q.json";
    std::ofstream(input)<<R"({"schema":"sprezzatura-surface-charts-v1","mesh":"a.obj","max_faces":1})";
    if (parse_json(split_charts(input,dir/"ok")).at("charts").array().size()!=2) return 2;
    std::ofstream(input)<<R"({"schema":"sprezzatura-surface-charts-v1","mesh":"a.obj","max_faces":1,"max_depth":0})";
    try {split_charts(input,dir/"bad");}
    catch (const std::invalid_argument&) {return fs::exists(dir/"bad")?3:0;}
    return 4;
}
