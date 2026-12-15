#include "wf/lasagna_export.hpp"
#include "wf/arrays.hpp"
#include <fstream>
#include <unistd.h>
using namespace wf::flow;
namespace fs=std::filesystem;
struct Temp {
    Path root=fs::temp_directory_path()/("wf-ome-"+std::to_string(getpid()));
    Temp(){if (!fs::create_directory(root)) throw std::runtime_error("test path exists");}
    ~Temp(){std::error_code ec;fs::remove_all(root,ec);}
};
int main() {
    Temp temp;
    auto base=temp.root;
    Array n{{2,2,3,3},{}},p{{2,2,3},std::vector<double>(12,0.5)};
    for (int i=0;i<12;++i) n.data.insert(n.data.end(),{1,0,-1});
    save_array(base/"n.npy",n);
    save_array(base/"p.npy",p);
    std::ofstream(base/"q.json")<<R"({"schema":"sprezzatura-lasagna-export-v1","chunk":2,
      "spacing_xyz":[3,1,4],"origin_xyz":[5,2,1],"normals":"n.npy","support":"p.npy","density":"p.npy",
      "tangents":"n.npy","presence":"p.npy","surface_phase":"p.npy"})";
    auto dir=base/"export";
    export_lasagna(base/"q.json",dir);
    auto verify=[&](std::string name,double expected) {
        const auto a=load_array(dir/(name+".ome.zarr")/"0");
        if (a.shape!=p.shape || a.data!=std::vector<double>(12,expected)) throw std::runtime_error(name);
    };
    verify("surface_nx",52);
    verify("surface_ny",128);
    verify("surface_grad_mag",2500);
    verify("surface_cos",128);
    verify("surface_presence",128);
    verify("nx",26);
    verify("ny",128);
    verify("presence",128);
}
