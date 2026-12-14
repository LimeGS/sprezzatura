#include "wf/arrays.hpp"
#include <fstream>
#include <string>

using namespace wf::flow;

// A standalone protocol double. It sees only a staged crop and returns
// native arrays. No model implementation or runtime is linked into the CLI.
int main(int argc,char** argv) {
    if (argc!=5 || std::string(argv[2])!="cpu") return 2;
    const Path dir(argv[4]);
    std::string mode;
    if (!(std::ifstream(argv[3])>>mode) || mode=="fail") return 3;
    auto ct=load_array(dir/"ct.npy");
    auto probability=ct, phase=ct;
    Array normal{ct.shape,std::vector<double>(3*ct.data.size())};
    normal.shape.push_back(3);
    for (std::size_t i=0;i<ct.data.size();++i) {
        phase.data[i]=(i%ct.shape.back())/4.;
        normal.data[3*i]=1;
        probability.data[i]=mode=="invalid"?1.5:.875;
    }
    if (std::string(argv[1])=="sd2") {
        for (double& v:ct.data) v/=255.;
        save_array(dir/"presence.npy",ct,"<f4");
        return 0;
    }
    if (std::string(argv[1])!="winding-surface") return 4;
    save_array(dir/"surface_prob.npy",probability,"<f4");
    save_array(dir/"normal_xyz.npy",normal,"<f4");
    if (mode!="partial") save_array(dir/"phase.npy",phase,"<f4");
    if (mode=="extra") std::ofstream(dir/"unexpected")<<"extra";
    return 0;
}
