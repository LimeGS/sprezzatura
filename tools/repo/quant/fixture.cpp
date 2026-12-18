// Deterministic native stdin/stdout worker. Only the test executable invokes it.
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main(int argc,char** argv) {
    if (argc < 5) return 1;
    const std::string op = argv[1];
    if (op == "ridge" || op == "ridge-risk") {
        const auto side = std::stoul(argv[3]);
        std::vector<float> maps(2*side*side*side);
        if (!std::cin.read(reinterpret_cast<char*>(maps.data()),maps.size()*4) || std::cin.peek() != EOF) return 2;
        if (op == "ridge-risk") {
            std::cout << "0.85\n";
            return 0;
        }
        if (maps.front() == .375f || maps.front() == .625f) {
            uint32_t count = 3;
            std::cout.write(reinterpret_cast<char*>(&count),4);
            for (float x : {0.f,1.f,maps.front() == .375f ? 2.f : .01f}) {
                std::array<float,10> node{x,0,0,1,0,0,0,0,1,.5};
                std::cout.write(reinterpret_cast<char*>(node.data()),40);
            }
            count = 0;
            std::cout.write(reinterpret_cast<char*>(&count),4);
            return 0;
        }
        uint32_t n = maps.front() == .25f ? 0 : 1;
        std::array<float,10> node{maps.front() == .75f ? 1.5f : 1.f,0,2,1,0,0,0,0,1,.5};
        std::cout.write(reinterpret_cast<char*>(&n),4);
        if (n) std::cout.write(reinterpret_cast<char*>(node.data()),40);
        n = 0;
        std::cout.write(reinterpret_cast<char*>(&n),4);
        if (maps.front() == .125f) std::cout.put('!');
        return 0;
    }
    if (argc != 6) return 3;
    const std::string precision = argv[5];
    if (precision != "bf16" && precision != "weights" && precision != "both") return 3;
    const auto option = std::getenv("SPREZZATURA_NN_FIXTURE");
    const std::string mode = option ? option : "";
    const std::string model = argv[2];
    const auto side = std::stoul(argv[4]), n = side*side*side;
    std::cerr << model << " bf16 cpu reference bf16 channel-first\n";
    if (model == "winding" && mode != "legacy")
        std::cerr << "surface_input " << (mode == "wrong" ? "scaled" : std::getenv("SPREZZATURA_NN_SURFACE_INPUT")) << '\n';
    std::vector<char> cube(n);
    float shift = precision == "bf16" ? 0.f : precision == "weights" ? .125f : .5f;
    if (mode == "shift") shift = .25f;
    if (mode == "zero") shift = -0.f;
    if (mode == "nan") shift = std::numeric_limits<float>::quiet_NaN();
    const std::filesystem::path checkpoint(argv[3]);
    if (checkpoint.filename() == "unstable" || checkpoint.filename() == "variable") {
        const auto counter = checkpoint.filename() == "unstable" ? checkpoint : checkpoint.parent_path()/"count";
        int count = 0;
        std::ifstream(counter) >> count;
        std::ofstream(counter) << count+1;
        if (count >= 2) shift = .25f;
    }
    if (mode == "replace") std::ofstream(checkpoint.parent_path()/"baseline-copy",std::ios::app) << 'x';
    int i = 0;
    while (std::cin.read(cube.data(),n)) {
        int t = i++ ? (option ? 4 : 8)*cube.front() : 1000;
        std::cerr << "forward_ms " << (mode == "bad" ? "nan" : std::to_string(t)) << '\n';
        std::array<float,5> values{1,shift,1,0,0};
        for (int j = 0; j < (model == "qual" ? 2 : 5); ++j) {
            std::vector<float> channel(n,values[j]);
            std::cout.write(reinterpret_cast<char*>(channel.data()),n*4);
        }
    }
    return std::cin.gcount() ? 4 : 0;
}
