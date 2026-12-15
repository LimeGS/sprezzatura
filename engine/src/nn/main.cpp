// sprezzatura-nn: model worker without Python. It speaks the stream protocol
// of `sprezzatura fibres` and `sprezzatura winding` on the socket at fd 0.
// Guide: docs/guides/field/native-networks.md
#include "serve.hpp"

#include <iostream>

int main(int argc, char** argv) try {
    return wf::nn::command(std::vector<std::string>(argv+1, argv+argc));
} catch (const std::exception& error) {
    std::cerr << "sprezzatura-nn: " << error.what() << '\n';
    return 1;
}
