// sprezzatura-nn: model worker without Python. It speaks the stream protocol
// of `sprezzatura fibres` and `sprezzatura winding` on the socket at fd 0.
// Guide: docs/guides/field/native-networks.md
#include "serve.hpp"
#include "log.hpp"

int main(int argc, char** argv) try {
    return wf::nn::command(std::vector<std::string>(argv+1, argv+argc));
} catch (const std::exception& error) {
    wf::nn::log_msg(wf::nn::LogLevel::error, "nn.main", std::string("sprezzatura-nn: ") + error.what());
    return 1;
}
