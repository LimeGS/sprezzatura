// Optional local MLX benchmark bridge. Read the pinned checkpoint as data.
// stdout contains a sequence of ASCII key/shape lines followed by float32 bytes.
#include "pth.hpp"

#include <bit>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) try {
    static_assert(std::endian::native == std::endian::little);
    if (argc != 2) throw std::runtime_error("usage: export-ema CHECKPOINT");
    const auto checkpoint = wf::nn::read_checkpoint(argv[1], [](const auto& key) {
        return key.starts_with("ema_model/") && key.find("all_modules") == key.npos;
    });
    if (checkpoint.sha256 != "f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9")
        throw std::runtime_error("expected the pinned WSM v3 weights");
    for (const auto& [name, tensor] : checkpoint.tensors) {
        std::cout << name.substr(10);
        for (auto extent : tensor.shape) std::cout << ' ' << extent;
        std::cout << '\n';
        std::cout.write(reinterpret_cast<const char*>(tensor.data.data()),
                        static_cast<std::streamsize>(tensor.data.size() * sizeof(float)));
    }
    return std::cout.flush() ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
