// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include "../src/nn/pth.hpp"

#include <cstdint>
#include <exception>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > (1u << 20)) return 0;
    try {
        wf::fuzz::TempDir dir("fuzz-pth");
        const auto file = dir.path() / "weights.pth";
        wf::fuzz::write_bytes(file, data, size);
        (void)wf::nn::read_checkpoint(file, [](const std::string&) { return true; });
    } catch (const std::exception&) {
    }
    return 0;
}

#ifndef WF_USE_LIBFUZZER
int main(int argc, char** argv) {
    return wf::fuzz::run_standalone(argc, argv, {
        std::string("PK\x03\x04", 4) + std::string(32, '\0'),
        std::string("PK\x05\x06", 4) + std::string(18, '\0'),
        "not-a-checkpoint",
    });
}
#endif
