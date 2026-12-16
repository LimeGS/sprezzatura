// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include "../src/nn/npz.hpp"
#include "wf/arrays.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > (1u << 20)) return 0;
    try {
        wf::fuzz::TempDir dir("fuzz-npz-nn");
        const auto file = dir.path() / "out.npz";
        // Exercise both raw malformed NPZ reading and Npz writer round-trip.
        wf::fuzz::write_bytes(file, data, size);
        const auto keys = wf::flow::npz_keys(file);
        if (!keys.empty()) {
            (void)wf::flow::load_npz(file, keys.front());
        }
    } catch (const std::exception&) {
    }
    try {
        wf::fuzz::TempDir dir("fuzz-npz-rt");
        const auto file = dir.path() / "roundtrip.npz";
        std::vector<float> payload(std::max<std::size_t>(1, (size / sizeof(float)) % 64));
        const std::size_t copy_bytes = std::min(size, payload.size() * sizeof(float));
        if (copy_bytes) std::memcpy(payload.data(), data, copy_bytes);
        wf::nn::Npz writer;
        writer.add("field", "<f4", {payload.size()}, payload.data(), payload.size() * sizeof(float));
        const auto archive = writer.finish();
        wf::fuzz::write_bytes(file, archive.data(), archive.size());
        const auto keys = wf::flow::npz_keys(file);
        if (!keys.empty()) {
            (void)wf::flow::load_npz(file, keys.front());
        }
    } catch (const std::exception&) {
    }
    return 0;
}

#ifndef WF_USE_LIBFUZZER
int main(int argc, char** argv) {
    return wf::fuzz::run_standalone(argc, argv, {
        std::string("PK\x05\x06", 4) + std::string(18, '\0'),
        std::string(64, 'A'),
    });
}
#endif
