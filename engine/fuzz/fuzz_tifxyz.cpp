// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include "wf/render.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > (1u << 20)) return 0;
    try {
        wf::fuzz::TempDir dir("fuzz-tifxyz");
        const auto surf = dir.path() / "surf";
        std::filesystem::create_directories(surf);
        const std::size_t json_len = std::min<std::size_t>(size, 256);
        wf::fuzz::write_bytes(surf / "meta.json", data, json_len);
        const std::size_t rem = size - json_len;
        const std::size_t part = rem / 3;
        wf::fuzz::write_bytes(surf / "x.tif", data + json_len, part);
        wf::fuzz::write_bytes(surf / "y.tif", data + json_len + part, part);
        wf::fuzz::write_bytes(surf / "z.tif", data + json_len + 2 * part, rem - 2 * part);
        wf::flow::verify_tifxyz(surf);
        (void)wf::flow::read_tifxyz(surf);
    } catch (const std::exception&) {
    }
    return 0;
}

#ifndef WF_USE_LIBFUZZER
int main(int argc, char** argv) {
    std::string seed_meta =
        "{\"bbox\":[[0,0,0],[1,1,1]],\"format\":\"tifxyz\",\"scale\":[1,1],\"type\":\"seg\",\"uuid\":\"fuzz\"}";
    seed_meta.resize(256, ' ');
    std::string tiff_hdr("II*\0\x08\0\0\0\0\0", 10);
    return wf::fuzz::run_standalone(argc, argv, {
        seed_meta + tiff_hdr + tiff_hdr + tiff_hdr,
        "{}",
        "not-tifxyz",
    });
}
#endif
