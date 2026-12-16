// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include "wf/arrays.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > (1u << 20)) return 0;
    try {
        wf::fuzz::TempDir dir("fuzz-arrays");
        const auto npy = dir.path() / "a.npy";
        wf::fuzz::write_bytes(npy, data, size);
        try {
            (void)wf::flow::array_shape(npy);
            (void)wf::flow::load_array(npy);
        } catch (const std::exception&) {
        }

        const auto npz = dir.path() / "a.npz";
        wf::fuzz::write_bytes(npz, data, size);
        try {
            const auto keys = wf::flow::npz_keys(npz);
            if (!keys.empty()) (void)wf::flow::load_npz(npz, keys.front());
        } catch (const std::exception&) {
        }

        const auto zarr = dir.path() / "a.zarr";
        std::filesystem::create_directories(zarr);
        const std::size_t split = size > 16 ? size / 2 : size;
        wf::fuzz::write_bytes(zarr / ".zarray", data, split);
        wf::fuzz::write_bytes(zarr / "0.0", data + split, size - split);
        try {
            (void)wf::flow::array_shape(zarr);
            wf::flow::ArrayReader reader(zarr);
            const auto& shape = reader.shape();
            if (shape.size() == 3) {
                const wf::flow::Shape lo{0, 0, 0};
                const wf::flow::Shape hi{
                    std::min<std::size_t>(shape[0], 4),
                    std::min<std::size_t>(shape[1], 4),
                    std::min<std::size_t>(shape[2], 4),
                };
                (void)reader.crop(lo, hi);
            }
        } catch (const std::exception&) {
        }
    } catch (const std::exception&) {
    }
    return 0;
}

#ifndef WF_USE_LIBFUZZER
int main(int argc, char** argv) {
    std::string npy_header = "\x93NUMPY\x01\x00";
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }\n";
    while ((10 + dict.size()) % 16 != 0) dict.insert(dict.size() - 1, " ");
    const auto len = static_cast<std::uint16_t>(dict.size());
    npy_header.push_back(static_cast<char>(len & 0xffu));
    npy_header.push_back(static_cast<char>((len >> 8) & 0xffu));
    npy_header += dict + std::string(8, '\0');

    const std::string zarr_seed =
        "{\"chunks\":[2,2],\"compressor\":null,\"dtype\":\"<f4\",\"fill_value\":0,"
        "\"filters\":null,\"order\":\"C\",\"shape\":[2,2],\"zarr_format\":2}";
    return wf::fuzz::run_standalone(argc, argv, {npy_header, zarr_seed, "PK\x05\x06"});
}
#endif
