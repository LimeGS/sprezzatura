// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include "wf/fibre_pairs.hpp"

#include <cstdint>
#include <exception>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > (1u << 20)) return 0;
    try {
        wf::fuzz::TempDir dir("fuzz-spzpair");
        const auto pairs = dir.path() / "pairs.bin";
        wf::fuzz::write_bytes(pairs, data, size);
        wf::flow::FibrePairOptions opts;
        opts.source_spacing = {1.0, 1.0, 1.0};
        opts.max_pairs = 1024;
        wf::flow::FibrePairCounts counts;
        (void)wf::flow::fibre_pair_constraints(
            pairs, {8, 8, 8}, wf::flow::Geometry{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}},
            1.0, opts, &counts);
    } catch (const std::exception&) {
    }
    return 0;
}

#ifndef WF_USE_LIBFUZZER
int main(int argc, char** argv) {
    std::string hdr("SPZPAIR1", 8);
    hdr.resize(64, '\0');
    return wf::fuzz::run_standalone(argc, argv, {hdr, "SPZPAIR1", "INVALID"});
}
#endif
