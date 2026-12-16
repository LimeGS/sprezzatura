// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include "wf/prepared.hpp"

#include <cstdint>
#include <exception>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > (1u << 20)) return 0;
    try {
        wf::fuzz::TempDir dir("fuzz-wfrows");
        const auto file = dir.path() / "problem.wfrows";
        wf::fuzz::write_bytes(file, data, size);
        (void)wf::Problem::load_file(file.c_str(), false);
    } catch (const std::exception&) {
    }
    return 0;
}

#ifndef WF_USE_LIBFUZZER
int main(int argc, char** argv) {
    std::string minimal = "WFROWS1\n2 2 2\n0 0 0\n0 1\n0 1\n0 0\n";
    return wf::fuzz::run_standalone(argc, argv, {minimal, "WFROWS1\n", "INVALID"});
}
#endif
