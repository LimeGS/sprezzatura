// SPDX-License-Identifier: Apache-2.0
#include "wf/json.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string_view>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > (1u << 20)) return 0;
    try {
        const std::string_view text(reinterpret_cast<const char*>(data), size);
        const auto parsed = wf::flow::parse_json(text);
        if (parsed.is_string()) {
            (void)wf::flow::quote_json(parsed.str());
        } else if (parsed.is_array()) {
            (void)parsed.array().size();
        } else if (parsed.is_object()) {
            (void)parsed.object().size();
        }
        (void)parsed.dump();
    } catch (const std::exception&) {
    }
    return 0;
}

#ifndef WF_USE_LIBFUZZER
#include "driver.hpp"
int main(int argc, char** argv) {
    static const std::string kEmptyObj = "{}";
    static const std::string kEmptyArr = "[]";
    static const std::string kUnicode = "{\"k\":\"\\u0041\\u2603\",\"n\":1.25,\"ok\":true}";
    static const std::string kNested = "[[[{\"a\":[1,-2,0,false,null]}]]]";
    return wf::fuzz::run_standalone(argc, argv, {kEmptyObj, kEmptyArr, kUnicode, kNested});
}
#endif
