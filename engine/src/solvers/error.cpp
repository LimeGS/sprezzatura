#include "wf/error.h"
#include "error_text.hpp"

#include <cstdio>
#include <string>

namespace {
thread_local std::string last;
}

namespace wf::detail {
void fail(char* error, const char* message) noexcept {
    try {
        last = message;
    } catch (...) {
        last.clear();
    }
    if (error) (void)std::snprintf(error, 256, "%s", message);
}
}  // namespace wf::detail

const char* wf_last_error_v1(void) { return last.c_str(); }
