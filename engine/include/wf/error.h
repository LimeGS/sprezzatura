#pragma once
/// @file
/// @brief Thread-local text of the last failure reported by a wf_* call.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/attributes.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Return the complete text of the last failure that a wf_* call reported
/// on the calling thread. The caller's 256-byte buffer holds at most the
/// first 255 bytes of the same text. The pointer stays valid until the
/// next wf_* failure on this thread. The result is empty before a failure.
WF_NODISCARD const char* wf_last_error_v1(void);

#ifdef __cplusplus
}

#include <cstring>
#include <string>

/// C++ API of the native engine.
namespace wf {
/// Expand a 256-byte error buffer to the complete text when both describe
/// the same failure. Otherwise return the buffer unchanged.
inline std::string error_text(const char* buffer) {
    const char* full = wf_last_error_v1();
    const auto n = std::strlen(buffer);
    return n && std::strncmp(full, buffer, n) == 0 ? std::string(full) : std::string(buffer);
}
}  // namespace wf
#endif
