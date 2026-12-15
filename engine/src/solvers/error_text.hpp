#pragma once

namespace wf::detail {
// Record the complete failure text for wf_last_error_v1 and copy at most
// 255 bytes into the optional caller buffer. Never throws.
void fail(char* error, const char* message) noexcept;
}  // namespace wf::detail
