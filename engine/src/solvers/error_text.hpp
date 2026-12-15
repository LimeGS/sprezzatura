#pragma once

#include <exception>
#include <type_traits>

namespace wf::detail {
// Record the complete failure text for wf_last_error_v1 and copy at most
// 255 bytes into the optional caller buffer. Never throws.
void fail(char* error, const char* message) noexcept;

// Execute a mutating or pointer-returning operation safely across an extern "C" boundary.
template<class T, class F>
T abi_guard(char* error, T failure, const char* fallback, F&& operation) noexcept {
    if (error) error[0] = '\0';
    try {
        return operation();
    } catch (const std::exception& e) {
        fail(error, e.what());
    } catch (...) {
        fail(error, fallback);
    }
    return failure;
}

// Execute a status-returning operation across an extern "C" boundary.
// Operations returning void evaluate to status 0 on success.
template<class F>
int abi_call(char* error, const char* fallback, F&& operation) noexcept {
    return abi_guard<int>(error, 1, fallback, [&]() -> int {
        if constexpr (std::is_void_v<std::invoke_result_t<F>>) {
            operation();
            return 0;
        } else {
            return operation();
        }
    });
}
}  // namespace wf::detail
