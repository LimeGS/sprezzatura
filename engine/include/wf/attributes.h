#pragma once
/// @file
/// @brief Shared function attributes for the versioned C and C++ headers.

/// Require callers to inspect non-void status codes, handles and allocations.
#if defined(__cplusplus) && __cplusplus >= 201703L
#define WF_NODISCARD [[nodiscard]]
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
#define WF_NODISCARD [[nodiscard]]
#elif defined(__GNUC__) || defined(__clang__)
#define WF_NODISCARD __attribute__((warn_unused_result))
#else
#define WF_NODISCARD
#endif
