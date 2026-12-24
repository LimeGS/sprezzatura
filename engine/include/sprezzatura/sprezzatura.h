#pragma once
/// @file
/// @brief In-process C ABI of the Sprezzatura workflow (libsprezzatura).
///
/// Part of the versioned C SDK. libsprezzatura runs every command of the
/// `sprezzatura` executable inside the calling process, with the same options,
/// configuration files, results and exit codes. sz_catalogue_v1 lists the
/// commands, their options and the configuration each one reads.
///
/// One call runs at a time in a process. A second concurrent call returns
/// SZ_BUSY. Receipts bind the SHA-256 of the shared library, not that of an
/// executable, so a run resumes only with the code that started it.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Marks an exported symbol of libsprezzatura.
#if defined(__GNUC__) || defined(__clang__)
#define SZ_API __attribute__((visibility("default")))
#else
#define SZ_API
#endif

/// Require callers to inspect non-void workflow C API return codes and strings.
#if defined(__cplusplus) && __cplusplus >= 201703L
#define SZ_NODISCARD [[nodiscard]]
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
#define SZ_NODISCARD [[nodiscard]]
#elif defined(__GNUC__) || defined(__clang__)
#define SZ_NODISCARD __attribute__((warn_unused_result))
#else
#define SZ_NODISCARD
#endif

/// ABI version that sz_abi_version_v1 returns.
#define SZ_ABI_VERSION 1u
/// sz_run_v1 received invalid output slots, an invalid count or a null argument.
#define SZ_INVALID (-1)
/// Another sz_run_v1 call is active in this process. Nothing ran.
#define SZ_BUSY (-2)
/// The library could not allocate the result. The command may have run.
#define SZ_NO_MEMORY (-3)
/// The geometry filter requires a supported floating point environment.
#define SZ_FP_ENVIRONMENT (-4)

/// Return SZ_ABI_VERSION.
SZ_NODISCARD SZ_API uint32_t sz_abi_version_v1(void);

/// Return the static JSON catalogue of commands. The library owns the text.
/// Each entry has the command words, its options with type, requirement and
/// default, the configuration schema it reads and its guide.
SZ_NODISCARD SZ_API const char* sz_catalogue_v1(void);

/// Write the lowercase hexadecimal SHA-256 of the loaded library and a
/// terminating NUL into sha256. Return 0, or -1 when the library cannot be read.
SZ_NODISCARD SZ_API int sz_identity_v1(char sha256[65]);

/// Filter 1..65536 geometry rows. Mode 0: coverage, 1: orientation, 2: contact.
/// Each row has 24 doubles. Supply disjoint, non-null caller-owned buffers.
/// Write one signed byte per row (-1 unresolved, 0 false, 1 true). Thread-safe.
/// Return 0, SZ_INVALID for a bad mode, count or pointer, or SZ_FP_ENVIRONMENT for an
/// unsupported floating point environment. Failure leaves codes unchanged.
SZ_NODISCARD SZ_API int sz_classify_predicates_v1(int mode, size_t count, const double* rows, int8_t* codes);

/// Decode a half-open ZYX crop of a local three-dimensional NPY or Zarr
/// array. The caller owns three size_t values in each bound and exactly
/// count doubles in destination, in C order. Keep the source immutable.
/// Return 0 on success, SZ_INVALID on an invalid input or a decoding error,
/// or SZ_NO_MEMORY on allocation failure. An error leaves destination intact.
SZ_NODISCARD SZ_API int sz_read_crop_f64_v1(const char* path, const size_t* lo,
                                             const size_t* hi, double* destination, size_t count);

/// Run one command. args holds the words after the program name, exactly as
/// on the command line, for example {"run", "--config", "r.json", "--output", "out"}.
/// Each word is a NUL-terminated C string. Reject embedded NULs before conversion.
/// Pass separate result and error slots. The word count must be below INT_MAX.
/// On return *result holds the text the command printed, possibly empty, and
/// *error holds "<class> error: <text>" after a failure or NULL. Release both
/// with sz_free_v1. The return value is the executable's exit code (0 success,
/// 1 failure, 2 unconverged wfrows verification, 3 paused, 4 field outside
/// tolerance, 5 warning, 6 failed run,
/// 128 + signal after sz_cancel_v1), or SZ_INVALID, SZ_BUSY or SZ_NO_MEMORY.
/// The call does not install signal handlers. The `mcp` server is refused.
/// With WF_CURL, {"remote","list"} discovers Studio tools and
/// {"remote","call","--tool",name,"--arguments",json} calls one tool.
/// Inspect *result for Studio error details even when the command returns 1.
SZ_NODISCARD SZ_API int sz_run_v1(const char* const* args, size_t count, char** result, char** error);

/// Ask the active sz_run_v1 call to stop at its next checkpoint, as the first
/// SIGINT does for the executable. Safe from any thread. No effect when idle.
SZ_API void sz_cancel_v1(void);

/// Release a string returned by sz_run_v1. NULL is ignored.
SZ_API void sz_free_v1(char* text);

#ifdef __cplusplus
}
#endif
