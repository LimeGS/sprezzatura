#pragma once
/// @file
/// @brief In-process C ABI of the Sprezzatura workflow (libsprezzatura).
///
/// Part of the versioned C SDK. libsprezzatura runs catalogue commands in the
/// calling process. Use the executable for the mcp stdio server.
/// sz_catalogue_v1 lists command options and configuration readers.
///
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
/// A requested Zarr object or cached chunk is missing.
#define SZ_NOT_FOUND (-5)
/// A cached or source Zarr object failed SHA-256 integrity verification.
#define SZ_TAMPERED (-6)
/// Online streaming was requested from a library built without libcurl support.
#define SZ_UNSUPPORTED (-7)

/// Opaque handle to a persistent Zarr streaming and decoding session.
typedef struct sz_zarr_session sz_zarr_session_t;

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

/// Open a persistent Zarr session owning a native ZarrCache (for remote URLs)
/// and a paired ArrayReader (for both remote and local Zarr arrays).
/// @param source Remote Zarr array URL (Vesuvius S3 or HuggingFace HTTPS) or local Zarr directory.
/// @param cache_dir Local cache directory for remote URLs; ignored (may be NULL) for local paths.
/// @param format Metadata format ("auto", "v2", or "v3"); NULL defaults to "auto".
/// @param online Non-zero to enable libcurl network streaming; 0 for offline/local-only access.
/// @param metadata_sha256 Optional expected lowercase 64-hex SHA-256 of .zarray/zarr.json (NULL to skip).
/// @param out_session Receives the opened session handle on success; release with sz_zarr_close_v1.
/// @param out_error Optional slot receiving a diagnostic string on failure; release with sz_free_v1.
/// @return 0 on success, SZ_INVALID, SZ_NO_MEMORY, SZ_NOT_FOUND, SZ_TAMPERED, or SZ_UNSUPPORTED.
SZ_NODISCARD SZ_API int sz_zarr_open_v1(const char* source, const char* cache_dir,
                                        const char* format, int online,
                                        const char* metadata_sha256,
                                        sz_zarr_session_t** out_session, char** out_error);

/// Query provenance, geometry, cache statistics, and touched chunk pins of a Zarr session as JSON.
/// Thread-safe with concurrent sz_zarr_crop_f64_v1 and sz_zarr_verify_v1 calls on the same session.
/// @param session Open Zarr session handle.
/// @param out_json Receives a NUL-terminated JSON object string; release with sz_free_v1.
/// @param out_error Optional slot receiving a diagnostic string on failure; release with sz_free_v1.
/// @return 0 on success, SZ_INVALID, or SZ_NO_MEMORY.
SZ_NODISCARD SZ_API int sz_zarr_info_v1(const sz_zarr_session_t* session,
                                        char** out_json, char** out_error);

/// Decode a half-open ZYX crop [lo, hi) from an open Zarr session into destination in C order.
/// Missing remote chunks are downloaded concurrently via ZarrCache and pinned once by SHA-256.
/// Sparse HTTP 404 chunks decode as the array's declared fill value. Thread-safe.
/// @param session Open Zarr session handle.
/// @param lo Three-element lower ZYX bound (inclusive).
/// @param hi Three-element upper ZYX bound (exclusive).
/// @param destination Caller-owned buffer of exactly count doubles.
/// @param count Product of (hi[d] - lo[d]) across d=0..2.
/// @param out_error Optional slot receiving a diagnostic string on failure; release with sz_free_v1.
/// @return 0 on success, SZ_INVALID, SZ_NO_MEMORY, SZ_NOT_FOUND, or SZ_TAMPERED.
SZ_NODISCARD SZ_API int sz_zarr_crop_f64_v1(sz_zarr_session_t* session,
                                            const size_t* lo, const size_t* hi,
                                            double* destination, size_t count,
                                            char** out_error);

/// Re-verify cached/source metadata and all chunk SHA-256 pins touched during the session.
/// Thread-safe with concurrent sz_zarr_crop_f64_v1 and sz_zarr_info_v1 calls on the same session.
/// @param session Open Zarr session handle.
/// @param out_error Optional slot receiving a diagnostic string on failure; release with sz_free_v1.
/// @return 0 on success, SZ_INVALID, SZ_NO_MEMORY, or SZ_TAMPERED.
SZ_NODISCARD SZ_API int sz_zarr_verify_v1(const sz_zarr_session_t* session, char** out_error);

/// Close a Zarr session and release its ZarrCache and ArrayReader resources. NULL is ignored.
/// @param session Session handle returned by sz_zarr_open_v1, or NULL.
SZ_API void sz_zarr_close_v1(sz_zarr_session_t* session);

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
