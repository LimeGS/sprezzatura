#pragma once
/// @file
/// @brief Durable block checkpoints: chunk codec, leased writer and manifest publication.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/attributes.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
namespace wf {
/// Preview a chunk as a commit would store it.
/// Same codec as a commit, including the fallback to exact unshifted values.
/// Values, optional exact mask, and output are contiguous arrays of count entries.
void preview_core(const double* values, const uint8_t* exact, size_t count, double* output);
}
extern "C" {
#endif

/// The caller owns all buffers except the bytes from wf_checkpoint_read_v1.
/// On error, discard outputs. Supply NULL or at least 256 bytes for error.
/// Return 0 on success, 1 for invalid data, 2 for storage admission failure,
/// 3 for a failed operation or lost ownership, and -errno on POSIX errors.
typedef struct wf_checkpoint_writer_v1 wf_checkpoint_writer_v1;
/// One stored checkpoint chunk, as decoded from disk.
typedef struct {
    size_t shape[3];               ///< dense ZYX, C order
    size_t count;                  ///< Number of entries, product of shape
    const void* delta;             ///< count float32 or float64 entries
    size_t width;                  ///< Bytes per delta entry: 4 (float32) or 8 (float64)
    double offset;                 ///< Added to each float32 delta. Zero when width is 8
    const uint8_t* observed;       ///< high bit first
    size_t mask_bytes;             ///< zero or ceil(count/8)
} wf_checkpoint_chunk_v1;

/// If lossless is nonzero on success, use the original values with zero offset.
/// Otherwise delta contains count float32 deltas. Supply NULL for exact
/// or one byte per entry. A nonzero byte requests exact reconstruction.
WF_NODISCARD int wf_checkpoint_encode_v1(const double* values, const uint8_t* exact, size_t count,
                                         float* delta, double* offset, double* error_max, int* lossless,
                                         char error[256]);
/// C interface to wf::preview_core. Output has count entries.
WF_NODISCARD int wf_checkpoint_preview_v1(const double* values, const uint8_t* exact, size_t count,
                                          double* output, char error[256]);
/// Pack count support bytes into bits, high bit first. capacity is in bytes.
WF_NODISCARD int wf_checkpoint_pack_v1(const uint8_t* support, size_t count, uint8_t* packed,
                                       size_t capacity, char error[256]);
/// Check the shape, width, offset and mask of a decoded chunk.
WF_NODISCARD int wf_checkpoint_validate_v1(const wf_checkpoint_chunk_v1* chunk, char error[256]);
/// Copy the overlap into a caller-initialized box, either double or uint8_t
/// according to observed. Both origins and shape are in ZYX order.
WF_NODISCARD int wf_checkpoint_box_v1(const wf_checkpoint_chunk_v1* chunk, const size_t origin[3],
                                      const size_t low[3], const size_t shape[3], void* result,
                                      size_t count, int observed, char error[256]);
/// Copy decoded values at local chunk indices into result in request order.
/// local and order have entries elements. result has count elements.
WF_NODISCARD int wf_checkpoint_gather_v1(const wf_checkpoint_chunk_v1* chunk, const int64_t* local,
                                         const int64_t* order, size_t entries, double* result,
                                         size_t count, char error[256]);

/// On success, close the returned writer with wf_checkpoint_close_v1.
/// The writer holds an exclusive POSIX lease. If resume is 1, read the
/// manifest before publication. Publication checks the recorded generation.
/// Supply a single component for each member name. Finish all reads and
/// publication before closing the handle. Only the process that opened the
/// writer can use it. A child process must open its own writer after fork().
WF_NODISCARD int wf_checkpoint_open_v1(const char* root, int resume, wf_checkpoint_writer_v1** writer,
                                       char error[256]);
/// Release the lease and free the writer.
void wf_checkpoint_close_v1(wf_checkpoint_writer_v1* writer);
/// Confirm that this writer still holds the lease.
WF_NODISCARD int wf_checkpoint_check_v1(wf_checkpoint_writer_v1* writer, char error[256]);
/// Check storage before writing additional bytes. With a non-NULL cap, the
/// checkpoint tree plus additional must not exceed *cap bytes. The volume must
/// keep reserve bytes free after the write. Status 2 means storage is refused.
WF_NODISCARD int wf_checkpoint_admit_v1(wf_checkpoint_writer_v1* writer, uint64_t additional,
                                        const uint64_t* cap, uint64_t reserve, char error[256]);
/// For CHECKPOINT.json, pass NULL for digest and expected. For other members,
/// supply the SHA-256 and an optional expected size in bytes.
/// On success, release the returned bytes with wf_checkpoint_free_v1.
WF_NODISCARD int wf_checkpoint_read_v1(wf_checkpoint_writer_v1* writer, const char* name,
                                       const char* digest, const size_t* expected, void** data,
                                       size_t* size, char error[256]);
/// Free bytes returned by wf_checkpoint_read_v1.
void wf_checkpoint_free_v1(void* data);
/// Stage a single immutable chunk for a write-back sweep, or atomically replace
/// STATUS.json / COARSE_OPERATOR.npz. The manifest is published only by publish.
WF_NODISCARD int wf_checkpoint_write_v1(wf_checkpoint_writer_v1* writer, const char* name,
                                        const void* data, size_t size, char error[256]);
/// Store size bytes as the immutable member COARSE_CORRECTION.\<sha256\>.npy.
/// digest receives the SHA-256 as 64 hexadecimal characters and a terminator.
WF_NODISCARD int wf_checkpoint_correction_v1(wf_checkpoint_writer_v1* writer, const void* data,
                                             size_t size, char digest[65], char error[256]);
/// A write-through commit publishes the named immutable chunk first.
/// For a sweep commit, stage the chunks first. Pass NULL for name and data
/// and zero for size. Only manifest publication advances the checkpoint.
WF_NODISCARD int wf_checkpoint_publish_v1(wf_checkpoint_writer_v1* writer, const void* manifest,
                                          size_t length, const char* name, const void* data,
                                          size_t size, char error[256]);
/// Delete a superseded generation archive. name must be a generation file
/// name, and digest and size must match the stored file.
WF_NODISCARD int wf_checkpoint_retire_v1(wf_checkpoint_writer_v1* writer, const char* name,
                                         const char* digest, size_t size, char error[256]);

#ifdef __cplusplus
}
#endif
