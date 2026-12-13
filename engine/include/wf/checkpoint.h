#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
namespace wf {
// Same codec as a commit, including the fallback to exact unshifted values.
// Values, optional exact mask, and output are contiguous arrays of count entries.
void preview_core(const double* values, const uint8_t* exact, size_t count, double* output);
}
extern "C" {
#endif

// All buffers remain caller-owned except the result of wf_checkpoint_read_v1.
// On error discard outputs. A non-null error buffer must hold 256 bytes.
// Return 0 on success, 1 for invalid data, 2 for storage admission failure,
// 3 for a failed operation or lost ownership, and -errno on POSIX errors.
typedef struct wf_checkpoint_writer_v1 wf_checkpoint_writer_v1;
typedef struct {
    size_t shape[3];               // dense ZYX, C order
    size_t count;
    const void* delta;             // count float32 or float64 entries
    size_t width;
    double offset;
    const uint8_t* observed;       // high bit first
    size_t mask_bytes;             // zero or ceil(count/8)
} wf_checkpoint_chunk_v1;

// When lossless is returned, use the original values with zero offset.
// Otherwise delta contains the quantized float32 deltas. exact may be NULL.
int wf_checkpoint_encode_v1(const double* values, const uint8_t* exact, size_t count,
                            float* delta, double* offset, double* error_max, int* lossless,
                            char error[256]);
int wf_checkpoint_preview_v1(const double* values, const uint8_t* exact, size_t count,
                             double* output, char error[256]);
int wf_checkpoint_pack_v1(const uint8_t* support, size_t count, uint8_t* packed,
                          size_t capacity, char error[256]);
int wf_checkpoint_validate_v1(const wf_checkpoint_chunk_v1* chunk, char error[256]);
// Copy the overlap into a caller-initialized box, either double or uint8_t
// according to observed. Both origins and shape are in ZYX order.
int wf_checkpoint_box_v1(const wf_checkpoint_chunk_v1* chunk, const size_t origin[3],
                         const size_t low[3], const size_t shape[3], void* result,
                         size_t count, int observed, char error[256]);
int wf_checkpoint_gather_v1(const wf_checkpoint_chunk_v1* chunk, const int64_t* local,
                            const int64_t* order, size_t entries, double* result,
                            size_t count, char error[256]);

// The writer holds an exclusive POSIX lease. Resume requires reading the
// manifest first. Publication checks that the recorded generation is unchanged.
// Filename arguments are single components, never paths. Drain all readers and
// any in-flight publication before closing the handle.
int wf_checkpoint_open_v1(const char* root, int resume, wf_checkpoint_writer_v1** writer,
                          char error[256]);
void wf_checkpoint_close_v1(wf_checkpoint_writer_v1* writer);
int wf_checkpoint_check_v1(wf_checkpoint_writer_v1* writer, char error[256]);
int wf_checkpoint_admit_v1(wf_checkpoint_writer_v1* writer, uint64_t additional,
                           const uint64_t* cap, uint64_t reserve, char error[256]);
// Optional expected size. Only CHECKPOINT.json can be read without a SHA-256.
// Free the returned buffer with wf_checkpoint_free_v1 on success.
int wf_checkpoint_read_v1(wf_checkpoint_writer_v1* writer, const char* name,
                          const char* digest, const size_t* expected, void** data,
                          size_t* size, char error[256]);
void wf_checkpoint_free_v1(void* data);
// Stage a single immutable chunk for a write-back sweep, or atomically replace
// STATUS.json / COARSE_OPERATOR.npz. The manifest is published only by publish.
int wf_checkpoint_write_v1(wf_checkpoint_writer_v1* writer, const char* name,
                           const void* data, size_t size, char error[256]);
int wf_checkpoint_correction_v1(wf_checkpoint_writer_v1* writer, const void* data,
                                size_t size, char digest[65], char error[256]);
// With a non-null name a write-through commit publishes the immutable chunk
// first. A sweep commit uses previously staged chunks and passes NULL.
int wf_checkpoint_publish_v1(wf_checkpoint_writer_v1* writer, const void* manifest,
                             size_t length, const char* name, const void* data,
                             size_t size, char error[256]);
int wf_checkpoint_retire_v1(wf_checkpoint_writer_v1* writer, const char* name,
                            const char* digest, size_t size, char error[256]);

#ifdef __cplusplus
}
#endif
