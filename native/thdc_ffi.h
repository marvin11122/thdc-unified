#pragma once
#include <stdint.h>
#if defined(_WIN32)
# if defined(THDC_BUILD)
#  define THDC_API __declspec(dllexport)
# else
#  define THDC_API __declspec(dllimport)
# endif
#else
# define THDC_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* T-HDC: Tropical state -> 16384-bit hyperdimensional vector + Hamming search.
 * All functions return 0 on success, negative on failure.
 * Call thdc_last_error(handle) for a human readable reason (thread-local snapshot,
 * valid until the next thdc_last_error call on the same thread). */

/* Creates an engine. dimension must be in [1, 16384].
 * Errors: -1 null out-param, -2 dimension out of range, -3 allocation failed,
 *         -4 cudaStreamCreate failed, -5 cudaMalloc(tropical) failed,
 *         -6 cudaMalloc(hypervector) failed. */
THDC_API int32_t thdc_create(int32_t dimension, void** engine_handle);

/* Encodes up to `dimension` int16 tropical values into 256x uint64 (=16384 bits).
 * Bit i is 1 iff tropical_values[i] < 0. Bits >= dimension are 0.
 * `hypervector` must have room for 256 uint64. Errors: -1 null arg,
 * -2 bad dimension, -3..-6 CUDA failure (see thdc_last_error). */
THDC_API int32_t thdc_encode(void* engine_handle, const int16_t* tropical_values, uint64_t* hypervector, int32_t dimension);

/* Hamming distance of `query` against `candidate_count` candidate vectors.
 * words_per_vector in [1, 256]; candidates is candidate_count*words_per_vector uint64.
 * A grow-only device scratch buffer is cached per engine, so repeated calls with
 * the same or smaller size do not allocate.
 * Errors: -1 null arg, -2 bad arguments, -3 scratch cudaMalloc, -6 memcpy,
 *         -7 kernel launch, -8 cudaStreamSynchronize. */
THDC_API int32_t thdc_hamming(void* engine_handle, const uint64_t* query, const uint64_t* candidates, int32_t candidate_count, int32_t words_per_vector, int32_t* distances);

/* Stable, thread-local snapshot of the last error (never NULL). */
THDC_API const char* thdc_last_error(void* engine_handle);

/* Name of the CUDA device the engine runs on (thread-local snapshot, never NULL). */
THDC_API const char* thdc_device_name(void);

/* Device memory in bytes. Both out-params must be non-NULL. */
THDC_API int32_t thdc_device_memory(uint64_t* free_bytes, uint64_t* total_bytes);

THDC_API void thdc_destroy(void* engine_handle);

#ifdef __cplusplus
}
#endif
