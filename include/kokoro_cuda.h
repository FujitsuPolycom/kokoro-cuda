/*
 * kokoro_cuda.h - Public C ABI for kokoro-cuda
 *
 * Pure CUDA Driver API (dlopen("libcuda.so.1")) inference engine for Kokoro-82M.
 * Zero libcudart, zero libcudnn, zero libcublas, zero libcufft, zero TensorRT.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KOKORO_CUDA_H
#define KOKORO_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KOKORO_CUDA_VERSION_MAJOR 0
#define KOKORO_CUDA_VERSION_MINOR 1
#define KOKORO_CUDA_VERSION_PATCH 0
#define KOKORO_CUDA_VERSION_STR   "0.1.0"

#define KOKORO_CUDA_SAMPLE_RATE   24000
#define KOKORO_CUDA_NUM_VOICES    54
#define KOKORO_CUDA_MAX_TOKENS    512
#define KOKORO_CUDA_DEFAULT_FRAMES 220

/** Opaque handle to a loaded Kokoro-82M CUDA engine instance. */
typedef struct kokoro_engine kokoro_engine_t;

/**
 * Create and initialize a Kokoro-82M CUDA inference engine.
 *
 * Loads the embedded CUDA module via dlopen("libcuda.so.1"), uploads packed
 * FP16/FP32 weights (`kokoro_fp16.bin`) into a single device buffer, memory-maps
 * the voice pack (`voices_fp16.bin`), and pre-allocates a single static GPU
 * scratchpad arena sized for `max_frames` acoustic frames.
 *
 * @param weights_path Path to packed weights binary (`kokoro_fp16.bin`).
 * @param voices_path  Path to packed voices binary (`voices_fp16.bin`).
 * @param max_tokens   Maximum token sequence length (clamped to [64, 512]).
 * @param max_frames   Maximum acoustic frame count (clamped to [64, 600]);
 *                     each frame produces 600 audio samples (25 ms at 24 kHz).
 * @return Non-NULL engine handle on success, or NULL on error (see kokoro_last_error()).
 */
kokoro_engine_t* kokoro_create(
    const char* weights_path,
    const char* voices_path,
    int max_tokens,
    int max_frames
);

/**
 * Synthesize 24 kHz mono FP32 PCM audio from Kokoro phoneme token IDs.
 *
 * Leading and trailing PAD (0) tokens are added automatically by the engine;
 * callers pass only the raw phoneme token IDs (`n_tokens <= max_tokens - 2`).
 *
 * @param handle       Engine handle returned by kokoro_create().
 * @param token_ids    Array of `n_tokens` Kokoro vocabulary token IDs.
 * @param n_tokens     Number of raw phoneme tokens (`0 <= n_tokens <= max_tokens - 2`).
 * @param voice_idx    Speaker index in [0, num_voices - 1].
 * @param speed        Speaking rate multiplier (> 0.05; 1.0 = nominal speed).
 * @param out_pcm      Caller-allocated float buffer receiving 24 kHz audio samples.
 * @param max_samples  Capacity of `out_pcm` in float samples (recommend `max_frames * 600`).
 * @param out_gpu_ms   Optional pointer receiving wall-clock synthesis time in milliseconds.
 * @return Number of samples written to `out_pcm` (> 0) on success, or -1 on error.
 */
int kokoro_synthesize(
    kokoro_engine_t* handle,
    const int32_t* token_ids,
    int n_tokens,
    int voice_idx,
    float speed,
    float* out_pcm,
    int max_samples,
    double* out_gpu_ms
);

/**
 * Query static GPU memory allocations owned by the engine.
 *
 * @param handle            Engine handle.
 * @param out_weights_bytes Optional pointer receiving device weight buffer size in bytes.
 * @param out_scratch_bytes Optional pointer receiving static scratchpad arena size in bytes.
 */
void kokoro_get_mem_info(
    const kokoro_engine_t* handle,
    size_t* out_weights_bytes,
    size_t* out_scratch_bytes
);

/**
 * Return the number of voices present in the loaded voice pack (54 for Kokoro v1.0).
 */
int kokoro_get_num_voices(const kokoro_engine_t* handle);

/**
 * Return the maximum number of output samples the engine can produce per call (`max_frames * 600`).
 */
int kokoro_get_max_samples(const kokoro_engine_t* handle);

/**
 * Enable (1) or disable (0) deterministic excitation in the harmonic source module.
 * Deterministic mode disables stochastic noise injection for reproducible parity checks.
 */
void kokoro_set_deterministic(kokoro_engine_t* handle, int deterministic);

/**
 * Optional directory path for dumping intermediate FP32 stage tensors (`*.bin`).
 * Pass NULL or empty string to disable.
 */
void kokoro_set_debug_dump_dir(kokoro_engine_t* handle, const char* dir);

/**
 * Destroy an engine handle and release all GPU allocations, mmaps, and contexts.
 * Safe to call with NULL.
 */
void kokoro_destroy(kokoro_engine_t* handle);

/**
 * Return a human-readable message describing the most recent error on the
 * calling thread, or an empty string if no error has been recorded.
 */
const char* kokoro_last_error(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KOKORO_CUDA_H */
