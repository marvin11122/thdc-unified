#include "thdc_ffi.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>

namespace {

constexpr int32_t kHyperDimBits  = 16384;
constexpr int32_t kHyperWords    = kHyperDimBits / 64; // 256
constexpr size_t  kErrorBufSize  = 512;

struct ThdcEngineContext {
    int32_t dimension = 0;
    int16_t*  d_tropical_y = nullptr;
    uint64_t* d_query_hv   = nullptr;
    // Reusable scratch for thdc_hamming (grow-only, protected by work_mutex).
    void*  d_workspace = nullptr;
    size_t workspace_bytes = 0;
    // Pinned host staging: pageable H2D runs at ~1.6 GB/s on PCIe, pinned at ~5.8 GB/s.
    void*  h_staging = nullptr;
    size_t h_staging_bytes = 0;
    cudaStream_t stream = nullptr;
    int32_t device = 0;

    // Grows the device scratch buffer only when needed; returns false on OOM.
    bool EnsureWorkspace(size_t bytes, cudaError_t* err) {
        if (bytes <= workspace_bytes) return true;
        if (d_workspace) { cudaFree(d_workspace); d_workspace = nullptr; workspace_bytes = 0; }
        void* fresh = nullptr;
        *err = cudaMalloc(&fresh, bytes);
        if (*err != cudaSuccess) return false;
        d_workspace = fresh;
        workspace_bytes = bytes;
        return true;
    }

    // Grows the pinned host staging buffer only when needed.
    bool EnsureStaging(size_t bytes, cudaError_t* err) {
        if (bytes <= h_staging_bytes) return true;
        if (h_staging) { cudaFreeHost(h_staging); h_staging = nullptr; h_staging_bytes = 0; }
        void* fresh = nullptr;
        *err = cudaMallocHost(&fresh, bytes);
        if (*err != cudaSuccess) return false;
        h_staging = fresh;
        h_staging_bytes = bytes;
        return true;
    }

    // Serializes access to the shared per-engine device buffers / stream.
    mutable std::mutex work_mutex;
    mutable std::mutex error_mutex;
    char last_error[kErrorBufSize] = { 0 };

    int32_t Fail(int32_t code, const char* msg) {
        std::lock_guard<std::mutex> lock(error_mutex);
        std::snprintf(last_error, kErrorBufSize, "%s", msg);
        return code;
    }
    int32_t FailCuda(int32_t code, const char* op, cudaError_t err) {
        std::lock_guard<std::mutex> lock(error_mutex);
        std::snprintf(last_error, kErrorBufSize, "%s: %s (cudaError %d)", op, cudaGetErrorString(err), static_cast<int>(err));
        return code;
    }
    void ClearError() {
        std::lock_guard<std::mutex> lock(error_mutex);
        last_error[0] = '\0';
    }
};

__global__ void tropical_to_hypervector_kernel(
    const int16_t* __restrict__ d_tropical_y,
    uint64_t* __restrict__ d_query_words,
    int m
) {
    const int word_idx = threadIdx.x;
    if (word_idx >= kHyperWords) return;

    uint64_t compiled_word = 0;
    #pragma unroll
    for (int bit = 0; bit < 64; ++bit) {
        const int state_idx = word_idx * 64 + bit;
        if (state_idx < m && d_tropical_y[state_idx] < 0) {
            compiled_word |= (1ULL << bit);
        }
    }
    d_query_words[word_idx] = compiled_word;
}

__global__ void hamming_search_kernel(
    const uint64_t* __restrict__ query,
    const uint64_t* __restrict__ candidates,
    int32_t* __restrict__ distances,
    int candidate_count,
    int words_per_vector
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= candidate_count) return;

    const uint64_t* candidate_ptr = candidates + static_cast<size_t>(idx) * words_per_vector;
    int dist = 0;
    for (int w = 0; w < words_per_vector; ++w) {
        dist += __popcll(query[w] ^ candidate_ptr[w]);
    }
    distances[idx] = dist;
}

constexpr int kThreadsPerBlock = 256;

} // namespace

extern "C" {

THDC_API int32_t thdc_create(int32_t dimension, void** engine_handle) {
    if (!engine_handle) return -1;
    *engine_handle = nullptr;
    if (dimension <= 0 || dimension > kHyperDimBits) return -2;

    ThdcEngineContext* ctx = new (std::nothrow) ThdcEngineContext();
    if (!ctx) return -3;
    ctx->dimension = dimension;

    if (cudaGetDevice(&ctx->device) != cudaSuccess) { delete ctx; return -4; }
    cudaError_t err = cudaStreamCreate(&ctx->stream);
    if (err != cudaSuccess) { delete ctx; return -4; }
    err = cudaMalloc(reinterpret_cast<void**>(&ctx->d_tropical_y), static_cast<size_t>(dimension) * sizeof(int16_t));
    if (err != cudaSuccess) { cudaStreamDestroy(ctx->stream); delete ctx; return -5; }
    err = cudaMalloc(reinterpret_cast<void**>(&ctx->d_query_hv), static_cast<size_t>(kHyperWords) * sizeof(uint64_t));
    if (err != cudaSuccess) { cudaFree(ctx->d_tropical_y); cudaStreamDestroy(ctx->stream); delete ctx; return -6; }

    *engine_handle = static_cast<void*>(ctx);
    return 0;
}

THDC_API int32_t thdc_encode(void* engine_handle, const int16_t* tropical_values, uint64_t* hypervector, int32_t dimension) {
    if (!engine_handle || !tropical_values || !hypervector) return -1;
    ThdcEngineContext* ctx = static_cast<ThdcEngineContext*>(engine_handle);
    if (dimension <= 0) return ctx->Fail(-2, "dimension must be >= 1");
    if (dimension > ctx->dimension) return ctx->Fail(-2, "dimension exceeds engine capacity");

    std::lock_guard<std::mutex> lock(ctx->work_mutex);

    cudaError_t err = cudaMemcpyAsync(ctx->d_tropical_y, tropical_values,
                                      static_cast<size_t>(dimension) * sizeof(int16_t),
                                      cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return ctx->FailCuda(-3, "cudaMemcpyAsync(tropical H2D)", err);

    tropical_to_hypervector_kernel<<<1, kHyperWords, 0, ctx->stream>>>(ctx->d_tropical_y, ctx->d_query_hv, dimension);
    err = cudaGetLastError();
    if (err != cudaSuccess) return ctx->FailCuda(-4, "tropical_to_hypervector_kernel launch", err);

    err = cudaMemcpyAsync(hypervector, ctx->d_query_hv, static_cast<size_t>(kHyperWords) * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost, ctx->stream);
    if (err != cudaSuccess) return ctx->FailCuda(-5, "cudaMemcpyAsync(hypervector D2H)", err);

    err = cudaStreamSynchronize(ctx->stream);
    if (err != cudaSuccess) return ctx->FailCuda(-6, "cudaStreamSynchronize(encode)", err);

    ctx->ClearError();
    return 0;
}

THDC_API int32_t thdc_hamming(void* engine_handle, const uint64_t* query, const uint64_t* candidates,
                              int32_t candidate_count, int32_t words_per_vector, int32_t* distances) {
    if (!engine_handle || !query || !candidates || !distances) return -1;
    ThdcEngineContext* ctx = static_cast<ThdcEngineContext*>(engine_handle);
    if (candidate_count <= 0) return ctx->Fail(-2, "candidate_count must be >= 1");
    if (words_per_vector <= 0 || words_per_vector > kHyperWords)
        return ctx->Fail(-2, "words_per_vector must be in [1, 256]");

    const size_t q_bytes = static_cast<size_t>(words_per_vector) * sizeof(uint64_t);
    const size_t c_bytes = static_cast<size_t>(candidate_count) * q_bytes;
    const size_t d_bytes = static_cast<size_t>(candidate_count) * sizeof(int32_t);

    std::lock_guard<std::mutex> lock(ctx->work_mutex);

    // Carve all three device buffers out of one cached, 256-byte aligned scratch region.
    auto align256 = [](size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); };
    const size_t off_candidates = align256(q_bytes);
    const size_t off_distances  = off_candidates + align256(c_bytes);
    const size_t total_bytes    = off_distances + align256(d_bytes);

    cudaError_t err = cudaSuccess;
    if (!ctx->EnsureWorkspace(total_bytes, &err)) return ctx->FailCuda(-3, "cudaMalloc(hamming workspace)", err);

    char* base = static_cast<char*>(ctx->d_workspace);
    void* const d_query      = base;
    void* const d_candidates = base + off_candidates;
    void* const d_distances  = base + off_distances;

    if (!ctx->EnsureStaging(c_bytes, &err)) return ctx->FailCuda(-4, "cudaMallocHost(candidates staging)", err);

    err = cudaMemcpyAsync(d_query, query, q_bytes, cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return ctx->FailCuda(-6, "cudaMemcpyAsync(query H2D)", err);
    // A previous call that failed mid-flight may still be reading h_staging.
    err = cudaStreamSynchronize(ctx->stream);
    if (err != cudaSuccess) return ctx->FailCuda(-8, "cudaStreamSynchronize(before staging reuse)", err);
    std::memcpy(ctx->h_staging, candidates, c_bytes);
    err = cudaMemcpyAsync(d_candidates, ctx->h_staging, c_bytes, cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return ctx->FailCuda(-6, "cudaMemcpyAsync(candidates H2D)", err);

    const int blocks = (candidate_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    hamming_search_kernel<<<blocks, kThreadsPerBlock, 0, ctx->stream>>>(
        static_cast<const uint64_t*>(d_query),
        static_cast<const uint64_t*>(d_candidates),
        static_cast<int32_t*>(d_distances),
        candidate_count, words_per_vector);
    err = cudaGetLastError();
    if (err != cudaSuccess) return ctx->FailCuda(-7, "hamming_search_kernel launch", err);

    err = cudaMemcpyAsync(distances, d_distances, d_bytes, cudaMemcpyDeviceToHost, ctx->stream);
    if (err != cudaSuccess) return ctx->FailCuda(-6, "cudaMemcpyAsync(distances D2H)", err);
    err = cudaStreamSynchronize(ctx->stream);
    if (err != cudaSuccess) return ctx->FailCuda(-8, "cudaStreamSynchronize(hamming)", err);

    ctx->ClearError();
    return 0;
}

THDC_API const char* thdc_last_error(void* engine_handle) {
    thread_local char snapshot[kErrorBufSize];
    if (!engine_handle) {
        std::snprintf(snapshot, kErrorBufSize, "%s", "Invalid handle (null engine)");
        return snapshot;
    }
    ThdcEngineContext* ctx = static_cast<ThdcEngineContext*>(engine_handle);
    std::lock_guard<std::mutex> lock(ctx->error_mutex);
    std::memcpy(snapshot, ctx->last_error, kErrorBufSize);
    if (snapshot[0] == '\0') std::snprintf(snapshot, kErrorBufSize, "%s", "no detail recorded");
    return snapshot;
}

THDC_API const char* thdc_device_name(void) {
    thread_local char name[256];
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess ||
        prop.name[0] == '\0') {
        std::snprintf(name, sizeof(name), "%s", "unknown CUDA device");
    } else {
        std::snprintf(name, sizeof(name), "%s (sm_%d%d, %d SMs)", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    }
    return name;
}

THDC_API int32_t thdc_device_memory(uint64_t* free_bytes, uint64_t* total_bytes) {
    if (!free_bytes || !total_bytes) return -1;
    size_t free_mem = 0, total_mem = 0;
    cudaError_t err = cudaMemGetInfo(&free_mem, &total_mem);
    if (err != cudaSuccess) return -2;
    *free_bytes = static_cast<uint64_t>(free_mem);
    *total_bytes = static_cast<uint64_t>(total_mem);
    return 0;
}

THDC_API void thdc_destroy(void* engine_handle) {
    if (!engine_handle) return;
    ThdcEngineContext* ctx = static_cast<ThdcEngineContext*>(engine_handle);
    if (ctx->d_tropical_y) cudaFree(ctx->d_tropical_y);
    if (ctx->d_query_hv) cudaFree(ctx->d_query_hv);
    if (ctx->d_workspace) cudaFree(ctx->d_workspace);
    if (ctx->h_staging) cudaFreeHost(ctx->h_staging);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

} // extern "C"
