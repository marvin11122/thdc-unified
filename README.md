# T-HDC Unified Engine (CUDA + F#)

Tropical-state encoder + Hamming-distance search: a CUDA shared library (`thdc_native`) behind a
small C ABI, wrapped by F# (`TropicalFabric`). Built and verified on an NVIDIA GeForce GTX 1070
(sm_61, CUDA 12.4, .NET 8).

```
tropical int16[dimension]  --encode-->  uint64[256]  (16384-bit hypervector, bit i = values[i] < 0)
uint64[256] query  vs  N x uint64[256] candidates  --hamming-->  int32[N] popcount(query XOR candidate)
```

## Layout

| Path | Purpose |
|------|---------|
| `native/thdc_ffi.h` | C ABI (documented error codes, stable thread-local error string) |
| `native/thdc_engine.cu` | Kernels + engine context (stream, device buffers, pinned staging) |
| `native/CMakeLists.txt` | CMake target `thdc_native` (sm_61..sm_90 + PTX) |
| `managed/Native.fs` | P/Invoke + `Engine` (IDisposable, finalizer, validation) |
| `managed/Tests.fs` | 12 self tests against a CPU reference implementation |
| `managed/Program.fs` | CLI: default (smoke + tests), `--test`, `--bench` |
| `build.sh` | configure + build + run in one step |

## Build & run

```bash
./build.sh            # build native + managed, run smoke test + self tests
./build.sh --test     # tests only
./build.sh --bench    # benchmark
```

Requirements: CMake >= 3.24, CUDA Toolkit (nvcc), .NET 8 SDK (`dotnet` in `PATH` or `~/.dotnet`),
an NVIDIA GPU with a driver matching the toolkit.

## C ABI

```c
int32_t thdc_create(int32_t dimension, void** engine_handle);       // dimension in [1, 16384]
int32_t thdc_encode(void* h, const int16_t* values, uint64_t* hypervector, int32_t dimension);
int32_t thdc_hamming(void* h, const uint64_t* query, const uint64_t* candidates,
                     int32_t candidate_count, int32_t words_per_vector, int32_t* distances);
const char* thdc_last_error(void* h);       // thread-local snapshot, never NULL
const char* thdc_device_name(void);         // e.g. "NVIDIA GeForce GTX 1070 (sm_61, 15 SMs)"
int32_t thdc_device_memory(uint64_t* free_bytes, uint64_t* total_bytes);
void thdc_destroy(void* h);
```

Return codes: `0` = ok, `-1` null argument, `-2` invalid argument/dimension, `-3` scratch
`cudaMalloc`, `-4` pinned staging alloc / create failure (see header), `-5`/`-6` allocations and
copies, `-7` kernel launch, `-8` stream synchronisation. The exact meaning of every code is listed in
`native/thdc_ffi.h`.

## F# API

```fsharp
use engine = new Native.Engine(16384)          // throws on dimension outside [1, 16384]
let hv     = engine.Encode(values: int16[])    // uint64[256]
let d1     = engine.Hamming(hv, candidates)    // uint64[256][] rows, pooled staging
let d2     = engine.HammingFlat(hv, flat, n)   // already flattened n*256 words, zero-copy
let info   = Native.deviceInfo()               // device name + memory
```

## Self tests

`dotnet TropicalFabric.dll --test` (12 tests, all passing on GTX 1070):

- encode vs CPU reference, 256 randomized cases incl. dim 1 / 63 / 64 / 65 / 16383 / 16384
- all-negative dim=1000: popcount 1000, words 0..14 all ones, word 15 = `(1<<40)-1`, rest zero
- sign rule: only negative values (< 0) set bits, 0 and positives do not
- encode determinism across interleaved calls
- Hamming vs CPU reference, 200 randomized searches (1..64 candidates)
- multi-block Hamming: 10,000 candidates with planted distances 0..200 and 16384
- Hamming of encoded tropical states equals sign-mismatch count
- engine isolation (two engines with different dimensions)
- invalid dimensions rejected; wrong Encode length rejected; malformed Hamming input rejected
- use-after-dispose fails; double dispose is safe

## Benchmark (GTX 1070, PCIe, 16384 candidates x 16384 bits = 33.6 MB per call)

| Path | Time | Throughput |
|------|------|------------|
| Encode (dim=16384) | 0.057 ms | 17.6k calls/s |
| `HammingFlat` (pre-flattened) | 23.9 ms | 11.2 Gbit-ops/s, 1.40 GB/s transfer-inclusive |
| `Hamming` (rows, incl. F# staging) | 49.5 ms | 0.68 GB/s |
| kernel only (measured separately) | 0.58 ms | - |
| pinned H2D copy (measured separately) | 5.6 ms | 5.99 GB/s |

Breakdown: the search kernel itself is 0.58 ms. The rest of the `HammingFlat` budget is the host
copy into pinned staging (~16 ms at ~2 GB/s on this machine) plus the 5.6 ms PCIe transfer. The
staging copy is unavoidable with a pageable input pointer; passing a pinned buffer would remove it.
`Hamming` (row-wise) additionally pays the F# flattening copy (~19 ms with the pooled buffer, vs
~67 ms with `Array.concat`). `HammingFlat` is the recommended path for hot loops.

## Bugs fixed compared to the original draft

1. **`Native.fs` did not compile**: `NativePtr.toNativeInt` requires
   `open Microsoft.FSharp.NativeInterop` (missing in the original file, FS0039).
2. **`thdc_last_error` returned a dangling pointer**: it returned `std::string::c_str()` after
   unlocking the mutex, so a concurrent `SetError` could reallocate it. Now the context stores a
   fixed `char[512]` and `thdc_last_error` returns a thread-local snapshot.
3. **CUDA errors were swallowed**: kernel launches and `cudaMemcpyAsync` calls in `thdc_hamming`
   were not checked at all. Every call now checks and records the reason in `last_error`.
4. **No argument validation**: negative `candidate_count` / `words_per_vector` reached
   `cudaMalloc` with wrapped `size_t` values; `thdc_create` accepted dimension 0 or > 16384 (and
   `dimension * sizeof(int16_t)` was computed in `int32`). All bounds are now checked.
5. **Shared state was not thread safe**: `d_tropical_y` / `d_query_hv` / stream were used by all
   callers without synchronisation; encode and search now serialise on a per-engine mutex.
6. **Per-call `cudaMalloc`/`cudaFree` in `thdc_hamming`** (3 allocations per call, each one a
   device sync). Replaced with a cached, grow-only device scratch buffer and a pinned host staging
   buffer. Measured: 62 ms -> 24 ms per 16384-candidate call (with the F# fast path).
7. **Hard-coded `CUDA_ARCHITECTURES "61"`**: worked only on Pascal. Now `61;70;75;80;86;89;90`
   plus `90-virtual` PTX, so other GPUs JIT from PTX instead of failing with "no kernel image".
8. **F# wrapper flattened with `Array.concat`** (67 ms per 33.6 MB call, fresh LOH allocation).
   Now `Buffer.BlockCopy` into an `ArrayPool` buffer (~19 ms, no allocation) and a zero-copy
   `HammingFlat` overload.
9. **`Engine` had no finalizer**, so a forgotten `Dispose` leaked device memory. Added one plus
   `GC.SuppressFinalize`; tests cover double dispose and use-after-dispose.
10. **Smoke test asserted nothing**: it printed distances but never checked them. `Program.fs` now
    fails (exit code 1) if the distances are not 334, and runs the 12 self tests by default.

## Known limitations

- Windows/macOS were not built here (only Linux + CUDA 12.4 + .NET 8 were available).
- `thdc_hamming` copies candidates into pinned staging on every call; only a pinned caller-side
  buffer or a device-resident candidate matrix would avoid that copy.
- No CPU fallback backend: the library requires a working CUDA device.
- `words_per_vector` is capped at 256 (16384 bits), matching the encoder output.
