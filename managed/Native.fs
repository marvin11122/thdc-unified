namespace TropicalFabric

open System
open System.Buffers
open System.Runtime.InteropServices
open Microsoft.FSharp.NativeInterop

#nowarn "9"

module Native =
    [<Literal>]
    let HyperWords = 256

    [<Literal>]
    let HyperBits = 16384

    [<Struct>]
    type DeviceInfo = {
        Name: string
        FreeBytes: uint64
        TotalBytes: uint64
    }

    [<DllImport("thdc_native", CallingConvention = CallingConvention.Cdecl)>]
    extern int32 thdc_create(int32 dimension, nativeint& engineHandle)

    [<DllImport("thdc_native", CallingConvention = CallingConvention.Cdecl)>]
    extern int32 thdc_encode(nativeint engineHandle, nativeint tropicalValues, nativeint hypervector, int32 dimension)

    [<DllImport("thdc_native", CallingConvention = CallingConvention.Cdecl)>]
    extern int32 thdc_hamming(nativeint engineHandle, nativeint query, nativeint candidates, int32 candidateCount, int32 wordsPerVector, nativeint distances)

    [<DllImport("thdc_native", CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint thdc_last_error(nativeint engineHandle)

    [<DllImport("thdc_native", CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint thdc_device_name()

    [<DllImport("thdc_native", CallingConvention = CallingConvention.Cdecl)>]
    extern int32 thdc_device_memory(uint64& freeBytes, uint64& totalBytes)

    [<DllImport("thdc_native", CallingConvention = CallingConvention.Cdecl)>]
    extern void thdc_destroy(nativeint engineHandle)

    let private check handle operation code =
        if code <> 0 then
            let detail = Marshal.PtrToStringAnsi(thdc_last_error(handle))
            failwithf "%s failed (%d): %s" operation code (if isNull detail then "no native detail" else detail)

    let deviceInfo () =
        let namePtr = thdc_device_name()
        let name = if namePtr = nativeint 0 then "unknown CUDA device" else Marshal.PtrToStringAnsi(namePtr)
        let mutable freeBytes = 0UL
        let mutable totalBytes = 0UL
        let code = thdc_device_memory(&freeBytes, &totalBytes)
        { Name = name; FreeBytes = (if code = 0 then freeBytes else 0UL); TotalBytes = (if code = 0 then totalBytes else 0UL) }

    type Engine(dimension: int) as this =
        do
            if dimension <= 0 || dimension > HyperBits then
                invalidArg (nameof dimension) (sprintf "dimension must be in [1, %d]" HyperBits)

        let mutable handle = nativeint 0
        do check handle "thdc_create" (thdc_create(dimension, &handle))

        member _.Dimension = dimension

        member _.Encode(values: int16 array) =
            if isNull values then nullArg (nameof values)
            if values.Length <> dimension then
                invalidArg (nameof values) (sprintf "expected %d tropical values, got %d" dimension values.Length)
            let output = Array.zeroCreate<uint64> HyperWords
            use pValues = fixed values
            use pOutput = fixed output
            check handle "thdc_encode" (thdc_encode(handle, NativePtr.toNativeInt pValues, NativePtr.toNativeInt pOutput, dimension))
            output

        /// Zero-copy search over an already flattened candidate matrix
        /// (candidateCount * 256 words). No managed allocation except the result array.
        member _.HammingFlat(query: uint64 array, flatCandidates: uint64 array, candidateCount: int) =
            if isNull query || query.Length <> HyperWords then
                invalidArg (nameof query) (sprintf "query must contain %d words" HyperWords)
            if isNull flatCandidates then nullArg (nameof flatCandidates)
            if candidateCount <= 0 then
                invalidArg (nameof candidateCount) "at least one candidate is required"
            if flatCandidates.Length < candidateCount * HyperWords then
                invalidArg (nameof flatCandidates)
                    (sprintf "expected at least %d words, got %d" (candidateCount * HyperWords) flatCandidates.Length)
            let distances = Array.zeroCreate<int> candidateCount
            use pQuery = fixed query
            use pCandidates = fixed flatCandidates
            use pDistances = fixed distances
            check handle "thdc_hamming" (
                thdc_hamming(handle, NativePtr.toNativeInt pQuery, NativePtr.toNativeInt pCandidates,
                             candidateCount, HyperWords, NativePtr.toNativeInt pDistances))
            distances

        /// Row-wise convenience overload. Flattens into a pooled buffer (no LOH churn)
        /// before handing the matrix to the GPU.
        member this.Hamming(query: uint64 array, candidates: uint64 array array) =
            if isNull query || query.Length <> HyperWords then
                invalidArg (nameof query) (sprintf "query must contain %d words" HyperWords)
            if isNull candidates || candidates.Length = 0 then
                invalidArg (nameof candidates) "at least one candidate is required"
            if candidates |> Array.exists (fun row -> isNull row || row.Length <> HyperWords) then
                invalidArg (nameof candidates) (sprintf "each candidate must contain %d words" HyperWords)
            let total = candidates.Length * HyperWords
            let rented = ArrayPool<uint64>.Shared.Rent(total)
            try
                let rowBytes = HyperWords * sizeof<uint64>
                for i in 0 .. candidates.Length - 1 do
                    Buffer.BlockCopy(candidates.[i], 0, rented, i * rowBytes, rowBytes)
                this.HammingFlat(query, rented, candidates.Length)
            finally
                ArrayPool<uint64>.Shared.Return(rented)

        interface IDisposable with
            member _.Dispose() =
                if handle <> nativeint 0 then
                    thdc_destroy(handle)
                    handle <- nativeint 0
                    GC.SuppressFinalize(this)

        override _.Finalize() = (this :> IDisposable).Dispose()
