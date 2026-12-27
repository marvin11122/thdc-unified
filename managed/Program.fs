namespace TropicalFabric

open System
open System.Diagnostics

module Program =
    let private runSmoke () =
        printfn "=== T-HDC Unified Engine: Local Smoke Test ==="
        let dim = 1000
        use engine = new Native.Engine(dim)

        // Tropischer Zustand: Werte < 0 setzen Bits im Hypervektor
        let tropicalState = Array.init dim (fun i -> if i % 3 = 0 then -1s else 5s)
        let queryHv = engine.Encode(tropicalState)
        printfn "Query hypervector encoded. First word: %d (0x%016X)" queryHv.[0] queryHv.[0]

        // Testkandidaten fuer die Hamming-Suche
        let candidates = Array.init 5 (fun _ -> Array.zeroCreate<uint64> Native.HyperWords)
        let distances = engine.Hamming(queryHv, candidates)

        printfn "Hamming distances across %d candidates:" distances.Length
        for i in 0 .. distances.Length - 1 do
            printfn "  Candidate %d distance: %d" i distances.[i]

        if distances |> Array.exists (fun d -> d <> 334) then
            failwith "smoke test failed: expected distance 334 for every zero candidate"
        printfn "=== Smoke test passed ==="

    let private runBench () =
        let rng = Random(7)
        let dim = 16384
        use engine = new Native.Engine(dim)
        let state = Array.init dim (fun _ -> if rng.Next(2) = 0 then -1s else 1s)

        let time (reps: int) (f: unit -> unit) =
            let sw = Stopwatch.StartNew()
            for _ in 1 .. reps do f ()
            sw.Stop()
            sw.Elapsed.TotalMilliseconds / float reps

        for _ in 1 .. 20 do engine.Encode(state) |> ignore
        let msEncode = time 500 (fun () -> engine.Encode(state) |> ignore)
        printfn "Encode  (dim=16384):            %6.3f ms/call | %7.0f calls/s" msEncode (1e3 / msEncode)

        let query = engine.Encode(state)
        let candidateCount = 16384
        let candidates =
            Array.init candidateCount (fun _ ->
                Array.init Native.HyperWords (fun _ -> uint64 (rng.Next()) ||| (uint64 (rng.Next()) <<< 31)))
        let flat = Array.concat candidates

        engine.HammingFlat(query, flat, 16) |> ignore
        engine.Hamming(query, Array.sub candidates 0 16) |> ignore

        let reps = 20
        let msFlat = time reps (fun () -> engine.HammingFlat(query, flat, candidateCount) |> ignore)
        let msRows = time reps (fun () -> engine.Hamming(query, candidates) |> ignore)
        let bytes = float candidateCount * float Native.HyperWords * 8.0
        let bits = float candidateCount * float Native.HyperBits
        printfn "Hamming flat (%d candidates):   %6.2f ms/call | %5.2f GB/s transfer-inclusive | %5.2f Gbit-ops/s"
            candidateCount msFlat (bytes / (msFlat * 1e6)) (bits / (msFlat * 1e6))
        printfn "Hamming rows (incl. F# staging):%6.2f ms/call | %5.2f GB/s transfer-inclusive"
            msRows (bytes / (msRows * 1e6))

    [<EntryPoint>]
    let main args =
        let info = Native.deviceInfo()
        printfn "CUDA device : %s" info.Name
        printfn "Device memory: %.2f GiB total, %.2f GiB free"
            (float info.TotalBytes / 1073741824.0) (float info.FreeBytes / 1073741824.0)

        let mode = if args.Length > 0 then args.[0].ToLowerInvariant() else "all"
        let mutable code = 0
        match mode with
        | "--bench" -> runBench ()
        | "--test" -> if not (Tests.all ()) then code <- 1
        | _ ->
            runSmoke ()
            if not (Tests.all ()) then code <- 1
        code
