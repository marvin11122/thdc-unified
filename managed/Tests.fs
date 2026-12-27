namespace TropicalFabric

open System
open System.Numerics

module Reference =
    let encode (values: int16 array) =
        let words = Array.zeroCreate<uint64> Native.HyperWords
        for i in 0 .. values.Length - 1 do
            if values.[i] < 0s then
                words.[i >>> 6] <- words.[i >>> 6] ||| (1UL <<< (i &&& 63))
        words

    let hamming (a: uint64 array) (b: uint64 array) =
        let mutable d = 0
        for w in 0 .. a.Length - 1 do
            d <- d + BitOperations.PopCount(a.[w] ^^^ b.[w])
        d

module Tests =
    let mutable Passed = 0
    let mutable Failed = 0

    let private run name (body: unit -> unit) =
        try
            body ()
            Passed <- Passed + 1
            printfn "  [PASS] %s" name
        with ex ->
            Failed <- Failed + 1
            printfn "  [FAIL] %s -- %s" name ex.Message

    let private eq (expected: 'a) (actual: 'a) (msg: string) =
        if expected <> actual then failwithf "%s: expected %A, got %A" msg expected actual

    let private expectThrow (what: string) (body: unit -> unit) =
        let mutable threw = false
        try body () with _ -> threw <- true
        if not threw then failwithf "expected an exception for: %s" what

    let private popcount (w: uint64) = BitOperations.PopCount w

    let private randomWords (rng: Random) (count: int) =
        Array.init count (fun _ ->
            Array.init Native.HyperWords (fun _ ->
                uint64 (rng.Next()) ||| (uint64 (rng.Next()) <<< 31)))

    let all () =
        Passed <- 0
        Failed <- 0
        printfn "=== T-HDC self tests (GPU vs CPU reference) ==="

        run "encode matches reference on 256 randomized cases (incl. dim 1/63/64/65/16383/16384)" (fun () ->
            let rng = Random(20261227)
            for trial in 1 .. 256 do
                let dim =
                    match trial with
                    | 1 -> 1
                    | 2 -> 63
                    | 3 -> 64
                    | 4 -> 65
                    | 5 -> 16383
                    | 6 -> 16384
                    | _ -> rng.Next(1, 16385)
                use engine = new Native.Engine(dim)
                let values = Array.init dim (fun _ -> int16 (rng.Next(-4, 5)))
                let gpu = engine.Encode(values)
                let cpu = Reference.encode values
                for w in 0 .. Native.HyperWords - 1 do
                    if gpu.[w] <> cpu.[w] then
                        failwithf "trial %d (dim=%d) word %d: expected %x, got %x" trial dim w cpu.[w] gpu.[w])

        run "all-negative dim=1000 sets exactly 1000 low bits and nothing above" (fun () ->
            use engine = new Native.Engine(1000)
            let hv = engine.Encode(Array.create 1000 -1s)
            eq 1000 (Array.sumBy popcount hv) "popcount"
            for w in 0 .. 14 do eq UInt64.MaxValue hv.[w] (sprintf "word %d" w)
            eq ((1UL <<< 40) - 1UL) hv.[15] "word 15"
            for w in 16 .. 255 do eq 0UL hv.[w] (sprintf "word %d" w))

        run "sign rule: only negative values set bits (0 and positives do not)" (fun () ->
            use engine = new Native.Engine(5)
            let hv = engine.Encode([| -1s; 0s; 1s; Int16.MinValue; Int16.MaxValue |])
            eq 9UL hv.[0] "first word"
            for w in 1 .. 255 do eq 0UL hv.[w] (sprintf "word %d" w))

        run "encode is deterministic and order independent across calls" (fun () ->
            use engine = new Native.Engine(2048)
            let rng = Random(99)
            let a = Array.init 2048 (fun _ -> int16 (rng.Next(-10, 10)))
            let b = Array.init 2048 (fun _ -> int16 (rng.Next(-10, 10)))
            let a1 = engine.Encode(a)
            engine.Encode(b) |> ignore
            let a2 = engine.Encode(a)
            eq a1 a2 "repeat encode")

        run "hamming matches reference on 200 randomized searches" (fun () ->
            let rng = Random(31337)
            let dim = 16384
            use engine = new Native.Engine(dim)
            for trial in 1 .. 200 do
                let count = rng.Next(1, 65)
                let query = engine.Encode(Array.init dim (fun _ -> if rng.Next(2) = 0 then -1s else 1s))
                let candidates = randomWords rng count
                candidates.[trial % count] <- Array.copy query
                let got = engine.Hamming(query, candidates)
                let expected = candidates |> Array.map (Reference.hamming query)
                eq expected got (sprintf "trial %d" trial))

        run "hamming multi-block: 10000 candidates with planted distances 0..200 and 16384" (fun () ->
            let rng = Random(4242)
            use engine = new Native.Engine(16384)
            let query = engine.Encode(Array.init 16384 (fun _ -> if rng.Next(2) = 0 then -1s else 1s))
            let count = 10000
            let candidates = Array.zeroCreate<uint64 array> count
            let expected = Array.zeroCreate<int> count
            for c in 0 .. count - 1 do
                let k = if c = 0 then 0 elif c = count - 1 then 16384 else rng.Next(0, 201)
                let row = Array.copy query
                if k = 16384 then
                    for w in 0 .. 255 do row.[w] <- ~~~row.[w]
                else
                    let touched = System.Collections.Generic.HashSet<int>()
                    while touched.Count < k do
                        let w = rng.Next(256)
                        if touched.Add w then row.[w] <- row.[w] ^^^ (1UL <<< rng.Next(64))
                candidates.[c] <- row
                expected.[c] <- k
            let got = engine.Hamming(query, candidates)
            for c in 0 .. count - 1 do
                if got.[c] <> expected.[c] then
                    failwithf "candidate %d: expected %d, got %d" c expected.[c] got.[c])

        run "hamming of encoded tropical states equals sign-mismatch count" (fun () ->
            let rng = Random(555)
            let dim = 4096
            use engine = new Native.Engine(dim)
            let a = Array.init dim (fun _ -> int16 (rng.Next(-2, 2)))
            let b = Array.init dim (fun _ -> int16 (rng.Next(-2, 2)))
            let ha, hb = engine.Encode(a), engine.Encode(b)
            let mismatches = Array.fold2 (fun acc x y -> if (x < 0s) <> (y < 0s) then acc + 1 else acc) 0 a b
            eq mismatches (engine.Hamming(ha, [| hb |]).[0]) "mismatch count")

        run "two engines with different dimensions are isolated" (fun () ->
            use e1 = new Native.Engine(100)
            use e2 = new Native.Engine(16384)
            let v1 = Array.init 100 (fun i -> if i % 2 = 0 then -1s else 1s)
            let v2 = Array.init 16384 (fun i -> if i % 5 = 0 then -1s else 1s)
            let h1 = e1.Encode(v1)
            let h2 = e2.Encode(v2)
            eq (Reference.encode v1) h1 "engine 1"
            eq (Reference.encode v2) h2 "engine 2"
            eq (Reference.encode v1) (e1.Encode(v1)) "engine 1 after engine 2")

        run "invalid dimensions are rejected by the constructor" (fun () ->
            expectThrow "dimension 0" (fun () -> new Native.Engine(0) |> ignore)
            expectThrow "dimension -5" (fun () -> new Native.Engine(-5) |> ignore)
            expectThrow "dimension 16385" (fun () -> new Native.Engine(16385) |> ignore)
            expectThrow "dimension Int32.MaxValue" (fun () -> new Native.Engine(Int32.MaxValue) |> ignore))

        run "Encode rejects wrong input length" (fun () ->
            use engine = new Native.Engine(16)
            expectThrow "too short" (fun () -> engine.Encode(Array.zeroCreate 15) |> ignore)
            expectThrow "too long" (fun () -> engine.Encode(Array.zeroCreate 17) |> ignore))

        run "Hamming rejects empty or malformed input" (fun () ->
            use engine = new Native.Engine(64)
            let q = engine.Encode(Array.zeroCreate 64)
            expectThrow "empty candidates" (fun () -> engine.Hamming(q, [||]) |> ignore)
            expectThrow "short candidate" (fun () -> engine.Hamming(q, [| Array.zeroCreate 255 |]) |> ignore)
            expectThrow "short query" (fun () -> engine.Hamming(Array.zeroCreate 10, [| q |]) |> ignore))

        run "use after dispose fails, double dispose is safe" (fun () ->
            let engine = new Native.Engine(64)
            let q = engine.Encode(Array.zeroCreate 64)
            (engine :> IDisposable).Dispose()
            (engine :> IDisposable).Dispose()
            expectThrow "encode after dispose" (fun () -> engine.Encode(Array.zeroCreate 64) |> ignore)
            expectThrow "hamming after dispose" (fun () -> engine.Hamming(q, [| q |]) |> ignore))

        printfn "=== %d passed, %d failed ===" Passed Failed
        Failed = 0
