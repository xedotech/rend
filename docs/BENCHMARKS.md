# Benchmark protocol and ledger

| Metric | Current value | Method | Shareable claim |
| --- | --- | --- | --- |
| DRAM CM | 3.000× GREEN on a 3 MiB synthetic fixture / 1 MiB window | Structural file scan; denominator is worker-owned peak window | Arithmetic and bounded IO only; no model-fit claim |
| VRAM CM | UNSUPPORTED | No GPU backend | No |
| WAI | Null | Requires declared work units/time/concurrency | No |
| Expert hot set | Unit test passed: 3 tiny files, 2 hot under 8-byte ceiling | Real disk files, bounded cache | No decode claim |
| GenPerf A/B | Initial 0.931×; synced repeat 1.013× (OFF 0.1444 s; ON 0.1425 s) | 64 MiB random file, 6 alternating independent-reader pairs, DONTNEED hint; repeat added fsync, Linux overlay FS | **No reliable gain**; no CAD/photo claim |
| Silent Boost A/B | Instrumented exact-file repeat **1.027×** (OFF 0.1666 s; ON 0.1622 s); earlier exact-file repeat 0.855× | 64 MiB file, 6 alternating independent-reader pairs, opt-in daemon; ON status confirmed it advised the exact watched file | **No reliable gain** on this VM; trial spread exceeds difference |
| ffmpeg CPU encode | **0.993× NO GAIN** (OFF 2.4643 s; ON 2.4806 s) | 4 alternating pairs; 60 frames, 512×512 random raw YUV420P input, libx264 medium, null output, advisory prefetch | Negative control on this VM only |

Run environment: Linux 6.18.44 x86_64, Intel Xeon E5-2673 v4, 15 GiB RAM, overlay filesystem. `posix_fadvise(DONTNEED)` is advisory and does not guarantee a cold cache. Timings include a Python reader process. Synced GenPerf repeat OFF trials: 0.1502, 0.1457, 0.1320, 0.1431, 0.1549, 0.1300 s; ON: 0.1604, 0.1482, 0.1623, 0.1253, 0.1271, 0.1368 s. Their spread exceeds the median difference. Earlier exact-file Boost repeat OFF: 0.1264, 0.1552, 0.1297, 0.1575, 0.1230, 0.1589 s; ON: 0.1697, 0.1514, 0.2273, 0.1718, 0.1635, 0.1634 s; daemon telemetry was unavailable in that repeat. Instrumented exact-file Boost repeat OFF: 0.1949, 0.1492, 0.2311, 0.1566, 0.1409, 0.1766 s; ON: 0.1583, 0.1471, 0.1443, 0.1661, 0.1747, 0.1667 s. The harness checked `watched file advised: yes` before each ON read. ffmpeg OFF trials: 2.5969, 2.5276, 2.4010, 2.3594 s; ON: 2.5946, 2.4523, 2.5089, 2.3931 s. No model was loaded. For future claims retain machine, OS, storage, RAM, GPU, model source/hash, quant, context, background load, file sizes, cache protocol, repeats, median/spread and failure logs.
