# Benchmark protocol and ledger

| Metric | Current value | Method | Shareable claim |
| --- | --- | --- | --- |
| DRAM CM | Unrun | Structural file scan; denominator is worker-owned peak window | No |
| VRAM CM | UNSUPPORTED | No GPU backend | No |
| WAI | Null | Requires declared work units/time/concurrency | No |
| Expert hot set | Unrun | Real disk files, bounded cache | No decode claim |
| GenPerf / Boost A/B | Unrun | Independent reader scripts | No |
| ffmpeg CPU encode | Unrun | Negative-control design | No numeric claim |

For every run retain machine, OS, storage, RAM, GPU, model source/hash, quant, context, background load, file sizes, cache protocol, repeats, median/spread and failure logs. A 3 MiB synthetic fixture in product-smoke checks arithmetic only.
