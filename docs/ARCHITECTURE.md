# Architecture

This describes the **current preview**, not the complete design. The full intended runtime contracts, live measurements and integration gates are in [PRODUCT_CONTRACT.md](PRODUCT_CONTRACT.md). A sidecar engine that does not obey these contracts is not the finished Rend accelerator.

`BudgetTracker` owns an atomic current count and peak for one plane. `try_admit` atomically reserves bytes; an RAII lease releases on drop. Material totals are informative snapshots and may briefly lag the atomic total under concurrency. Reservations cover requested buffer lengths, not allocator metadata, process heap, kernel page cache or other processes. A separate process RSS sample is required for a product claim.

Weights scan with a bounded buffer. Experts use a disk-backed directory and an LRU hot set. KV uses pinned byte vectors where admitted and writes cold data to an on-disk spill file. Activations return a recompute decision on admission failure; the caller must actually recompute. Optimizer policy is future. CoolScheduler samples load and thermal hints on Linux to lower batch and pause advisory prefetch.

DRAM and VRAM trackers are independent. VRAM Proof is UNSUPPORTED until allocations and device telemetry are wired. Proof JSON includes method, peak, ceiling, CM, WAI and notes. WAI formula is `(completed declared useful units / elapsed seconds) × mean active jobs / peak resident GiB`. Null means no measured workload; units must be stated alongside a value. It is not FLOPS or watts.

The app invokes a local llama-cli and keeps up to eight in-memory sessions. It does not mediate that engine's allocations; a later worker protocol must pass budget, per-material telemetry and cancellation through the engine before marketing model-fit gains. App model download is on demand. Silent Boost is opt-in, user mode, and advisory.
