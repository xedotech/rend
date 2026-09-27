# Linux kernel ceiling: matched A/B (2026-09-27)

**Status: locally measured on one Linux VM. Not release verified.**

## What changed

`rend_core::ceiling` replaces the Windows-only `winjob` with one API per platform:

| Platform | Mechanism | What the kernel limits |
| --- | --- | --- |
| Linux (delegated cgroup v2) | `memory.max`, `memory.swap.max=0` | Resident memory, **including page cache** charged to the workload |
| Linux (cgroup v1, as on this VM) | `memory.limit_in_bytes` + `memsw` | Same |
| Linux without cgroup write access | `RLIMIT_DATA` | Private writable address space; not page cache |
| Windows | Job Object `LIMIT_PROCESS_MEMORY` | Committed private bytes (not resident set) |
| macOS | none available | Measure-only; refuses unless `--allow-unenforced` |

The child joins its cgroup in `pre_exec`, before `exec`, so the workload never runs outside the limit. `rend perf-launch --cap-mib N [--json]` and `rend probe enforce` both use it. `rend doctor` reports which mechanism this host provides.

## Matched A/B

The raw record is `evidence/2026-09-27-linux-ceiling/matched-ab.json`, produced by `scripts/linux_ceiling_ab.py`.

**Conditions:**
- **Machine:** Linux 6.18 x86_64 VM, 4 threads, 15.7 GiB RAM.
- **Model:** Qwen2.5-0.5B-Instruct Q3_K_M. The pinned revision, 432,041,824 bytes, was SHA-256 checked.
- **Prompt:** the same ChatML `Hello` prompt for both engines, greedy decoding, 12 tokens.
- **Caches:** `drop_caches` ran before **every** run, so model pages are charged to the run that reads them.
- **Baseline:** llama.cpp `llama-completion` built from the `llama-cpp-python` 0.3.35 vendored source (commit `4df29be`), default mmap, 4 threads, context 512.
- **Repeats:** 3 per cell.

| Kernel cap | llama.cpp | Rend row-window decoder |
| --- | --- | --- |
| 4096 MiB | 3/3 OK · peak charged ~705 MB · 1.5–2.4 s | 3/3 OK · peak charged ~381 MB (page cache; RSS 12 MB) · 7.0–7.5 s |
| 512 MiB | 3/3 OK · 2.1–2.4 s | 3/3 OK · 6.8–7.2 s |
| 256 MiB | 3/3 OK but thrashing · 18.9–21.4 s | 3/3 OK · 8.7–9.5 s |
| 128 MiB | **0/3** | 3/3 OK · 9.0–9.7 s |
| 64 MiB | **0/3** | 3/3 OK · 10.4–10.6 s |
| 32 MiB | **0/3** | 3/3 OK · 11.5–12.4 s |
| 16 MiB | **0/3** | 3/3 OK · 14.0–14.7 s |
| 8 MiB | 0/3 | **0/3** (OOM-killed) |

Every completed run of both engines produced the same text: `Hello! How can I assist you today?`

**Findings:**
- **Enforced floor:** Rend's is 16 MiB and llama.cpp's is 256 MiB here. That is 16× lower for identical output, with resident memory and page cache both counted.
- **Speed with plenty of memory:** llama.cpp is about 4× faster. Rend's scalar kernels are the honest cost.
- **Speed under pressure:** at 256 MiB Rend was about 2× faster than a thrashing llama.cpp. Below 256 MiB only Rend completes.
- **Warm-cache runs:** with the cache warm and charged elsewhere, Rend also completed at 8 MiB (peak charged about 8.3 MB). The cold floor above is the fair number.

## Limitations

- These are single-VM results, and there are only three repeats per cell.
- The model is 0.5B. 3B/7B models and target 8–16 GiB PCs are still open.
- llama.cpp could have run with `--no-mmap` or smaller buffers; only its defaults were tested.
- This is not a Windows or macOS result. The Windows Job Object caps commit, which is a different quantity (see `WINDOWS_ENGINE_VERIFICATION.md`).
- CM and WAI for live serving are in [SCALE_OUT.md](SCALE_OUT.md).
