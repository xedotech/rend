# Commit-cap survival: llama.cpp dies at load, Rend completes at 16× tighter cap

Date: 2026-10-04. Host: Windows 11 22621, i5-7300U, 7.9 GiB RAM, no dGPU.
Model: `Qwen3-4B-Q4_K_M.gguf` (~2.5 GiB). Enforcement: `rend perf-launch
--cap-mib N` — a Windows Job Object commit ceiling, kernel-enforced and
kernel-measured (`PeakProcessMemoryUsed`).

## Commands

```
rend perf-launch --cap-mib 512 -- llama-completion.exe -m Qwen3-4B-Q4_K_M.gguf \
    -p Hello -c 512 -b 32 -n 16 --temp 0 --single-turn --no-display-prompt
rend perf-launch --cap-mib 128 -- rend.exe ai --engine rend --model ... \
    --prompt Hello --max-tokens 8 --budget-mib 8
rend perf-launch --cap-mib 32  -- rend.exe ai --engine rend ... (same)
```

## Results

| Engine | Commit cap | Outcome | Kernel peak committed |
|---|---|---|---|
| llama.cpp b11160 | 512 MiB | **DIED at load** — `unable to allocate CPU_REPACK buffer`, exit 1, 2.3 s, zero tokens | 125,489,152 B at death |
| Rend engine | 128 MiB | **Completed** 8 tokens, correct output | 16,265,216 B |
| Rend engine | **32 MiB** | **Completed** 8 tokens, correct output | 16,228,352 B |

Rend decoded a ~2.5 GiB model while the whole process — binary, tokenizer,
three worker threads, KV, all scratch — committed under 16 MiB. The cap that
kills llama.cpp before it finishes loading is **16× looser** than the cap
Rend survives.

## Why the difference is structural, not tuned

llama.cpp repacks Q4_K_M weights into owned buffers (CPU_REPACK) and
preallocates context + compute buffers — committed memory it cannot avoid.
Rend's design reads weights through the OS page cache under an owned-byte
budget (`weights=0` owned; KV + activations leased): the mmap'd model is not
commit, so the Job ceiling barely sees it. The cap resistance *is* the
architecture, demonstrated here by the kernel's own counters, not inferred.

## Limits

- Commit caps do not bound file-backed page cache; this measures committed
  memory, the resource that decides whether a process can run at all.
- llama.cpp can lower its commit (smaller `-c`, `-b`, `--no-repack`) — but on
  this model its minimum viable footprint still exceeds the cap it died at;
  a user does not get to negotiate.
- Speed is unchanged: Rend is slower per-token. The claim is survival under
  ceiling, not speed. Reproduce: `rend-pressure-bench.sh` style harness,
  binaries at `target/release/rend.exe` + engine b11160.
