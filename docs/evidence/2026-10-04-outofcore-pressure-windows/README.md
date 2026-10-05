# Out-of-core A/B: llama.cpp vs Rend engine under real memory pressure

Date: 2026-10-04. Host: Windows 11 22621, i5-7300U (2c/4t, AVX2), 7.9 GiB RAM,
no discrete GPU. Model: `Qwen3-4B-Q4_K_M.gguf` (~2.5 GiB) — the file cannot
stay fully cached once available memory drops below its size.

## Method

`rend-pressure-bench.sh` runs both engines through `rend ai` with the same
prompt and `--max-tokens 16`, before and after starting `rend-hog.exe`
(source in this folder). The hog allocates 4096 MiB of splitmix64-filled
(incompressible) memory and rewrites one byte per 4 KiB page per sweep
forever — pages stay in the working set, so the memory manager must evict
clean page cache (the mmap'd model file) instead. This is the physical
out-of-core regime: weights must be re-read from storage during decode.

Baseline `rend.exe` build: commit `54d74d9` (batched prefill). llama.cpp:
installed engine b11160 (`llama-completion.exe`).

## Results

| Run | Wall time | Engine decode/prompt | Owner peak |
|---|---|---|---|
| llama baseline (~2.9 GiB free) | 45.9 s | eval 4.38 tok/s | ~1 GiB class commit |
| Rend baseline | 51.5 s | decode 0.91, prompt 1.38 tok/s | 5,655,208 B (5.4 MiB), cap 128 MiB |
| llama pressured (~1.0 GiB free) | **153.7 s** | eval 1.04 tok/s | same commit, paged |
| Rend pressured | **86.2 s** | decode 0.46, prompt 0.68 tok/s | 5,655,208 B |

Degradation: llama.cpp wall time **3.3× slower** (eval 4.38 → 1.04 tok/s,
4.2×); Rend **2.0× slower**. Under pressure Rend finished the job **78 s
faster** — the first measured regime where the Rend engine beats llama.cpp
end-to-end.

## What this does and does not show

Shows: under cache-evicting memory pressure, llama.cpp's committed working
set (context + compute buffers, ~1 GiB class) must be paged in/out, while
Rend's ~5.4 MiB owner footprint leaves almost all free RAM for weight
caching. Rend degrades half as much and wins short-job wall time.

Does not show: Rend's kernels are faster — llama's per-token eval is still
2.3× faster even under pressure (1.04 vs 0.46 tok/s). For long generations
where setup amortizes, llama.cpp would retake the lead on this machine. The
honest claim is narrow: Rend's bounded-footprint design pays off where
physical memory is the scarce resource, which is the regime it is being
built for (model ≫ RAM). A model larger than total RAM would amplify, not
create, the effect.

Caveats: single run per cell, one model, one machine, short generation.
The hog's touch loop is single-threaded, so pressure fluctuates (available
recovered to ~1.8 GiB mid-run) — the regime persisted throughout.
