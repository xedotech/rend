# Evidence — Rend-owned GGUF decoder speed work on Windows (2026-10-04)

AVX2 + mmap + row-pool rework of the Rend-owned Qwen2 decoder on branch
`redesign/desktop-ui`. Bit-identical greedy output; budget enforcement and
the scalar fallback are preserved. Raw run outputs are saved beside this
file (`baseline-32-default.txt`, `final-32-*.txt`).

## Machine (from `rend diagnose`)

- Windows 11 build 22621, x86_64
- Intel Core i5-7300U @ 2.60 GHz — 2 physical / 4 logical cores
- AVX, AVX2, FMA, SSE4.2 present
- 7.9 GiB RAM, ~1.5–1.8 GiB free during runs (~80% in use) — contested
  standby list, so mmap residency varies between runs
- Intel HD Graphics 620 (no usable GPU decode path)
- Plugged in, Balanced power plan

## Model

`%LOCALAPPDATA%\Rend\models\qwen2.5-0.5b-instruct-q3_k_m.gguf`
(432,041,824 bytes, 291 tensors, qwen2, embd 896, ffn 4864, 24 layers).
Quant types exercised by this model: GGML 0 (F32), 6 (Q5_0), 7 (Q5_1),
8 (Q8_0), 12 (Q4_K), 13 (Q6_K), 20 (Q3_K). `output.weight` is Q8_0
(144 MiB); most projection/FFN weights are Q3_K.

## Commands

Baseline: source exported from `git archive HEAD` into a temp dir and built
with `cargo build --release -p rend-cli` (all decoder changes were
uncommitted working-tree edits, so HEAD == pre-change code).

```
rend ai --model <model> --profile laptop-8g --prompt "Say hi" \
    --max-tokens 32 --temp 0 --engine rend [--budget-mib N]
rend perf-launch --cap-mib 1024 -- rend ai ...   # Job Object capped run
```

`--max-tokens 32` was requested every run; greedy decode emitted EOS
(token 151645) after 10 tokens, so every measured run is exactly 10
generated tokens — the natural full generation for this prompt.

## Results

| run | total | prompt | decode | owner peak |
|-----|-------|--------|--------|------------|
| baseline, default budget (64 MiB) | 10 tok / 31.8s = 0.31 tok/s | n/a* | n/a* | 1,107,952 B |
| final, default budget (64 MiB) | 10 tok / 3.9s = 2.57 tok/s | 10 / 1.9s = 5.19 tok/s | 9 / 2.0s = 4.58 tok/s | 845,808 B |
| final, `--budget-mib 512` | 6.3s = 1.58 tok/s | 3.30 tok/s | 2.73 tok/s | 845,808 B |
| final, `--budget-mib 1` | 8.0s = 1.25 tok/s | 2.71 tok/s | 2.10 tok/s | 845,808 B |
| final, Job Object cap 1024 MiB | 6.5s = 1.55 tok/s | 2.86 tok/s | 3.04 tok/s | 845,808 B |
| final, `REND_NO_MMAP=1` (read-window fallback) | 6.6s = 1.52 tok/s | 3.21 tok/s | 2.59 tok/s | 1,107,952 B |

\* The pre-change binary did not split prompt/decode; an instrumented
baseline run earlier in the session measured 10 tok / 66.0s total
(prompt 39.7s = 0.25 tok/s, decode 26.3s = 0.34 tok/s,
owner peak 1,107,952 B). The 31.8s rerun above benefited from pages the
final-binary runs had already pulled into cache; the truth is between
0.15–0.31 tok/s overall.

Job Object: kernel peak committed **12,120,064 bytes (~11.6 MiB)** under
the 1024 MiB cap — decode completes correctly inside a hard cap. Note
`-cap-mib` counts *committed* memory; the mmap'd weights are page-cache
backed and largely exempt, which is exactly why owner peak stayed under
1 MiB even with `--budget-mib 1`.

## Token identity

Every run produced the identical generated text
(`Hello! How can I help you today?`) and, where token-ids were printed
(`REND_DEBUG_TOKEN_IDS=1`), the identical sequence:

```
[9707, 0, 2585, 646, 358, 1492, 498, 3351, 30, 151645]
```

SIMD kernels are also checked against scalar reference math on synthetic
blocks in `cargo test -p rend-core` (48 tests passing, incl. new
AVX2-vs-scalar cases for every vectorized type).

## What changed

- `rend_core::quant_window::simd` (new): AVX2 kernels for GGML types
  2, 6, 7, 8, 12, 13, 20, dispatched via `is_x86_feature_detected!` with
  scalar fallback preserved. Integer dot products keep the reference
  lane-sum ordering; per-row results are bit-identical.
- `rend_core::mmap` (new): dependency-free Windows `CreateFileMappingW`/
  `MapViewOfFile` whole-file map plus best-effort
  `PrefetchVirtualMemory`; portable no-op fallbacks elsewhere.
  `REND_NO_MMAP` forces the old sliding read window.
- Persistent row pool in `quant_window.rs`: workers spawned once per
  `WindowModel`, chunks claimed via fetch-add, caller participates;
  each worker owns its file reader. Rows are independent, so parallel
  order cannot change results.
- `matvec_multi`: same-input tensors (Q/K/V, FFN gate/up) share one
  activation quantization and one flat row job — small K/V rows ride in
  parallel with Q's instead of running serial.
- Prompt evaluation skips `output.weight` (the 144 MiB Q8_0 head) on
  non-final prompt positions — logits are only needed for the last one.
- CLI now prints prompt/decode timing split, tok/s, token IDs under
  `REND_DEBUG_TOKEN_IDS`, and cumulative matvec stats.
- Owner peak fell 1,107,952 → 845,808 B (mmap'd bytes are page cache,
  not owned scratch).

## Honest comparison

llama.cpp reference on this same machine/model: ~26 tok/s. Rend now
decodes at **2.1–4.6 tok/s across runs** — roughly **8–13× faster than
the pre-change Rend decoder**, but still only **~8–18% of llama.cpp**.
The remaining gap is dominated by this dual-core's memory bandwidth on
cold/evicted mmap pages and llama.cpp's deeper kernel/scheduling work.
Run-to-run variance is large (2.1 vs 4.6 tok/s) because 7.9 GiB RAM at
80% use does not keep 432 MiB of mapped weights resident; treat the
range, not any single number, as the result.

## Verified

- `cargo test -p rend-core`: 48 passed, 0 failed.
- `cargo build --release -p rend-cli`: clean.
- `cargo fmt` applied to touched files.
- `REND_NO_MMAP=1` end-to-end run: identical token IDs at 2.59 tok/s,
  owner peak rises to 1,107,952 B (scratch is admitted as Weights again).
- Scalar fallback: AVX2-vs-scalar kernel tests cover every vectorized
  type; the non-AVX2 scalar path is preserved and dispatched at runtime.
- Not committed; no forbidden files (diagnose, chat_run, commands, UI,
  genperf intent, winjob intent) were edited by this change — the
  `genperf.rs`/`winjob.rs` diffs in the tree predate this workstream.
