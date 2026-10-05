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

## Follow-up: Qwen3 architecture + Q3_K_S/Q6_K kernels

Same machine, same command shape, second model:

`%LOCALAPPDATA%\Rend\models\qwen3-1.7b-q3_k_m.gguf`
(939,539,008 bytes, 310 tensors, `general.architecture = qwen3`,
embd 2048, ffn 6144, 28 layers, 16 query heads, 8 KV heads,
head_dim 128, per-head QK RMS-norm tensors `attn_q_norm`/`attn_k_norm`,
`--single-turn` think-mode output).

What this added on top of the Qwen2 work:

- `qwen_window.rs`: config/execution is now keyed off the model's own
  `general.architecture` string — `qwen2.*` vs `qwen3.*` metadata keys,
  `key_length` (head_dim) decoupled from `embd/heads`, optional
  Q/K/V/O projection biases, optional per-head QK RMS-norm applied
  before RoPE, and tied-embedding fallback when `output.weight` is
  absent. Qwen2 models resolve exactly as before (regression:
  `Say hi` still yields `[9707, 0, 2585, 646, 358, 1492, 498, 3351,
  30, 151645]`).
- `quant_window.rs` + `simd.rs`: scalar and AVX2 kernels for GGML
  types 11 (Q3_K_S) and 14 (Q6_K) — the K-quants this model's
  `token_embd`/`attn` tensors use. Q3_K/Q6_K share the Q8_K activation
  path; AVX2 output is `f32::to_bits`-identical to scalar in tests.
- `chat_run.rs`, `library.rs`, Composer hint: the Rend engine now
  advertises Qwen2 **and** Qwen3 (`runs_in_rend` covers both).

Measured (`Say hi`, greedy; the two saved runs used `--max-tokens 16`,
budget/fallback variants stopped earlier as noted; raw logs
`qwen3-16-default.txt`, `qwen3-16-llamacpp.txt`):

| run | result |
|-----|--------|
| Rend, default budget (64 MiB) | 16 tok / 8.2s — prompt 3.22 tok/s, decode 2.96 tok/s, owner peak 3,485,728 B |
| Rend, `--budget-mib 512` (10 tok) | identical token IDs, owner peak 2,797,600 B |
| Rend, `--budget-mib 4` (10 tok, tight) | identical token IDs — KV 2.18 MB + activations ~0.62 MB fit |
| Rend, `REND_NO_MMAP=1` (8 tok) | identical token prefix; weight scratch 262,144 B re-admitted as owned |
| Rend, Job Object cap 3072 MiB (10 tok) | identical token IDs; kernel peak committed 13,135,872 B |
| llama.cpp b11160, same model/prompt/`--temp 0` | **identical greedy text**: `<think>\nOkay, the user said "Say hi." I need to respond in` — 12.12 tok/s prompt, 6.11 tok/s decode |

Rend token IDs: `[151667, 198, 32313, 11, 279, 1196, 1053, 330,
45764, 15588, 1189, 358, 1184, 311, 5889, 304]`. llama.cpp does not
print IDs in this harness, but the decoded greedy text matches
token-for-token, including the leading `<think>` block.

Honest comparison: on this 1.7B model Rend decodes at ~3.0 tok/s vs
llama.cpp's ~6.1 tok/s — roughly half. Owner peak (3.5 MB) is honest:
KV alone is 2.87 MB at 16 tokens on a 2048-embd/28-layer model;
mapped weights remain page-cache backed, exactly as with Qwen2.

## Follow-up 2: Qwen3-4B Q4_K_M — "divergence" resolved as prompt-format mismatch

Third model: `%LOCALAPPDATA%\Rend\models\Qwen3-4B-Q4_K_M.gguf`
(2,497,280,256 bytes, 398 tensors, `general.architecture = qwen3`,
"Qwen3 4B Instruct Awq" conversion, embd 2560, ffn 9728, 36 layers,
32 query heads / 8 KV heads — GQA ratio 4, head_dim 128 via
`key_length`; Q4_K (type 12) for Q/K/O/gate/up, Q6_K (type 14) for
attn_v + ffn_down + tied token_embd — this is the first model where
`heads*head_dim` (4096) differs from `embedding` (2560)).

Reported symptom: `rend ai --engine rend --prompt "Say hi" --raw`
yielded grammatical but wrong-looking text (`to the new year…`),
while `llama-completion -p "Say hi"` yielded the think-mode reply.

Bisection (all artifacts beside this file):

| probe | Rend | llama.cpp reference |
|-------|------|---------------------|
| single token 45764, position 0 (`probe layer-trace` vs C-ABI `llama_decode`) | argmax **87** @ 13.41 | argmax **87** @ 13.373 (`ref-4b-t45764.json`, `rend-4b-t45764.json`) |
| raw sequence [45764,15588], position 1 (`probe sequence` vs C-ABI) | argmax **311** @ 21.663 | argmax **311** @ 21.635 (`ref-4b-seq2.json`) |
| templated 10-token prompt, position 9 (vs C-ABI) | first generated token **151667** | argmax **151667** (`ref-4b-templated.json`) |
| templated `--max-tokens 16` (`ai` vs `llama-completion`) | `<think>\nOkay, the user just said "Say hi". I need to respond` | **byte-identical** (`qwen3-4b-16-templated.txt`, `qwen3-4b-16-llamacpp.txt`) |

Root cause of the report: `llama-completion` **auto-applies the
model's built-in chat template** to `-p` input when the GGUF carries
one (its prompt echo shows the im_start scaffold), while
`rend ai --raw` feeds the bare two-token text. Different prompts,
different correct outputs: Rend's raw-mode argmax (311, " to") is
exactly what llama.cpp's own decoder produces for those tokens —
verified through the engine's C ABI (`llama_decode`), not through the
templating CLI. With the template applied on both sides, Rend's
16-token output is byte-identical to the engine's.

No decoder defect existed: the GQA ratio-4 / `heads*head_dim != embd`
geometry, the Q4_K-heavy tensor mix, and the Q6_K attn_v/ffn_down path
were already correct — the earlier per-arch config work
(`key_length`, `q_width()`, `head/repeat` KV mapping) handled all of
it. The remaining ~0.03 argmax-logit gap (21.663 vs 21.635) is the
documented accumulation-ordering residual, not a divergent token.

Speed on the 4B: 16 tok / ~24–27 s (decode ~0.9–1.1 tok/s,
prompt ~1.0 tok/s, owner peak 4,307,624 B — KV 3.69 MB + activations
on a 2560-embd/36-layer model). Slower per token than the 1.7B, as
expected for 2.7× the weight bytes on this bandwidth-bound machine.
A user-visible footgun does remain: `rend ai --raw` and the external
engine's templated `-p` are silently different prompt semantics —
worth a hint in the CLI help, no silent template changes.

Regression re-verified after the 4B checks (no code changed):
Qwen2.5-0.5B still emits `[9707, 0, 2585, 646, 358, 1492, 498, 3351,
30, 151645]`; Qwen3-1.7B still emits `[151667, 198, 32313, 11, 279,
1196, 1053, 330, …]`; `cargo test -p rend-core` 48/48 green.

## Follow-up 3: batched prompt prefill + greedy speculative decoding

Two ordered speed mechanisms, measured on the same machine.

### Phase 1 — tiled batch prefill (`matvec_multi_batch`)

Prompt positions now run in tiles (cap 32, `REND_PREFILL_TILE` override;
the tile shrinks toward size 1 under tight owner budgets — the 1 MiB
Qwen2.5-0.5B regression still passes at 852,976 B peak). Each tile runs
one grouped matvec per tensor set across all positions: the row pool's
flat job space iterates rows with positions innermost, so encoded row
bytes are decoded once per tile instead of once per position, and each
position's activation is quantized once per tensor group. Causal
attention is preserved by computing all K/V first, then attending each
position against past KV plus the in-batch prefix — identical visit
order, identical f16 rounding, bit-identical logits.

Same-prompt A/B (`REND_PREFILL_TILE=1` = per-position serial schedule
from the same binary):

| model | serial prompt | batched prompt | token IDs |
|-------|---------------|----------------|-----------|
| Qwen2.5-0.5B Q3_K_M, 10-token templated `Say hi` | 1.027 s (9.74 tok/s) | 0.784 s (12.8 tok/s) | identical `[9707, 0, 2585, …]` |
| Qwen3-1.7B Q3_K_M, 10-token templated `Say hi` | 2.370 s (4.22 tok/s) | 1.860 s (5.38 tok/s) | identical `[151667, 198, …]` |
| Qwen3-4B Q4_K_M, 44-token raw prompt | 36.887 s (1.19 tok/s), 12,860 matvec calls | 25.953 s (1.70 tok/s), 2,276 matvec calls | identical `[576, 5662, 572, 264, 882, 5662, 13, 576]` |

Honest read: **~1.3–1.4× prefill speedup, decode unchanged.** The win is
dispatch and shared activation quantization, not weight IO — mmap keeps
pages warm, so this host is compute-bound and batching cannot amortize
the dominant SIMD dot work. Single runs; page-residency variance
applies as before.

### Phase 2 — greedy speculative decoding (`--draft-model`, `--draft-k`)

`generate_greedy_speculative` co-resides a draft + target session on one
shared `BudgetTracker`. Per round: the draft catches up on any emitted
token it has not consumed (serial `step`s), proposes up to K tokens, and
the target verifies in ONE `prefill_positions` batch whose input is the
not-yet-consumed emitted tail plus the proposals — the tail's hidden
state yields the prediction for the first proposal position, so no
stale-logits vector is carried between rounds. Acceptance is
`spec_accept`: longest prefix where the target argmax equals the
proposal; a mismatch emits the target's own choice (the correction), a
full match also emits the bonus argmax — every emitted token is a target
argmax, so output is identical to sequential greedy **by construction**.
Rejected positions are unwound with `truncate_kv` on both sessions
(position resyncs to the real KV length). Vocab compatibility is gated
by `GgufBpe::vocab_fingerprint` (FNV-1a over ordered token bytes): a
Qwen2.5-0.5B draft vs a Qwen3 target is refused (`1c16172a…` vs
`6cf94d60…`); Qwen3-1.7B and the freshly fetched official
Qwen3-0.6B-Q8_0 (639,446,688 B, huggingface.co/Qwen/Qwen3-0.6B-GGUF)
both match the 4B (`6cf94d60…`).

Correctness on `--raw` prompt `The quick brown fox jumps over the lazy
dog. Meanwhile, in a distant city,` `--max-tokens 16`: emitted IDs
`[264, 4428, 17133, 374, 1483, 304, 264, 2155, 2266, 13, 2585, 1558,
279, 17133, 330, 1782]` — **bit-identical under sequential, 1.7B-draft,
and 0.6B-draft runs, and the text is identical to llama.cpp's**.

Speed — measured negative result on this pairing/host:

| pairing | decode tok/s | accepted | verdict |
|---------|--------------|----------|---------|
| sequential target only | 0.96 | — | baseline |
| 1.7B draft, k=4 | 0.27 | 9/28 (1.29/round) | ~3.5× slower |
| 0.6B draft, k=4 | 0.30 | 6/40 (0.60/round) | ~3× slower |

Why it loses here, structurally: the verify batch saves weight re-reads
but not compute — rows×positions work equals K+1 serial forwards of
SIMD dots, and this host is compute-bound (mmap keeps pages warm).
Draft steps cost ~0.2–0.5× a target step each and K of them serialize
per round, while low acceptance (15–32% — a small model rarely predicts
the 4B's greedy choice verbatim) yields ~1.6–2.3 emitted tokens per
round against ~2–3 target-equivalents of work. Speculation pays only
when acceptance is high *and* decode is weight-IO-bound (e.g., a target
far exceeding resident RAM) — neither holds for page-cached Q4_K models
on this machine. The mechanism is correct and stays behind explicit
flags; default behavior is unchanged sequential decode.

llama.cpp b11160 reference, same 4B model/prompt: prompt eval 22.5 s /
17 tok, decode **5.38 tok/s** — Rend decode remains ~5.6× slower than
the engine (the gap that motivates batching work generally), while
Rend's batched prompt throughput (1.29 tok/s) exceeds the engine's
single-prompt eval on this box (0.76 tok/s — dominated by fixed setup
on a 17-token prompt, not a like-for-like steady-state claim).

Budget honesty: both sessions admit into the same tracker — spec runs
peaked at 11.97–12.23 MB owner (draft+target KV both counted); under
`--budget-mib 8` with the 17-token prompt, the verify-batch output
admission was denied (`requested: 3,038,720, available: 2,607,288`),
the CLI printed an explicit warning, and the run fell back to
sequential decoding producing the correct token prefix — no silent
bypass, no partial state carried into the fallback.

`cargo test -p rend-core`: 49/49 green including the new `spec_accept`
acceptance-math tests. `cargo fmt --check` clean; `cargo clippy` clean.
