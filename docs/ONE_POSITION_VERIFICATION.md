# Qwen one-position windowed forward experiment — 2026-09-25

This is a Stage 4 decoder experiment, **not** a released capacity result. The [founder's prompt](FOUNDER_MASTER_PROMPT.md), [product contract](PRODUCT_CONTRACT.md), [runtime blueprint](REND_RUNTIME_BLUEPRINT.md), and [beginner UX contract](BEGINNER_UX.md) remain the target. The earlier [single-row result](WINDOWED_QUANT_VERIFICATION.md) is retained as a historical milestone; raw outputs for this extension are in [`evidence/2026-09-25-window/`](evidence/2026-09-25-window/).

## Implemented source and comparison

The optional `tensor-probe` feature now indexes the pinned Qwen2.5-0.5B-Instruct Q3_K_M GGUF without loading all weights. A row-window kernel handles F32, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, and IQ4_NL, covering every matrix encoding present in that Q3 file and the tested Q4_0 model. Encoded rows are loaded on demand under `Material::Weights` leases; output and intermediate vectors have activation leases. The parser also reads bounded numeric architecture metadata and a selected tokenizer token. Its file/index and ordinary runtime allocations are not fully leased.

The scalar block layouts were checked against [pinned ggml definitions](https://github.com/ggml-org/llama.cpp/blob/b11160/ggml/src/ggml-common.h) and [dequantization routines](https://github.com/ggml-org/llama.cpp/blob/b11160/ggml/src/ggml-quants.c). `scripts/verify-quant-row.ps1` compares Rend's first-row dot with the verified b11160 `ggml-base.dll` `to_float` result. The tested Q3 rows for IQ4_NL, Q5_0, Q5_1, Q4_K, Q5_K, and Q8_0, plus one Q4_0 model row, passed at absolute differences below 0.000001; see the three `ggml-*-row-comparison.json` files. This is a row-level numeric comparison, not a full decoder accuracy proof. The first harness version crashed when it unloaded and reloaded the native DLL in one PowerShell process; the retained-DLL version passed repeated comparisons. That harness failure is preserved separately from model results.

The new `rend probe first-layer` path computes a selected token embedding, RMS normalization, Q/K/V projections, one-position grouped-value attention, attention output, gated MLP, and residual. `rend probe one-position` repeats all 24 layers, holds one KV entry per layer, applies final normalization, and computes the output logits. At position zero with one token, rotary position encoding is the identity and attention has one key; Q/K are calculated but cannot affect the one-key softmax. This does **not** implement a tokenizer-driven prompt, a second token, KV reread/spill, cancellation inside each matrix row, or a user-facing decoder. The `gguf` product feature intentionally still fails compilation.

The pinned model is Qwen publisher revision `9217f5db79a29953eb74d5343926648285ec7e67`, 432,041,824 bytes, SHA-256 `590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0`. It is a local ignored test input and is not bundled. The Q4_0 comparison model has SHA-256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.

From the repository root, with the verified Q3 model at the local path, reproduce the opt-in calculation with:

```powershell
cargo run --locked --release -p rend-cli --features tensor-probe -- probe one-position --model models/qwen2.5-0.5b-instruct-q3_k_m.gguf --token-id 0 --budget-mib 1
```

`scripts/verify-quant-row.ps1` requires the separately installed and SHA-verified pinned b11160 Windows engine; its `-Cli`, `-Model`, and `-Output` arguments identify the optional probe binary, local GGUF, and JSON evidence path.

## Measured on this Windows build PC

Windows 11 Pro, Intel Core i5-7300U, approximately 7.88 GiB visible RAM. Single runs, with no controlled repeat statistics. The optional probe binary is not part of the Windows preview zip.

| Run | Observed result | Meaning |
| --- | --- | --- |
| `probe first-layer`, token ID 151643, 1 MiB owner budget | Hidden mean `0.009344`, Q norm `239.357559`, KV `1,024` bytes, peak owner reservation `47,608` bytes, 3.185 s | A real first-layer calculation, not generation |
| `probe one-position`, token ID 151643, 1 MiB | Argmax ID `99918`, logit `9.600532`, 24-layer KV `24,576` bytes, peak owner reservation `636,856` bytes, 19.574 s | One position through the model, not multi-token decode |
| `probe one-position`, token ID 0 (`!`), 1 MiB | Argmax ID `9535` (`spec`), logit `9.817520`, KV `24,576` bytes, peak owner reservation `636,856` bytes, 15.993 s | Next-token choice from one isolated run |
| Same token 0 path, 0.5 MiB | Rejected before final output allocation: 607,744 bytes requested, 495,176 available | Owner-buffer admission works at this boundary |
| Token 151936 input | Rejected as outside vocabulary | Invalid input is fail-closed |

A final `cargo run --locked --release` of the optional token-0 command after all source edits reproduced argmax ID `9535`, logit `9.817520`, KV `24,576` bytes and peak owner reservation `636,856` bytes; that one execution reported 5.223 s. The command's cold release-feature dependency compilation took 11m 21s and is excluded from the probe's reported execution time. See `final-one-position-token0.log`. The earlier 15.993-second token-0 run and this 5.223-second run are not controlled repeats or a speed improvement claim.

The verified pinned llama.cpp b11160 CPU engine's exact `!` prompt tokenized to ID 0 and greedily emitted `spec` at `--temp 0 --top-k 1 --repeat-penalty 1`; banning ID 9535 changed its output to `ascus`. The Rend one-position argmax ID 9535 and selected token text agree with this reference for one position. We did **not** compare every logit or run matching multi-token generation. Reference logs: `llama-token0-baseline.log` and `llama-token0-ban9535.log`.

A separate Windows process run for token 0 sampled `PeakWorkingSet64` about every 10 ms: **5,472,256 bytes** peak across 804 samples, versus the **636,856-byte** owner reservation and nominal **1,048,576-byte** owner budget. The sample excludes OS page cache and is not a process-tree or physical-memory ceiling. Thus neither this result nor the 432 MB file size may be used to calculate live model-fit CM. The one-position time is not comparable with the external engine's much faster single-token eval because implementations, threading and measurement paths differ.

## Verification and release disposition

Final workspace formatting, 28 default tests passed with five network/live tests ignored, four optional CLI tests, strict workspace and optional-feature Clippy, release-profile workspace build, and release structural product smoke passed. The refreshed [Windows preview archive](evidence/2026-09-25-window/one-position-package-validation.json) was extracted on the build PC: five manifest entries matched SHA-256, names avoid Windows case-fold collision, and packaged CLI returned VRAM `UNSUPPORTED` with exit 0. It was not installed on a clean host. The smoke's structural `CM 3.0` remains a 3 MiB file scan through a 1 MiB owned buffer, not inference capacity.

- **Implemented source:** GGUF index, mixed-quant row windows, one-position 24-layer forward, selected-token metadata lookup, owner leases and explicit admission rejection.
- **Compiled:** full Windows release workspace and optional probe; Linux and clean-host builds remain open.
- **Locally measured:** first-layer and one-position values, narrow reference agreement, owner reservations and a larger process working set. No hard physical ceiling, live CM, token stream, matched A/B or benefit to games, editing, thermal comfort or workstation scale was measured.
- **Release verified:** no. Stage 4 next needs tokenizer-driven multi-token output with correct positional attention and bounded KV, whole-worker accounting/enforcement, repeatable matched constrained baseline, live Proof and the required package/novice gates. Keep the distinct consumer and workstation experiments from the runtime blueprint open; do not infer them from this AI result.
