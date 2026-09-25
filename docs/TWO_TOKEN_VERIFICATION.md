# Incremental Qwen token-ID generation experiment — 2026-09-25

This continues [the one-position experiment](ONE_POSITION_VERIFICATION.md) within Stage 4. The [founder's original target](FOUNDER_MASTER_PROMPT.md), [product contract](PRODUCT_CONTRACT.md), [runtime blueprint](REND_RUNTIME_BLUEPRINT.md) and [beginner UX contract](BEGINNER_UX.md) still govern the product. This experiment does not establish a hard memory ceiling, live capacity multiplier, consumer workload benefit or release-ready decoder.

## Implemented source

The optional `tensor-probe` path now retains per-layer K/V across input positions, applies full-head GPT-NeoX rotary position encoding to Q/K and causal grouped-query attention over cached plus current values, and computes an argmax from the output projection. `rend probe sequence --token-ids ...` evaluates supplied token IDs. `rend probe generate --token-ids ... --max-new-tokens ...` incrementally feeds each chosen ID into the next position without recalculating earlier layers. It stops if the GGUF's declared EOS ID is selected. The windowed weight rows and material leases from the earlier experiment remain in use.

The positional and attention formulas were checked against [Candle's Qwen implementation](https://github.com/huggingface/candle/blob/main/candle-transformers/src/models/quantized_qwen2.rs), [Candle's rotary kernel](https://github.com/huggingface/candle/blob/main/candle-nn/src/rotary_emb.rs) and the [pinned llama.cpp Qwen graph](https://github.com/ggml-org/llama.cpp/blob/b11160/src/models/qwen2.cpp). A focused test checks second-position rotation and a two-key weighted attention result. The model tokenizer still is **not** implemented in Rend: commands take numeric token IDs and print numeric token IDs. The output is not streaming user text, and the optional probe is not included in the preview package. Ordinary Rust/index/allocator allocations, process memory and OS page cache are outside the owner leases.

## Local reference and results

The local ignored input is the publisher's Qwen2.5-0.5B-Instruct Q3_K_M GGUF, revision `9217f5db79a29953eb74d5343926648285ec7e67`, 432,041,824 bytes, SHA-256 `590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0`. Windows 11 Pro, Intel Core i5-7300U, approximately 7.88 GiB visible RAM. These are single runs without controlled performance statistics.

The pinned, separately SHA-verified llama.cpp b11160 CPU engine was run with `--no-conversation --temp 0 --top-k 1 --repeat-penalty 1`, context 512 and two CPU threads. Its raw `!spec` prompt tokenized to **IDs 0 and 9535**. Its greedy next output was a newline; banning ID 198 changed the emitted newline sequence from one to two newlines. Its raw `!` prompt with two generated tokens emitted **`spec` then a newline**. The first attempted `!spec` reference command omitted `--no-conversation`, applied the model's chat template, and had ten prompt tokens; its log is retained as an invalid comparison, not counted as a match.

| Rend run | Observed result | Boundary |
| --- | --- | --- |
| `probe sequence --token-ids 0,9535 --budget-mib 1` | Next argmax ID `198`, logit `14.087616`; 49,152 KV bytes; peak owner reservation 661,432 bytes; 9.086 s | Agrees with the pinned engine's one-newline continuation after the same two input IDs |
| `probe generate --token-ids 0 --max-new-tokens 2 --budget-mib 1` | Generated IDs `[9535, 198]`; 49,152 KV bytes; peak owner reservation 661,432 bytes; 9.996 s | Incremental two-output token-ID path agrees with the engine's `spec` then newline |
| Same generate command, 0.5 MiB owner budget | Rejected before first output: 607,744 bytes requested, 495,176 available | Owner allocation gate, not physical RAM limit |
| Same generate command, 0.625 MiB owner budget | First position completed; second output allocation rejected: 607,744 bytes requested, 601,672 available | Growing KV and output pressure is visible to the owner budget |

The reference inference is supported by the exact prompt token IDs, generated text, and ID-198 ban control; it is **not** a comparison of every logit or all possible prompts. Reference logs are `llama-two-input-raw-baseline.log`, `llama-two-input-ban198-jsonl.log`, and `llama-two-output-baseline.jsonl`. The manual and greedy Rend logs are `two-position-rend.log` and `two-token-greedy-rend.log`; rejection logs are retained beside them.

A separate two-output Rend run sampled one Windows process's `PeakWorkingSet64` about every 10 ms: **5,173,248 bytes** peak over 406 samples while owner reservations peaked at **661,432 bytes** under a nominal **1,048,576-byte** owner budget. See `two-token-greedy-working-set.json`. The sample omits page cache and is neither a whole-process-tree nor a hard physical-memory ceiling. Neither the model file size nor the owner reservation supplies a valid live CM denominator. The ~10-second Rend run and the engine's short evaluation timings are different implementation/measurement paths and cannot support a speed claim.

Reproduce the optional token-ID experiment, after separately verifying and placing the model:

```powershell
cargo run --locked --release -p rend-cli --features tensor-probe -- probe generate --model models/qwen2.5-0.5b-instruct-q3_k_m.gguf --token-ids 0 --max-new-tokens 2 --budget-mib 1
```

## Verification and remaining gates

The full Windows workspace release build, workspace/default and optional-feature tests, formatting, strict workspace/feature Clippy, structural product smoke, fail-closed `gguf` guard, and refreshed Windows preview archive checks are recorded in [`evidence/2026-09-25-window/`](evidence/2026-09-25-window/). The structural smoke's `CM 3.0` is still only a file-window scan. The archive is a preview on this build PC, not a clean-host or GGUF-enabled product release.

- **Implemented source:** row-window Qwen incremental attention and greedy token-ID loop with per-position KV admission and EOS stop.
- **Compiled:** Windows workspace and optional probe; Linux build and clean-host installation remain open.
- **Locally measured:** two emitted token IDs, narrow pinned-engine agreement, owner rejection and a larger process working set. No hard process ceiling, live CM, matched enforced A/B or user-text decode was measured.
- **Release verified:** no. Still required: model tokenizer/detokenizer, real user-prompt streaming, bounded KV spill/reuse across longer requests, whole-worker DRAM enforcement/accounting, fair isolated baseline, live Proof, beginner usability and packages. Editing, game frame/load, laptop thermal/battery and workstation claims require their own target-PC experiments under the runtime blueprint.
