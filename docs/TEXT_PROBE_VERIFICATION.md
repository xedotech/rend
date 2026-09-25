# Raw-text decoder experiment — 2026-09-25

This is an optional Stage 4 experiment under the unchanged [founder prompt](FOUNDER_MASTER_PROMPT.md), [product contract](PRODUCT_CONTRACT.md), [runtime blueprint](REND_RUNTIME_BLUEPRINT.md) and [beginner UX contract](BEGINNER_UX.md). The decoder is not in the preview package or the GUI. It does not establish usable out-of-core chat, hard DRAM residency, live CM, consumer acceleration or release readiness.

The working tree remains uncommitted over base commit `bc1a1dfd2b1e334c9a49bbd25088a204f60fb88a`. [Source hashes for this milestone](evidence/2026-09-25-window/text-milestone-source-hashes.json) identify the tested Rust, manifests and verification scripts; the validation logs below describe this Windows build PC, not a clean host.

## Inputs and method

- Windows 11 Pro, Intel Core i5-7300U, about 7.88 GiB visible RAM; CPU-only path. The curated Qwen2.5-0.5B-Instruct Q3_K_M GGUF is 432,041,824 bytes, SHA-256 `590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0`, pinned to its publisher revision `9217f5db79a29953eb74d5343926648285ec7e67`.
- The on-demand official Qwen tokenizer JSON is pinned to publisher revision `7ae557604adf67be50417f59c2c2f167def9a775`, 7,031,645 bytes, SHA-256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`. [The fetch script](../scripts/fetch-probe-tokenizer.ps1) verifies exact bytes before use. The local input record is `evidence/2026-09-25-window/tokenizer-input.json`.
- Rend verifies the tokenizer size/hash, loads its real encoding and decoding rules, then compares **all 151,665 real tokenizer IDs** to the GGUF vocabulary. The GGUF has 151,936 entries; its remaining 271 names are `[PAD{id}]`. Rend checks that padding exactly and refuses generated padded IDs. A file-size floor is charged to `Material::Heap`; deserialized maps, index allocations, process memory and OS cache are not comprehensively leased.
- `rend probe text --model ... --tokenizer ... --prompt ... --max-new-tokens 2 --budget-mib 64` runs the Rend-owned row-window Qwen path, retains KV across positions and streams decoded text. The reference is the separately verified llama.cpp b11160 CPU engine with the same GGUF, raw prompt (`--no-conversation`), `--temp 0 --top-k 1 --repeat-penalty 1`, context 512 and two threads. This is narrow greedy-output checking, not full logit parity or speed A/B.

## Results and negative controls

| Check | Observed result | Limit |
| --- | --- | --- |
| Raw prompt `!` | Rend prompt ID `[0]`, generated IDs `[9535, 198]`, streamed `spec` plus newline, matching the pinned engine's two outputs. KV 49,152 bytes; owner reservation peak 7,693,077 bytes under a 64 MiB owner setting. | One short prompt; no physical memory enforcement. `text-probe-vocab-pad.log` and `text-probe-working-set.json`. |
| One Windows process sample | `PeakWorkingSet64` **72,130,560 bytes** across 1,044 samples about 20 ms apart, exceeding the 67,108,864-byte owner setting. | Single process; page cache and whole-system pressure omitted. No live CM or hard DRAM ceiling. `text-probe-working-set.json`. |
| Raw prompt `Hello` | Both paths encoded prompt ID `[9707]`, but Rend generated IDs `[11, 358]` and text `, I`; pinned engine generated text beginning ` SMART` (token ID 79608 in the pinned vocabulary). The pinned engine still chose ` SMART` after `+0.1` bias to Rend's comma ID 11, and chose comma after `+1` bias. | **Decoder parity fails.** The `!` match must not be generalized. `text-probe-hello.log`, `llama-hello-raw.log`, `llama-hello-one-jsonl.log` and the two `llama-hello-bias11-*.jsonl` controls. |
| 4 MiB owner setting | Tokenizer file-size floor admission rejected with exit 1 before any decoded output. | Only the declared owner floor was enforced; not a process limit. `text-probe-budget-reject.log`. |
| Initial vocabulary check | First implementation rejected 151,665 versus 151,936 counts. Inspection found 271 exact padded GGUF IDs; full real-token and padding comparison then passed. | The initial failure is retained in `text-probe-initial.log`, not hidden as a pass. |

The initial default-feature tokenizer build also emitted an MSVC `LNK4098` runtime-library warning; disabling unused tokenizer defaults while keeping `onig` removed that warning in the subsequent build. Exact model/tokenizer hashes describe these local inputs, not a signed product supply chain.

Full first-row decoded-value comparisons against the pinned ggml `to_float` path passed for seven representative tensors: IQ4_NL, Q5_0, Q5_1, Q4_K, Q5_K, token embedding IQ4_NL and output Q8_0. All **14,208 sampled row elements** passed with maximum absolute difference under `3.4e-9`; see `evidence/2026-09-25-window/ggml-mixed-full-row.json`. Earlier selected basis-column diagnostics are in `ggml-q4k-q5k-basis.json` and `ggml-mixed-basis.json`. These samples do not establish the whole computation graph or all rows. The `Hello` mismatch remains open until traced through intermediate tensors/logits and corrected. More prompts, long KV, cancellation, output quality, tokenizer edge cases and physical memory behavior need independent tests.

## Gate state

| State | Verdict |
| --- | --- |
| **Implemented source** | Optional pinned tokenizer bridge, GGUF vocabulary check, raw prompt encode and incremental decoded output. |
| **Compiled** | Windows optional `tensor-probe` debug build and full default release-profile workspace build passed. |
| **Locally measured** | One greedy-output match, one mismatch, one owner rejection and one process working-set sample. No product gain. |
| **Release verified** | **No.** `gguf` remains fail-closed; CLI/GUI package omits the probe. Stage 4 needs numerical decoder parity on varied prompts, bounded long-request KV, complete worker memory accounting/enforcement, useful-work output and an isolated matched baseline under the same limit. Later gates include novice UX, Windows/Linux installables, consumer editing/game/thermal target-PC A/B, signed entitlement, and real GPU/workstation studies. |

## Final local validation for this source state

The Windows **release-profile full workspace build and structural smoke passed** in `evidence/2026-09-25-window/text-milestone-product-smoke.log`: 29 default tests passed, five live/network tests remained ignored, and the separate DRAM structural/VRAM UNSUPPORTED contracts held. The optional `tensor-probe` test target passed five tests. Workspace and optional-feature strict Clippy, `cargo fmt --all --check`, and `git diff --check` passed. The deliberate `gguf` compile guard still rejected the feature with exit 101 and its explicit not-implemented message.

A fresh `dist/Rend-windows-release-preview.zip` was built with SHA-256 `9f193994b02a3fbd74e5bf81991dddb36d4bd03150bc83d8defa5487f9e5d2db`. [Local extraction validation](evidence/2026-09-25-window/text-milestone-package-validation.json) checked all five manifest file hashes, the exact `Rend.exe`/`rend-cli.exe` naming, no bundled model and packaged CLI VRAM `UNSUPPORTED` with exit 0. This is build-PC preview validation, not a clean-host install, beginner journey, GGUF decoder or paid release. The relevant logs are `text-milestone-probe-tests.log`, `text-milestone-workspace-clippy.log`, `text-milestone-probe-clippy.log`, `text-milestone-format.log`, `text-milestone-gguf-guard.log` and `text-milestone-package.log` in the same evidence directory.
