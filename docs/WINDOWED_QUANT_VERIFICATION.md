# Row-window quantized tensor experiment — 2026-09-25

This is a Stage 4 decoder prerequisite, not a release result. The [founder prompt](FOUNDER_MASTER_PROMPT.md), [product contract](PRODUCT_CONTRACT.md) and [expanded runtime blueprint](REND_RUNTIME_BLUEPRINT.md) remain the target. Raw command output is retained in [`evidence/2026-09-25-window/`](evidence/2026-09-25-window/).

## What changed

`rend-core` now has a bounded GGUF v3 directory reader. It checks metadata and tensor counts, string and array bounds, architecture, alignment, tensor shapes, block layouts, file ranges and overlap before returning tensor offsets. On the pinned local Qwen Q3_K_M model it found 291 tensors, including `blk.0.attn_q.weight` as GGML type 20 (IQ4_NL), shape `[896, 896]`, absolute offset 235,693,408 and encoded length 451,584 bytes. The Q4_0 file yielded the same shape as type 2. The parser locates bytes; it does not decode the model or authenticate an arbitrary file. Its declared index/metadata limits are implementation limits, not a memory-ceiling proof.

An optional `rend-cli --features tensor-probe` command, `rend probe window`, reads **one encoded matrix row at a time** and performs a scalar matvec against a vector of ones. It supports only 2D Q4_0 and IQ4_NL. GGML's [pinned block definitions](https://github.com/ggml-org/llama.cpp/blob/b11160/ggml/src/ggml-common.h) and [pinned scalar dequantization](https://github.com/ggml-org/llama.cpp/blob/b11160/ggml/src/ggml-quants.c) specify the 18-byte/32-value block, IQ4_NL codebook and low/high nibble positions used here. A `Material::Weights` lease covers the single encoded row, `Material::Heap` the input vector and `Material::Activations` the output vector. They do **not** cover the GGUF index, Rust runtime, allocator overhead, filesystem cache or physical process memory.

## Local results

Windows 11 Pro, Intel Core i5-7300U, approximately 7.88 GiB visible RAM, Rust/Cargo 1.98.1, local uncommitted worktree. Models were previously fetched from pinned Qwen publisher revision `9217f5db79a29953eb74d5343926648285ec7e67`; Q3 and Q4 size/SHA-256 checks are documented in [the prior experiment](TENSOR_PROBE_VERIFICATION.md) and were repeated on the current local files in the [input/source inventory](evidence/2026-09-25-window/input-and-source-hashes.json). The model files remain ignored local inputs and are not packaged.

| Command/condition | Observed result | Boundary |
| --- | --- | --- |
| `rend models inspect --model ...q3_k_m.gguf --name blk.0.attn_q.weight` | Exit 0; type 20, 896×896, 451,584 encoded bytes | Directory/bounds validation only |
| `rend probe window --model ...q3_k_m.gguf --name blk.0.attn_q.weight --budget-mib 1` | Exit 0; mean `-0.088181`; 7,672-byte peak Rend reservation; 2.892 s once | One IQ4_NL tensor computed; no token or model-fit claim |
| Same row-window command with publisher Q4_0 file | Exit 0; mean `-0.082979`; 7,672-byte peak reservation; 3.434 s once | Scalar Q4_0 path |
| Prior Candle whole-tensor Q4_0 probe, rerun in the same final source | Exit 0; mean `-0.082974`; 910,336-byte peak reservation; 4.087 s once | Means differ by 0.000005; elapsed times are not a controlled speed comparison |
| Q3 row-window command with `--budget-mib 0.007` | Exit 1 before output allocation: requested 3,584 bytes, only 3,252 available after input and row | Owned-buffer admission rejection |
| Candle Q3 whole-tensor probe | Exit 1, `unknown dtype for tensor 20` | Compatibility miss remains for the Candle path |

A separate single Q3 row-window run sampled the process's Windows `PeakWorkingSet64` about every 10 ms: **4,726,784 bytes**, with 7,672 bytes peak Rend reservations under the 1 MiB setting. The 161 samples and exact stdout are in [the raw record](evidence/2026-09-25-window/window-working-set.json). This demonstrates that even the lower-buffer path is **not** physically capped by its lease budget. The OS file cache is outside this process measure. There is no valid CM denominator, throughput statistic, token output, equivalent A/B, or workstation/gaming benefit here.

## Checks and disposition

On the final source, full workspace default tests passed (23 passed, five live/network tests ignored), optional probe tests passed (three), formatting and strict workspace/feature Clippy passed, and the full release-profile workspace built. Release-profile [product smoke](evidence/2026-09-25-window/release-product-smoke.log) passed its structural DRAM/unsupported VRAM/Boost-OFF/compare guards; its `CM 3.0` is still just the 3 MiB file scan through a 1 MiB buffer. The default debug workspace build failed to replace `target/debug/rend-desktop.exe` because two existing desktop processes from the previous day's visible inspection still held it open; the build was not retried by closing the visible window. The separate release-profile build and smoke completed. `gguf` still deliberately fails compilation, `--compare` remains rejected, and packaged preview results from the prior milestone were not rebuilt or revalidated after this change.

- **Implemented source:** bounded v3 index and one row-window Q4_0/IQ4_NL matrix calculation with owner-level leases.
- **Compiled:** complete Windows release-profile workspace, default and optional feature tests; Linux and clean-host builds remain open.
- **Locally measured:** one-tensor values, owner reservations, one Windows process working-set sample, and pre-allocation rejection. No hard physical ceiling or application benefit measured.
- **Release verified:** no. The next gate remains a complete compatible layer/token path with KV, cancellation, whole-worker memory accounting and matched constrained A/B. Consumer editing/game/thermal policies and workstation scale remain independent later gates.
