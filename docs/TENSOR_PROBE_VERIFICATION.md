# Curated-model and tensor-probe verification — 2026-09-24

This is an intermediate input and compute gate for Stage 4 of the [product contract](PRODUCT_CONTRACT.md). It is **not** an SCF decoder, hard process-memory proof, live CM, or release verification. The founder prompt and expanded runtime blueprint remain the target. Raw command output and source hashes are retained under [`evidence/2026-09-24-decoder/`](evidence/2026-09-24-decoder/).

## Machine and source

- Windows 11 Pro 10.0.22621, Intel Core i5-7300U, approximately 7.88 GiB visible RAM, Rust/Cargo 1.98.1, `x86_64-pc-windows-msvc`. No GPU allocation or VRAM experiment was run.
- Local uncommitted workspace at base commit `bc1a1dfd2b1e334c9a49bbd25088a204f60fb88a`. The evidence directory contains a SHA-256 inventory of the tested source and scripts. The model files are local ignored inputs, not packaged artifacts.
- The optional `tensor-probe` feature depends on Candle 0.11.0. The release `gguf` feature still deliberately fails to compile because Rend does not yet provide bounded full-model decoding.

## Curated input gate

The GUI's Get action is pinned to Qwen's [publisher repository revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) `9217f5db79a29953eb74d5343926648285ec7e67`. Its Q3_K_M file is 432,041,824 bytes with publisher-listed SHA-256 `590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0`. A live ignored test downloaded the full file over HTTPS and verified size, streamed SHA-256 and GGUF header. It passed in 325.93 seconds. A subsequent edit added a cancellation check inside the checksum loop. The final-source ignored test then reused and fully rehashed the already-downloaded file in 110.77 seconds; the full network transfer was not repeated. The unit tests cover good/bad digest, bad size and cancellation before network and at verification entry. The download path removes incomplete files on failure or cancellation and leaves an existing mismatched file untouched.

This verifies the bytes against a **pinned publisher-reported digest**, not a signed publisher identity, safe GGUF parsing, an integrated decoder, or a completed GUI journey. Manually selected local models still receive only a header check.

## Single quantized tensor experiment

The Q3_K_M file failed during Candle GGUF index parsing with `unknown dtype for tensor 20` and exit 1. GGML type 20 is IQ4_NL, unsupported by this Candle reader. The passing checksum means this is an engine compatibility miss, not evidence of a damaged download. The GUI currently curates Q3_K_M, so its new verified download cannot yet feed this experimental compute path.

For the experiment, a separate Q4_0 file from the same pinned Qwen revision was fetched on demand by `scripts/fetch-probe-model.ps1`. Its size is 428,730,208 bytes and its SHA-256 is `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`; both were verified locally. It is not a replacement curated GUI choice yet.

Commands and observed outcomes:

| Command | Observed result | Meaning |
| --- | --- | --- |
| `cargo run --locked -p rend-cli --features tensor-probe -- probe tensor --model models/qwen2.5-0.5b-instruct-q3_k_m.gguf --name blk.0.attn_q.weight --budget-mib 64` | Exit 1, `unknown dtype for tensor 20` | Parser compatibility failure retained |
| Same command with `q4_0.gguf` and `--budget-mib 64` | Exit 0, finite output mean `-0.082974`, Rend reservation peak 910,336 bytes, elapsed 3.132 s | One actual Candle quantized matmul ran |
| Same Q4_0 command with `--budget-mib 0.5` | Exit 1, 903,168-byte weight reservation rejected against 524,288 available | Admission blocked before tensor load |

The probe accounts for two copies of one tensor's file bytes, plus input and output tensors, through Rend leases. It does **not** bound Candle parser metadata, allocator, scratch, process RSS, OS page cache or the rest of a model. The measured value is a *reservation peak*, not a physical resident peak. One matmul has no token, model-fit CM, throughput, first-token time, useful-job count or A/B comparison. The 3 MiB structural scan and prior Linux IO no-gain results also remain separate.

A separate local process run sampled the debug probe's Windows working set about every 10 ms and read the OS-reported `PeakWorkingSet64`. Under the 64 MiB setting, the 910,336-byte reservation accompanied a **29,507,584-byte process peak**. Under the rejected 0.5 MiB setting, the process still peaked at **29,499,392 bytes** before exiting 1. These are single-run process measurements, not repeatable performance statistics or a process-tree/DRAM enforcement test. They demonstrate that the advertised probe budget is **not** a physical process-memory ceiling: runtime and GGUF index allocations occur outside its leases, including before weight admission. See [raw working-set record](evidence/2026-09-24-decoder/tensor-probe-working-set.json).

## Final Windows validation

After the source changes, `cargo build --locked --workspace --jobs 2`, `cargo test --locked --workspace --jobs 2` (17 passed, one network test ignored), `cargo fmt --all --check`, strict workspace Clippy, and `scripts/product-smoke.ps1` passed. The opt-in `tensor-probe` test target passed 3 tests, and strict feature Clippy passed. The ignored 432 MB network test was run separately and passed; it was not part of the default 17. The `gguf` feature still emits its deliberate compile error. `git diff --check` passed.

A fresh Windows **debug preview**, SHA-256 `F98345E8372A4D370FDF9D041332F730D347D56BBF9B2AFECAF23C313D8EC845`, was built after updating its user guide. It was extracted locally; all five manifest entries matched their sizes and hashes, the archive had `Rend.exe` and `rend-cli.exe` without a colliding `rend.exe`, and its CLI returned VRAM `UNSUPPORTED` with exit 0. This is local package inspection, not a release-profile or clean-host install. No model or engine was bundled.

No `llama-cli` was found on this host's PATH or in the local sidecar, and `REND_LLAMA_CLI` is unset. The GUI download → external-engine chat → Proof journey therefore has no verified local engine result in this milestone; the source-only controls and the separate tensor probe cannot substitute for it.

## Gate disposition

- **Implemented source:** pinned streamed GUI download and optional one-tensor admission/compute probe.
- **Compiled and locally tested:** Windows workspace plus feature tests and strict Clippy; see retained logs. The Q4_0 tensor computed, and the low-budget and Q3 cases failed as described. A debug preview was built and inspected locally.
- **Locally measured:** elapsed single-operation time, Rend reservations and a separate one-run Windows process working set; no enforced whole-process limit or inference performance measured.
- **Release verified:** no. The next gate is a bounded layer-forward and token path with KV, measured full worker memory and cancellation, followed by matched baseline/Rend A/B on an 8–16 GiB host. The existing `gguf` label, live Proof and release checklist remain blocked.
