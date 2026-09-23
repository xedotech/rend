# Rend

Rend is a greenfield semantic residency prototype for constrained PCs. This tree is **not a shippable accelerator**. It measures an explicit worker-owned memory window and offers Linux advisory IO warming. It does not increase physical RAM, establish inference acceleration, or include a GPU backend.

## Build (GUI requires Rust 1.95+; core/CLI require 1.91+)

```sh
cargo test --workspace
cargo run -p rend-cli -- proof capacity --plane both --input /path/to/local.gguf --budget-gib 0.0625 --json
cargo run -p rend-cli -- ai --model /path/to/local.gguf --prompt 'Hello' --stream
cargo run -p rend-app
./scripts/product-smoke.sh
```

For chat, install a compatible `llama-cli` and set `REND_LLAMA_CLI`; Windows may put `llama-cli.exe` in `sidecar/`. The GUI can download a small publisher GGUF when online. The CLI and app check the fixed GGUF header before launching the engine; this is not model authentication or full tensor validation. Once a model and engine are local, chat and the file-window Proof can run without a cloud call. Chat currently invokes an external engine and **does not** yet route tensor residency through SCF.

`proof capacity` without `--input` returns UNSUPPORTED. With a file it reports `CM = scanned file bytes / peak Rend-owned window bytes`, labeled *file-window structural scan*. The process RSS, OS page cache, throughput, simultaneous useful jobs and true model fit remain unmeasured. WAI is null until a workload supplies work units, elapsed time and concurrency. VRAM is UNSUPPORTED, exit 0. Expert directory Proof measures a structural hot set, not live MoE decode.

`FEATURES=gguf` package builds fail closed until the in-process backend is real. The lean AppImage/deb path and Windows zip script are unrun. License import stores an envelope but is **unverified** and confers no paid entitlement. Review [RELEASE_CHECKLIST](docs/RELEASE_CHECKLIST.md) before any external distribution.

## Source layout

- `rend-core`: atomic budget, file and expert windows, KV spill, pacing, Proof, Linux advisory Boost and GenPerf.
- `rend-cli`: explicit commands and guarded claims.
- `rend-app`: five-view egui desktop source with local model download, engine streaming, Proof and settings.
- `scripts`: source smoke, independent reader A/B and guarded packages.

The repository was created locally from the current specification. Rust 1.91 was installed during verification. The dependency-free core and CLI pass unit tests and `scripts/core-smoke.py`; the GUI still cannot be compiled here: eframe 0.36.2 requires Rust 1.95 and the crate registry is unreachable. No model-fit, CAD/photo or GPU claim has been validated.
