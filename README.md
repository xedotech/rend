# Rend

Rend is a greenfield semantic residency prototype for constrained PCs. This tree is **not a shippable accelerator**. It measures an explicit worker-owned memory window and offers Linux advisory IO warming. It does not increase physical RAM, establish inference acceleration, or include a GPU backend.

## Build (requires Rust 1.95+)

```sh
cargo test --workspace
cargo run -p rend-cli -- proof capacity --plane both --input /path/to/local.gguf --budget-gib 0.0625 --json
cargo run -p rend-cli -- ai --model /path/to/local.gguf --prompt 'Hello' --stream
cargo run -p rend-app
./scripts/product-smoke.sh
```

For chat, install a compatible `llama-cli` and set `REND_LLAMA_CLI`; Windows may put `llama-cli.exe` in `sidecar/`. The GUI can download a small publisher GGUF when online. Once a model and engine are local, chat and the file-window Proof can run without a cloud call. Chat currently invokes an external engine and **does not** yet route tensor residency through SCF.

`proof capacity` without `--input` returns UNSUPPORTED. With a file it reports `CM = scanned file bytes / peak Rend-owned window bytes`, labeled *file-window structural scan*. The process RSS, OS page cache, throughput, simultaneous useful jobs and true model fit remain unmeasured. WAI is null until a workload supplies work units, elapsed time and concurrency. VRAM is UNSUPPORTED, exit 0. Expert directory Proof measures a structural hot set, not live MoE decode.

`FEATURES=gguf` package builds fail closed until the in-process backend is real. The lean AppImage/deb path and Windows zip script are unrun. License import stores an envelope but is **unverified** and confers no paid entitlement. Review [RELEASE_CHECKLIST](docs/RELEASE_CHECKLIST.md) before any external distribution.

## Source layout

- `rend-core`: atomic budget, file and expert windows, KV spill, pacing, Proof, Linux advisory Boost and GenPerf.
- `rend-cli`: explicit commands and guarded claims.
- `rend-app`: five-view egui desktop source with local model download, engine streaming, Proof and settings.
- `scripts`: source smoke, independent reader A/B and guarded packages.

The repository was created locally from the current specification. The working environment had no Rust/Cargo or reachable package registry, so compilation and performance tests are **not** reported as passed.
