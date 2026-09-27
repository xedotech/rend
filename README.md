# Rend

**The target product is a semantic residency / scale-in platform for Linux, Windows and macOS: from 8–16 GiB PCs through workstations to rack and data-center nodes.** It must run real local workloads under a hard, material-aware DRAM/VRAM ceiling, improve useful capacity and comfort when measured, and prove results per memory plane. The intended result includes real out-of-core GGUF inference, live expert/KV decisions, honest IO optimization, a five-view desktop app, and installable Linux/Windows builds. Its founder's goal is more ambitious than what happens to be in this repository today.

The founder has expanded that goal: an ordinary user with a lagging laptop should get a guided diagnosis and a **measured, task-specific** improvement where possible, while the strategic focus remains workstation and AI-lab scale. That includes CPU contention, runtime scheduling, storage, GPU pressure and thermal behavior, with no universal speed/temperature guarantee. The [runtime blueprint](docs/REND_RUNTIME_BLUEPRINT.md) defines these mechanisms, boundaries, experiments and priority relative to the original SCF work.

**Coding agents: read [AGENTS.md](AGENTS.md), the [founder's original master prompt](docs/FOUNDER_MASTER_PROMPT.md), the [full product contract](docs/PRODUCT_CONTRACT.md) and the [runtime blueprint](docs/REND_RUNTIME_BLUEPRINT.md) before implementing anything.** The [beginner UX contract](docs/BEGINNER_UX.md) adds the founder's requirement for a guided, easy-to-use path from first run through a useful result. [Release checklist](docs/RELEASE_CHECKLIST.md) tracks what remains; [benchmark ledger](docs/BENCHMARKS.md) contains actual measurements. Do **not** redefine Rend as a file scanner, prefetch wrapper or llama.cpp chat UI because those are the pieces currently present.

This tree is **an early prototype, not a shippable accelerator**. It measures an explicit worker-owned memory window and offers Linux advisory IO warming. It does not increase physical RAM, establish inference acceleration, or include a GPU backend. In this build environment, GenPerf and Silent Boost produced no reliable IO gain. A structural CM from a file scan cannot justify the canonical “roughly double effective compute scale” ambition.

## New in the 2026-09-27 reconstruction

- **Hard ceilings on every OS** (`rend_core::ceiling`): Linux cgroup v2/v1 (resident memory **including page cache**) or `RLIMIT_DATA`; Windows Job Object commit cap; macOS is measure-only. On Linux, the Rend decoder produced output identical to llama.cpp under a **16 MiB** cold-cache kernel cap. llama.cpp needed **256 MiB** and failed at 128 MiB or below. llama.cpp is about 4× faster when memory is plentiful. See [Linux ceiling A/B](docs/LINUX_CEILING_VERIFICATION.md).
- **Racks and data centers:** `rend serve` (a node with calibrated per-job memory envelopes, a bounded queue, explicit rejections, an OpenAI-compatible API, Prometheus metrics and a web console) and `rend fleet` (headroom-aware routing and failover across nodes that join or are pinned). Three kernel-capped nodes on one VM showed live Proof **GREEN, CM 6.4**, and rejected overload explicitly. See [scale-out](docs/SCALE_OUT.md). There is no multi-host evidence yet.
- `rend doctor` reports OS, memory tier (edge / workstation / server) and the hard-ceiling mechanism this host provides.
- **Redesigned desktop app** with seven views, a guided three-step journey, chat and live Proof under a real OS memory limit, a Scale-out view, and dark and light themes. See [desktop app](docs/DESKTOP_APP.md).
- **Packages and CI for all three OSes:** Linux tar.gz, .deb and AppImage; a universal macOS .app/.dmg; the Windows zip. All are built and smoke-tested on GitHub Actions runners.

![Rend desktop: live Proof](docs/screenshots/app-proof-done.png)

## Build (GUI requires Rust 1.95+; core/CLI require 1.91+)

```sh
cargo test --workspace
cargo run -p rend-cli -- proof capacity --plane both --input /path/to/local.gguf --budget-gib 0.0625 --json
cargo run -p rend-cli -- ai --model /path/to/local.gguf --prompt 'Hello' --stream
cargo run -p rend-cli -- ai --engine rend --model /path/to/qwen2.5.gguf --prompt 'Hello'
cargo run -p rend-cli -- serve --model /path/to/qwen2.5.gguf --cap-mib 64   # node + console on :8710
cargo run -p rend-cli -- fleet --node http://127.0.0.1:8710                # fleet + console on :8700
cargo run -p rend-cli -- doctor
cargo run -p rend-app
./scripts/product-smoke.sh
```

On Windows, Settings can fetch a pinned llama.cpp CPU engine on demand; the GUI's curated Qwen GGUF download is pinned to a publisher revision. Both full downloads check size and SHA-256 before use. A compatible manual `llama-completion.exe` or `llama-cli.exe` can also be supplied in `sidecar/`, or selected with `REND_LLAMA_CLI`. Manually selected GGUF files receive only a preliminary header check. These checks do not authenticate a signed publisher. Once a model and engine are local, preview chat and file-window Proof can run without a cloud call. Chat invokes an external engine and **does not** yet route tensor residency through SCF. A [local Windows engine test](docs/WINDOWS_ENGINE_VERIFICATION.md) produced a real answer. An optional [raw-text decoder experiment](docs/TEXT_PROBE_VERIFICATION.md) now pins the official tokenizer and streams two decoded tokens through Rend-owned windowed weights and retained KV. It matches the pinned engine for raw `!` but **diverges for `Hello`** and exceeds its owner setting in measured process working set. It remains outside the packaged CLI and is not a release decoder or model-fit result.

`proof capacity` without `--input` returns UNSUPPORTED. With a file it reports `CM = scanned file bytes / peak Rend-owned window bytes`, labeled *file-window structural scan*. The process RSS, OS page cache, throughput, simultaneous useful jobs and true model fit remain unmeasured. WAI is null until a workload supplies work units, elapsed time and concurrency. VRAM is UNSUPPORTED, exit 0. Expert directory Proof measures a structural hot set, not live MoE decode.

`FEATURES=gguf` package builds fail closed until the in-process backend is real. Windows debug and release-profile **preview** zips have been built and locally exercised; Linux packages and clean-host release validation remain open. The Windows engine is verified and fetched on demand, not bundled. License import stores an envelope but is **unverified** and confers no paid entitlement. Review [RELEASE_CHECKLIST](docs/RELEASE_CHECKLIST.md) before any external distribution.

## Source layout

- `rend-core`: atomic budget, kernel ceilings (`ceiling`), host memory and tiers (`sysmem`), file and expert windows, KV spill, GGUF index, BPE tokenizer and row-window Qwen2 decoder, pacing, Proof, Linux advisory Boost and GenPerf.
- `rend-serve`: node server, fleet coordinator, HTTP/SSE, Prometheus metrics and the embedded web console.
- `rend-cli`: explicit commands and guarded claims.
- `rend-app`: five-view egui desktop source with local model download, engine streaming, Proof and settings.
- `scripts`: source smoke, independent reader A/B and guarded packages.

The full Windows workspace builds with Rust 1.98.1/MSVC and has passed default tests, strict Clippy and formatting; the current change's final gate is tracked in the [release checklist](docs/RELEASE_CHECKLIST.md). A pinned engine, curated Qwen Q3 model and preview chat produced a real local answer; the engine's separate process reached 613,883,904 bytes peak working set in one sampled run. This is not an enforced memory ceiling. The optional token-ID probe reserved 661,432 owned bytes but its process reached 5,173,248 bytes peak working set in a separate sampled run. The newer tokenizer-driven raw-text probe reserved 7,693,077 owned bytes under a 64 MiB setting while its process peaked at 72,130,560 bytes. The visible guide, Settings, Models and Proof were inspected earlier, and the release-profile preview GUI opened from an extracted zip on this Windows host. See the [Windows engine ledger](docs/WINDOWS_ENGINE_VERIFICATION.md), [Windows baseline](docs/WINDOWS_BUILD_VERIFICATION.md) and [raw-text ledger](docs/TEXT_PROBE_VERIFICATION.md). No model-fit, CAD/photo, thermal, gaming or GPU capacity claim has been validated.

On Windows PowerShell, add the installed Cargo bin directory to PATH for the session, then run `./scripts/product-smoke.ps1`. PowerShell 7 can build a local preview with `./scripts/pack-windows.ps1 -Profile release` (or `debug`). The release-profile preview zip was extracted and hash-checked on this build PC; it has not passed clean-host release verification. Cargo builds the GUI as `rend-desktop.exe` to avoid colliding with the CLI; packaging names them `Rend.exe` and `rend-cli.exe`. Linux packages retain `rend` for the CLI.
