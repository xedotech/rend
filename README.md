# Rend

**The target product is a semantic residency / scale-in platform from personal PCs through workstations, racks and data centers.** The 8–16 GiB PC is one validation target, not a product limit. Rend must run cooperating workloads under declared, material-aware DRAM/VRAM ceilings, improve useful capacity and comfort when measured, and prove results per memory plane. The intended result includes real out-of-core GGUF inference, live expert/KV decisions, honest IO optimization, desktop apps for Windows, Linux and macOS, and later operator-grade multi-job and multi-node control. Its founder's goal is more ambitious than what happens to be in this repository today. The [platform scope and evidence gates](docs/PLATFORM_SCOPE_2026.md) distinguish these tiers.

The founder has expanded that goal: an ordinary user with a lagging laptop should get a guided diagnosis and a **measured, task-specific** improvement where possible, while the strategic focus remains workstation and AI-lab scale. That includes CPU contention, runtime scheduling, storage, GPU pressure and thermal behavior, with no universal speed/temperature guarantee. The [runtime blueprint](docs/REND_RUNTIME_BLUEPRINT.md) defines these mechanisms, boundaries, experiments and priority relative to the original SCF work.

**Coding agents: read [AGENTS.md](AGENTS.md), the [founder's original master prompt](docs/FOUNDER_MASTER_PROMPT.md), the [full product contract](docs/PRODUCT_CONTRACT.md) and the [runtime blueprint](docs/REND_RUNTIME_BLUEPRINT.md) before implementing anything.** The [beginner UX contract](docs/BEGINNER_UX.md) adds the founder's requirement for a guided, easy-to-use path from first run through a useful result. [Release checklist](docs/RELEASE_CHECKLIST.md) tracks what remains; [benchmark ledger](docs/BENCHMARKS.md) contains actual measurements. Do **not** redefine Rend as a file scanner, prefetch wrapper or llama.cpp chat UI because those are the pieces currently present.

This tree is **an early prototype, not a shippable accelerator**. It measures an explicit worker-owned memory window and offers Linux advisory IO warming. It does not increase physical RAM, establish inference acceleration, or include a GPU backend. In this build environment, GenPerf and Silent Boost produced no reliable IO gain. A structural CM from a file scan cannot justify the canonical “roughly double effective compute scale” ambition.

The first Observe-layer slice is in: `rend diagnose` (CLI) and the app's **This PC** view run a read-only hardware/OS scan and report likely bottlenecks. It is implemented and locally measured on Windows only, changes nothing, and makes no performance claim; Linux and macOS return an explicit basics-only report. See [the scan evidence](docs/evidence/2026-10-04-diagnose-windows/README.md).

## Build (GUI requires Rust 1.95+ and Node 20+; core/CLI require 1.91+)

The desktop app is Tauri 2 with a React interface in `crates/rend-app/ui`. Its binary embeds the built interface, so build that first:

```sh
npm ci --prefix crates/rend-app/ui
npm run build --prefix crates/rend-app/ui
cargo test --workspace
cargo run -p rend-cli -- proof capacity --plane both --input /path/to/local.gguf --budget-gib 0.0625 --json
cargo run -p rend-cli -- ai --model /path/to/local.gguf --prompt 'Hello' --stream
cargo run -p rend-app
./scripts/product-smoke.sh
```

To work on the interface with live reload, run `npm run dev --prefix crates/rend-app/ui` and `cargo run -p rend-app --no-default-features`. The dev server alone (http://localhost:5173) runs on sample data in any browser; add `?fresh` for a first-run profile. Linux builds need WebKitGTK 4.1 (`libwebkit2gtk-4.1-dev`); Windows needs the WebView2 runtime, which Windows 11 includes.

`bash scripts/build-installer.sh` builds this platform's installer into `dist/installers`: an NSIS `Rend_<version>_x64-setup.exe` on Windows (per-user, no admin), a `.deb` and `.AppImage` on Linux, and a `.dmg` plus a zipped `Rend.app` on macOS. Each bundles `rend-cli` beside the app so Proof can find it after installation. CI builds all three; it installs, launches and removes the Windows setup on a hosted runner and the `.deb` in a clean Ubuntu 24.04 container, launches the macOS app and verifies the `.dmg`, and uploads every installer as an artifact. The AppImage is built but not yet exercised. The installers are **unsigned previews**: Windows SmartScreen and macOS Gatekeeper will warn until they are code-signed.

On Windows, Settings can fetch a pinned llama.cpp CPU engine on demand; the GUI's curated Qwen GGUF download is pinned to a publisher revision. Both full downloads check size and SHA-256 before use. A compatible manual `llama-completion.exe` or `llama-cli.exe` can also be supplied in `sidecar/`, or selected with `REND_LLAMA_CLI`. Manually selected GGUF files receive only a preliminary header check. These checks do not authenticate a signed publisher. Once a model and engine are local, preview chat and file-window Proof can run without a cloud call. Chat invokes an external engine and **does not** yet route tensor residency through SCF. A [local Windows engine test](docs/WINDOWS_ENGINE_VERIFICATION.md) produced a real answer. An optional [raw-text decoder experiment](docs/TEXT_PROBE_VERIFICATION.md) now pins the official tokenizer and streams two decoded tokens through Rend-owned windowed weights and retained KV. It matches the pinned engine for raw `!` but **diverges for `Hello`** and exceeds its owner setting in measured process working set. It remains outside the packaged CLI and is not a release decoder or model-fit result.

`proof capacity` without `--input` returns UNSUPPORTED. With a file it reports `CM = scanned file bytes / peak Rend-owned window bytes`, labeled *file-window structural scan*. The process RSS, OS page cache, throughput, simultaneous useful jobs and true model fit remain unmeasured. WAI is null until a workload supplies work units, elapsed time and concurrency. VRAM is UNSUPPORTED, exit 0. Expert directory Proof measures a structural hot set, not live MoE decode.

`FEATURES=gguf` package builds fail closed until the in-process backend is real. Windows debug and release-profile **preview** zips have been built and locally exercised; Linux packages and clean-host release validation remain open. The Windows engine is verified and fetched on demand, not bundled. License import stores an envelope but is **unverified** and confers no paid entitlement. Review [RELEASE_CHECKLIST](docs/RELEASE_CHECKLIST.md) before any external distribution.

## Source layout

- `rend-core`: atomic budget, file and expert windows, KV spill, pacing, Proof, Linux advisory Boost and GenPerf.
- `rend-cli`: explicit commands and guarded claims.
- `rend-app`: Tauri desktop app with a React interface (`ui/`): a sidebar of chats, a composer-first Chat with a live memory panel, live Proof under a memory limit, Models, Launch an app (GenPerf), Settings and a Ctrl/⌘ K command palette. The Rust side (`src/commands.rs`) owns all state and work; the interface only renders it. Set `REND_STATE_FILE` to keep a test or portable profile's saved state separate.
- `scripts`: source smoke, independent reader A/B and guarded packages.

The full Windows workspace builds with Rust 1.98.1/MSVC and has passed default tests, strict Clippy and formatting; the current change's final gate is tracked in the [release checklist](docs/RELEASE_CHECKLIST.md). A pinned engine, curated Qwen Q3 model and preview chat produced a real local answer; the engine's separate process reached 613,883,904 bytes peak working set in one sampled run. This is not an enforced memory ceiling. The optional token-ID probe reserved 661,432 owned bytes but its process reached 5,173,248 bytes peak working set in a separate sampled run. The newer tokenizer-driven raw-text probe reserved 7,693,077 owned bytes under a 64 MiB setting while its process peaked at 72,130,560 bytes. The visible guide, Settings, Models and Proof were inspected earlier, and the release-profile preview GUI opened from an extracted zip on this Windows host. See the [Windows engine ledger](docs/WINDOWS_ENGINE_VERIFICATION.md), [Windows baseline](docs/WINDOWS_BUILD_VERIFICATION.md) and [raw-text ledger](docs/TEXT_PROBE_VERIFICATION.md). No model-fit, CAD/photo, thermal, gaming or GPU capacity claim has been validated.

On Windows PowerShell, add the installed Cargo bin directory to PATH for the session, then run `./scripts/product-smoke.ps1`. PowerShell 7 can build a local preview with `./scripts/pack-windows.ps1 -Profile release` (or `debug`). The release-profile preview zip was extracted and hash-checked on this build PC; it has not passed clean-host release verification. Cargo builds the GUI as `rend-desktop.exe` to avoid colliding with the CLI; packaging names them `Rend.exe` and `rend-cli.exe`. Linux packages retain `rend` for the CLI.
