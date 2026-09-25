# Windows workspace verification — 2026-09-23

The founder's original prompt and expanded runtime blueprint are unchanged. This milestone removes the Windows build/toolchain blocker; it does not complete Rend's live capacity or release gates.

## Source and machine

- Base commit: `bc1a1dfd2b1e334c9a49bbd25088a204f60fb88a`; verification includes the uncommitted changes in this milestone. [Source hashes](evidence/2026-09-23-windows/source-hashes.json) identify the tested Rust, manifests, lockfile and scripts.
- Windows 11 Pro 10.0.22621, Intel Core i5-7300U, 8,260,824 KiB visible RAM (about 7.88 GiB), Intel HD Graphics 620. Adapter presence is not live VRAM evidence.
- Installed Rust/Cargo 1.98.1, rustfmt, Clippy and Visual Studio 2022 C++ Build Tools. Target: `x86_64-pc-windows-msvc`; eframe 0.36.2. Cargo.lock now records resolved dependencies.
- Used two build jobs after the initial build; `CARGO_INCREMENTAL=0` avoids observed Windows access-denied warnings while finalizing incremental caches. These warnings were not compilation failures. Cargo's bin directory was added only to command-session PATH, not global PATH.

## Evidence ledger

| Requirement | State | Evidence and limits |
| --- | --- | --- |
| Full workspace including desktop | **Compiled** | `cargo build --locked --workspace --jobs 2`; [native smoke log](evidence/2026-09-23-windows/windows-smoke.log) includes the final build |
| Full test suite | **Locally tested** | 15 passed: 10 core, 2 CLI, 3 desktop; same log. Platform-gated Linux tests were not run on Windows |
| Strict lint and formatting | **Locally tested** | `cargo clippy --locked --workspace --all-targets --jobs 2 -- -D warnings` and `cargo fmt --all --check`; [Clippy log](evidence/2026-09-23-windows/workspace-clippy.log) |
| Native and original shell smoke | **Locally tested** | PowerShell script and Git Bash `scripts/product-smoke.sh` pass; [shell log](evidence/2026-09-23-windows/shell-smoke.log). Git Bash is not a Linux build |
| Structural DRAM Proof | **Locally measured structural check** | 3 MiB fixture, 1 MiB owned buffer, CM 3.0, WAI null. Not process RSS, live model fit or acceleration |
| Unsupported VRAM | **Locally tested** | Exit 0, UNSUPPORTED, null CM; [extracted CLI output](evidence/2026-09-23-windows/packaged-proof.json) |
| Fail-closed GGUF feature | **Locally tested** | `cargo check --locked -p rend-core --features gguf` fails with the intended explicit not-implemented error; [guard log](evidence/2026-09-23-windows/gguf-guard.log). Do not run all-features and mistake this intentional gate for decoder support |
| GUI states | **Headless tests only** | Five views render empty states without starting work; missing model blocks chat; unavailable VRAM never becomes GREEN. No visual/keyboard/novice validation |
| Windows debug preview zip | **Built and locally exercised** | `scripts/pack-windows.ps1 -Profile debug`; 10,844,066 bytes. Names inspected, five file hashes verified after extraction; [package log](evidence/2026-09-23-windows/windows-package.log) |
| Extracted GUI startup | **Locally exercised** | A responsive window titled Rend, nonzero window handle, successful close and exit 0; [process evidence](evidence/2026-09-23-windows/package-validation.json). No screenshot or full user journey; not a clean host |
| Installable full product | **Not release verified** | No trusted bundled engine, integrated decode, signed entitlement, clean-host or Linux package result |

Local archive: `dist/Rend-windows-debug-preview.zip` (ignored build artifact), SHA-256 `3822E74CA2C7F107BE82E3AECB00983D109DE60FBBC8E2F676088E0137ECC384`. It contains `Rend.exe`, `rend-cli.exe`, `LICENSE`, `START_HERE.txt`, `sidecar/README.txt` and `SHA256.json`; no engine or model weights. The manifest records integrity of this local build, not an issuer signature or external provenance.

## Defects corrected and negative results retained

The old Cargo binary names collided on Windows even before packaging. The GUI's internal name is now `rend-desktop`; package names and Linux CLI `rend` are preserved. The shell zip guard previously rejected the required `Rend.exe` itself; it now checks the actual archive entries and creates a fresh archive. A native PowerShell packaging path avoids assuming GNU cross-compilers or external zip utilities on Windows. Shell files use LF through `.gitattributes`.

Strict Clippy exposed two pre-existing style issues in KV spill/Boost code and one test initialization issue; these were fixed without changing material policy. The first new headless GUI test failed because egui texture deltas were dropped without a renderer; the harness now explicitly clears them. The native smoke initially retained the expected negative comparison's exit code after printing PASS; it now returns success only after all assertions. Final reruns pass; earlier failures are not product-gain evidence.

Historical Linux IO misses remain unchanged in [BENCHMARKS.md](BENCHMARKS.md). This Windows run performed no model decoding, IO A/B, thermal/game experiment or GPU residency measurement.

## Next gates, in order

1. Replace the external CLI-only AI path with a decoder integration that obeys actual SCF weight/KV admissions, exposes cancellation and per-material telemetry, and counts the entire worker's memory. A sidecar invocation or structural scan cannot satisfy this gate.
2. Run a matched naive/SCF real-model workload under the same enforced ceiling with provenance, output validation, process memory and latency. Keep GGUF labeling and `--compare` blocked until this works.
3. Finish verified model/engine setup, streaming cancellation and the guided novice journey; test visually and with novices on clean Linux and Windows hosts.
4. Build and exercise release-profile Windows and genuine GGUF Linux packages, implement issuer-verified offline licensing, then run target-PC IO studies and real GPU soak. The consumer/runtime expansion remains part of the target and must retain its separate diagnosis, A/B and stop gates.
