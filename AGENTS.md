# Rend repository instructions

**2026-09-27 founder update:** the product spans PCs of any memory size, Linux, Windows, macOS, workstations, racks and data centers. Read `docs/PLATFORM_SCOPE_2026.md` before planning. Its scope supersedes the 8–16 GiB and Mac-deferred audience/platform limits below. Preserve the local-first SCF and evidence rules; do not mark a platform or scale tier shipped because a design document or video exists.

Read `docs/FOUNDER_MASTER_PROMPT.md`, `docs/PRODUCT_CONTRACT.md` and `docs/REND_RUNTIME_BLUEPRINT.md` before planning or editing. The first preserves the founder's original greenfield specification; the second records its technical contracts, acceptance tests, current evidence and unfinished work; the third records the founder's newer expansion across consumer comfort, CPU/runtime/scheduler/thermal behavior, workstation scale and AI labs. Read `docs/BEGINNER_UX.md`, `docs/RELEASE_CHECKLIST.md` and `docs/BENCHMARKS.md` next. The current implementation is a preview, **not** the target product. Do not infer product scope from what happens to be implemented.

The assignment is to build a local semantic residency / scale-in platform for Linux and Windows PCs with 8–16 GiB RAM. Deliver class-aware residency for weights, experts, KV, activations, optimizer and heap under hard, separate DRAM/VRAM ceilings; real out-of-core inference and honest live Proof; useful IO acceleration where measured; a polished five-view desktop app; offline signed licensing; and verified installable packages. It must not end as a file scanner, page-cache wrapper, or llama.cpp chat skin. It must not promise universal RAM expansion, FLOPS parity with accelerators, or SaaS.

The GUI must guide beginners **step by step** from first launch through model setup, local engine/chat and understandable Proof. Explain jargon in plain language and move advanced controls into optional details. Design normal, loading, unsupported, failure and no-gain states for every view; keyboard accessibility and clean-host usability matter. Follow `docs/BEGINNER_UX.md` and test the whole journey with nontechnical users. Do not confuse a source-only onboarding screen with validated beginner UX.

For a game, editing task or hot laptop, diagnose the actual bottleneck before applying a policy. Separate cold-load time, frame pacing, CPU scheduling, memory capacity, temperature and battery outcomes. Use read-only observation, opt-in launch assistance and deep cooperative runtime integration as different levels of control. Do not promise generic game FPS or cooler hardware without end-to-end target-PC A/B. Keep this expansion tied to SCF and complete the original live-AI release gates first; `docs/REND_RUNTIME_BLUEPRINT.md` specifies the experiments and stopping rules.

Work in the ordered stages in `docs/PRODUCT_CONTRACT.md`. Make the next stage real and reviewable, run its tests, update the evidence ledger and checklist, and continue. Do not mark a future stub, a source-only UI, a structural scan, a script that has not produced an artifact, or an unverified entitlement as shipped. Preserve negative results. Require real hardware for live GPU claims; an unsupported VRAM proof must exit successfully without claiming GREEN. On a machine without GPU or Windows, finish independent stages and record the specific hardware gate.

Keep the Linux executable `rend`. In a Windows package, use `Rend.exe` for the GUI and `rend-cli.exe` for the CLI. Never put `rend.exe` beside `Rend.exe` on a case-insensitive filesystem. Refuse a `gguf` label until the packaged decoder really runs. Models are fetched on demand, with provenance and integrity verification before release.

At every milestone distinguish **implemented source**, **compiled**, **locally measured**, and **release verified**. A 3 MiB file scanned through a 1 MiB buffer has a structural CM of 3; this does not mean a 3 MiB model can decode under 1 MiB of RAM or that compute has tripled. Current IO results on the build VM show no reliable gain. See `docs/BENCHMARKS.md`.

## Cursor Cloud specific instructions

The default Cloud Agent image includes Rust 1.83. `rend-app` requires Rust 1.95 or newer (`crates/rend-app/Cargo.toml`). Environment install selects the current stable toolchain and the Linux desktop packages from `.github/workflows/platform-ci.yml`, plus `libxkbcommon-x11-dev`, which the egui window loads at runtime.

From `/workspace`:

- `cargo fmt --all --check`
- `cargo clippy --locked --workspace --all-targets -- -D warnings`
- `cargo test --workspace --locked`
- `bash scripts/product-smoke.sh` — structural DRAM fixture reports GREEN; on a machine without a GPU, VRAM reports UNSUPPORTED and the command exits 0

Launch the desktop binary `target/debug/rend-desktop` with `LIBGL_ALWAYS_SOFTWARE=1` when the VM has no GPU. There is no boot-time service. Proof, chat, and the five views run on demand.
