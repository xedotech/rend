# Rend product contract and technical handoff

**Current platform scope:** the founder expanded Rend on 2026-09-27 to PCs of any memory size, Linux, Windows, macOS, workstations, racks and data centers. See [PLATFORM_SCOPE_2026.md](PLATFORM_SCOPE_2026.md). That update supersedes the narrower audience and Mac-deferred sequencing below; this document's SCF, evidence and honesty requirements still apply.

**Source of intent:** the founder's greenfield “MASTER BUILD PROMPT — Rend (Rebuild From Scratch).” The original text is preserved in [FOUNDER_MASTER_PROMPT.md](FOUNDER_MASTER_PROMPT.md). This document turns it into a technical implementation and evidence contract for coding agents opening the repository without the chat. The source tree represents work in progress; an implemented stub never narrows the founder's specification. If a future founder instruction changes scope, follow that instruction and update this file and the release checklist. The earlier Origin-repository suggestion was superseded by the explicit greenfield instruction; this is a new local git repository.

**Later founder expansion:** [REND_RUNTIME_BLUEPRINT.md](REND_RUNTIME_BLUEPRINT.md) extends the scope to beginner-friendly diagnosis and measured task-specific comfort for everyday 8–16 GiB PCs, including editing, game loading/frame pacing and thermal behavior, while keeping workstation and AI-lab scale as the strategic aim. It adds CPU/runtime/scheduler/IO policy under honest control boundaries. Preserve the original SCF work as the core differentiator and test each new claim independently.

## 1. The intended end state

Rend is a **semantic residency / scale-in platform** for PCs with roughly 8–16 GiB RAM, often integrated graphics. It is meant to let users complete more useful local AI and IO-heavy work **under an enforced memory ceiling on the same PC**, without cloud migration or a hardware refresh. “Keep the PC. Scale the software.” It is more ambitious than a chat app, a generic DRAM↔NVMe pager, a ramdisk, or a prefetch launcher. The product must make material-specific placement decisions during real workloads, run them, measure the resource cost and experience, and emit reproducible per-plane Proof.

Canonical ad line from the founder: “Running out of compute? RAM prices are high. What if you could roughly double your effective compute scale without changing your hardware and without cloud migration? That’s why we built Rend.” This is **ambition**, not a benchmark claim until matched workloads demonstrate it. Claim comfort and capacity under a hard ceiling, never wafer FLOPS. Intended business model: open core with an **offline, locally verified design-partner entitlement**, not cloud accounts or SaaS seats. Linux and Windows first; Mac later.

The founder rejected StreamMem, SoftCXL, CoolScheduler as a standalone product, generic tiering, Recipe Memory, EarthCUDA, Fidelity Kernel, storage-native packs, One World State, Result Search, Intent Grid, Telos, CommitRuntime, LeakBudget, DocGate, WarrantPlane, and RAM SaaS dashboards. Keep CoolScheduler, GenPerf and Silent Boost as parts of the overall product, not substitutes for live semantic residency.

## 2. Semantic Capacity Fabric (SCF): operational contract

### Materials and distinct policies

| Material | Required live behavior | Evidence before a product claim |
| --- | --- | --- |
| Weights | Quant-aware, tensor-aware windows/mmap or comparable bounded loading; local disk-backed cold segments; enforce leases for resident host/device bytes | A decoder actually consumes windowed weights; full model file size, resident peak, page faults, first token and tokens/s recorded |
| Experts (MoE) | Route selected hot experts into a budgeted cache, evict or prefetch cold experts using live routing; limit hot-set and device placement | Compare real decode traces, admitted work and latency at equal model/quant/context/budget; directory iteration alone is structural |
| KV cache | Request-aware hot pin/QoS plus measured host/disk spill where feasible; bound total allocation | Valid decode across long requests, per-request footprint, spill bytes, latency and quality |
| Activations | Decide recompute vs store based on pressure, then perform chosen work | Actual recomputation/storage and measured memory/latency tradeoff |
| Optimizer | Future material; count or explicitly mark unsupported, never imply training optimizer residency | Live training integration when built |
| Heap | Count ordinary worker allocations honestly, including runtime and scratch where instrumentable | Separate reservation totals from process RSS and mapped/page-cache accounting |

Policies must interact under **one hard limit per plane**. `BudgetTracker` admits bytes atomically or fails, tracks current and peak by material, releases through owned leases and prevents overflows/concurrent oversubscription. A reservation is not physical usage evidence. Budget tensor buffers, metadata and KV; sample process peak RSS and OS memory pressure separately. For mmap, determine resident pages using platform mechanisms when possible and label uncertainty. Do not subtract external engine memory from the denominator while presenting a model-fit claim. Failed admissions must have an explicit spill/recompute/reject outcome and error reporting.

### Planes

1. **DRAM / Edge:** CPU and iGPU PCs, actual host RAM ceiling. This is the first shipped altitude.
2. **VRAM / workstation:** independent VRAM limit and peak; GPU allocations with host DRAM spill reported separately. A device heartbeat alone cannot make a proof GREEN.
3. **Lab / rack:** later localhost multi-job admission, then real cross-device MoE placement. No fake K8s scale or multi-tenant cloud service.

`MemoryPlane::Dram` and `MemoryPlane::Vram` may use the same admission abstraction, but their results, limits and peaks must never be merged into a single CM. Without a live GPU backend, `rend proof capacity --plane vram|both` emits UNSUPPORTED/SKIP for VRAM and exits zero.

### KPI and proof semantics

- **CM = effective_addressable_bytes / peak_resident_on_that_plane**. Define the effective address space, measure the peak for the same workload and plane, and expose both byte values. A structural 3 MiB file read through a 1 MiB buffer yields `CM=3.0`, method `file-window structural scan`; it is **not** a model-fit or compute multiplier. A live inference CM needs decoded work under the ceiling with all relevant resident allocations and external worker/process memory disclosed.
- **WAI** should identify useful work units (e.g. completed requests/tokens), elapsed seconds, mean useful concurrency and resident GiB. Existing candidate implementation: `(completed useful units / elapsed seconds) × mean active jobs / peak resident GiB`. Keep unit labels and methodology attached; output null when there is no measured useful work. Do not call it FLOPS or power efficiency without actual watts.
- Proof output should include status GREEN/YELLOW/RED/UNSUPPORTED, method `structural` or `live`, plane, ceiling, peak, effective bytes, CM, WAI with units or null, workload/model identity and hash, hardware/OS, quant/context, repeats, baseline, failures and caveats. Store evidence locally and export machine-readable JSON and a readable summary. In the UI show a history sparkline and the chosen MoE Default/Dense policy.
- Acceptance target: DRAM CM ≥2 on a constrained demo with a valid method; the historic ~5.15 is a **reverification target**, never a result of this repo. Structural fixture GREEN can test arithmetic, but cannot satisfy the live capacity claim. The historical MoE scenarios (CM ~1.7→6.5 with admits 0→2, and ~1.7→11+ with admits 0→3) are test scenarios to reproduce with named data, not verified outcomes or real jobs admitted today.

## 3. Real local AI and software accelerator

Provide a usable GGUF path: Linux in-process decoding behind `--features gguf` for the requested release artifact, and a real Windows sidecar engine until a supported native in-process path exists. **2026-10-04 status:** the Rend-owned windowed decoder (`--engine rend`) is that in-process path on Windows — Qwen2/Qwen3 GGUFs decode under a `BudgetTracker` owner budget with verified-identical greedy output vs llama.cpp at ~8–18% of its speed; it is not yet the full SCF material graph (no class-aware eviction, KV QoS tiers or MoE). External `llama-cli` can bootstrap a preview and provide a baseline, but **merely invoking it does not route tensors through SCF**. For a shipped capacity product integrate the decoder or a narrowly defined worker API that exposes and obeys material admissions, evictions, KV QoS and telemetry during decode. Never mark the GGUF feature or package as implemented because a sidecar can run. If a dependency/engine architecture must change to get real control, document the tradeoff and benchmark it.

Profiles: `laptop-8g` and `double-capacity`, quant guidance IQ2/Q2/Q3, mmap on where appropriate, mlock off by default, small context/batch, progressive tokens and CoolScheduler pacing informed by load/thermal/lag. Show measurable tokens/s, first-token latency, process peak DRAM, swap/page faults and quality constraints. A target of “~27B comfort on 8 GiB” remains a **research gate**: test actual licensed models, quant and prompts; start with 3B/7B on real 8–16 GiB PCs. Reject or clearly label an unusable outcome rather than hiding severe latency.

Proof Mode A/B must run a **matched naive baseline and Rend path** under the same declared budget, model/hash, quant, context, prompt, output length and hardware. A “naive FAIL / Rend OK” example counts only if naive genuinely fails under the same enforcement method and Rend completes useful output with recorded time and memory. Use isolated workers for RSS and failures where feasible; count sidecar memory. `--compare` must keep rejecting until this exists. `--stream` must actually stream useful tokens.

## 4. Product surfaces

**Desktop app** with industrial-premium dark visual design, polished enough to compare with local model runners, an honest first-run “Effective Capacity” explanation and five modes:

**Beginner-first UX is a release requirement, not surface decoration.** A person who does not know what GGUF, KV, CM or a sidecar means should be able to install Rend, understand what it can and cannot do, get/select a model, set up the local engine, chat, and interpret Proof through a guided path. Every mode must have clear next actions, helpful empty and error states, human-language summaries and optional technical detail. See [BEGINNER_UX.md](BEGINNER_UX.md) for the interaction contract and clean-host usability checks.

1. **Local AI / Chat:** actual streaming, model picker, profiles, temperature 0–1.5, ≤8 sessions, error/cancel handling, session persistence if included in the claimed UX, and live cost telemetry.
2. **Models:** disk scan and filter, curated publisher GGUF downloads with Get/Use/Delete/Open folder, progress, integrity/provenance validation, models downloaded on demand rather than bundled.
3. **Proof:** per-plane CM and WAI hero with method/limitations, MoE Default/Dense policies, history sparkline, copy Markdown, export JSON, DRAM and VRAM runs, baseline and raw evidence access.
4. **GenPerf:** launch CAD/Photo/Video/3D/Coding workloads **through Rend** with the same file/directory prefetch policy as CLI; default prefetched for the intended IO-heavy categories and measurable OFF/ON. Never claim CAD viewport FPS from a file proxy.
5. **Settings:** engine setup/download with provenance on Windows, default-OFF Silent OS Boost with opt-in watch paths and benchmark/status, temperature, optional minimize behavior and local license import/status.

**CLI** names and required contract: `rend proof capacity --plane dram|vram|both [--budget-gib N]`, `rend ai --model PATH.gguf --profile laptop-8g|double-capacity [--stream] [--compare]`, `rend perf-launch --cmd ... [--prefetch] [--prefetch-dir DIR]` or safe `-- PROGRAM [ARGS...]`, `rend silent-boost start|stop|status|bench [--photo|--ide|--file PATH]`, `rend license status|import PATH`, `rend models scan|list`, plus a real product smoke. Validate arguments, avoid shell interpolation, and make unsupported flags honest. Windows package renames the CLI binary `rend-cli.exe`.

## 5. GenPerf and Silent OS Boost: different pathways

**GenPerf** operates on workloads launched through Rend. Linux uses `posix_fadvise(SEQUENTIAL|WILLNEED)` and appropriate readahead; Windows uses a documented best-effort user-mode equivalent — **implemented 2026-10-04**: a `CreateFileW` sequential-scan read-through (measured bytes/seconds reported) plus opt-in `SetPriorityClass(ABOVE_NORMAL)`, with honest OFF/ON results recorded (no reliable end-to-end read gain on the test PC; ~2.3–3.5× priority effect under CPU contention only). Test with representative independent CAD/photo stacks and a generic IO harness. The founder's historical classes (~3–5× CAD proxy, ~2.8–3.6× photo, ≥2.5× IO) must be remeasured on the target box; the CPU ffmpeg encode ~1× miss must stay visible. A boost to page-cache read times is not an end-to-end render or viewport FPS result.

**Silent OS Boost** assists already-running apps without modifying their memory. Explicitly OFF by default; user-mode daemon discovers accessible `/proc/*/fd`, maps, XDG recents and opt-in watch list on Linux, then issues bounded advisory hints through CoolScheduler. Windows implementation uses recent/document hints only: no driver, no SoftRAM. Benchmark with an **independent reader**, OFF/ON alternating trials, per-trial cache protocol, exact-file/advisory telemetry, a single-file case, photo-stack, many-small-files IDE reopen and a CPU encode no-gain control. Show gain only where statistically and practically meaningful. Do not combine GenPerf launch gains and background Boost gains.

Historical Boost targets from the brief: single cold file ~2.2–2.5×, photo stack ~2×, many-small-file IDE reopen ~1.2–1.3×, CPU encode no gain. These are **not measurements in this repository**; reproduce or revise with buyer hardware and honest controls.

This repo's instrumented 64 MiB Linux VM measurements: GenPerf 1.013× synced repeat, Silent Boost 1.027× with exact-file advisory confirmed, ffmpeg 0.993×. All are **no reliable gain / NO GAIN** here. The complete ledger and limitations are in `BENCHMARKS.md`. A new technique, better fixture and target-PC data may produce gain; do not erase misses or cargo-cult historical figures.

## 6. GPU, future rack and novelty

The GPU foundation should define a separate VRAM `BudgetTracker`, weights window, KV pin/host spill and activation recompute/store choices; optional `gpu` feature may discover a device and provide a heartbeat but **must not** emit live CM without live allocations, decode and VRAM peaks. With a real 8–12 GiB GPU, execute `GPU_SOAK.md` matched A/B on model/quant/context under equal VRAM ceilings. Report host spill and its DRAM peak separately. Only after Edge and workstation evidence, build local multi-job `serve` admission under a shared ceiling and then real MoE expert-window trading across devices. Procurement JSON/PDF, tensor-level eviction and optional policy-decision routers are post-parity extensions, not replacements for SCF.

Prior art: PagedAttention, FlexGen, ZeRO-Infinity and FluxMoE overlap materially with KV paging, heterogeneous offload and expert placement. `DISCOVERY_SCF.md` and `NOVEL.md` state that a differentiated combination is a hypothesis to prove, not a patent or priority claim. Ollama/LM Studio provide runner UX; Rend must demonstrate budgeted semantic residency plus reproducible Proof to differ. Any TypeSafe Jev-like component remains an optional policy **decision router**, never a replacement for SCF.

## 7. Packaging, licensing, security

- Linux: installable lean AppImage plus separate real GGUF AppImage **and** deb built with `FEATURES=gguf`. Scripts and CI refuse any `-gguf` label if the decoder/backend is absent; inspect the produced binary and launch it on a clean host. Current scripts intentionally fail GGUF builds, and no AppImage/deb artifact has been produced.
- Windows: tested portable zip with **GUI-only `Rend.exe`**, `rend-cli.exe`, `sidecar/` engine and fetch/verification script, `START_HERE.txt`, optional Open with Rend. Prevent both final zip and intermediate Windows case-fold collisions. No multi-GB model weights bundled. A script alone is not a built zip. Test on Windows or document and execute an actual cross-build and clean-host run.
- Offline design-partner license must verify a provisioned issuer signature, product/feature claims and expiry locally; import alone does not grant entitlement. Protect file paths, handle updates/revocation policy offline and avoid embedded secret signing keys. A 14-day pilot and $29–49/month or $199–499 one-time are *pricing experiments*, with a refund when the agreed Proof cannot run or Boost IO bench ≤1.0×. No cloud account/seat requirement.
- Treat downloaded models and binaries as untrusted: authenticated HTTPS, hashes/signatures and provenance, bounded parsing, no path traversal, no shell command interpolation, least privilege, update/uninstall paths. A four-byte GGUF magic check is only a preliminary filter.

## 8. Strict build sequence and reviewable completion

| Stage | Deliverable; test or evidence before advancing | Present state |
| --- | --- | --- |
| 1 | Workspace, concurrency-safe hard `BudgetTracker`, CM unit tests | Core/CLI tests pass |
| 2 | Material policies and CoolScheduler; integrate decisions with real workloads | Structural weights/expert/KV foundation; integration absent |
| 3 | DRAM Proof, real MoE scenarios, CLI, distinguish structural/live | Structural Proof only; live scenarios absent |
| 4 | Linux GGUF integrated decode and Windows sidecar, real streaming and isolated A/B | [Pinned Windows engine](WINDOWS_ENGINE_VERIFICATION.md) ran preview chat; [Candle's Q3 parser miss](TENSOR_PROBE_VERIFICATION.md) remains. The [Rend-owned raw-text path](TEXT_PROBE_VERIFICATION.md) now reaches greedy parity with the pinned engine on 4/5 prompts (5th is a 0.0033-margin reference tie), emulating ggml int-dots/fp16-KV/fp16-flash-attn; GGUF-native BPE tokenizer is corpus-verified identical to HF. `probe enforce`/`perf-launch --cap-mib` give a real Windows Job Object commit ceiling: matched A/B shows 618.8 MB engine peak commit vs 1.85 MB Rend peak (~334×) for identical greedy output at ~4.2 s/token. Still probe-only, not a released SCF path; `gguf` feature fails closed |
| 5 | Polished five-mode egui app and persistent first-run flow | Windows compiled; visible guide/Settings/Models/Proof inspected and headless chat/Stop tests pass; persistent journey, keyboard and novice QA absent |
| 6 | GenPerf launch wiring, representative A/B and negative control | Linux hints and VM negative result; target workload gains absent |
| 7 | Silent Boost daemon, independent A/B, settings OFF by default | Linux preview and verified no reliable VM gain; Windows missing |
| 8 | Dual Proof VRAM SKIP; device allocation/offload and live soak later | Correct UNSUPPORTED stub only |
| 9 | Linux GGUF AppImage/deb and Windows zip with artifact guards | Windows debug and release-profile preview zips built/extracted/hash-checked; release GUI and packaged chat ran on build PC, on-demand engine passed isolated data-profile setup; clean-host installs and Linux packages absent |
| 10 | Product smoke, all docs, honest competitor scorecard, payer/demo materials | Full Windows workspace/source smoke and external-engine preview chat pass; SCF-controlled model workflow and buyer proof remain blocked |
| 11 | Live GPU soak when actual GPU exists | No GPU evidence |
| 12 | Rack/local multi-job admission after workstation parity | Not implemented |

Build dependencies do not replace the sequence: while waiting for Windows or GPU, finish independent parts of earlier stages. A blocked test is recorded as blocked, never passed. Run unit/integration tests for budget/CM/boost/CTA; validate real model paths; inspect package contents and clean installs; walk first-run → fetch/select model → stream chat → live Proof offline after fetching. Acceptance includes a guided, beginner-tested first-run path; real ≥2 DRAM capacity under a constrained workload, MoE scenario evidence, representative GenPerf IO gain **if achieved**, transparent ffmpeg miss, Silent Boost OFF/ON with default OFF, VRAM SKIP without GPU, signed local entitlement, and all packaging and docs. When a target gain is not reproducible, investigate and report the miss; do not manufacture a success checkbox.

**Evidence ledger — 2026-10-04, first Observe-layer slice:** `rend diagnose` / `rend diagnose --json`, the Tauri `diagnose` and `save_diagnosis` commands, and the **This PC** view are implemented and locally measured on one Windows 11 laptop (i5-7300U, 7.9 GiB, iGPU): read-only, ~0.4 s scan, exit 0, valid JSON (`schema: 1`) that preserves `null` for unmeasured fields such as iGPU `dedicated_bytes`, findings `ram_8gb_class` and `gpu_no_dedicated`, and no change to system state. Linux/macOS return an explicit basics-only report with `supported: false`. This is source implemented and locally measured — **not** release-verified — and it carries no acceleration, capacity, thermal or FPS claim. See [scan evidence](evidence/2026-10-04-diagnose-windows/README.md). The blueprint's remaining Observe/Assist/Control layers are not implemented.

## 9. Documentation and buyer proof

Maintain `FULL_PROJECT_ARCHIVE`, `DISCOVERY_SCF`, `NOVEL`, `ARCHITECTURE`, `SOFTWARE_ACCELERATOR`, `EIGHT_GB_27B`, `SILENT_OS_BOOST`, `WORKLOAD_GAINS`, `BENCHMARKS`, `COMPETITORS`, `UX_PARITY`, `ROADMAP_EDGE_GPU_RACK`, `GPU_WORKSTATION`, `GPU_SOAK`, `WINDOWS_GGUF`, `LINUX_GGUF`, `RELEASE_CHECKLIST`, `DEMO_SCRIPT`, `VC_ONEPAGER`, `PAYER_BENCHMARKS_WTP`, `MORNING_READY`, `SECURITY`, and `BRAND`. Update each with evidence as the corresponding capability becomes real. Do not let polished copy outrun tested code.

Seven-minute buyer demo: machine/ceiling → live per-plane Proof/CM → matched naive versus Rend local AI task under budget → independent Silent Boost OFF/ON with the buyer's own file → optional GenPerf launch. Include JSON, limitations and the no-gain cases. Product voice: industrial-premium, founder-honest and numbers with footnotes. The ultimate product is measured **comfort and capacity** on the same PC, not a FLOPS brochure.

## 10. Immediate Codex handoff

1. Open this repository and read this file, `AGENTS.md`, `RELEASE_CHECKLIST.md`, `BENCHMARKS.md`, and `ARCHITECTURE.md`. Preserve the full goal even when fixing small bugs.
2. On a machine with current Rust and registry access, compile and run **the whole** workspace and egui UI, fix API/portability defects, then run `scripts/product-smoke.sh`. Verify onboarding, model download and streaming with a known GGUF and engine. Do not infer GUI success from the core/CLI smoke.
3. Design and implement the first actual SCF-to-decoder control path with bounded weight/KV residency, telemetry and cancellation, or document why the chosen decoder cannot expose the required control and select one that can. Build a fair naive/Rend A/B on real 8–16 GiB hardware with clear stop conditions.
4. Advance the remaining stages, packaging and signed local entitlement. Keep a table of each requirement, source commit, test artifact, machine and status. Do not declare completion until every required installable artifact and buyer workflow has been tested.

The existing core/CLI smoke (`python3 scripts/core-smoke.py`) tests only dependency-free parts. It does **not** verify the product. The resulting archive includes this repository's git history so implementation can continue from the current commit.
