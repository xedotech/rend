# MASTER BUILD PROMPT — Rend (Rebuild From Scratch)

You have **no access** to any existing Rend repository, Origin, or prior codebase. Treat this document as the **only** specification. Create a **new** git repo and build Rend end-to-end until the success criteria are met. Do not ask for the old repo. Do not invent SoftRAM, unlabeled FLOPS races, or SaaS.

---

## 0. Mission

**Problem:** PCs with ~8–16 GB RAM (often Intel iGPU, no discrete CUDA) thrash on local AI, CAD/photo cold IO, and “buy a new laptop / rent Nvidia / rent Cerebras” culture.

**Product:** **Rend** — a **semantic residency / scale-in platform** that multiplies **effective capacity under a hard memory ceiling** on existing hardware, without cloud migration.

**Not:** SoftRAM, Ollama/LM Studio clone, llama.cpp wrapper UI, SaaS dashboard, or FLOPS brochure vs wafers.

**Canonical ad line:**  
Running out of compute? RAM prices are high. What if you could roughly double your effective compute scale without changing your hardware and without cloud migration? That’s why we built Rend.

**Ambition:** Product-of-the-year altitude — companies keep the PC and scale software instead of refreshing hardware or renting accelerators. Claim **comfort + capacity under a hard ceiling**, never wafer FLOPS.

**GTM:** Open-core / paywalled **local** design-partner license file. Not SaaS seats.

**Platforms:** Linux + Windows first. Mac deferred.

---

## 1. Ideation history (do not rebuild rejected ideas as the product)

Rejected as too small / wrong altitude:
- StreamMem, SoftCXL, CoolScheduler-as-product, generic DRAM↔NVMe tierers
- Recipe Memory, EarthCUDA, Fidelity Kernel, storage-native packs
- One World State, Result Search, Intent Grid, Telos (verified futures fabric)
- CommitRuntime, LeakBudget, DocGate, WarrantPlane, RAM SaaS dashboards

**What locked:** Rend = class-aware materials under a hard budget + heterogeneous local offload + true out-of-core weights + measurable Proof KPIs + honest GenPerf / Silent OS Boost for real IO pain.

---

## 2. Core invention — Semantic Capacity Fabric (SCF)

### 2.1 Materials (each has its own policy)
| Material | Rough policy |
|---|---|
| Weights | Windowed / mmap / quantized residency; never pretend full model fits if it doesn’t |
| Experts (MoE) | Admit few hot experts; cold experts on disk; trader raises admits under same GiB |
| KV | Pin hot + spill host; QoS under budget |
| Activations | Recompute vs store under pressure |
| Optimizer | Future / stub |
| Heap | Ordinary process heap; counted honestly |

### 2.2 Memory planes
1. **DRAM / Edge** — host RAM hard ceiling (primary ship path)
2. **VRAM / Workstation** — VRAM hard ceiling; DRAM spill (stubs + SKIP without GPU; live soak when GPU exists)
3. **Rack / Lab** — multi-job admission later; do not fake K8s scale

### 2.3 KPI definitions (implement exactly)
- **CM (Capacity Multiplier)** = `effective_addressable_bytes / peak_resident_on_plane`  
  Example target on constrained demo: DRAM **CM ≈ 5.0+ GREEN** (historically ~5.15).
- **WAI** (workload amp): concurrent useful work under ceiling — implement a clear formula, surface it, don’t invent miracles.
- MoE Proof radios:
  - Scenario s1: CM roughly 1.7→6.5, admits 0→2 under same budget
  - Scenario s2: denser pack ~1.7→11+, admits 0→3
- Separate DRAM CM from VRAM CM always.

**Forbidden marketing:** SoftRAM “double all RAM,” unlabeled FLOPS vs Cerebras/Nvidia, claiming GPU results on a CPU-only machine.

### 2.4 Prior-art distance (write DISCOVERY_SCF.md)
Document honest distance vs PagedAttention, FlexGen, ZeRO-Infinity, FluxMoE, SoftRAM folklore, ramdisks, Ollama/LM Studio (runners without hard semantic budget + Proof).

---

## 3. Greenfield repo layout (create this)

```
rend/
  Cargo.toml                 # workspace
  crates/
    rend-core/               # budget, SCF, residency, cool_scheduler, gguf/sidecar, gpu_plane, silent_boost, metrics, license
    rend-cli/                # `rend` binary
    rend-app/                # premium egui GUI binary `Rend` / `Rend.exe`
  scripts/
    product-smoke.sh
    genperf-ab.sh
    silent-boost-ab.sh
    build-linux-appimage.sh  # must support FEATURES=gguf; refuse mislabel lean as -gguf
    build-linux-deb.sh
    pack-windows.sh          # Rend.exe + rend-cli.exe + sidecar/ — NEVER rend.exe beside Rend.exe
  docs/                      # all docs listed in §8
  assets/                    # icons, brand
  README.md
  LICENSE
```

**Language:** Rust (edition 2021+). GUI: `egui` + `eframe`. Prefer `tokio` only where needed. Keep default CPU builds compiling without CUDA.

---

## 4. Core library contracts (implement for real)

### 4.1 BudgetTracker
```text
struct BudgetTracker {
  plane: MemoryPlane, // Dram | Vram
  limit_bytes: u64,
  peak_resident: AtomicU64,
  ...
}
enum Material { Weights, Experts, Kv, Activations, Optimizer, Heap }
fn try_admit(material, bytes) -> Result<(), BudgetError>
fn record_resident(material, bytes)
fn cm(effective_addressable: u64) -> f64
```
Hard fail when admit would exceed limit. Tests required.

### 4.2 Residency managers (stubs → real)
- Weights: sliding window / mmap segments under budget
- KV: pin set + spill path
- Activations: recompute-vs-store switch under pressure
- Experts: hot-set size N with disk-backed cold experts

### 4.3 CoolScheduler
Thermal / lag-aware pacing: lower n_batch / pause prefetch when system load or temp proxy high. Used by AI path and Silent Boost.

### 4.4 Proof engine
- Run structural capacity demo under a chosen DRAM (and optionally VRAM) budget
- Output JSON + human summary: status GREEN|YELLOW|RED|UNSUPPORTED, cm, wai, peak, limit, notes
- MoE Default | Dense radios change expert admit policy
- Export proof JSON; copy markdown summary to clipboard (GUI)

### 4.5 GPU plane
- Same BudgetTracker on `MemoryPlane::Vram`
- Without GPU: Proof returns SKIP/UNSUPPORTED, exit code 0, honest message
- With GPU (optional feature `gpu`): device heartbeat + structural then live CM under VRAM
- CLI: `rend proof capacity --plane dram|vram|both`

---

## 5. Product surfaces

### 5.1 Desktop app (5 modes)
1. **Local AI / Chat** — streaming chat, model picker, presets `laptop-8g` and `double-capacity`, temperature 0–1.5, history ≤8 sessions
2. **Models** — scan local GGUF, curated download list (Hugging Face URLs), Get / Use / Delete / Open folder, search filter
3. **Proof** — Capacity hero (CM/WAI), MoE radios, sparkline history, Copy summary, Export JSON, Run DRAM proof, Run VRAM proof
4. **GenPerf** — launch CAD/Photo/Video/Coding-class workloads **through Rend** with prefetch toggles (default ON for CAD/Photo/Video/3D)
5. **Settings** — engine download (Windows sidecar), Silent OS Boost toggle (**default OFF**), watch folders, Minimize to tray optional, license file path

First-run: Effective Capacity onboarding modal. Industrial-premium dark UI (not a terminal skin).

### 5.2 CLI (`rend`)
Implement at minimum:
```text
rend proof capacity [--plane dram|vram|both] [--budget-gib N]
rend ai --model PATH.gguf [--profile laptop-8g|double-capacity] [--stream] [--compare]
rend perf-launch --cmd "..." [--prefetch] [--prefetch-dir DIR]
rend silent-boost start|stop|status|bench [--photo|--ide|--file PATH]
rend license status|import PATH
rend models scan|list
```
Windows pack names the CLI binary **`rend-cli.exe`**. Linux binary may be `rend`.

### 5.3 Packaging rules (critical)
- **Linux:** lean AppImage + separate **GGUF** AppImage/deb built with `FEATURES=gguf`. Script must **refuse** to name a lean build `*-gguf*`.
- **Windows zip:**
  - `Rend.exe` = GUI only
  - `rend-cli.exe` = CLI
  - `sidecar/` = llama.cpp engine (downloadable)
  - `START_HERE.txt`
  - **Never** ship `rend.exe` next to `Rend.exe` (Windows case-insensitivity collision).
- Models are downloaded on demand; do not ship multi-GB weights in the zip.

---

## 6. Feature systems

### 6.1 Software accelerator (8 GB × ~27B comfort path)
- Profiles: `laptop-8g`, `double-capacity`
- Quant guidance IQ2/Q2/Q3; progressive decode; mmap on; mlock off; small n_ctx/n_batch; KV QoS; CoolScheduler
- Proof Mode: naive path FAIL vs Rend OK under tight budget (document methodology)
- Docs: SOFTWARE_ACCELERATOR.md, EIGHT_GB_27B.md

### 6.2 GGUF / local AI
- Linux: optional Cargo feature `gguf` for in-process; without it, honest CTA to rebuild with feature or set `REND_LLAMA_CLI`
- Windows: **sidecar** llama-cli / llama-server (do not claim MSVC in-process if you don’t ship it)
- Measure and display tok/s and peak DRAM honestly

### 6.3 GenPerf (Rend-launched only)
- Prefetch via `posix_fadvise(WILLNEED|SEQUENTIAL)` + readahead (Linux); best-effort equivalents on Windows
- Target measured class (re-verify on the build machine; publish real numbers):
  - CAD-class IO proxy: multi-× GAIN (~3–5× historically)
  - Photo stack: ~2.8–3.6×
  - ffmpeg CPU encode: ~1.0× → label **NO GAIN** and keep it in the UI/docs
- Never claim OS-wide CAD viewport FPS without a real CAD A/B

### 6.4 Silent OS Boost (already-running apps)
- User-mode daemon; **default OFF**
- Discover hot files: `/proc/*/fd`, maps, XDG recents, optional watch list
- Advisory WILLNEED / readahead; CoolScheduler
- Independent reader A/B (not GenPerf):
  - Single cold file ~2.2–2.5×
  - Photo stack ~2×
  - Many small IDE files ~1.2–1.3×
  - CPU encode **NO GAIN**
- Windows: user-mode recent/docs hints only — **no kernel driver, no SoftRAM**
- Docs: SILENT_OS_BOOST.md

### 6.5 GPU (foundation then soak)
- Implement stubs + SKIP path first
- When a GPU exists: live VRAM CM under working set; capacity-under-ceiling notes, not FLOPS
- Write GPU_WORKSTATION.md + GPU_SOAK.md with exact commands and expected SKIP vs GREEN

### 6.6 Rack (last)
- Localhost multi-job admission under shared ceiling
- MoE expert trading across devices later
- No cloud multi-tenant SaaS

---

## 7. Honesty / marketing rules (hard)

**Allowed:** CM/WAI under ceiling; Rend-launched GenPerf gains; Silent Boost OFF/ON benches; local AI fits where naive OOMs; published NO GAINs.

**Forbidden:** SoftRAM; unlabeled FLOPS vs Cerebras/Nvidia; “every app always 3×”; Cursor Bench / SWE-bench as Rend’s value; GPU claims without GPU.

**7-minute buyer demo:** Proof CM → Local AI under budget → Silent Boost OFF/ON → optional GenPerf launch.

**Pilot offer shape:** 14-day design partner; ~$29–49/mo or ~$199–499 one-time; refund if Proof won’t run or Boost IO bench ≤1.0× on their machine.

---

## 8. Docs to write while building

FULL_PROJECT_ARCHIVE.md, DISCOVERY_SCF.md, NOVEL.md, ARCHITECTURE.md, SOFTWARE_ACCELERATOR.md, EIGHT_GB_27B.md, SILENT_OS_BOOST.md, WORKLOAD_GAINS.md, BENCHMARKS.md, COMPETITORS.md, UX_PARITY.md, ROADMAP_EDGE_GPU_RACK.md, GPU_WORKSTATION.md, GPU_SOAK.md, WINDOWS_GGUF.md, LINUX_GGUF.md, RELEASE_CHECKLIST.md, DEMO_SCRIPT.md, VC_ONEPAGER.md, PAYER_BENCHMARKS_WTP.md, MORNING_READY.md, SECURITY.md, BRAND.md

---

## 9. Build order (strict)

1. Workspace + BudgetTracker + CM tests  
2. Material residency stubs + CoolScheduler  
3. Proof engine (DRAM) + MoE scenarios + CLI  
4. GGUF path (Linux feature + Windows sidecar design)  
5. Premium egui app (5 modes + first-run)  
6. GenPerf prefetch + A/B scripts + GUI wiring  
7. Silent OS Boost daemon + benches + Settings (default OFF)  
8. Dual Proof VRAM SKIP/GREEN stubs + `--plane`  
9. Packaging scripts with AppImage FEATURES guard + Windows EXE naming guard  
10. product-smoke + docs + competitor honesty  
11. Only then: live GPU soak on real hardware  
12. Rack admission last  

---

## 10. Success criteria (all required)

- [ ] New repo builds clean on Linux; Windows pack builds on a Windows host or cross-documented path
- [ ] Installable Linux GGUF AppImage/deb + Windows zip with correct `Rend.exe` / `rend-cli.exe`
- [ ] First-run → fetch/select model → chat streams → Proof runs offline-capable after model present
- [ ] DRAM Proof CM ≥ 2.0 GREEN on constrained demo budget; MoE scenarios green
- [ ] GenPerf shows real IO GAIN and publishes ffmpeg **NO GAIN**
- [ ] Silent Boost OFF/ON bench works; default OFF; UI never says SoftRAM
- [ ] VRAM Proof SKIP without GPU (exit 0); structure ready for soak
- [ ] `product-smoke` green; unit tests for budget/CM/boost/CTA
- [ ] Docs above present; DEMO_SCRIPT + VC_ONEPAGER + PAYER_BENCHMARKS_WTP written
- [ ] No SaaS; local license import works; no FLOPS fraud in UI copy

---

## 11. Novel extensions (after parity)

Only after §10 is green:
- Live VRAM offload A/B on real 8–12 GB GPU with CM under VRAM
- MoE expert trader tied to live decode (not only Proof radios)
- DiskLLM / per-tensor eviction under SCF
- Localhost multi-job `serve` under shared ceiling
- Procurement Proof pack (JSON/PDF) for design partners

---

## 12. Voice

Industrial-premium, founder-honest, numbers with footnotes. Keep the PC. Scale the software. Publish misses.

---

## 13. First reply expected from you

1. Confirm: greenfield rebuild, no prior repo.  
2. Create the workspace skeleton.  
3. Implement BudgetTracker + CM tests first.  
4. Proceed through §9 without stopping for permission unless blocked on hardware (GPU soak).

END OF MASTER PROMPT.
