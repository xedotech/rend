# Rend runtime blueprint: consumer comfort → workstation scale

**Founder scope expansion, 2026-09-23.** The original [master prompt](FOUNDER_MASTER_PROMPT.md) remains preserved. The founder further specified a product that a nontechnical 8–16 GiB PC owner can install to improve *measured* lag, editing work, game loading or heat where possible, while the strategic center is workstation and AI-lab scale on existing hardware. CPU, runtime, scheduler, storage and GPU behavior all matter. This document adds a concrete architecture and falsifiable research program to the [product contract](PRODUCT_CONTRACT.md); it is **not evidence that these gains exist yet**.

## A useful promise with three levels of control

| Level | What Rend may control | Possible benefit | Hard limit |
| --- | --- | --- | --- |
| Observe | OS-supported counters for memory/CPU/IO pressure, process tree, optional GPU budget, available temperature/power sensors and task times | Tell the user why a specific task is slow and whether Rend can act | Observation alone does not speed anything up; platform APIs may be unavailable |
| Assist | Apps explicitly launched through Rend, plus separately opt-in advisory hints for existing apps; file hints, process-tree scheduling and cache policy within user permissions | Quicker **cold** opens or less foreground interference when IO/competition dominates | Cannot generally rewrite a closed game's renderer, assets, allocator or anti-cheat-protected process; can be worse than the OS default |
| Integrate | Rend's own AI engine or cooperating plugin/SDK that exposes tensor/task boundaries, material classes and QoS | Genuine SCF placement, bounded residency, runtime scheduling, admission and out-of-core work | Requires real engine integration; a launcher around `llama-cli` remains only Assist |

The differentiated thesis is a **single local constraint controller** that links these levels: find the actual bottleneck, choose an action with a known scope, enforce its budget, observe the effect, and stop or roll back when it loses. The platform should prefer an honest “Your game is GPU-bound; Rend has no validated improvement for this scene” over a generic “boosted” badge. A nontechnical user sees simple actions; a workstation buyer sees budgets, methods and raw evidence.

### Control loop / possible invention to test

1. **Workload Passport:** an opt-in, local record of an app/task, its phase and performance objective. Examples: `open photo project`, `cold game launch`, `play matched scene`, `scrub timeline`, `decode tokens`, `serve two models`. Record identity/version, files or model hash, input size, device and privacy setting; never upload raw paths by default.
2. **Constraint Map:** distinguish CPU saturation, CPU contention, memory reclaim/swap, IO stall, storage throughput/latency, GPU memory pressure, GPU rendering limit, thermal throttling and unknown. Use measurements with confidence and counterexamples; a large file alone does not prove IO is the bottleneck. Linux exposes per-resource pressure stall signals for CPU/memory/IO; Windows needs separately validated counters. See [Linux PSI](https://cdn.kernel.org/doc/html/latest/accounting/psi.html).
3. **Demand Horizon:** infer upcoming material use only from available application events and known file/model structures. Schedule prefetched bytes or compute before a deadline if expected benefit exceeds IO, energy and cache pollution cost. An AI model's next expert or a Rend-launched photo stack can expose such hints; a closed game's future assets generally cannot. Track **prefetch debt** so warming does not evict the foreground working set.
4. **Resource Contract:** declare hard per-plane memory ceilings, CPU/IO/background-share budgets, task priority and thermal/power constraints. SCF arbitrates weights, experts, KV and activations. A separate scheduler chooses when to prefetch, decode, yield or recompute. Never convert a process's *virtual commit* cap into a physical resident-memory claim.
5. **Shadow Plan and reversible trial:** record baseline, propose a single change, run a short trial with a return-to-default path, compare useful task outcomes, then keep the policy only while benefit remains. If the task is already CPU/GPU bound, cache hints should be skipped. If battery/heat rises or frame pacing worsens, stop and say why. Preserve failed experiments in the Proof ledger.

This is a design hypothesis. Kernel schedulers, caches and graphics drivers already optimize many of these resources. Rend must show incremental value on the same machine and workload before calling any policy unique or superior. The original prior-art analysis remains applicable; add OS power/QoS and gamer performance tools to the competitor review as evidence is collected.

## Four user-facing promises, each with an honest metric

| User task | Candidate Rend action if diagnosis supports it | What the user should see in Proof | Where no gain is expected |
| --- | --- | --- | --- |
| Open a large editing/CAD/photo project | Prefetch the *right* files at launch, avoid memory pressure and competing IO, keep metadata close to use | Median/p95 open time, input bytes, project hash, cache protocol, app responsiveness and peak memory | Warm cache, compute-bound filters, export encoding |
| Start a game or revisit a loading-heavy scene | User-approved launch profile and exact hot-file hints, prioritize foreground relative to **Rend-owned** background work | Cold load time; separately measured scene frame-time p95/p99, 1% lows, stutter counts, temperature, battery | GPU shader/render bottleneck, anti-cheat restrictions, unknown future assets; never infer FPS from a load-time gain |
| Keep an 8 GiB laptop responsive while multitasking | Diagnose reclaim and IO pressure, admit new Rend jobs only if headroom remains, avoid harmful prefetch, allow opt-in background QoS/pacing | Input-to-action latency, foreground task completion, swap/pressure, battery/temperature, before/after | Single foreground CPU-heavy job at full utilization; tightening its CPU cap may slow it |
| Run local models / workstation jobs | Real SCF material placement, quant/KV policies, bounded tensor/expert windows, shared admission | Completed useful tasks, first token/tokens per second, latency distribution, output quality, separate peak DRAM/VRAM, CM/WAI and power where measured | No compatible runtime control; disk offload can be too slow |

Do not advertise a universal “faster laptop,” “games run faster,” or “runs cooler” until a **named task** and representative target device support that statement. Improving speed and reducing heat can conflict: higher clocks and prefetch may raise power. Offer separate **Responsive**, **Balanced**, and **Cool/quiet** objectives, each with measured tradeoffs. Thermal protection is not a claim of more CPU cycles. Cold-load and frame-rate claims are separate.

## Concrete platform interfaces and limitations

**Linux:** use `/proc/pressure/{cpu,memory,io}` or per-cgroup PSI to detect resource stalls. For a Rend-launched cooperative process tree, cgroup v2 can provide `memory.high`, `memory.max`, `memory.peak`, `cpu.weight` and IO controls when the user has delegated permissions. `memory.high` throttles/reclaims; `memory.max` is a hard ceiling that may OOM the workload. Verify delegation and failure behavior; do not assume an ordinary desktop app can alter global cgroups. The [kernel cgroup v2 documentation](https://cdn.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html) defines these contracts. Linux thermal counters and utilization clamping are optional, hardware-dependent inputs, not universal knobs. See [utilization clamping](https://kernel.org/doc/html/latest/scheduler/sched-util-clamp.html).

**Windows:** launch Rend-owned process trees under [Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects) for supported priority/CPU/commit limits and telemetry; Windows Job memory limits describe **committed virtual memory**, so also report working set and other relevant process metrics. Use documented power/QoS APIs only when permissions and process ownership make them appropriate; [EcoQoS](https://learn.microsoft.com/en-us/windows/win32/procthread/quality-of-service) favors efficient cores/frequencies for background work and should not be applied to the performance-critical foreground task by default. For graphics memory, query [DXGI video-memory budgets](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo) and separately measure live device allocations and application behavior. Respect anticheat and game security boundaries. No driver or unauthorized injection.

**Game measurement:** choose a reproducible game/scene, resolution, graphics settings and save state; report cold load and frame pacing separately, not just average FPS. An external frame capture tool such as the [Intel PresentMon project](https://github.com/GameTechDev/PresentMon) can provide Windows presentation metrics, with documented instrumentation limits for some OpenGL/Vulkan data. Include OEM power mode, battery/AC, ambient temperature, background tasks and game version. A launch hint that improves load time but worsens 1% lows is a mixed result and should be described as such.

**GPU workstation/lab:** a VRAM allocation policy is real only if it changes the allocation path of a compatible model/CAD/render runtime. A DXGI budget or adapter presence is a limit or observation, **not a measured capacity gain**. For multiple local AI jobs, a shared admission controller can reject/queue requests before OOM, separate their host/device peaks and enforce latency fairness. Cross-device MoE expert trading comes after a single-device live decode trace, not before. Mac and multi-tenant SaaS stay outside this ship path.

## Runtime components and suggested Rust boundaries

| Component | Responsibility | First concrete artifact |
| --- | --- | --- |
| `rend-observe` | OS adapters, sampled counters, event timestamps, confidence and unsupported fields | Read-only `rend diagnose --task ...` with machine-local JSON and no gain claim |
| `rend-policy` | Workload Passport, bottleneck classification, safe policy gates, rollback and objective choice | A deterministic decision log explaining “why this action/why skipped” |
| `rend-core` / SCF | Existing material budget tracker extended to real mmap/device allocation and lease accounting | One controlled decoder request and a matched baseline under the same limit |
| `rend-runner` | Safe process launch/admission, platform controls and workload event/telemetry capture | Per-task launch report with process-tree and OS enforcement status |
| `rend-proof` | Metric definitions, capture provenance, independent A/B, no-gain publication | Machine-readable and beginner-readable proof bundle with structural/live labels |
| `rend-app` | Novice guided setup, profiles, task progress and five-mode advanced navigation | Clean-host first-run → select → chat → Proof usability test |

These are conceptual module boundaries, **not newly implemented crates**. Reuse the existing Rust workspace when sensible; splitting into crates is optional. Keep CPU-only builds green and avoid a background daemon when a short-lived local probe suffices. Opt-in monitoring should impose negligible measured overhead and keep raw task data local.

## Experiments that determine whether each promise is viable

1. **8 GiB / 16 GiB Edge study:** recruit at least one integrated-graphics PC for each class. Record idle memory, storage type, swap, CPU, thermal sensors, battery/AC, app versions and counter availability. Select one reproducible lagging editing task, one game cold-load and scene, and one local model. Diagnose first, then one policy at a time against OS defaults. Alternate OFF/ON and report medians, spread, p95/p99, RSS/commit, PSI/pressure, IO, power/temperature, quality and negative controls. Validate cold-cache assumptions rather than relying on advisory DONTNEED alone.
2. **Consumer stop gate:** require a practically meaningful gain in the *user's declared task* without worse responsiveness, heat or battery outside predeclared tolerances. If no supported policy helps, show “No proven improvement on this task” and leave it unchanged. A game that loads 10% faster but drops frame stability is not a blanket success.
3. **AI live capacity:** same model/hash/quant/context/prompt and budget. Measure naive versus SCF-controlled decode, both in isolated workers, with all relevant DRAM/VRAM and process-tree peaks, tokens/s, first token and output validity. Vary budgets and cold/warm state. Structural file CM does not count.
4. **Workstation concurrency:** two or more realistic jobs, per-job SLA and total host/GPU ceilings. Measure admission success, completed useful work, p95 latency, fairness, peak memory, swap and energy. Compare to stock runtime and best practical baseline, not an intentionally crippled straw man.
5. **UX study:** use [BEGINNER_UX.md](BEGINNER_UX.md) on clean installs. Test that users can identify which claim has been proven and recover from an unsupported device, an OOM, a slow model and a no-gain result without a terminal.

Every test is a proposed gate, not a performed experiment. Existing build-VM results in [BENCHMARKS.md](BENCHMARKS.md) were negative for IO and do not measure games, editing applications, CPU scheduling or lower heat.

## Sequencing to avoid derailing the product

1. Keep the original SCF/GGUF live-decoder path as the core differentiator. Finish full desktop build, integrated decoder and live proof first.
2. In parallel only where it does not block that work, add a **read-only** bottleneck diagnostic and the novice path. Do not market diagnostics as acceleration.
3. Add one safe, measurable consumer launch policy for an editing workload or cold game load **after** a target-PC baseline demonstrates a plausible bottleneck. Build a task-specific rollback and no-gain state.
4. Expand CPU/thermal/IO policy only when a controlled experiment shows an incremental win over OS defaults on target hardware. Keep no-gain and adverse outcomes.
5. Grow workstation job admission and GPU placement after actual single-job DRAM/VRAM decode, then AI-lab multi-job Proof. The lab trajectory is strategic, but it rests on Edge evidence.

**Release wording:** “Rend tests and applies local workload policies under declared resource limits. Results depend on your task and hardware; each gain is shown with a baseline and method.” The founder's stronger canonical ad line becomes supportable only after representative, reproducible buyer evidence. No universal CPU/GPU/thermal multiplier, no SoftRAM, no cloud rental and no FLOPS comparison to wafers.
