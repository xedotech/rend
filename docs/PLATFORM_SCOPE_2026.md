# Rend platform scope: desktop to data center

**Founder update, 2026-09-27.** Rend is not an 8–16 GiB laptop product. That machine class remains an important validation target, but the product spans Windows and Linux PCs, macOS, workstations, racks and data centers. This update supersedes the platform and audience limits in the original founder prompt and older contracts. It does not turn any unbuilt tier into a shipped feature or change the evidence standard in [PRODUCT_CONTRACT.md](PRODUCT_CONTRACT.md).

## One product, distinct control surfaces

Rend controls the residency and admission of *cooperating workloads* under declared resource budgets and measures useful work and its cost. The same concepts can be reused across scales; OS enforcement, GPU allocation and distributed coordination require separate implementations and proof.

| Tier | Initial control surface | User outcome to test | State on 2026-09-27 |
| --- | --- | --- | --- |
| Personal PC, 8–16 GiB or larger | Local diagnosis, opt-in launcher, integrated model worker | A named task completes within its measured budget; no-gain is a valid result | Preview source and limited Windows experiment |
| Linux/Windows workstation | Per-job DRAM/VRAM ceilings, one or more integrated workers | More completed useful jobs or a larger useful model under an equal enforced limit, with latency cost disclosed | DRAM commit-cap probe on Windows; no release path or live VRAM proof |
| macOS desktop/workstation | Core and UI portability first; OS-specific resident/commit and Metal adapters later | Same local workflow and honest macOS-specific measurements | Unbuilt and unverified |
| Single rack | Local admission controller for multiple nodes or devices, persistent local evidence, failure isolation | Fair, bounded multi-job throughput versus a matched baseline | Design only |
| Data center | Operator-managed clusters with scoped identities, scheduling, telemetry and rollback; local or private deployments | Fleet-level useful work per constrained resource with explicit availability and security SLOs | Research/design only |

No generic RAM multiplier, game FPS, thermal, VRAM or fleet gain follows from a file scan, owner-level lease, commit cap, UI, or node inventory. A data center deployment is not automatically SaaS: the default architecture is customer-operated and avoids uploading model contents or raw user paths.

## Architecture seams

1. **SCF worker (shared Rust core):** material-aware admission for weights, experts, KV, activations, optimizer and heap. Every allocation path must be integrated or declared untracked. Separate DRAM and VRAM planes, owner reservations, OS process metrics and page cache. A cancelled job releases all leases.
2. **OS adapters:** Linux cgroup v2 and PSI where delegated; Windows Job Objects with commit and working-set reporting kept distinct; macOS task/host memory and Metal instrumentation only when validated on a Mac. Feature detection is explicit. Unsupported never becomes GREEN.
3. **Local controller:** schedules multiple cooperating jobs against a shared node budget, queues or rejects before overload, supports priorities and cancellation, persists a local event ledger. It cannot count an external engine as controlled merely because Rend launched it.
4. **Cluster controller (later):** nodes advertise capabilities and independently enforce local admission. Leases have identity, expiry and fencing tokens; lost heartbeats revoke future admissions, not memory already committed. Requests are idempotent, retries bounded, and partitions fail closed for new work. Quotas and tenant isolation require an explicit threat model before multi-tenant use.
5. **Proof plane:** attaches workload identity, model/input hash, machine, OS, quant/context, enforcement method, full process tree, elapsed useful work, peaks, errors and comparison method. Report per-node and fleet aggregates without combining DRAM and VRAM into one CM. Disclose energy only if instrumented.
6. **Surfaces:** one beginner-first desktop journey (Chat, Models, Proof, GenPerf, Settings); an operator CLI and optional local admin UI for workstations/racks. A data center surface must prioritize inventory, admission, incidents and evidence, not reproduce consumer onboarding.

The controller protocol is an internal interface, not a public network service yet. Before exposing it, define authentication, encrypted transport, authorization, audit retention, secret handling, update strategy and protocol versioning. Keep single-machine operation possible without a controller service or account.

## Build order and gates

| Milestone | Deliverable | Required validation |
| --- | --- | --- |
| A. Existing local product | SCF-controlled decoder path, full process ceiling accounting, usable GUI and local Proof | Matched A/B on target PCs, no hidden sidecar memory; Linux/Windows clean installs |
| B. macOS portability | Core/CLI/app builds, signed/notarized packaging plan and macOS-specific unsupported states | Real Intel/Apple Silicon CI and clean-host user journey; no Metal claim from compilation |
| C. Workstation | Live VRAM admission/spill and multi-job local controller | Real GPU soak and fairness/latency A/B under equal DRAM and VRAM limits |
| D. Rack | Node agent and cluster controller with failure-safe admission | Two or more physical nodes; partition, crash, recovery, quota and load tests |
| E. Data center | Hardened deployment and operator UX | Security review, upgrade/rollback, observability, capacity and availability soak |

These are ordered evidence gates, not a commitment to a date or a claim that the present repository can be packaged for every platform. Shipping a smaller preview is acceptable only when labeled as a preview with its limitations.

## Motion introduction contract

The 60-second introduction in `assets/motion/` presents Rend's ambition with original abstract 3D geometry, restrained typography and sound. It distinguishes the local prototype from the desktop-to-data-center direction. It never displays an invented benchmark, a shipped macOS/rack badge, or a universal speed or memory claim. See `assets/motion/STORYBOARD.md` for timing and copy.
