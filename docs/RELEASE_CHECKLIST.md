# Release checklist — blocked

The normative target is the [founder's original prompt](FOUNDER_MASTER_PROMPT.md) plus its [technical contract](PRODUCT_CONTRACT.md), [runtime expansion](REND_RUNTIME_BLUEPRINT.md) and [beginner UX requirement](BEGINNER_UX.md). Source present, compiled, measured and clean-host verified are different states. Do not mark a release gate passed just because a stub, script or documentation exists.

- [x] New local git repository and three-crate workspace source.
- [x] Hard-budget and CM unit tests written; independent DRAM/VRAM types.
- [x] File-window and expert hot-set structural source; explicit unsupported GPU path.
- [x] Five-view desktop source, four-step explanatory guide and default-OFF Boost control; not built or user tested.
- [x] Linux/Windows package scripts with GGUF and case-fold guards.
- [x] Rust 1.91 core/CLI compile and `scripts/core-smoke.py` PASS, including GGUF header rejection and feature guard; Rust formatting applied.
- [ ] Rust 1.95+ and egui dependencies available; full workspace build, lint and product-smoke PASS.
- [ ] GUI launches on clean Linux and Windows; model download → chat → Proof manually tested.
- [ ] Novices complete guided install → model → engine → chat → Proof without a terminal, can explain what Proof measured, and can recover from no-gain/error states; see `BEGINNER_UX.md`.
- [ ] Consumer bottleneck diagnosis and one reversible, task-specific editing/game/lag policy measured against OS defaults on a target 8–16 GiB PC; report load, frame, responsiveness, heat and battery separately where applicable. No universal gain claim.
- [ ] True SCF-integrated decode and matched local AI A/B; WAI from useful work.
- [ ] MoE live decode, real 3B/7B comfort and memory peak verified.
- [ ] GenPerf and independent Boost IO gains repeated on target PCs; ffmpeg NO GAIN published.
- [ ] Signed offline license validation and release terms approved.
- [ ] GGUF AppImage/deb and Windows zip built, inspected, installed and exercised.
- [ ] GPU offload soaked on real hardware before any VRAM GREEN.

No release or payment should occur with a blocked checklist.
