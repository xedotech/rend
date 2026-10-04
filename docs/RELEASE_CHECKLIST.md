# Release checklist — blocked

The founder's 2026-09-27 [platform expansion](PLATFORM_SCOPE_2026.md) adds macOS, workstations, racks and data centers, with 8–16 GiB PCs retained as one test class. All new tier gates remain open. The motion introduction is a communication artifact, not product validation.

The `platform-ci.yml` matrix builds and tests source on Linux, Windows and macOS, then packages preview artifacts. The macOS zip is unsigned and unnotarized; a hosted build is not Intel/Apple Silicon clean-host or release verification.

**2026-09-28 preview packaging evidence:** At source commit `76c2cef`, the [hosted matrix](https://github.com/xedotech/rend/actions/runs/36485957318) passed formatting, full workspace tests and builds on Ubuntu 24.04, Windows and macOS. The Linux deb installed in a clean Ubuntu 24.04 container; its CLI ran and its GUI stayed alive under Xvfb for four seconds. The extracted Windows CLI and both extracted macOS CLIs ran `help`. These are CI-runner preview checks, not an end-to-end model download/chat/Proof journey, independent clean-host GUI test, signed macOS distribution, live capacity result or rack/data-center workload.

The normative target is the [founder's original prompt](FOUNDER_MASTER_PROMPT.md) plus its [technical contract](PRODUCT_CONTRACT.md), [runtime expansion](REND_RUNTIME_BLUEPRINT.md) and [beginner UX requirement](BEGINNER_UX.md). Source present, compiled, measured and clean-host verified are different states. Do not mark a release gate passed just because a stub, script or documentation exists.

- [x] New local git repository and three-crate workspace source.
- [x] Hard-budget and CM unit tests written; independent DRAM/VRAM types.
- [x] File-window and expert hot-set structural source; explicit unsupported GPU path.
- [x] Five-view desktop source, four-step explanatory guide and default-OFF Boost control; Windows build and headless state tests pass, novice testing remains open.
- [x] Linux/Windows package scripts with GGUF and case-fold guards.
- [x] Three-platform hosted preview package matrix at `76c2cef`; Linux clean-container install/CLI/short GUI launch, Windows extracted CLI and macOS extracted CLI checks passed. See the preview packaging evidence above; release gates remain open.
- [x] Rust 1.91 core/CLI compile and `scripts/core-smoke.py` PASS, including GGUF header rejection and feature guard; Rust formatting applied.
- [x] Windows Rust 1.98.1/MSVC full workspace build, 15 tests, formatting, strict Clippy and both native/shell source smoke PASS. See [Windows verification](WINDOWS_BUILD_VERIFICATION.md).
- [x] Windows **debug preview** zip built; names and five content hashes inspected after extraction; packaged CLI VRAM SKIP and responsive GUI startup/clean exit verified on the build PC.
- [x] Curated Qwen GGUF download pinned to a publisher revision; full size/SHA-256 verified in a live local fetch. Optional single-tensor Q4_0 matmul and pre-load budget rejection measured; Q3_K_M parser miss retained. These are input/experiment gates, not full decode or physical RAM proof. See [experiment ledger](TENSOR_PROBE_VERIFICATION.md).
- [x] Post-change Windows workspace build, 17 default tests (one network test ignored), formatting, strict Clippy, native smoke and optional tensor-probe tests pass. Fresh debug preview extracted; five hashes and packaged VRAM skip rechecked. No clean-host or release-profile claim.
- [x] Pinned Windows CPU engine downloaded, SHA-256 checked, installed and version-tested on this PC. The curated Q3 model produced a local answer in CLI and headless desktop-backend tests; Stop test passed. Full workspace rebuild, 18 default tests (five live tests ignored by default), strict Clippy, native smoke, fail-closed GGUF guard and refreshed extracted debug zip pass. One external-engine process reached 613,883,904 bytes peak working set in a single run. This is preview chat, not SCF capacity or live Proof; see [engine ledger](WINDOWS_ENGINE_VERIFICATION.md).
- [x] Windows release-profile **preview** zip built, extracted and hash-checked on the build PC; packaged CLI answered from the verified Q3 model and returned VRAM UNSUPPORTED with exit 0; GUI opened and closed. Fresh isolated data profile installed the engine and supported packaged chat. This advances the artifact gate, but is not clean-host or product release verification.
- [x] Bounded GGUF v3 directory reader and experimental one-row Q4_0/IQ4_NL matvec compiled; pinned Q3 tensor produced a finite value with 7,672-byte owner reservation, Q4 matched the earlier Candle mean closely, and an insufficient reservation rejected. Windows full release-profile workspace build, 23 default tests, strict lint, optional probe tests and release-profile structural product smoke pass. A 4,726,784-byte one-run process working set demonstrates the lease is not a physical DRAM ceiling. See [row-window evidence](WINDOWED_QUANT_VERIFICATION.md). Existing visible desktop processes locked the default debug executable, so that build is not counted as passed for this milestone.
- [x] Optional mixed-quant row-window probe completed one Qwen position through all 24 layers and matched the pinned engine's greedy next-token choice for `!`. Row dequantization compared against pinned ggml; a 0.5 MiB owner budget rejected, while measured process working set exceeded the 1 MiB owner budget. Final Windows workspace tests/lint/release build, structural smoke and refreshed preview zip checks pass. This is **source and local experiment evidence**, not live model-fit CM or a release decoder. See [one-position ledger](ONE_POSITION_VERIFICATION.md).
- [x] Optional incremental Qwen token-ID probe retained KV across positions and greedily emitted `[9535, 198]` after ID `0`, matching the pinned engine's `spec` then newline in one raw-prompt test. At 0.625 MiB, the second output admission rejected; one sampled process reached 5,173,248 bytes under a 1 MiB owner budget. Full checks and a refreshed preview zip pass on this PC. This is **not** a hard DRAM ceiling, user-text decoder or live Proof. See [two-token ledger](TWO_TOKEN_VERIFICATION.md).
- [x] Optional raw-text Qwen probe now verifies an on-demand pinned official tokenizer, checks all real GGUF token IDs and padded IDs, then streams decoded output. Raw `!` matched the pinned engine; raw `Hello` **did not**. A 4 MiB owner setting rejected tokenizer admission, while one 64 MiB run reached 72,130,560 bytes process working set. Seven representative first-row tensor decodes matched pinned ggml element by element, but graph parity remains open. The full release-profile workspace build, 29 default tests (five ignored), five optional tests, strict Clippy, format, structural smoke and `gguf` fail-closed guard passed. A fresh Windows release-preview zip was extracted, its five manifest hashes verified, and packaged VRAM returned UNSUPPORTED with exit 0 on this build PC. This is no hard ceiling or shipped chat. See [raw-text ledger](TEXT_PROBE_VERIFICATION.md).
- [x] **Desktop redesign, 2026-10-03.** Six views with saved setup, chats, settings and Proof history; native file pickers; replies labeled with the engine that wrote them; a live Proof that runs `rend-cli perf-launch --cap-mib` around `ai --engine rend --budget-mib` and parses a new `rend-stats` line; per-material peak capture in `BudgetTracker`; prompt-reading progress from the decoder; and the audit's app bugs fixed (report save location, GenPerf passing the file, unsupported features disabled, answer length, engine errors shown, console window in release builds). Verified on Windows with Rust 1.98.1:
  - full workspace build;
  - 63 default tests (5 live tests ignored);
  - strict Clippy and formatting;
  - each view opened with example saved state on one Windows 11 PC.

  **Live run, same day:** on this 8 GB, 4-core PC, the release app was driven through its accessibility tree with the verified Qwen Q3 model (see [desktop evidence](evidence/2026-10-03-desktop/README.md)):
  - Rend-engine chat answered in the app.
  - Proof fit a Windows-enforced 16 MiB limit (whole-process peak 10.3 MiB, Rend's count 0.93 MiB).
  - Proof at 8 MiB was reported as "Didn't fit".
  - Enter, Esc and Ctrl+N worked from the keyboard.
  - Chats and setup progress survived restarts.

  The external engine was also covered:
  - The pinned llama.cpp engine installed from Settings and answered in Chat.
  - Both live external-engine tests passed.
  - **Matched comparison** under the same Job Object: at 2048 MiB, llama.cpp peaked at 323 MB committed versus Rend's 10.9 MB (Rend about 8× slower). At 16 MiB, llama.cpp could not start while Rend completed.
  - The two greedy outputs diverged after " Paris", contrary to the 25 Sep parity note; not yet investigated.
  - This is one prompt on one machine, not the SCF release decoder or a WAI result.

  Not done: the optional `tensor-probe` build, the packaged zip on a clean host, Linux and macOS GUIs, a real screen reader, and novice testing.
- [x] **Desktop rebuild on Tauri 2 + React, 2026-10-03.** Same backend and features, new Codex-style monochrome interface (see [BRAND](BRAND.md) and [BEGINNER_UX](BEGINNER_UX.md)). The interface builds into `crates/rend-app/ui/dist`, which the binary embeds; CI and all three packaging scripts build it first. Verified on Windows with Rust 1.98.1 and Node 22: interface typecheck and build, workspace build, default tests, strict Clippy and formatting. The release build, driven through UI Automation with the verified Qwen Q3 model, streamed a Rend-engine answer with its live memory count (1.2 MiB peak under 16 MiB), stopped an answer, ran Proof (fit at 16 MiB with a 10 MiB whole-process peak; didn't fit at 8 MiB) and got a llama.cpp answer ([evidence](evidence/2026-10-03-desktop-tauri/README.md)). Not done: the Windows zip rebuilt with this version, Linux and macOS GUI runs beyond CI, a screen reader, clean hosts and novices.
- [x] **Desktop installers, 2026-10-04.** `scripts/build-installer.sh` uses Tauri's bundler with `rend-cli` as a sidecar: NSIS per-user setup on Windows, `.deb` and AppImage on Linux, `.app` and `.dmg` on macOS. CI builds all three and installs, launches and removes each on a fresh runner (Linux in a clean Ubuntu container). On the Windows build PC, the setup installed to `%LOCALAPPDATA%\Rend`, the installed app ran Proof (fit at 16 MiB), and uninstall removed the app while keeping the downloaded model ([evidence](evidence/2026-10-04-installer-default-location/README.md)). Unsigned: SmartScreen and Gatekeeper will warn. Not done: code signing, interactive and upgrade installs, clean-host novice install.
- [ ] Full desktop workspace build/lint/tests on Linux; clean-host verification on both platforms.
- [ ] GUI launches on clean Linux and Windows; model download → chat → Proof manually tested.
- [ ] Novices complete guided install → model → engine → chat → Proof without a terminal, can explain what Proof measured, and can recover from no-gain/error states; see `BEGINNER_UX.md`.
- [ ] Consumer bottleneck diagnosis and one reversible, task-specific editing/game/lag policy measured against OS defaults on a target 8–16 GiB PC; report load, frame, responsiveness, heat and battery separately where applicable. No universal gain claim.
- [ ] True SCF-integrated decode and matched local AI A/B; WAI from useful work.
- [ ] MoE live decode, real 3B/7B comfort and memory peak verified.
- [ ] GenPerf and independent Boost IO gains repeated on target PCs; ffmpeg NO GAIN published.
- [ ] Signed offline license validation and release terms approved.
- [ ] GGUF AppImage/deb and Windows zip built, inspected, installed and exercised.
- [ ] GPU offload soaked on real hardware before any VRAM GREEN.
- [ ] macOS core/CLI/GUI compiled and tested on Intel and Apple Silicon; signed/notarized clean-host package and truthful Metal states.
- [ ] Workstation multi-job admission and live DRAM/VRAM Proof under equal limits, with latency/fairness evidence.
- [ ] Physical rack failure-isolation and multi-node admission tests; data-center security, deployment and availability gates.

Customer discovery and clearly labeled preview demos can proceed. Paid claims, release and scale should wait for the blocked product and hardware gates, including distinct consumer editing/game/thermal and workstation tests; an AI tensor experiment is not proof of those outcomes.
