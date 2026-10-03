# UX parity

The founder requires beginner-first use, from first launch through a local result and understandable Proof. [BEGINNER_UX.md](BEGINNER_UX.md) specifies the full guided journey, ordinary-language copy, error/no-gain states, accessibility and clean-host usability gate. This preview does **not** meet that gate.

**2026-10-03 redesign.** The desktop app now has six views. See [BEGINNER_UX.md](BEGINNER_UX.md) for what each does.

- **Start here** is a four-step setup. It is saved across restarts and only marks a step done after a real event.
- **Chat** keeps up to eight saved chats. Each reply is labeled with the engine that wrote it, and a memory gauge shows Rend-engine answers live.
- **Models** has native file pickers and shows each file's architecture, quantization and compatible engines.
- **Proof** runs a live answer in a separate process; on Windows a Job Object enforces the memory limit.
- **GenPerf** passes the chosen file to the app.
- **Settings** covers theme, text size, answer length, engine files, Silent Boost and the unverified license.

The new app compiles, passes its unit tests, and each view was opened with example saved state on one Windows 11 PC. That is not a live-model, clean-host or novice result.

Missing before parity with polished runners:

- a live Proof and Rend-engine chat exercised with a real model after this redesign;
- richer model metadata and memory guidance for more than one curated model;
- tray integration and live MoE Proof;
- verified screen-reader semantics (AccessKit is enabled but untested);
- installation on Linux and macOS for this change;
- clean-machine novice QA.

The model and engine downloads have checksum verification and cancellation, but only the Windows build-PC path has been tested.
