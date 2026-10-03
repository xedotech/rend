# UX parity

The founder requires beginner-first use, from first launch through a local result and understandable Proof. [BEGINNER_UX.md](BEGINNER_UX.md) specifies the full guided journey, ordinary-language copy, error/no-gain states, accessibility and clean-host usability gate. This preview does **not** meet that gate.

**2026-10-03 redesign.** The desktop app now has six views. See [BEGINNER_UX.md](BEGINNER_UX.md) for what each does.

- **Start here** is a four-step setup. It is saved across restarts and only marks a step done after a real event.
- **Chat** keeps up to eight saved chats. Each reply is labeled with the engine that wrote it, and a memory gauge shows Rend-engine answers live.
- **Models** has native file pickers and shows each file's architecture, quantization and compatible engines.
- **Proof** runs a live answer in a separate process; on Windows a Job Object enforces the memory limit.
- **GenPerf** passes the chosen file to the app.
- **Settings** covers theme, text size, answer length, engine files, Silent Boost and the unverified license.

The new app compiles and passes its unit tests. On one 8 GB Windows 11 PC, the release app completed model selection, a Rend-engine chat and a live Proof with the verified model (see the [desktop evidence](evidence/2026-10-03-desktop/README.md)). That is not a clean-host or novice result.

Missing before parity with polished runners:

- the external engine exercised in the new app;
- richer model metadata and memory guidance for more than one curated model;
- tray integration and live MoE Proof;
- a real screen-reader user (AccessKit exposes the controls with names, checked through UI Automation);
- installation on Linux and macOS for this change;
- clean-machine novice QA.

The model and engine downloads have checksum verification and cancellation, but only the Windows build-PC path has been tested.
