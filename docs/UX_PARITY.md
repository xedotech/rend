# UX parity

The founder requires beginner-first use, from first launch through a local result and understandable Proof. [BEGINNER_UX.md](BEGINNER_UX.md) specifies the full guided journey, ordinary-language copy, error/no-gain states, accessibility and clean-host usability gate. This preview does **not** meet that gate.

**2026-10-03 rebuild.** The desktop app is now Tauri 2 with a React interface in a Codex-style monochrome design: a sidebar of chats, a composer-first Chat with a live memory panel, Proof, Models, Launch an app, Settings and a Ctrl/⌘ K palette. See [BEGINNER_UX.md](BEGINNER_UX.md) for what each does.

On one 8 GB Windows 11 PC, the release build streamed a Rend-engine answer with its live memory count, stopped an answer, ran Proof (fit at 16 MiB, didn't fit at 8 MiB) and got an answer from the llama.cpp engine, all driven through UI Automation. That is not a clean-host or novice result.

Missing before parity with polished runners:

- richer model metadata and memory guidance for more than one curated model;
- multi-turn context for the Rend engine (it answers each question on its own, because it reads prompts at seconds per token);
- tray integration and live MoE Proof;
- a real screen-reader user (the web view exposes named controls, checked through UI Automation);
- installation on Linux and macOS for this change;
- clean-machine novice QA.

The model and engine downloads have checksum verification and cancellation, but only the Windows build-PC path has been tested.
