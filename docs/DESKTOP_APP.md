# Desktop app (2026-09-27 redesign)

**Status: implemented, compiled on Linux, Windows and macOS (CI), and exercised end to end on Linux under Xvfb with the real Qwen2.5-0.5B model. Not novice-tested or clean-host verified.**

## Design

- **One design system with the web console:**
  - Tokens: ink, surface, well, hairline, mint accent, blue secondary, amber warning and red danger.
  - Fonts: Inter for text and JetBrains Mono for numbers, embedded under the OFL (licences in `crates/rend-app/assets/fonts`).
  - Themes: dark and light, with the choice persisted.
- **Layout:** a sidebar with a label and a plain-language hint per view, plus setup progress. The content area uses cards, one primary action per step, and technical detail one level down.
- **Language:** plain words first. "Capacity multiple", "Hard memory limit" and "Computer memory (DRAM)" come first; mechanisms and raw bytes sit in *How it was measured*.

## Views and states

| View | What it does | States designed |
| --- | --- | --- |
| Start here | Three-step journey (model → question → proof), machine card (RAM, class, CPU, which hard limit this OS supports), "does / doesn't" honesty list | fresh, in progress, all set |
| Chat | Rend engine (default) or an external engine; **Hard memory limit** runs each answer as a separate process under the OS ceiling; streaming, Stop, suggestions, up to 8 sessions | no model, empty, thinking, streaming, answered with measured stats, stopped, limit too tight |
| Models | Verified curated download with progress/cancel; local list with size and **engine compatibility** (Qwen2 runs in Rend, other architectures need an external engine); Use and confirmed Delete | empty folder, downloading, verified, unreadable file |
| Proof | **Live proof**: a real 8-token answer under a chosen kernel limit gives CM = model bytes / kernel peak, GREEN only when enforced. VRAM card says "Not supported yet". Structural checks under Advanced | none yet, running, GREEN, YELLOW (unenforced OS), RED (limit too tight or failure), history |
| Scale out | Start this computer as a node (limit, job slots, port, LAN sharing requires a 12+ char token, optional fleet join), live node status, open the web console; watch a fleet | idle, starting, running, node exited, fleet unreachable, node vs fleet address |
| GenPerf | Launch through Rend with optional file preparation | ready, launched, prepare failed, measured no-gain note |
| Settings | Appearance, engines, external engine download (Windows), Silent Boost (default off), license (unverified), folders, restart the guide | — |

Helper processes (capped answers and nodes) exit with the app. On Linux this uses `PR_SET_PDEATHSIG`; on Windows the Job Object is kill-on-close.

## Exercised on Linux (Xvfb, 1240×820, real model)

| Step | Result |
| --- | --- |
| First launch | Start here, 0 of 3 done ([app-home-done.png](screenshots/app-home-done.png) shows the finished state) |
| Models | The local model is listed with its "REND ENGINE" chip; **Use** selects it and persists it ([app-models.png](screenshots/app-models.png)) |
| Chat, 64 MiB hard limit | "A memory limit is a limit on the amount of memory a program can use…": 25 tokens in 19.0 s, **kernel peak 29.2 MiB of 64 MiB**, cgroup v1 ([app-chat-answer.png](screenshots/app-chat-answer.png)) |
| Proof, 32 MiB limit | GREEN, **50.4×** (412 MiB model, kernel peak 8.17 MiB, warm cache) ([app-proof-done.png](screenshots/app-proof-done.png)); light theme run 52.0× ([app-light-proof.png](screenshots/app-light-proof.png)) |
| Scale out | The node started under a 256 MiB kernel limit (192 MiB admission). The fleet view showed 3 of 3 nodes and a 144 MiB total ([app-scale-running.png](screenshots/app-scale-running.png)). Killing the app took the node down with it |

The warm-cache Proof figures are higher than a cold run would give: on cgroup v1, pages another process already cached stay charged to that process. The app says so in *How it was measured*. The strict cold-cache floor is in [LINUX_CEILING_VERIFICATION.md](LINUX_CEILING_VERIFICATION.md).

## Open

- Native file pickers, session rename/delete, persistent chat history.
- Verified keyboard navigation. Ctrl+1–7 are bound but did not register under the window-manager-less Xvfb harness; Tab focus is egui's default.
- Screen-reader semantics.
- A person using the Windows and macOS builds on clean hosts.
- The five-novice usability test in [BEGINNER_UX.md](BEGINNER_UX.md).
