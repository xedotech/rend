# Beginner-first desktop experience

**Founder addition after the original master prompt:** Rend must be easy for someone who has never used a local AI model, GGUF, a CLI or memory metrics. The intended product should make the journey from an idea to a useful local result understandable at each step. Visual polish is necessary, but a beautiful five-view shell without a completed guided flow does not satisfy this requirement.

## First ten minutes: a visible path

| Step | Screen and primary action | What Rend should explain in ordinary language | Completion evidence |
| --- | --- | --- | --- |
| 1 | Welcome → “Set up Rend” | Runs locally on this PC; helps manage demanding tasks within a memory limit; measured benefits vary by task and machine | User understands local/offline boundary and current preview limitation |
| 2 | Models → “Get a model” or “Use a model on my PC” | A model is the downloaded file chat uses; show required disk space, download size, publisher, progress and verification | Validated model selected; recovery from download interruption |
| 3 | Engine → “Install local engine” / automatic detection | The engine is what runs the model; show one click path where supported, license/provenance, available storage and clear manual fallback | Known compatible engine runs a small test locally; no shell command required in default path |
| 4 | Chat → “Try a question” | Choose a plain-language profile (“Use less memory” / “Balance speed and capacity”), stream output, show progress/cancel, save up to eight sessions | First token, final response, latency and memory peak; helpful failure handling |
| 5 | Proof → “Check how it ran” | Explain the memory limit, what stayed resident, useful result and whether the comparison is live or a structural file test | Per-plane evidence with the same workload identity; no false “doubled PC” conclusion |
| 6 | Optional → “Speed up a file-heavy app” / “Test background boost” | GenPerf launches an app through Rend; Silent Boost is opt-in for apps already running; both may show no gain | OFF/ON method and result, default-OFF Boost and easy stop |

Use a compact progress indicator and one primary action per step. Allow skipping, backing up, returning later and advanced settings without trapping the user. Onboarding state must persist and be recoverable if interrupted. For someone already holding a model, offer a local file picker rather than forcing another download. After the model and engine are present, the normal chat/proof path works offline. The optional engine download and model download require network only during setup.

## Plain words first, technical details one click away

| Technical term | First-level UI language | Optional “How this works” detail |
| --- | --- | --- |
| GGUF | Local model file | File format, publisher, hash, quantization and engine compatibility |
| DRAM / VRAM | Computer memory / graphics memory | Separate limits, peaks, method and spill accounting |
| CM | Capacity ratio for **this measured task** | `effective_addressable_bytes / peak_resident_on_plane`, units, model/task identity, limitations |
| WAI | Useful work under this memory limit | Declared work units/s, mean active jobs, peak GiB, sample period; unavailable when not measured |
| KV / weights / experts | Conversation memory / model parts | Live material policy, actual resident bytes, spill/recompute, quality/latency cost |
| Structural Proof | File-window check | Scans file through bounded buffer; says **nothing** about real model fit or speed |
| Live Proof | Measured result from a real task | Baseline, limits, hardware, quant, context, output, latency, error logs |

Do not display “5× faster” or “five times more RAM” for CM 5.0. Make a no-gain result easy to read without hiding it behind a technical tab. Never color-code outcome as the only explanation: use readable text labels and method notes. Use human-readable GiB/MB alongside exact bytes in export. Preserve raw JSON for technical buyers.

## Five views and all essential states

- **Chat:** clear start state (“Choose a model”), compatible engine status, profile descriptions and estimated memory, streamed tokens, stop button, nonzero engine exit surfaced, long-answer scroll, session picker/rename/delete with a limit of eight. Explain offline status after setup.
- **Models:** curated models with publisher, size/quant, approximate RAM guidance qualified by machine, search, disk scan, download progress, checksum/provenance, Use/Delete/Open folder and confirmation before destructive actions. Explain partial downloads, invalid files and insufficient storage.
- **Proof:** prompt for a real task/model when needed, separate DRAM and VRAM, “No graphics memory test available” instead of an error on CPU-only PCs, capacity explanation, WAI only from actual work, a readable comparison and clear difference between structural/live. MoE Default/Dense should state what changed and whether it affected a real decode. Copy, JSON export and history are secondary actions.
- **GenPerf:** choose a workload type and its program/input with a file picker, then launch. Show advisory warming status, measured OFF/ON if provided, scope (“only when launched through Rend”) and ffmpeg CPU encode no-gain example. Do not suggest all CAD apps will gain.
- **Settings:** temperature with a suggested default and an Advanced section; sidecar setup, model/watch folder pickers, local license state. Silent Boost is OFF until explicitly enabled after explaining it and showing a reversible Stop action and benchmark. A paid entitlement must show verified status or “Unverified,” never silently enable paywalled features.

At minimum, design and verify **empty, loading, success, error, unsupported and no-gain** states for each applicable view. Downloads and chat need cancellation and cleanup of partial state. Accessibility gates: keyboard navigation, visible focus, scalable text, contrast, semantic labels and success/error text independent of color. Avoid dev jargon in first-run and novice paths; make expert controls available without making them mandatory.

## Real usability gate

On clean Linux and Windows installs, give several novice users (target five, including an 8 GiB PC owner) the goal: “Set this up, ask a question locally, and tell me what Proof actually established.” Do not coach them or require a terminal. Record completion, time to first useful answer (target ≤10 minutes after prerequisites/network are available), wrong interpretations of CM, model/engine setup failures and attempts to recover. Revise the flow and rerun until novices complete it and correctly distinguish structural from live Proof. This is a **target test**, not a result in this repository.

**2026-10-03 redesign (current source).** The app has six views: Start here, Chat, Models, Proof, GenPerf and Settings.

- **Start here** replaces the pop-up guide. Its four steps (model, engine, first answer, Proof) are saved across restarts and complete only from real events.
- **Chat** keeps up to eight saved chats with rename and delete. Each reply is labeled with the engine that wrote it, and the external engine's errors are shown in the reply. A memory gauge shows what a Rend-engine answer holds.
- **Models** has a native file picker. It reads architecture and quantization from the GGUF header, labels which engines can run each file, and confirms deletes inline.
- **Proof** runs a live answer in a separate process, with a Windows Job Object enforcing the limit. It shows the peak, a per-material breakdown and untracked memory, and gives the capacity ratio only as a secondary, explained line. Structural checks sit under Advanced.
- **Every view** has designed empty, error, unsupported and no-gain states.
- **Keyboard:** Ctrl+1–6, Ctrl+N, Ctrl+O, Enter to send, Shift+Enter for a new line and Esc to stop, plus text size, dark/light/system themes and visible focus rings on custom widgets.

This redesign compiles and passes its unit tests. On one 8 GB Windows 11 PC, the release app was then driven through its accessibility tree with the verified model (see the [desktop evidence](evidence/2026-10-03-desktop/README.md)):
- choose the model, get a Rend-engine chat answer, run Proof (fit at 16 MiB, didn't fit at 8 MiB);
- keyboard send, stop and new chat;
- state restored after a restart.

AccessKit exposes the controls with their names, but no screen-reader user has tried it. That run was on the build PC, not a clean host, and the external engine wasn't exercised. The paragraph below describes the earlier preview.

Earlier source contained five modes and a four-step explanatory onboarding guide with simple empty-state actions. The Windows GUI compiles and its visible guide, Settings, Models and Proof were inspected on one build PC. The curated Qwen model and pinned Windows CPU engine each passed full size/SHA-256 download checks; headless desktop-backend tests streamed real answers and stopped a worker (see [engine verification](WINDOWS_ENGINE_VERIFICATION.md)). The Settings action can now fetch the engine on demand. This does **not** establish a complete beginner journey: visible Chat Send, keyboard accessibility, scalable text, clean-host setup and novice comprehension have not passed. The guide saves a marker when closed, but its current step is not restored after interruption and Close does not verify setup; native file dialogs and persistent chat history are missing, and text appeared small/tightly spaced. Do not mark the beginner journey complete from source, automated backend tests or a single operator inspection.
