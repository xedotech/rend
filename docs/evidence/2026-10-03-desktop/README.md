# Desktop redesign: live run on one Windows PC (2026-10-03)

**Machine:** Windows 11, 8 GB RAM (7.9 GiB usable), 4 cores. This is the build PC, not a clean host.

**Binaries:** release build of branch `redesign/desktop-ui`, run from the target directory (not the packaged zip).

**Model:** `qwen2.5-0.5b-instruct-q3_k_m.gguf`.
- Downloaded from `Qwen/Qwen2.5-0.5B-Instruct-GGUF` at revision `9217f5db79a2`.
- Size 432,041,824 bytes and SHA-256 `590d2479…1469d0` both matched the pinned values.
- Saved to `%LOCALAPPDATA%\Rend\models`.

## The Proof pipeline from the CLI

The app runs this command for a live Proof on Windows:

```
rend perf-launch --cap-mib N -- rend ai --engine rend --raw --budget-mib N --model … --prompt "The capital of France is" --max-tokens 4
```

| Limit | Result | Whole process (Job Object peak commit) | Rend's count (owner peak) | Log |
| --- | --- | --- | --- | --- |
| 16 MiB | Fit: 4 tokens, " Paris, and it", 9.7 s decode | 10,838,016 B | 972,784 B (weights 262,144, KV 98,304, activations 612,336) | [live-proof-cap-16-mib.log](live-proof-cap-16-mib.log) |
| 8 MiB | Did not fit: `memory allocation of 1372758 bytes failed`, exit 1 | 8,306,688 B | not reported | [live-proof-cap-8-mib.log](live-proof-cap-8-mib.log) |

Most of the whole-process peak (about 9.4 MiB at 16 MiB) is outside Rend's budget tracker: runtime, code and buffers that Rend does not lease. The Proof screen shows this as "Not tracked by Rend". It also computes the capacity ratio from the whole-process peak, not from Rend's count.

## The app, driven through its accessibility tree

The release app was driven through Windows UI Automation. It exposes its widgets through AccessKit, so the steps below used the same names a screen reader would announce. Text in the chat box was entered with real keystrokes.

1. **Start here** showed "Setup · 0 of 4 done" and this PC's memory, system and core count.
2. **Models** listed the file as "Qwen2 · Q3_K_M", and "Use this model" selected it.
3. **Chat (Rend engine, 16 MiB limit)** answered two questions:
   - "What is 17 × 23?": 105 tokens · 2 min 35 s · held at most 2.3 MiB ([screenshot](app-chat-rend-engine.png)).
     - The 0.5B model's answer was wrong (68). The suggested question was replaced afterwards.
     - That build counted the end-of-text token; it's now excluded.
   - "Name three planets in our solar system.": "The three planets in our solar system are Mercury, Venus, and Earth." 15 tokens · 38.8 s · held at most 1.2 MiB ([screenshot](app-chat-rend-engine-planets.png)).
   - Setup advanced after the first answer.
4. **Proof at 16 MiB** read "The answer fit inside a 16 MiB limit."
   - Whole-process peak 10 MiB, Rend's count 950 KiB, 9.4 MiB not tracked by Rend.
   - Capacity ratio 40× ([screenshot](app-proof-16-mib-fit.png)).
   - Setup reached "Setup complete".
5. **Proof at 8 MiB** read "Didn't fit · The answer needed more than 8 MiB" ([screenshot](app-proof-8-mib-did-not-fit.png)).
6. **Keyboard:**
   - Typing a question and pressing Enter sent it.
   - Ctrl+N during an answer showed "Stop the current answer before starting a new chat."
   - Esc stopped an answer ("Answer stopped.").
7. **Choose a file on this PC** opened the native "Choose a model file" dialog.
8. **Restarts:** after restarting the app with the same state file, the chats, chosen model and setup progress came back.

These runs found defects that were fixed in the same branch:
- The notice overlapped Dismiss in the narrow chat column, then stretched to full height.
- Status chips and the gauge were invisible to the accessibility tree.
- A wrong-answer suggested question.
- A stale "about 5 s per token" claim. This PC measured roughly 1.5–2.5 s per token.
- An off-by-one token count.
- A suggestion that didn't enable Send until the next input event.
- "0 tokens" and "0 s" shown for a run that stopped before answering.

## External engine and a matched memory comparison

**Install.** Settings → "Get llama.cpp (19 MB, verified)" downloaded the pinned `llama-b11160-bin-win-cpu-x64.zip`, verified it and installed it. Settings then showed "Ready · llama-completion.exe".

**Chat.** With the external engine selected, "Name three planets in our solar system." was answered in 4.3 s, labeled "llama.cpp · external" and "memory not managed by Rend" ([screenshot](app-chat-external-engine.png)).

**Live tests.** `cargo test -p rend-app -- --ignored external_engine` passed both tests: a labeled streamed answer, and Stop with cleanup.

**Matched comparison.** Same model, raw prompt "The capital of France is", 4 new tokens, greedy, each process under `rend perf-launch --cap-mib N` (Windows Job Object, kernel peak commit):

| Engine | Cap | Exit | Peak commit | Wall | Output | Log |
| --- | --- | --- | --- | --- | --- | --- |
| llama.cpp b11160 (`-c 512 -b 32 -no-cnv`) | 2048 MiB | 0 | 323,096,576 B | 1.7 s | " Paris. It is" | [log](ab-llama-cpp-b11160-cap-2048.log) |
| Rend engine (`--budget-mib 2048`) | 2048 MiB | 0 | 10,866,688 B | 13.2 s | " Paris, and it" | [log](ab-rend-engine-cap-2048.log) |
| llama.cpp b11160 | 16 MiB | 1 | 15,998,976 B (at the cap) | 0.4 s | none | [log](ab-llama-cpp-b11160-cap-16.log) |
| Rend engine (`--budget-mib 16`) | 16 MiB | 0 | 10,895,360 B | 13.8 s | " Paris, and it" | [log](ab-rend-engine-cap-16.log) |

What this run shows:
- Under the same enforced limit, the external engine could not start at 16 MiB, while Rend's engine completed the task.
- Rend's peak commit was about 30× lower, and it was about 8× slower.
- This is one prompt on one machine, with 4 tokens.

One open question: the two greedy outputs diverge after " Paris". `BENCHMARKS.md` (25 Sep) reports greedy parity on this prompt. This run used `-c 512 -b 32` for llama.cpp; the cause of the difference is not investigated here.

## Not covered here

- The packaged zip and a clean host.
- Linux and macOS GUIs.
- A real screen reader.
- Novice users.
