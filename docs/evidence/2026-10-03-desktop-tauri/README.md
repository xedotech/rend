# Desktop app on Tauri + React, Windows run (2026-10-03)

One 8 GB, 4-core Windows 11 Pro PC (the build PC, not a clean host). Rust 1.98.1, Node 22, WebView2 from Windows. Model: the verified `qwen2.5-0.5b-instruct-q3_k_m.gguf` (432,041,824 bytes, sha256 `590d2479…69d0`). External engine: the pinned llama.cpp b11160 `llama-completion.exe`. A separate profile was used through `REND_STATE_FILE`.

The app was driven through Windows UI Automation. The WebView2 interface exposes its controls with the same names a screen reader announces ("Send", "Stop answer", "Run · about 20 s"). The message text was set through the text box's value. Screenshots are window captures.

| # | Step | Result |
| --- | --- | --- |
| 1 | Launch with model and engine present | First-run chat: headline, composer with model, engine and limit menus, three starter questions, setup line showing Model ✓ Engine ✓ ([01](01-first-run.png)) |
| 2 | Debug build, Rend engine, send a question | Answer started; live panel showed the engine's own count (866 KiB of 16 MiB) and prompt progress ([02](02-answer-streaming.png)). The unoptimized build was too slow to finish; Stop ended it and restored Send. |
| 3 | Release build, Rend engine, "Name three planets in our solar system." | "The three planets in our solar system are Mercury, Venus, and Earth." 15 tokens, 50.1 s, held at most 1.2 MiB under a 16 MiB limit; panel split 256 KiB model parts, 598 KiB working memory, 372 KiB conversation ([03](03-rend-engine-answer.png)) |
| 4 | Proof at 16 MiB | Fit, enforced by Windows. Whole-process peak 10 MiB; Rend's count 950 KiB; 9.4 MiB not tracked by Rend (runtime, code, buffers). Answer " Paris, and it" ([04](04-proof-fit-16mib.png)) |
| 5 | Proof at 8 MiB | Didn't fit: "Windows stopped the test process at the limit." ([05](05-proof-did-not-fit-8mib.png)) |
| 6 | Switch to llama.cpp in the composer, "What is 17 times 23?" | "17 times 23 is 391." in 3.1 s; the memory panel states that Rend doesn't manage or measure that engine ([06](06-llama-cpp-answer.png)) |

Screenshot 06 was taken after two small fixes found in this run: a user-stopped answer is no longer shown in error red, and the chat list's time no longer touches the title.

Not covered here: the packaged Windows zip of this version, Linux and macOS runs beyond CI, a screen-reader user, a clean host, and novice testing. The earlier egui app's run is in [2026-10-03-desktop](../2026-10-03-desktop/README.md).
