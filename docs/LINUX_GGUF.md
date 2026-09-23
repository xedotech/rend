# Linux GGUF

Lean source can invoke a locally installed `llama-cli` through `REND_LLAMA_CLI`; no engine is bundled. `FEATURES=gguf` AppImage/deb scripts fail because the in-process decoder is not implemented, and `rend-core --features gguf` fails at compile time to prevent mislabeled artifacts. The GGUF release gate requires a real decoder, isolated RSS telemetry, smoke inference on a known model and an artifact inspection that proves engine inclusion.
