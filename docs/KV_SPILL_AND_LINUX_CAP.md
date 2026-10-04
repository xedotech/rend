# KV spill and Linux process cap — 2026-10-04

This is a Stage 2/4 follow-up on the Linux build VM. It does not establish live model-fit CM, a resident DRAM ceiling, a released GGUF decoder, or a clean-host package. The `gguf` feature still fails at compile time.

## KV pin-or-spill inside the row-window decoder

`QwenSession` admits each new fp16 K+V entry under `Material::Kv`. When that admission does not fit, the oldest hot entry is written to a session spill directory and its lease is dropped. Attention rereads those bytes through a scratch buffer that is itself leased for the life of the session (one decoded K+V pair plus the file buffer). A failed spill write leaves the entry hot. A truncated or overlong spill file fails the reread. If nothing hot remains and the request still does not fit, decode returns an explicit rejection.

Unit tests in `qwen_window`:

- Two synthetic past entries, spilled, then attended: output bits match the all-hot path.
- A 16-byte budget holding two 8-byte entries spills the oldest to admit the next 8 bytes, then rejects a 24-byte request after the remaining hot entry is spilled. The spilled lanes reread as the original bits. A failed spill path (parent is a file, not a directory) keeps the lease.

This is owner-lease accounting for the decoder's KV vectors. It does not cap process RSS, allocator metadata, page cache, or a real Qwen forward. No GGUF was loaded for this measurement. Expert hot-set and activation recompute remain outside the decoder. CoolScheduler still paces only the external engine.

## Linux `perf-launch --cap-mib`

The command applies `RLIMIT_AS` in the child before `exec`. That limits the new program's virtual address space. It does not limit resident DRAM or page cache.

A cgroup v2 `memory.max` child is created only when `cgroup.subtree_control` already contains the `memory` token. On this VM that file is empty. Enabling it, including as root, returned `Device or resource busy` because the current cgroup still contains processes. The cgroup path is therefore implemented and unmeasured here.

| Check | Result |
| --- | --- |
| Host | Linux 6.12.94+ x86_64, MemTotal 16,398,384 kB, Rust 1.99.0. `cgroup.subtree_control` empty. |
| 64 KiB touch under `--cap-mib 256` | Exit 0. Method `rlimit-as`. `ru_maxrss` 1,409,024 bytes. Limit 268,435,456 bytes. |
| 64 MiB touch under `--cap-mib 8` | `malloc` returned NULL, child exit 2, CLI exit 1. Peak RSS 1,507,328 bytes because the touch never ran. Limit 8,388,608 bytes. |
| Workspace | `cargo test --workspace --locked` on Rust 1.99.0: rend-app 5 passed / 1 ignored network download, rend-cli 4 passed, rend-core 38 passed. `scripts/product-smoke.sh` PASS (structural DRAM CM 3.0 on a 3 MiB zero file, VRAM UNSUPPORTED, Silent Boost OFF). |
| `gguf` feature | `cargo check -p rend-core --features gguf` exit 101, compile error `gguf feature is not implemented`. |

`ru_maxrss` is the kernel's resident high-water mark for the child, in bytes after multiplying Linux's kilobyte report by 1024. It is not proof that the virtual cap was tight, and the rejected run's RSS is only the process that failed `malloc`.

## State

| State | Verdict |
| --- | --- |
| Implemented source | Decoder KV spill/reread and Linux `RLIMIT_AS` cap. Cgroup `memory.max` source is present and unused on this host. |
| Compiled | Stable Rust 1.99.0 workspace tests and Clippy `-D warnings` on `rend-core` and `rend-cli`. |
| Locally measured | Synthetic attention bit-match; 8 MiB virtual cap rejects a 64 MiB touch; 256 MiB cap allows a 64 KiB touch. |
| Release verified | **No.** Not a live decode under a resident ceiling, not a matched model A/B, not a package. |
