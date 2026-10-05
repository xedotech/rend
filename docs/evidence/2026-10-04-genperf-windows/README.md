# Evidence — GenPerf "Launch an app" on Windows (2026-10-04)

First measured run of the two Windows launch mechanisms, from the release
CLI build on branch `redesign/desktop-ui`. Everything below ran through the
same `rend_core::genperf` code the app calls.

## What shipped

- `genperf::advise` on Windows: `CreateFileW` with
  `FILE_FLAG_SEQUENTIAL_SCAN`, then an end-to-end `ReadFile` loop through one
  reusable 1 MiB buffer — the user-mode stand-in for Linux
  `posix_fadvise(SEQUENTIAL|WILLNEED)`. It returns real byte/time counters,
  and callers report `read_through` honestly (measured pull vs a hint).
  `advise_dir` warms a folder, bounded at 512 files / 2 GiB.
- `genperf::raise_priority`: `SetPriorityClass(ABOVE_NORMAL_PRIORITY_CLASS)`
  on the spawned child handle — a bigger CPU share while the machine is
  saturated, ending when the app exits.
- `launch_app`: the read-ahead runs on a second thread overlapping the
  spawn, then the reply states what actually happened
  ("Opened X. Read 412 MiB ahead at 1,158 MiB/s. Higher priority set.").
- CLI exercise path: `rend perf-launch [--prefetch FILE]
  [--prefetch-dir DIR] [--priority] -- PROGRAM`.

## Machine (from `rend diagnose`, see scan.txt / scan.json)

- Windows 11 build 22621, x86_64
- Intel i5-7300U @ 2.60 GHz — 4 logical / 2 physical cores
- 7.9 GiB RAM, ~76% in use (~1.8 GiB free) — a small, contested standby list
- C: fixed NTFS, media "unknown" (85 GiB free of 237.7 GiB)
- On battery, Balanced plan; not administrator

## Results (full log in `results.md`, scripts beside it)

**Read-ahead — mechanism real, no reliable end-to-end gain on this PC.**
After churning 6 GiB of system files through the cache, the advise read
pulled the 412 MiB model at 0.87–1.13 GiB/s — this disk's sequential rate.
A fresh reader then read it at 599–765 MiB/s, inside the OFF spread
(515–1,139 MiB/s). Warm reads ran 0.6–1.8 GiB/s. Ranges overlap; with
~1.8 GiB free RAM the warmed pages do not stay cleanly resident. The toggle
copies the honest framing: helps only when the app waits on the disk —
measurable on a slower disk or a colder cache, not proven here.

**Higher priority — real, measured ~2–3× under saturation.** With 4 busy
loops saturating the 4 logical CPUs, the probe's throughput went from
79–127K to 277–308K iterations/s (~2.4–3.5×), and the Rend engine's decode
from 1.54–1.72 to 3.64–3.68 tok/s (~2.3×). The same saturated window is the
valid comparison — idle single-core rates drifted (135–230K iter/s) with
the laptop's clock. No benefit without contention; ends with the process.

## Verified

- `cargo test -p rend-core`: genperf tests — whole-file read count,
  directory/missing-file errors, `advise_dir` caps, and a real spawned
  child's `GetPriorityClass == 0x8000`.
- `cargo test -p rend-app`: `launch_blocking` on a real spawn reports
  "MiB ahead at" + "Higher priority set."; serde default keeps
  `genperf_priority` off in old state files.
- CLI end-to-end: `perf-launch --prefetch` prints measured MiB/s;
  `--priority` prints "above normal set on the launched process".

## Limits of this evidence

One laptop, on battery, 76% memory pressure, media type unknown. The
priority ratio is a CPU-share measurement, not a promise of faster app
loads; read-ahead showed no end-to-end win here — both are mechanisms with
measured behavior, not guaranteed gains. No claim about games, FPS,
battery, or other machines.

## 2026-10-04 follow-up — Windows Silent Boost (power-plan assist)

`rend silent-boost` on Windows is now real and reversible: `start` saves
the active scheme GUID to `boost.winplan` and calls `PowerSetActiveScheme`
(High performance); `stop` restores the saved plan; `status` reports the
state file rather than guessing. `bench` times a fixed single-threaded
CPU probe OFF → ON → restore.

Three bench passes on this host (i5-7300U, AC power, Balanced → High
performance): 1.424→1.328 s (1.072×), 1.599→1.541 s (1.038×), 1.427→1.351 s
(1.057×). A small, consistent gain — the plan change is real and measured,
but on an AC-powered desktop-class workload it is modest; battery or
thermally throttled machines are where it should matter more. Honest
verdict printed either way. `powercfg /getactivescheme` confirmed the
switch and the restore on this PC.
