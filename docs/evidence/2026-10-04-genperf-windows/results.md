# Raw measurements — Windows GenPerf (2026-10-04)

Machine: Windows 11 build 22621 · i5-7300U 2.60 GHz (4 logical / 2 physical)
· 7.9 GiB RAM (76% in use at scan time) · C: fixed NTFS, media "unknown" ·
on battery, Balanced plan. See `scan.txt` / `scan.json` (`rend diagnose`).

Test file: `C:\Users\THIS PC\AppData\Local\Rend\models\
qwen2.5-0.5b-instruct-q3_k_m.gguf` — 432,041,824 bytes (412.0 MiB).

## Read-ahead throughput (`rend perf-launch --prefetch FILE -- whoami.exe`)

Sequential warm-ish runs (file recently read, ~1.8 GiB RAM free):

| run | time | rate |
| --- | --- | --- |
| 1 | 0.225 s | 1,831 MiB/s |
| 2 | 0.266 s | 1,549 MiB/s |
| 3 | 0.684 s | 602 MiB/s |

## Reader A/B after cache eviction (`churn-cache.ps1`, 6 GiB of system files)

OFF = fresh reader straight after churn. ON = churn, then
`perf-launch --prefetch` (advise measured), then the same reader.

| trial | advise rate | reader rate |
| --- | --- | --- |
| OFF 1 | – | 1,139 MiB/s |
| ON 1 | 1,158 MiB/s | 765 MiB/s |
| OFF 2 | – | 515 MiB/s |
| ON 2 | 886 MiB/s | 599 MiB/s |

The advise run after churn reads at 0.87–1.13 GiB/s — the disk's own sequential
rate on this machine. Post-advise reader times (599–765 MiB/s) sit **inside
the OFF spread** (515–1,139 MiB/s): no reliable end-to-end reader gain is
measurable on this machine. With ~1.8 GiB of free RAM the standby list is
small and contested; the warmed file does not stay cleanly resident.

## Directory warm-up (`perf-launch --prefetch-dir`)

`b11160` engine directory: `advised 23 files, 29.8 MiB in 0.136 s` (bounded:
512 files / 2 GiB caps in code).

## Priority under CPU saturation

Burners: 4 × `powershell -File burner.ps1` (`while($true){}`), one per logical
CPU. Probe: `counter.ps1` busy-loop, 15 s per trial, launched through
`rend perf-launch` with/without `--priority` (same
`genperf::raise_priority` the app calls — `SetPriorityClass`,
ABOVE_NORMAL_PRIORITY_CLASS).

Interleaved trials:

| trial | iterations | iter/s |
| --- | --- | --- |
| OFF 1 | 1,539,756 | 102,635 |
| ON 1 | 4,621,345 | 308,023 |
| OFF 2 | 1,905,037 | 126,936 |
| ON 2 | 4,149,129 | 276,563 |
| OFF 3 | 1,186,929 | 79,108 |
| ON 3 | 4,563,957 | 304,209 |

Idle baselines (no burners): 135,381 · 140,301 · 138,748 · 230,111 iter/s —
single-core throughput itself drifts with the laptop's clock, so OFF vs ON
**within the same saturated window** is the comparison that counts:
79–127K vs 277–308K iter/s ≈ **2.4–3.5× more work done**.

Real workload cross-check — `rend ai --engine rend --max-tokens 16`, same
interleave under burners:

| trial | total rate | decode rate |
| --- | --- | --- |
| OFF 1 | 1.72 tok/s | 3.26 tok/s |
| ON 1 | 3.68 tok/s | 6.34 tok/s |
| OFF 2 | 1.54 tok/s | 2.47 tok/s |
| ON 2 | 3.64 tok/s | 6.28 tok/s |

≈ **2.3×** the OFF throughput while contention lasted. The boost applies to
the spawned process for its lifetime only; it does not persist, reserve
cores, or help when the CPU is not saturated.
