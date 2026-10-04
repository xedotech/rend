# Evidence — `rend diagnose` on Windows (2026-10-04)

First live run of the read-only "This PC" scan, from the release CLI build on
the branch `redesign/desktop-ui`.

## Machine (taken from the scan itself)

- Windows 11, build 22621, x86_64
- Intel(R) Core(TM) i5-7300U CPU @ 2.60GHz — 4 logical / 2 physical, 2712 MHz
  base, 2611 MHz reported at scan time, SSE4.2/AVX/AVX2/FMA
- 7.9 GiB RAM, ~75% in use, page file `C:\pagefile.sys`
- C: fixed NTFS, 87.0 GiB free of 237.7 GiB (system drive, media `unknown`)
- Intel(R) HD Graphics 620, driver 31.0.101.2140, `dedicated_bytes: null`
  (integrated GPU shares system memory — honest null, not a fake VRAM figure)
- Balanced power plan, plugged in, battery 100%
- WebView2 present, not elevated

## Commands run

```text
cargo build --release -p rend-cli
target\release\rend-cli.exe diagnose          > scan.txt
target\release\rend-cli.exe diagnose --json   > scan.json
```

## Wall time

`diagnose --json` completed in ~0.6 s wall time (`duration_ms` field in the
JSON: 511 ms — the rest is process start/print). The scan itself reports
~0.5 s.

## Verified

- Exit code 0 for both text and JSON runs, with findings present
  (findings are information, not process failures).
- `scan.json` parses as valid JSON (Node `JSON.parse`), contains
  `"schema":1`, and emits `null` for unmeasured fields rather than omitting or
  inventing them (e.g. `gpus[0].dedicated_bytes: null` on the iGPU).
- Findings reported on this machine:
  - `ram_8gb_class` (check) — 7.9 GiB total.
  - `gpu_no_dedicated` (note) — no dedicated GPU memory.
- Read-only scan; nothing changed; no performance claim.

## Redaction

The scan output contains no user profile paths on this machine
(`C:\Users\THIS PC` occurrences: 0 — verified by grep), so no redaction was
required. Had any profile path appeared it would have been rewritten to
`C:\Users\you`.

## Limits of this evidence

A structural scan on one laptop. It does not show any speed-up, RAM increase,
thermal or FPS change, and `media: unknown` on C: means the SSD/HDD query did
not return a verdict — the report says so instead of guessing.
