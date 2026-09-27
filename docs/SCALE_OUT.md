# Scale-out: PC → workstation → rack → data center

**Status: implemented source, compiled and locally measured with three nodes on one Linux VM. No multi-host, rack or data-center measurement exists yet.**

## Pieces

- **`rend serve`** turns one host into a node:
  - It loads a GGUF model once. The parsed index and tokenizer are shared, and each job opens its own file handle.
  - At startup it runs two real decode positions to calibrate a per-job **envelope**: the measured base working set plus 25% margin, plus the exact f16 KV bytes per position. This is based on the model, not a guess.
  - Each request reserves its envelope from the node's hard `BudgetTracker` ceiling and then decodes under its own per-job tracker of that size. Job slots cap CPU concurrency.
  - A request that does not fit waits in a bounded queue, then gets an explicit rejection: `429` queue full, `503` timeout, or `400` larger than the ceiling. The node never overcommits.
  - `--cap-mib N` relaunches the node inside a kernel ceiling (`rend_core::ceiling`). The node then reports the kernel's own charge and peak.
- **`rend fleet`** is a coordinator with no model:
  - Nodes are pinned with `--node URL` or `--nodes-file`, or they join themselves with `rend serve --join URL --advertise URL` and heartbeat every 10 s. Silent nodes expire after 45 s.
  - Each request goes to the healthy node with a free slot and the most free envelope bytes. If that node's admission control rejects it, the fleet tries the next one. Only when every node rejects does the client get `503`.
- **API** (the same on nodes and fleets):
  - `POST /v1/chat/completions` (OpenAI-compatible, SSE streaming), `GET /v1/models`, `GET /v1/status` (JSON with live Proof), `GET /metrics` (Prometheus), `GET /v1/health`, and `GET /`, the web console.
- **Security:**
  - The default bind is loopback. Binding anywhere else requires `--token` (a bearer token, compared in constant time).
  - Requests are bounded: 16 KiB of headers, 1 MiB of body, a 30 s read timeout and a connection cap.
  - Terminate TLS at a reverse proxy; node URLs are `http://` only.
  - The console uses a strict CSP and `textContent` rendering.

## Live Proof on a node

- **CM** is model bytes (addressed by every decoded token) divided by the physical peak.
- The physical peak is the **kernel cgroup peak, including page cache**, when the node runs under `--cap-mib`. Otherwise it is the process peak RSS, and the status can be at most YELLOW.
- **GREEN** requires completed work under a kernel ceiling.
- **WAI** uses the contract formula: completion tokens/s × mean active jobs ÷ peak GiB. Its units are always shown next to it.
- The VRAM plane is not reported; it is unsupported.

## Measured: three capped nodes and one fleet on one VM (2026-09-27)

The raw files are in `evidence/2026-09-27-fleet/`.

**Setup:** three `rend serve` nodes (`rack1-n1..3`), each launched with `--cap-mib 64 --max-jobs 1 --max-queue 4` (admission ceiling 48 MiB). They joined a `rend fleet` dynamically. The model is the verified Qwen2.5-0.5B Q3_K_M. The machine is a 4-thread, 15.7 GiB VM.

**Calibration:** the base working set was 1,355,244 bytes, and the envelope for 128+128 tokens came to 4,500,972 bytes.

**Six concurrent chats:** all 6 completed with correct answers, spread across the three nodes. Requests beyond one job per node queued, for up to 20.6 s, rather than overcommitting. Each node's live Proof showed **GREEN, CM 6.44**: a 432 MB model decoded while the kernel held the whole node process to a 64 MiB peak, page cache included.

**Twenty concurrent chats (overload):**
- 15 completed and **5 were rejected** with explicit `503 no_capacity` after every node refused.
- Per node: completed 7–10, queue-full 5–6 and timeout 3–4.
- Reserved peaks stayed at 2.4–3.4 MB of the 48 MiB ceilings. No node was OOM-killed and no job failed.

**Throughput** is CPU-bound. Three concurrent 4-thread jobs share 4 cores, which gives about 1 aggregate completion token/s. This is not a speed claim.

Screenshots: `screenshots/console-node.png`, `screenshots/console-fleet.png` and `screenshots/console-node-mobile-light.png`.

## What this does not show yet

- **Multi-host:** it has not run across separate physical hosts, network partitions, or at rack scale (tens to thousands of nodes). The fleet caps membership at 4096 and polls every node every `--poll-ms`. That is fine for a rack but untested beyond a few nodes.
- **GPU nodes:** there is no VRAM plane. Nodes are DRAM-only until a live GPU backend exists (`GPU_SOAK.md`).
- **Models:** only Qwen2-architecture GGUF models run. Sampling is greedy only.
- **Operations:** there is no persistence, authentication beyond a shared bearer token, TLS, or multi-tenant isolation. Do not expose a node to the internet.
