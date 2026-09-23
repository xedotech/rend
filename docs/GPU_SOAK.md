# GPU soak gate

On an actual 8–12 GB GPU, record device/driver, baseline free VRAM, competing processes, model/quant/context and synchronized device memory counters. Run matched default vs Rend decode with three repetitions and variable budgets; capture tokens/s, first-token latency, VRAM peak, host spill/RSS, quality and errors. Run `rend proof capacity --plane both` after the backend is integrated. Current expected result is DRAM structural only with an input, VRAM UNSUPPORTED, exit 0. Do not set GREEN from an adapter heartbeat alone.
