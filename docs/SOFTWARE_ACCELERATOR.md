# Software accelerator path

Profiles currently set context/batch (512/32 for `laptop-8g`, 1024/64 for `double-capacity`) and CoolScheduler can reduce batch when thermal/load hints cross thresholds. `llama-cli` is an external engine; no SCF tensor windows or decode QoS are connected to it. The feature is a path, not an accelerator claim.

Required before the label is justified: per-tensor GGUF offsets, bounded host windows, decoding that consumes them, mlock disabled, mmap on where safe, KV policy tied to each request, progressive token display, peak process RSS and memory pressure, quality/latency controls, and a matched naive A/B. IQ2/Q2/Q3 reduce storage at quality cost; published results must specify quant and context.
