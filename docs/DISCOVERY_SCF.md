# Discovery and prior art distance

SCF's intended unit is a material-aware, hard-ceiling admission decision across weights, experts, KV, activations and ordinary heap, with a proof per memory plane. This is a proposed combination and product boundary, **not a claim of patent novelty or implementation superiority**.

| Work | Established contribution | Rend distance / overlap |
| --- | --- | --- |
| [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180) | KV cache blocks and efficient serving | Rend needs equivalent serious KV management; current pinned/spill stub is weaker. |
| [FlexGen](https://arxiv.org/abs/2303.06865) | GPU/CPU/disk offload and compression for LLM inference | Strong overlap with out-of-core weight ambition; Rend must prove laptop workload comfort and material-wide policy, not merely rename offload. |
| [ZeRO-Infinity](https://arxiv.org/abs/2104.07857) | Heterogeneous offload for large-scale training | Overlap on hierarchical placement; Rend targets PC inference and general IO, with measured per-plane procurement Proof. |
| [FluxMoE](https://arxiv.org/abs/2604.02715) | Decoupled expert residency in MoE serving | Direct overlap. The present hot set is structural; live decoding/trading is unbuilt. |
| OS paging, ramdisks, “SoftRAM” folklore | Generic pages, cache and/or storage claims | Rend must report owned working-set accounting and workload outcomes, never claim universal RAM expansion. |
| Ollama / LM Studio | Local model runner and library UX | Rend's differentiator must be verified hard semantic budget and Proof, neither of which is integrated into the external engine today. |

Before claiming distinct performance, run a matched comparison on the same machine/model/quant/context and publish misses.
