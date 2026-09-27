# Edge → workstation → rack

Edge: worker-isolated DRAM accounting, live 3B/7B decode windows, independent baseline, product UX and package validation. Workstation: same contracts on VRAM, host spill and real GPU soak. Rack: localhost per-job admission and expert placement only after one-workstation evidence. No multi-tenant SaaS or K8s scale claim is authorized by the current tree.


**2026-09-27:** the founder widened the scope to racks and data centers ([directive](FOUNDER_SCALE_DIRECTIVE.md)). `rend serve` and `rend fleet` now provide localhost-verified per-node admission and fleet routing ([SCALE_OUT.md](SCALE_OUT.md)). Next rack steps: multi-host runs on real separate machines, GPU nodes once the VRAM plane is live, and expert placement across nodes. Still no multi-tenant SaaS claim.
