# GPU workstation foundation

`MemoryPlane::Vram` has a separate hard budget type; it does not allocate actual GPU memory. `rend proof capacity --plane vram` prints UNSUPPORTED and exits 0 even if an adapter exists. The `gpu` Cargo feature is only a reserved switch. A genuine path needs adapter enumeration, byte-accurate device allocations, host spill accounting, workload admission and VRAM peak telemetry. DRAM CM cannot be copied into this plane.
