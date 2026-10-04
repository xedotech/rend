# Displacement upscale — 2026-10-04

Rend can build a denser displacement mesh from a regular height grid and Blender can import that mesh. This is bilinear resampling of the grid, then a binary STL. It is not a Blender viewport speedup, not Catmull-Clark subdivision, and not a CAD rebuild.

## What runs

`rend mesh generate` writes a `RENDHGT1` grid. `rend mesh upscale --factor 2|3|4` resamples it. `--resident window` keeps two source rows and one output row under the owner budget and writes the rest to disk. `--resident full` allocates the whole input and output. `--stl` streams a triangle mesh from those rows. `scripts/blender_height_upscale.py` generates a grid, upscales it, and imports the STL with Blender 4.0.2.

Corners of the source grid stay on the output grid. Windowed and full-resident output bytes match in the unit test.

## Measured on this machine

Linux 6.12.94+, 4 CPUs, MemTotal 16,398,384 kB, Rust 1.99.0, Blender 4.0.2. A 1,536×1,536 grid (9,437,184 data bytes) upscaled by 2 becomes 3,071×3,071 (37,724,184 height bytes).

| Path | Owner peak | Process VmHWM | Elapsed seconds, 3 runs |
| --- | --- | --- | --- |
| window, 1 job | 36,856 bytes | 3,112,960 bytes | 0.076, 0.129, 0.124 |
| full, 1 job | 47,161,348 bytes | 50,044,928 bytes | 0.172, 0.127, 0.123 |

The two elapsed sets overlap, so windowing is not a reliable speedup when both allocations fit. Asking for 4 jobs was slower on this grid because starting a worker per row cost more than the arithmetic; rows narrower than 16,384 output pixels stay on one worker.

Under a 32 MiB `RLIMIT_AS` cap the windowed path completed (owner peak 36,856 bytes, VmHWM 3,158,016 bytes). The full path aborted while allocating 37,724,164 bytes (process signal 6). That is a virtual-address cap, not a resident-DRAM ceiling.

Blender 4.0.2 imported a 2× upscale of a 96×96 grid: 36,481 vertices and 72,200 polygons, equal to the 191×191 grid. Import of that STL took about 0.013 s inside an already running Blender, plus 0.011 s reported by Blender's STL timer. A separate Blender subdivide of a 96×96 grid (`number_cuts=1`) took 0.047 s and produced 37,249 vertices. That modifier is a different operation from bilinear resampling, so the times are not a speedup claim.

## State

| State | Verdict |
| --- | --- |
| Implemented source | Heightfield generate/upscale, windowed residency, STL stream, Blender import script |
| Compiled | Rust 1.99.0 `rend` release binary and core tests |
| Locally measured | Identical window/full bytes on the unit grid; 32 MiB virtual cap separates the two paths; Blender imported the STL |
| Release verified | **No.** No viewport frame time, no FreeCAD run, no target-PC CAD project |
