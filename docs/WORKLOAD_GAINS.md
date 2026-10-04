# Workload gains

The first independent reader A/B on this Linux VM **missed** at 0.931×. A repeat with `fsync` before each DONTNEED hint gave 1.013×, with OFF median 0.1444 s and ON median 0.1425 s. That pass called `posix_fadvise` and returned before the pages were resident. Trial spread exceeded that difference.

GenPerf now follows the launch contract: `posix_fadvise(SEQUENTIAL|WILLNEED)`, `readahead`, then one reused 1 MiB read so the launch waits until the file cache holds the bytes. The historical class targets (~3–5× CAD, ~2.8–3.6× photo) were **not** reproduced. What this machine did show, with `DONTNEED` between trials and an independent child reader:

| Class | Fixture | OFF median | ON read median | Read-phase ratio | Prefetch median | End-to-end prefetch+read |
| --- | --- | --- | --- | --- | --- | --- |
| CAD-class IO proxy | 32 MiB assembly plus 128×64 KiB part files | 0.0497 s | 0.0285 s | 1.745× | 0.0301 s | 0.848× (slower) |
| Photo stack | 16×4 MiB files | 0.0611 s | 0.0307 s | 1.992× | 0.0378 s | 0.892× (slower) |
| ffmpeg CPU encode | 60×512×512 YUV420P, libx264 medium | 1.0419 s | 1.0241 s | 1.017× **NO GAIN** | 0.0209 s | 0.997× |

CAD OFF trials 0.0431, 0.0507, 0.0430, 0.0514, 0.0487, 0.0516 s; ON 0.0263, 0.0309, 0.0276, 0.0277, 0.0293, 0.0293 s. Photo OFF 0.0688, 0.0607, 0.0614, 0.0598, 0.0635, 0.0448 s; ON 0.0317, 0.0299, 0.0316, 0.0298, 0.0314, 0.0298 s. Encode OFF 1.1127, 1.0225, 1.0508, 1.0330 s; ON 1.0227, 1.0256, 1.0209, 1.0432 s. The encode trials overlap. A `drop_caches` repeat of the CAD proxy was 1.677× on the read (OFF 0.0627 s, ON 0.0374 s) and slower end to end (0.0627 s vs 0.0799 s).

Blender 4.0.2 opening a saved 200×200 grid (4,901,964 byte `.blend`) after the same prefetch was 1.057× (OFF 1.058, 0.995, 1.024 s; ON 0.965, 0.995, 0.969 s). The sets overlap. That is file-open time, not viewport frame time.

The read-phase ratios are page-cache effects on this VM. They are not a CAD viewport or Blender render speedup. Paying for the prefetch and then reading again is slower than one cold read.
