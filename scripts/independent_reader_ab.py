#!/usr/bin/env python3
"""A/B for file IO, with an independent reader process and a per-file cache hint.
Reports observations only; do not generalize a local page-cache effect to CAD FPS.
"""
import os
import pathlib
import statistics
import subprocess
import sys
import time

target = pathlib.Path(sys.argv[1]).resolve()
kind = sys.argv[2]

def project_files(path: pathlib.Path):
    if path.is_symlink():
        raise SystemExit("refusing a symlink")
    if path.is_file():
        return [path]
    found = []
    for item in path.rglob("*"):
        if item.is_symlink() or not item.is_file():
            continue
        found.append(item)
    return sorted(found)

files = project_files(target)
total = sum(item.stat().st_size for item in files)
if not files or total < 1024 * 1024:
    raise SystemExit("Use a regular file or directory totaling at least 1 MiB")
reader = (
    "import pathlib,sys\n"
    "root=pathlib.Path(sys.argv[1])\n"
    "files=[root] if root.is_file() else sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink())\n"
    "buf=bytearray(1024*1024)\n"
    "for path in files:\n"
    "    with path.open('rb') as handle:\n"
    "        while handle.readinto(buf):\n"
    "            pass\n"
)
def cold_hint():
    if not hasattr(os, "posix_fadvise"):
        raise SystemExit("POSIX fadvise is required for this Linux A/B")
    for item in files:
        fd = os.open(item, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)

def read_once():
    start = time.perf_counter()
    if kind == "encode":
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pixel_format", "yuv420p", "-video_size", "512x512", "-framerate", "30",
            "-i", str(target), "-frames:v", "60", "-c:v", "libx264", "-preset",
            "medium", "-f", "null", "-",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run([sys.executable, "-c", reader, str(target)], check=True)
    return time.perf_counter() - start

if kind not in {"boost", "genperf", "encode"}:
    raise SystemExit("unknown A/B mode")
cli = [os.environ["REND_BIN"]] if os.environ.get("REND_BIN") else [
    "cargo", "run", "--quiet", "-p", "rend-cli", "--"
]
if kind == "boost":
    subprocess.run(cli + ["silent-boost", "stop"], check=True, stdout=subprocess.DEVNULL)
    print("Boost ON uses the opt-in daemon; file reads run in a separate process.")
off, on, prefetch_times = [], [], []
for i in range(4 if kind == "encode" else 6):
    order = [False, True] if i % 2 == 0 else [True, False]
    for enabled in order:
        cold_hint()
        if enabled:
            if kind in {"genperf", "encode"}:
                flag = "--prefetch-dir" if target.is_dir() else "--prefetch"
                started = time.perf_counter()
                subprocess.run(cli + ["perf-launch", flag, str(target), "--", "true"], check=True, stdout=subprocess.DEVNULL)
                prefetch_times.append(time.perf_counter() - started)
            else:
                subprocess.run(cli + ["silent-boost", "start", "--watch-file", str(target)], check=True, stdout=subprocess.DEVNULL)
                time.sleep(17)
        try:
            if enabled and kind == "boost":
                status = subprocess.check_output(cli + ["silent-boost", "status"], text=True)
                if "watched file advised: yes" not in status:
                    raise RuntimeError(f"Boost did not confirm advising the watched file: {status.strip()}")
            (on if enabled else off).append(read_once())
        finally:
            if kind == "boost" and enabled:
                subprocess.run(cli + ["silent-boost", "stop"], check=True, stdout=subprocess.DEVNULL)
ratio = statistics.median(off) / statistics.median(on)
print(f"{kind}: OFF median={statistics.median(off):.4f}s; ON median={statistics.median(on):.4f}s; ratio={ratio:.3f}x")
print("OFF trials (s):", ", ".join(f"{t:.4f}" for t in off))
print("ON trials (s):", ", ".join(f"{t:.4f}" for t in on))
if prefetch_times:
    print(f"prefetch median={statistics.median(prefetch_times):.4f}s (not included in the ON read)")
    end_off = statistics.median(off)
    end_on = statistics.median(on) + statistics.median(prefetch_times)
    print(f"end-to-end median cold-read={end_off:.4f}s; prefetch+read={end_on:.4f}s; ratio={end_off/end_on:.3f}x")
print("Independent child workload, alternating order, DONTNEED hint. Cache eviction is advisory; repeat on the target machine.")
