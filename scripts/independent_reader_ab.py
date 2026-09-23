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
if not target.is_file() or target.stat().st_size < 1024 * 1024:
    raise SystemExit("Use an existing regular file of at least 1 MiB")
reader = "import sys; f=open(sys.argv[1], 'rb'); [None for _ in iter(lambda: f.read(1024*1024), b'')]"
def cold_hint():
    if not hasattr(os, "posix_fadvise"):
        raise SystemExit("POSIX fadvise is required for this Linux A/B")
    with target.open("rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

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
off, on = [], []
for i in range(4 if kind == "encode" else 6):
    order = [False, True] if i % 2 == 0 else [True, False]
    for enabled in order:
        cold_hint()
        if enabled:
            if kind in {"genperf", "encode"}:
                subprocess.run(cli + ["perf-launch", "--prefetch", str(target), "--", "true"], check=True, stdout=subprocess.DEVNULL)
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
print("Independent child workload, alternating order, DONTNEED hint. Cache eviction is advisory; repeat on the target machine.")
