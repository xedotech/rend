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
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

def read_once():
    start = time.perf_counter()
    subprocess.run([sys.executable, "-c", reader, str(target)], check=True)
    return time.perf_counter() - start

if kind not in {"boost", "genperf"}:
    raise SystemExit("unknown A/B mode")
cli = ["cargo", "run", "--quiet", "-p", "rend-cli", "--"]
if kind == "boost":
    subprocess.run(cli + ["silent-boost", "stop"], check=True, stdout=subprocess.DEVNULL)
    print("Boost ON uses the opt-in daemon; file reads run in a separate process.")
off, on = [], []
for i in range(6):
    order = [False, True] if i % 2 == 0 else [True, False]
    for enabled in order:
        cold_hint()
        if enabled:
            if kind == "genperf":
                subprocess.run(cli + ["perf-launch", "--prefetch", str(target), "--", "true"], check=True, stdout=subprocess.DEVNULL)
            else:
                subprocess.run(cli + ["silent-boost", "start", "--watch-dir", str(target.parent)], check=True, stdout=subprocess.DEVNULL)
                time.sleep(17)
        try:
            (on if enabled else off).append(read_once())
        finally:
            if kind == "boost" and enabled:
                subprocess.run(cli + ["silent-boost", "stop"], check=True, stdout=subprocess.DEVNULL)
ratio = statistics.median(off) / statistics.median(on)
print(f"{kind}: OFF median={statistics.median(off):.4f}s; ON median={statistics.median(on):.4f}s; ratio={ratio:.3f}x")
print("Independent reader, alternating order, DONTNEED hint. Cache eviction is advisory; repeat on the target machine. CPU encode is a separate negative control.")
