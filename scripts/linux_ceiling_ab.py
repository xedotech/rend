#!/usr/bin/env python3
"""Matched Linux A/B: pinned llama.cpp vs the Rend row-window decoder under
identical kernel memory ceilings (cgroup via `rend perf-launch --cap-mib`).

Same model file, prompt, greedy sampling and token count for both engines.
Page cache is dropped before every run (needs root) so file pages are charged
to the run that reads them. Output text is compared for identity. Emits one
JSON record per run plus a summary to --out.

Usage:
  python3 scripts/linux_ceiling_ab.py --rend target/release/rend \
      --llama /path/llama-completion --model qwen.gguf \
      --caps 8,16,32,64,128,256,512 --repeats 3 --out evidence/.../ab.json
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

PROMPT = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"


def drop_caches():
    try:
        subprocess.run(["sync"], check=True)
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        return True
    except OSError:
        return False


def run(rend, cap_mib, argv, timeout):
    cmd = [rend, "perf-launch", "--cap-mib", str(cap_mib), "--json", "--"] + argv
    start = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"timeout": True, "wall_s": timeout}
    record = {"wall_s": round(time.time() - start, 3), "stdout": p.stdout}
    for line in p.stderr.splitlines():
        if line.startswith("{\"mechanism\""):
            record["ceiling"] = json.loads(line)
    return record


def normalize(text):
    return text.replace("[end of text]", "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rend", required=True)
    ap.add_argument("--llama", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--caps", default="8,16,32,64,128,256,512")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    engines = {
        "llama.cpp": [a.llama, "-m", a.model, "-p", PROMPT, "-n", str(a.tokens),
                      "-c", "512", "--temp", "0", "--top-k", "1", "-t", "4",
                      "--no-display-prompt", "-no-cnv", "--single-turn"],
        "rend": [a.rend, "ai", "--engine", "rend", "--model", a.model,
                 "--prompt", "Hello", "--max-tokens", str(a.tokens), "--temp", "0"],
    }
    records = []
    reference = None
    for cap in [int(c) for c in a.caps.split(",")]:
        for name, argv in engines.items():
            for rep in range(a.repeats):
                dropped = drop_caches()
                r = run(a.rend, cap, argv, a.timeout)
                r.update({"engine": name, "cap_mib": cap, "repeat": rep,
                          "cache_dropped": dropped})
                ok = (r.get("ceiling") or {}).get("exit_code") == 0
                text = normalize(r.get("stdout", "")) if ok else None
                if ok and reference is None:
                    reference = text
                r["completed"] = ok
                r["output"] = text
                r["matches_reference"] = ok and text == reference
                r.pop("stdout", None)
                records.append(r)
                c = r.get("ceiling") or {}
                print(f"{name:10s} cap {cap:5d} MiB rep {rep}: "
                      f"{'OK ' if ok else 'FAIL'} peak_charged={c.get('peak_charged_bytes')} "
                      f"rss={c.get('peak_rss_bytes')} t={c.get('elapsed_s')} "
                      f"same={r['matches_reference']}", flush=True)
    summary = {}
    for r in records:
        key = f"{r['engine']}@{r['cap_mib']}"
        s = summary.setdefault(key, {"runs": 0, "completed": 0, "peaks": [], "elapsed": []})
        s["runs"] += 1
        if r["completed"]:
            s["completed"] += 1
            s["peaks"].append(r["ceiling"]["peak_charged_bytes"])
            s["elapsed"].append(r["ceiling"]["elapsed_s"])
    doc = {
        "experiment": "linux matched ceiling A/B",
        "date": time.strftime("%Y-%m-%d"),
        "host": {"kernel": platform.release(), "machine": platform.machine(),
                 "cpus": os.cpu_count(), "python": sys.version.split()[0]},
        "model": os.path.basename(a.model),
        "model_bytes": os.path.getsize(a.model),
        "prompt": PROMPT, "tokens": a.tokens, "reference_output": reference,
        "method": "rend perf-launch --cap-mib (kernel cgroup memory limit incl. page cache); drop_caches before each run",
        "summary": summary, "runs": records,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
