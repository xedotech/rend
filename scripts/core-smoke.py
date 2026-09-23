#!/usr/bin/env python3
"""Compile and exercise the dependency-free core and CLI without egui crates."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
RUSTC = shutil.which("rustc-1.91") or shutil.which("rustc")
if not RUSTC:
    raise SystemExit("Rust 1.91+ is required")


def run(*args, env=None):
    return subprocess.run(args, check=True, cwd=ROOT, env=env)


with tempfile.TemporaryDirectory(prefix="rend-core-smoke-") as temp:
    out = Path(temp)
    core = "crates/rend-core/src/lib.rs"
    cli = "crates/rend-cli/src/main.rs"
    library = out / "librend_core.rlib"
    run(RUSTC, "--edition=2021", "--crate-name", "rend_core", "--test", core,
        "-o", str(out / "core-tests"))
    run(str(out / "core-tests"))
    run(RUSTC, "--edition=2021", "--crate-name", "rend_core", "--crate-type", "rlib",
        core, "-o", str(library))
    gguf_guard = subprocess.run([
        RUSTC, "--edition=2021", "--crate-type", "rlib", "--cfg", 'feature="gguf"',
        core, "-o", str(out / "invalid-gguf.rlib")
    ], cwd=ROOT, capture_output=True)
    assert gguf_guard.returncode != 0 and b"not implemented" in gguf_guard.stderr
    build_env = dict(os.environ, CARGO_MANIFEST_DIR=str(ROOT / "crates/rend-cli"))
    run(RUSTC, "--edition=2021", "--test", cli, "--extern", f"rend_core={library}",
        "-o", str(out / "cli-tests"), env=build_env)
    run(str(out / "cli-tests"))
    run(RUSTC, "--edition=2021", cli, "--extern", f"rend_core={library}",
        "-o", str(out / "rend"), env=build_env)
    fixture = out / "fixture.bin"
    fixture.write_bytes(b"\0" * (3 * 1024 * 1024))
    output = subprocess.check_output([str(out / "rend"), "proof", "capacity", "--plane", "both",
        "--input", str(fixture), "--budget-gib", "0.0009765625", "--json"], cwd=ROOT, text=True)
    dram, vram = [json.loads(line) for line in output.splitlines()]
    assert dram["status"] == "GREEN" and dram["cm"] == 3.0
    assert dram["method"] == "file-window structural scan" and dram["wai"] is None
    assert vram["status"] == "UNSUPPORTED" and vram["cm"] is None
    run(str(out / "rend"), "perf-launch", "--prefetch", str(fixture), "--", "/usr/bin/true")
    invalid = subprocess.run([str(out / "rend"), "ai", "--compare"], cwd=ROOT, capture_output=True)
    assert invalid.returncode != 0
    invalid_model = out / "invalid.gguf"
    invalid_model.write_bytes(b"arbitrary content")
    rejected = subprocess.run([str(out / "rend"), "ai", "--model", str(invalid_model)],
                              cwd=ROOT, capture_output=True)
    assert rejected.returncode != 0 and b"invalid GGUF header" in rejected.stderr
    print("Core/CLI smoke PASS: real compile, unit tests, bounded file scan, VRAM skip, GGUF feature guard and header check, advisory launch, honest CTA")
