#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
cargo test --workspace
file="$(mktemp)"
trap 'rm -f "$file"' EXIT HUP INT TERM
dd if=/dev/zero of="$file" bs=1048576 count=3 status=none
cargo run --quiet -p rend-cli -- proof capacity --plane dram --input "$file" --budget-gib 0.0009765625 --json | grep '"status":"GREEN"'
cargo run --quiet -p rend-cli -- proof capacity --plane vram --json | grep '"status":"UNSUPPORTED"'
cargo run --quiet -p rend-cli -- silent-boost status | grep '^OFF:'
if cargo run --quiet -p rend-cli -- ai --compare >/dev/null 2>&1; then echo 'unverified A/B accepted' >&2; exit 1; fi
cargo run --quiet -p rend-cli -- doctor --json | grep '"ceiling_mechanism"'
if [ "$(uname -s)" = Linux ]; then
  # A kernel ceiling must stop a 64 MiB allocation under 16 MiB.
  if cargo run --quiet -p rend-cli -- perf-launch --cap-mib 16 -- python3 -c 'b=bytearray(64<<20)' >/dev/null 2>&1; then echo 'ceiling did not stop an oversize workload' >&2; exit 1; fi
  cargo run --quiet -p rend-cli -- perf-launch --cap-mib 64 --json -- true 2>&1 | grep '"exit_code":0'
fi
printf 'source smoke PASS: structural fixture, ceiling and doctor; no model/GPU/GUI/package validation\n'
