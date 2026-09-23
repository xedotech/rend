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
printf 'source smoke PASS: structural fixture, no model/GPU/GUI/package validation\n'
