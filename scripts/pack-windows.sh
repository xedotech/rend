#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
target="${TARGET:-x86_64-pc-windows-gnu}"
case "$target" in *windows*) ;; *) echo 'Windows target required' >&2; exit 1 ;; esac
repo_root="$(pwd)"
# Separate Cargo target directories: Windows filesystems fold Rend.exe and
# rend.exe even during compilation, before the final zip rename.
CARGO_TARGET_DIR="$repo_root/target/rend-gui" cargo build --release --target "$target" -p rend-app
CARGO_TARGET_DIR="$repo_root/target/rend-cli" cargo build --release --target "$target" -p rend-cli
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT HUP INT TERM
mkdir -p "$stage/sidecar" dist
cp "target/rend-gui/$target/release/Rend.exe" "$stage/Rend.exe"
cp "target/rend-cli/$target/release/rend.exe" "$stage/rend-cli.exe"
if [ -f "$stage/rend.exe" ]; then echo 'case-fold collision' >&2; exit 1; fi
cat > "$stage/START_HERE.txt" <<'EOF'
Rend preview: Rend.exe is the GUI; rend-cli.exe is the CLI.
No model or GGUF engine is bundled. Put a trusted llama-cli.exe in sidecar/,
or set REND_LLAMA_CLI to its absolute path. Fetch a model from the Models view.
Proof currently measures only a bounded file window. License files are unverified.
Do not sell or advertise this preview as a full capacity accelerator.
EOF
command -v zip >/dev/null || { echo 'zip required' >&2; exit 1; }
(cd "$stage" && zip -q -r "$OLDPWD/dist/Rend-windows-preview.zip" .)
if unzip -Z1 dist/Rend-windows-preview.zip | grep -Eiq '^rend\.exe$'; then echo 'Windows CLI/GUI name collision' >&2; exit 1; fi
