#!/usr/bin/env bash
# Builds this platform's desktop installer with Tauri's bundler:
#   Windows: NSIS setup .exe   Linux: .deb and .AppImage   macOS: .app and .dmg
# The CLI is bundled as a sidecar next to the app, because Proof runs it in a
# separate, memory-capped process. Extra arguments go to `tauri build`.
set -euo pipefail
cd "$(dirname "$0")/.."

ui=crates/rend-app/ui
[ -d "$ui/node_modules" ] || npm ci --prefix "$ui"
npm run build --prefix "$ui"

cargo build --release --locked -p rend-cli
triple="$(rustc -vV | sed -n 's/^host: //p')"
target_dir="${CARGO_TARGET_DIR:-target}"
case "$triple" in
  *windows*) cli=rend-cli; exe=.exe ;; # never rend.exe beside Rend.exe
  *apple*) cli=rend-cli; exe= ;;
  *) cli=rend; exe= ;; # Linux keeps the CLI name `rend`
esac
mkdir -p crates/rend-app/binaries
cp "$target_dir/release/rend$exe" "crates/rend-app/binaries/$cli-$triple$exe"

# The sidecar is added only here, so plain `cargo build` never needs it.
(
  cd crates/rend-app
  node ui/node_modules/@tauri-apps/cli/tauri.js build --ci \
    --config "{\"bundle\":{\"externalBin\":[\"binaries/$cli\"]}}" "$@"
)

out=dist/installers
mkdir -p "$out"
bundle="$target_dir/release/bundle"
find "$bundle" -maxdepth 2 -type f \( -name '*-setup.exe' -o -name '*.deb' -o -name '*.AppImage' -o -name '*.dmg' \) \
  -exec cp {} "$out/" \;
if [ -d "$bundle/macos/Rend.app" ]; then
  (cd "$bundle/macos" && ditto -c -k --sequesterRsrc --keepParent Rend.app "$OLDPWD/$out/Rend-$triple.app.zip")
fi
ls -l "$out"
