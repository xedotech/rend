#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "macOS preview packaging requires a Mac host" >&2
  exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
# The desktop binary embeds the built interface (crates/rend-app/ui/dist).
[[ -d crates/rend-app/ui/node_modules ]] || npm ci --prefix crates/rend-app/ui
npm run build --prefix crates/rend-app/ui
cargo build --release --locked -p rend-app -p rend-cli

architecture="$(uname -m)"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
app="$stage/Rend.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$stage/bin" dist
cp crates/rend-app/icons/icon.icns "$app/Contents/Resources/Rend.icns"
cp target/release/rend-desktop "$app/Contents/MacOS/Rend"
cp target/release/rend "$app/Contents/MacOS/rend-cli"
cp target/release/rend "$stage/bin/rend"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Rend</string>
<key>CFBundleIdentifier</key><string>ai.nutin.rend.preview</string>
<key>CFBundleVersion</key><string>0.1.0</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>CFBundleExecutable</key><string>Rend</string>
<key>CFBundleIconFile</key><string>Rend</string>
<key>NSHighResolutionCapable</key><true/>
<key>CFBundlePackageType</key><string>APPL</string>
</dict></plist>
PLIST
cat > "$stage/README_PREVIEW.txt" <<'NOTE'
Rend macOS source-build preview. Unsigned and not notarized.
This package is for controlled testing only. It does not establish a live
SCF-controlled decoder, Metal/VRAM proof, clean-host installation, or release.
Rend.app is the desktop UI. It includes a CLI for its own controls;
bin/rend is the standalone command-line program.
NOTE

output="$root/dist/Rend-macos-preview-$architecture.zip"
(cd "$stage" && ditto -c -k --sequesterRsrc --keepParent Rend.app "$output")
# Keep the CLI and preview notice in the same archive without duplicating the app.
(cd "$stage" && zip -q -r "$output" bin README_PREVIEW.txt)
unzip -tq "$output"
verify="$(mktemp -d)"
trap 'rm -rf "$stage" "$verify"' EXIT
ditto -x -k "$output" "$verify"
"$verify/Rend.app/Contents/MacOS/rend-cli" help >/dev/null
"$verify/bin/rend" help >/dev/null
echo "Preview archive: $output"
