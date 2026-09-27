#!/bin/sh
# Builds macOS artifacts into dist/ (run on macOS):
#   Rend-<ver>-macos-universal.dmg   Rend.app (GUI) with the CLI inside
#   rend-<ver>-macos-universal.tar.gz  bin/rend-cli (CLI only)
#   SHA256SUMS-macos
# The GUI and CLI get distinct names ("Rend" and "rend-cli") because the
# default APFS volume is case-insensitive. Ad-hoc signed only: not notarized.
# macOS offers no per-process hard memory limit Rend can apply, so ceilings
# are measure-only there (rend doctor says so).
set -eu
cd "$(dirname "$0")/.."
[ "$(uname -s)" = Darwin ] || { echo 'A macOS host is required' >&2; exit 1; }
version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
rustup target add aarch64-apple-darwin x86_64-apple-darwin >/dev/null
for t in aarch64-apple-darwin x86_64-apple-darwin; do
  cargo build --release --locked -p rend-cli -p rend-app --target "$t"
done
mkdir -p dist
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT HUP INT TERM

app="$stage/Rend.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
lipo -create -output "$app/Contents/MacOS/Rend" \
  target/aarch64-apple-darwin/release/rend-desktop target/x86_64-apple-darwin/release/rend-desktop
lipo -create -output "$app/Contents/MacOS/rend-cli" \
  target/aarch64-apple-darwin/release/rend target/x86_64-apple-darwin/release/rend

# Icon from the PNG master.
iconset="$stage/rend.iconset"
mkdir -p "$iconset"
for s in 16 32 128 256 512; do
  sips -z "$s" "$s" assets/rend.png --out "$iconset/icon_${s}x${s}.png" >/dev/null
  d=$((s * 2))
  sips -z "$d" "$d" assets/rend.png --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$app/Contents/Resources/rend.icns"

cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Rend</string>
  <key>CFBundleDisplayName</key><string>Rend</string>
  <key>CFBundleIdentifier</key><string>dev.rend.desktop</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleExecutable</key><string>Rend</string>
  <key>CFBundleIconFile</key><string>rend</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF
codesign --force --deep --sign - "$app"

# Guards: distinct names, both architectures, runnable CLI, no weights.
ls "$app/Contents/MacOS" | tr 'A-Z' 'a-z' | sort | uniq -d | grep . && { echo 'case-fold collision' >&2; exit 1; }
lipo -archs "$app/Contents/MacOS/rend-cli" | grep -q arm64
lipo -archs "$app/Contents/MacOS/rend-cli" | grep -q x86_64
"$app/Contents/MacOS/rend-cli" doctor
find "$stage" -iname '*.gguf' | grep . && { echo 'model weights must not be bundled' >&2; exit 1; }

dmgroot="$stage/dmg"
mkdir -p "$dmgroot"
cp -R "$app" "$dmgroot/"
ln -s /Applications "$dmgroot/Applications"
cat > "$dmgroot/START HERE.txt" <<EOF
Rend $version for macOS: development preview, not release verified.
Drag Rend to Applications. The CLI is at Rend.app/Contents/MacOS/rend-cli.
This build is ad-hoc signed, not notarized: right-click Rend > Open the first time.
macOS has no hard per-process memory limit Rend can apply; ceilings are measure-only.
EOF
dmg="dist/Rend-$version-macos-universal.dmg"
rm -f "$dmg"
hdiutil create -volname Rend -srcfolder "$dmgroot" -ov -format UDZO "$dmg" >/dev/null

cli="$stage/rend-$version-macos-universal"
mkdir -p "$cli/bin"
cp "$app/Contents/MacOS/rend-cli" "$cli/bin/rend-cli"
cp LICENSE "$cli/LICENSE"
tar -C "$stage" -czf "dist/rend-$version-macos-universal.tar.gz" "rend-$version-macos-universal"

(cd dist && shasum -a 256 "Rend-$version-macos-universal.dmg" "rend-$version-macos-universal.tar.gz" > SHA256SUMS-macos)
cat dist/SHA256SUMS-macos
echo "macOS preview artifacts built and inspected; notarization, clean-host and release gates remain open."
