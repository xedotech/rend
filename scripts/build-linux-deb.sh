#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "${FEATURES:-lean}" in
  lean) ;;
  gguf) echo 'GGUF deb blocked: no in-process decoder is implemented yet.' >&2; exit 1 ;;
  *) echo 'FEATURES must be lean or gguf' >&2; exit 1 ;;
esac
command -v dpkg-deb >/dev/null || { echo 'install dpkg-deb' >&2; exit 1; }
cargo build --release -p rend-cli -p rend-app
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT HUP INT TERM
mkdir -p "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/share/applications" "$stage/usr/share/icons/hicolor/256x256/apps" dist
cp target/release/rend-desktop "$stage/usr/bin/Rend"
cp target/release/rend "$stage/usr/bin/rend"
cp assets/rend.png "$stage/usr/share/icons/hicolor/256x256/apps/rend.png"
cat > "$stage/DEBIAN/control" <<'EOF'
Package: rend-preview
Version: 0.1.0
Architecture: amd64
Maintainer: Rend project <maintainer@example.invalid>
Description: Rend semantic residency preview (lean build)
EOF
cat > "$stage/usr/share/applications/rend.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Rend
Exec=Rend
Icon=rend
Categories=Utility;
EOF
dpkg-deb --build "$stage" dist/rend-preview-linux-lean.deb
