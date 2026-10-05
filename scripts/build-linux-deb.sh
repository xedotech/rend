#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "${FEATURES:-lean}" in
  lean) ;;
  gguf) echo 'GGUF deb blocked: no in-process decoder is implemented yet.' >&2; exit 1 ;;
  *) echo 'FEATURES must be lean or gguf' >&2; exit 1 ;;
esac
command -v dpkg-deb >/dev/null || { echo 'install dpkg-deb' >&2; exit 1; }
# The desktop binary embeds the built interface (crates/rend-app/ui/dist).
[ -d crates/rend-app/ui/node_modules ] || npm ci --prefix crates/rend-app/ui
npm run build --prefix crates/rend-app/ui
cargo build --release -p rend-cli -p rend-app
stage="$(mktemp -d)"
metadata="$(mktemp -d)"
trap 'rm -rf "$stage" "$metadata"' EXIT HUP INT TERM
mkdir -p "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/share/applications" "$stage/usr/share/icons/hicolor/256x256/apps" dist
cp target/release/rend-desktop "$stage/usr/bin/Rend"
cp target/release/rend "$stage/usr/bin/rend"
cp crates/rend-app/icons/128x128@2x.png "$stage/usr/share/icons/hicolor/256x256/apps/rend.png"
mkdir -p "$metadata/debian"
cat > "$metadata/debian/control" <<'EOF'
Source: rend-preview
Section: utils
Priority: optional
Maintainer: Rend project <maintainer@example.invalid>
Standards-Version: 4.6.0

Package: rend-preview
Architecture: any
Description: Rend semantic residency preview (lean build)
EOF
# Capture linked-library minimum versions from the binaries built on this host.
linked="$(cd "$metadata" && dpkg-shlibdeps -O "$stage/usr/bin/Rend" "$stage/usr/bin/rend")"
case "$linked" in
  shlibs:Depends=*) linked="${linked#shlibs:Depends=}" ;;
  *) echo 'Could not determine linked-library dependencies' >&2; exit 1 ;;
esac
cat > "$stage/DEBIAN/control" <<EOF
Package: rend-preview
Version: 0.1.0
Architecture: amd64
Maintainer: Rend project <maintainer@example.invalid>
Depends: $linked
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
