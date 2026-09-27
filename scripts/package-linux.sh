#!/bin/sh
# Builds Linux release artifacts into dist/:
#   rend-<ver>-linux-<arch>.tar.gz   portable: bin/Rend (GUI), bin/rend (CLI)
#   rend_<ver>_<debarch>.deb         /usr/bin/{Rend,rend}, desktop entry, icon,
#                                    rend-node.service (installed, not enabled)
#   Rend-<ver>-linux-<arch>.AppImage when appimagetool is available
#   SHA256SUMS
# No model weights are bundled. The in-process decoder is the experimental
# Qwen2 row-window path; artifacts are never labelled -gguf.
set -eu
cd "$(dirname "$0")/.."
case "${FEATURES:-lean}" in
  lean) ;;
  gguf) echo 'GGUF label refused: packages ship the experimental Qwen2 decoder, not a general GGUF backend.' >&2; exit 1 ;;
  *) echo 'FEATURES must be lean' >&2; exit 1 ;;
esac
version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
arch="$(uname -m)"
case "$arch" in x86_64) debarch=amd64 ;; aarch64) debarch=arm64 ;; *) debarch="$arch" ;; esac
cargo build --release --locked -p rend-cli -p rend-app
mkdir -p dist
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT HUP INT TERM

# Shared payload.
root="$stage/rend-$version-linux-$arch"
mkdir -p "$root/bin" "$root/share/applications" "$root/share/icons/hicolor/256x256/apps" "$root/share/rend"
install -m 755 target/release/rend-desktop "$root/bin/Rend"
install -m 755 target/release/rend "$root/bin/rend"
install -m 644 assets/rend.png "$root/share/icons/hicolor/256x256/apps/rend.png"
install -m 644 LICENSE "$root/LICENSE"
cat > "$root/share/applications/rend.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Rend
Comment=Local AI under a hard memory ceiling, with proof
Exec=Rend
Icon=rend
Categories=Utility;Development;
EOF
cat > "$root/share/rend/rend-node.service" <<'EOF'
[Unit]
Description=Rend node (decode under a hard memory ceiling)
After=network-online.target

[Service]
# Edit the model path, ceiling and token before enabling.
Environment=REND_TOKEN=change-me
ExecStart=/usr/bin/rend serve --model /var/lib/rend/models/model.gguf --bind 127.0.0.1:8710 --cap-mib 1024
DynamicUser=yes
StateDirectory=rend
ProtectSystem=strict
ProtectHome=yes
NoNewPrivileges=yes
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
cat > "$root/START_HERE.txt" <<EOF
Rend $version for Linux: development preview, not release verified.

  bin/Rend     desktop app (guided setup, chat, proof)
  bin/rend     command line: rend help, rend doctor, rend serve, rend fleet

The desktop app needs OpenGL and X11 or Wayland libraries (Debian/Ubuntu:
libgl1 libxkbcommon-x11-0 libxcursor1 libxrandr2 libxi6); the CLI needs none.

No model is bundled. Download one from the app (Models), or use your own
Qwen2-architecture GGUF with: rend ai --engine rend --model FILE.gguf
Rack/data-center nodes: see share/rend/rend-node.service and docs/SCALE_OUT.md.
Hard memory ceilings use Linux cgroups when permitted, else RLIMIT_DATA
(rend doctor shows which). VRAM is unsupported. Licensing is unverified.
EOF

tarball="dist/rend-$version-linux-$arch.tar.gz"
tar -C "$stage" -czf "$tarball" "rend-$version-linux-$arch"

# Debian package.
deb="$stage/deb"
mkdir -p "$deb/DEBIAN" "$deb/usr/bin" "$deb/usr/share/applications" "$deb/usr/share/icons/hicolor/256x256/apps" "$deb/lib/systemd/system" "$deb/usr/share/doc/rend"
install -m 755 "$root/bin/Rend" "$deb/usr/bin/Rend"
install -m 755 "$root/bin/rend" "$deb/usr/bin/rend"
install -m 644 "$root/share/applications/rend.desktop" "$deb/usr/share/applications/rend.desktop"
install -m 644 "$root/share/icons/hicolor/256x256/apps/rend.png" "$deb/usr/share/icons/hicolor/256x256/apps/rend.png"
install -m 644 "$root/share/rend/rend-node.service" "$deb/lib/systemd/system/rend-node.service"
install -m 644 LICENSE "$deb/usr/share/doc/rend/copyright"
size="$(du -sk "$deb" | cut -f1)"
cat > "$deb/DEBIAN/control" <<EOF
Package: rend
Version: $version
Section: utils
Priority: optional
Architecture: $debarch
Installed-Size: $size
Depends: libc6, libgl1, libxkbcommon0, libxkbcommon-x11-0, libx11-6, libx11-xcb1, libxcursor1, libxrandr2, libxi6
Recommends: libwayland-client0, libwayland-egl1
Maintainer: Rend project <maintainer@example.invalid>
Homepage: https://github.com/xedotech/rend
Description: Local AI under a hard memory ceiling, with proof (preview)
 Rend decodes models under enforceable per-plane memory ceilings and
 reports measured Proof. Includes the desktop app, the CLI, and the
 node/fleet server for racks. Development preview; not release verified.
EOF
debfile="dist/rend_${version}_$debarch.deb"
dpkg-deb --root-owner-group --build "$deb" "$debfile" >/dev/null

# AppImage (optional tool).
if command -v appimagetool >/dev/null 2>&1; then
  app="$stage/Rend.AppDir"
  mkdir -p "$app/usr/bin"
  install -m 755 "$root/bin/Rend" "$app/usr/bin/Rend"
  install -m 755 "$root/bin/rend" "$app/usr/bin/rend"
  cp assets/rend.png "$app/rend.png"
  cp "$root/share/applications/rend.desktop" "$app/rend.desktop"
  cat > "$app/AppRun" <<'EOF'
#!/bin/sh
here="$(dirname "$(readlink -f "$0")")"
# `Rend.AppImage cli ARGS` runs the command-line tool.
if [ "${1:-}" = cli ]; then shift; exec "$here/usr/bin/rend" "$@"; fi
exec "$here/usr/bin/Rend" "$@"
EOF
  chmod +x "$app/AppRun"
  ARCH="$arch" appimagetool --no-appstream "$app" "dist/Rend-$version-linux-$arch.AppImage" >/dev/null
else
  echo 'appimagetool not found: AppImage skipped (tarball and deb built).' >&2
fi

# Guards: names, no weights, runnable binaries.
tar -tzf "$tarball" | grep -q "bin/rend$"
tar -tzf "$tarball" | grep -q "bin/Rend$"
if tar -tzf "$tarball" | grep -qi '\.gguf$'; then echo 'model weights must not be bundled' >&2; exit 1; fi
dpkg-deb --contents "$debfile" > "$stage/deb-contents.txt"
grep -q "./usr/bin/rend$" "$stage/deb-contents.txt"
"$root/bin/rend" doctor >/dev/null
(cd dist && sha256sum "rend-$version-linux-$arch.tar.gz" "rend_${version}_$debarch.deb" $(ls "Rend-$version-linux-$arch.AppImage" 2>/dev/null) > SHA256SUMS)
cat dist/SHA256SUMS
echo "Linux preview artifacts built and inspected; clean-host install and release gates remain open."
