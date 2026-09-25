#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
features="${FEATURES:-lean}"
case "$features" in
  lean) suffix=lean ;;
  gguf) echo 'GGUF AppImage blocked: no in-process decoder is implemented yet.' >&2; exit 1 ;;
  *) echo 'FEATURES must be lean or gguf' >&2; exit 1 ;;
esac
command -v appimagetool >/dev/null || { echo 'install appimagetool' >&2; exit 1; }
cargo build --release -p rend-cli -p rend-app
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT HUP INT TERM
mkdir -p "$stage/Rend.AppDir/usr/bin" dist
cp target/release/rend-desktop "$stage/Rend.AppDir/usr/bin/Rend"
cp target/release/rend "$stage/Rend.AppDir/usr/bin/rend"
cp assets/rend.png "$stage/Rend.AppDir/rend.png"
cat > "$stage/Rend.AppDir/AppRun" <<'EOF'
#!/bin/sh
exec "$(dirname "$0")/usr/bin/Rend" "$@"
EOF
chmod +x "$stage/Rend.AppDir/AppRun"
cat > "$stage/Rend.AppDir/rend.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Rend
Exec=Rend
Icon=rend
Categories=Utility;
EOF
appimagetool "$stage/Rend.AppDir" "dist/Rend-linux-$suffix.AppImage"
echo 'Lean artifact only. Do not rename it -gguf.'
