#!/usr/bin/env bash
# Builds the desktop app: the desktop window plus the Ferro64 server.
#   macOS: dist/Ferro64.app, installed in /Applications (or ~/Applications).
#   Linux: dist/ferro64-linux/, plus a "Ferro64" entry in the applications
#          menu (~/.local/share/applications). --uninstall removes the entry.
# The server keeps using this folder's data/, models and settings; rebuild
# after updating the code.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ "$(uname -s)" = Linux ]; then
  DIST="$ROOT/dist/ferro64-linux"
  APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  # The file name matches the window's app id (the binary's name), so the
  # dock and taskbar show the menu entry's icon and name.
  ENTRY="$APPS/ferro64-desktop.desktop"
  if [ "${1:-}" = --uninstall ]; then
    rm -f "$ENTRY"
    command -v update-desktop-database >/dev/null && update-desktop-database "$APPS" 2>/dev/null || true
    echo "removed $ENTRY (the build in $DIST is left alone)"
    exit 0
  fi
  cargo build --release
  cargo build --release -p ferro64-desktop

  rm -rf "$DIST"
  mkdir -p "$DIST" "$APPS"
  cp target/release/ferro64-desktop "$DIST/ferro64-desktop"
  cp target/release/ferro64 "$DIST/ferro64-server"
  cp desktop/icons/icon.png "$DIST/ferro64.png"

  cat > "$ENTRY" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Ferro64
GenericName=AI Studio
Comment=Local AI studio: chat, code, images and documents on this machine
Exec="$DIST/ferro64-desktop"
Path=$ROOT
Icon=$DIST/ferro64.png
Terminal=false
Categories=Development;Utility;
Keywords=AI;LLM;chat;assistant;code;
StartupNotify=true
StartupWMClass=ferro64-desktop
DESKTOP
  chmod +x "$ENTRY"
  command -v update-desktop-database >/dev/null && update-desktop-database "$APPS" 2>/dev/null || true
  echo "built $DIST"
  echo "added Ferro64 to the applications menu ($ENTRY)"
  exit 0
fi

APP="$ROOT/dist/Ferro64.app"
cargo build --release
cargo build --release -p ferro64-desktop

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp target/release/ferro64-desktop "$APP/Contents/MacOS/Ferro64"
# Not "ferro64": macOS disks ignore case, so that would overwrite Ferro64.
cp target/release/ferro64 "$APP/Contents/MacOS/ferro64-server"

ICONSET="$(mktemp -d)/icon.iconset"
mkdir -p "$ICONSET"
for size in 16 32 128 256 512; do
  sips -z $size $size desktop/icons/icon.png --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
  sips -z $((size * 2)) $((size * 2)) desktop/icons/icon.png --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/icon.icns"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Ferro64</string>
  <key>CFBundleDisplayName</key><string>Ferro64</string>
  <key>CFBundleIdentifier</key><string>app.ferro64.desktop</string>
  <key>CFBundleExecutable</key><string>Ferro64</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

# Ad-hoc signature so macOS runs a locally built app.
codesign --force --deep --sign - "$APP" >/dev/null
echo "built $APP"

# Install it in Applications (Launchpad, Spotlight, Finder). Each rebuild
# replaces that copy. FERRO64_NO_INSTALL=1 leaves it in dist/ only.
if [ "${FERRO64_NO_INSTALL:-0}" != 1 ]; then
  DEST=/Applications
  [ -w "$DEST" ] || DEST="$HOME/Applications"
  mkdir -p "$DEST"
  if pgrep -f "$DEST/Ferro64.app/Contents/MacOS/Ferro64" >/dev/null; then
    echo "Ferro64 is open: quit it and run this again to update $DEST/Ferro64.app"
  else
    rm -rf "$DEST/Ferro64.app"
    ditto "$APP" "$DEST/Ferro64.app"
    echo "installed $DEST/Ferro64.app"
  fi
fi
