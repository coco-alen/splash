#!/bin/bash
# Build "Splash Skydive.app" into build/ and register the brain (../.venv and miniskydive.brain).
set -eu
cd "$(dirname "$0")/.."
ROOT="$(cd .. && pwd)"

CONFIG="${SKYDIVE_CONFIG:-release}"
SIGN_ID="${SKYDIVE_SIGN_ID:-}"
if [ -z "$SIGN_ID" ]; then
  # Auto-use a local self-signed dev cert if present so macOS TCC preserves permissions across rebuilds
  if security find-identity -v -p codesigning 2>/dev/null | grep -q '"Splash Skydive Dev"'; then
    SIGN_ID="Splash Skydive Dev"
  fi
fi
OUT="build"

mkdir -p "$OUT"
stage="$(mktemp -d "$PWD/$OUT/.bundle.XXXXXXXX")"
trap 'rm -rf "$stage"' EXIT
build_with_swiftpm() {
  echo "==> Building MiniSkydiveApp with SwiftPM ($CONFIG)"
  swift build -c "$CONFIG" --product MiniSkydiveApp &&
    BIN="$(swift build -c "$CONFIG" --show-bin-path)"
}

if [[ ${SKYDIVE_USE_SWIFTC:-0} != 1 ]] && build_with_swiftpm 2>"$stage/swiftpm.log"; then
  cat "$stage/swiftpm.log" >&2
else
  if [[ -s "$stage/swiftpm.log" ]]; then
    if grep -q '^dyld\[' "$stage/swiftpm.log"; then
      echo "==> SwiftPM failed to load (dyld). Falling back to the Swift compiler." >&2
    else
      cat "$stage/swiftpm.log" >&2
    fi
  fi
  echo "==> Building MiniSkydiveApp with swiftc ($CONFIG)"
  BIN="$stage"
  target="$(uname -m)-apple-macosx14.0"
  SDKROOT="$(xcrun --show-sdk-path)"
  # CLT can have a newer, incompatible beta SDK next to its supported SDK.
  # Use the toolchain's default symlink if xcrun selected that newer SDK.
  default_sdk="$(dirname "$SDKROOT")/MacOSX.sdk"
  if [[ -d "$default_sdk" && ! "$SDKROOT" -ef "$default_sdk" ]] &&
     ! swiftc -sdk "$SDKROOT" -target "$target" -typecheck - </dev/null >/dev/null 2>&1; then
    SDKROOT="$default_sdk"
  fi
  export SDKROOT
  flags=(-sdk "$SDKROOT" -target "$target" -swift-version 5 -I "$BIN")
  if [[ "$CONFIG" == debug ]]; then
    flags+=(-Onone -g -D DEBUG)
  else
    flags+=(-O)
  fi
  shopt -s nullglob
  for module in MiniSkydiveKit; do
    echo "==> Compiling $module"
    swiftc "${flags[@]}" -module-name "$module" -parse-as-library \
      -emit-module -emit-module-path "$BIN/$module.swiftmodule" \
      -emit-library -static -o "$BIN/lib$module.a" Sources/"$module"/*/*.swift
  done
  swiftc "${flags[@]}" -module-name MiniSkydiveApp Sources/MiniSkydiveApp/*.swift \
    -L "$BIN" -lMiniSkydiveKit -framework ScreenCaptureKit \
    -framework AVFoundation -framework ApplicationServices -framework AppKit \
    -framework Carbon -framework Security -framework Metal -framework MetalKit \
    -framework QuartzCore -framework CoreText -framework NaturalLanguage -o "$BIN/MiniSkydiveApp"
fi

APP="$OUT/Splash Skydive.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/MiniSkydiveApp" "$APP/Contents/MacOS/SplashSkydive"
cp "Resources/Info.plist" "$APP/Contents/Info.plist"
if [ -f "Resources/AppIcon.icns" ]; then
  cp "Resources/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
fi
if [ -f "Resources/BrandMark.png" ]; then
  cp "Resources/BrandMark.png" "$APP/Contents/Resources/BrandMark.png"
fi
printf 'APPL????' > "$APP/Contents/PkgInfo"

if [ -n "$SIGN_ID" ]; then
  codesign --force --options runtime --timestamp --entitlements "Resources/SplashSkydive.entitlements" --sign "$SIGN_ID" "$APP"
else
  # Ad hoc, but with a requirement that names the app by its identifier and not by this
  # build's hash: macOS keeps its permission grants (Microphone, Screen Recording,
  # Accessibility) against that requirement, so they survive a rebuild. With the default
  # requirement every build was a new app, and the old switches in System Settings stayed on
  # but applied to nothing.
  codesign --force --options runtime --entitlements "Resources/SplashSkydive.entitlements" --sign - \
    -r='designated => identifier "ai.inco.splash-skydive"' "$APP"
fi
codesign --verify --strict "$APP"
plutil -lint "$APP/Contents/Info.plist" >/dev/null

# Register dev/computer_use and its venv Python so the app finds its brain
SUPPORT_DIR="$HOME/Library/Application Support/Splash-Skydive"
mkdir -p "$SUPPORT_DIR"
cat > "$SUPPORT_DIR/brain.json" <<JSON
{
  "python": "$ROOT/.venv/bin/python",
  "root": "$ROOT"
}
JSON

echo "==> done: $PWD/$APP"
echo "    registered brain: $ROOT/.venv/bin/python"
