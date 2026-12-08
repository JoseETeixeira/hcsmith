#!/bin/sh
# Install a release build of hcsmith (all features: cloth, bake, sculpt).
# Usage: ./install.sh [path/to/hcsmith]   (default: build with cargo, then install target/release/hcsmith)
# Result: ~/.local/share/hcsmith/hcsmith-<sha12>, symlink ~/.local/bin/hcsmith, ~/.local/share/hcsmith/SPEC.md.
set -eu
cd "$(dirname "$0")"
BIN="${1:-}"
if [ -z "$BIN" ]; then
    nice -n 10 cargo build --release --locked -j "${JOBS:-4}" -p hcsmith-cli
    BIN="${CARGO_TARGET_DIR:-target}/release/hcsmith"
fi
[ -x "$BIN" ] || { echo "install.sh: no executable at $BIN" >&2; exit 1; }
SHA=$(sha256sum "$BIN" | cut -c1-64)
SHARE="$HOME/.local/share/hcsmith"
DEST="$SHARE/hcsmith-$(printf %s "$SHA" | cut -c1-12)"
mkdir -p "$SHARE" "$HOME/.local/bin"
cp "$BIN" "$DEST.tmp" && chmod 755 "$DEST.tmp" && mv -f "$DEST.tmp" "$DEST"
ln -sfn "$DEST" "$HOME/.local/bin/hcsmith"
"$DEST" spec all > "$SHARE/SPEC.md.tmp" && mv -f "$SHARE/SPEC.md.tmp" "$SHARE/SPEC.md"
echo "$SHA  $DEST" > "$SHARE/SHA256"
echo "installed $DEST"
echo "sha256 $SHA"
echo "symlink $HOME/.local/bin/hcsmith -> $(readlink "$HOME/.local/bin/hcsmith")"
echo "spec $SHARE/SPEC.md ($(wc -c < "$SHARE/SPEC.md") bytes)"
