#!/bin/bash
# 🖥 Double-click to build Protoart Studio PC (Windows, NVIDIA) on this Mac: dist/Protoart-Studio-PC-<version>.zip
# 1) checks the PC edition with its self-tests, 2) downloads Windows' Electron and Python and the libraries as Windows
# files (each checked), 3) packs the app into a zip to unzip on a Windows PC. About 1.5 GB of downloads the first time
# (kept for the next build). Everything is also written to pc_build.log.
cd "$(dirname "$0")"
VERSION="$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' app/package.json | head -1)"
ZIP="dist/Protoart-Studio-PC-$VERSION.zip"

finish() {
  echo
  read -r -p "Press Return to close this window." _
  exit "$1"
}

echo "== Protoart Studio PC $VERSION: building the Windows version"
PY="backend/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "Couldn't find the app's Python (backend/.venv). Start Protoart Studio once from this folder, then try again."
  finish 1
fi

echo "== 1/2 Checking the PC edition (self-tests)…"
PROTOART_EDITION=pc "$PY" packaging/run_tests.py test_pc_edition 2>&1 | tee pc_tests.log | grep -E "^(FAIL|[0-9]+ tests passed)" || true

echo
echo "== 2/2 Building (a few minutes; longer the first time)…"
"$PY" packaging/build_pc_app.py 2>&1 | tee pc_build.log
status=${PIPESTATUS[0]}
if [ "$status" -ne 0 ] || [ ! -f "$ZIP" ]; then
  echo
  echo "The build stopped with an error (details in pc_build.log). Send pc_build.log to Claude."
  afplay /System/Library/Sounds/Basso.aiff 2>/dev/null
  finish 1
fi
# 🔏 the signature the app checks before it installs an update (packaging/release_key.js), as for the Mac's DMG
if [ -f "$HOME/.protoart-release/update-signing-key.pem" ]; then
  node packaging/release_key.js sign "$ZIP" || { echo "Couldn't sign the zip (see above)."; finish 1; }
else
  echo "Note: not signed (no signing key on this Mac): PC updates inside the app will refuse it."
fi
echo
echo "✅ Done: $ZIP"
echo "   Checksum (SHA-256): $(cut -d' ' -f1 "$ZIP.sha256")"
echo "   Copy it to a Windows PC with an NVIDIA card, unzip it, and open \"Protoart Studio PC.exe\" (see READ ME FIRST.txt)."
open -R "$ZIP" 2>/dev/null
afplay /System/Library/Sounds/Glass.aiff 2>/dev/null
finish 0
