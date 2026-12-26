#!/bin/bash
# 🔏 Double-click to sign the PC zip you already built (dist/Protoart-Studio-PC-<version>.zip) with your update
# signing key, so PC copies accept it as an update. Writes the .sig file to upload next to the zip on the release.
# (Build PC version.command now does this by itself; this is for a zip built before it did.)
cd "$(dirname "$0")"
VERSION="$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' app/package.json | head -1)"
ZIP="dist/Protoart-Studio-PC-$VERSION.zip"
if [ ! -f "$ZIP" ]; then echo "No $ZIP yet: double-click Build PC version.command first."; read -r -p "Press Return to close." _; exit 1; fi
node packaging/release_key.js sign "$ZIP"
echo
ls -l "$ZIP" "$ZIP.sha256" "$ZIP.sig" 2>/dev/null
open -R "$ZIP.sig" 2>/dev/null
read -r -p "Press Return to close this window." _
