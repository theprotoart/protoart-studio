#!/bin/bash
# 📈 Double-click: adds today's Protoart Studio download numbers to download-stats.csv (in this folder) and shows them.
cd "$(dirname "$0")/.." 2>/dev/null || cd "$(dirname "$0")"
[ -f packaging/download_stats.py ] || cd "$(dirname "$0")"
PY=backend/.venv/bin/python; [ -x "$PY" ] || PY=python3
"$PY" packaging/download_stats.py
echo; read -n 1 -s -r -p "Press any key to close."
