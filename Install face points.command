#!/bin/bash
# 🎯 Installs the face points library (ai-edge-litert 2.5.0, Apache-2.0, ~11 MB) into Protoart Studio's own Python,
# for the exact face outlines and 😀 Copy an expression. Run it once before "Rebuild installer" (the built app has it).
cd "$(dirname "$0")"
echo "Installing the face points library…"
PYTHONNOUSERSITE=1 backend/.venv/bin/python -m pip install "ai-edge-litert==2.5.0" "backports.strenum==1.2.8" 2>&1 | tail -3
PYTHONNOUSERSITE=1 backend/.venv/bin/python -c "import ai_edge_litert.interpreter; print('Face points library: OK')"
echo
read -r -p "Done. Press Return to close this window." _
