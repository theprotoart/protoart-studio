#!/bin/bash
# Checks MOSS-Image's ⚡ light prompt reader against its full one (a few minutes; downloads Qwen3.5-2B, 4.6 GB, once).
# Close Protoart Studio first. Results: mosslight.log
cd "$(dirname "$0")"
echo "Checking the light prompt reader against MOSS-Image's own…"
PYTHONNOUSERSITE=1 "$HOME/.protoartstudio/venv-moss/bin/python" backend/check_moss_light.py 2>&1 | grep -v "Warning\|warn(" | tee mosslight.log
echo
read -r -p "Done. Press Return to close this window." _
