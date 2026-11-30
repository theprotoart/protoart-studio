#!/bin/bash
# Checks the fast engine's image prompt (Instant look / IP-Adapter) against the standard engine's (a few minutes).
# Close Protoart Studio first so both have the memory. Results: ipcheck.log
cd "$(dirname "$0")"
echo "Checking the fast engine's image prompt against the standard one…"
{
  echo "== standard engine (PyTorch) =="
  PYTHONNOUSERSITE=1 backend/.venv/bin/python backend/check_fast_ipadapter.py torch
  echo "== fast engine (MLX) =="
  PYTHONNOUSERSITE=1 "$HOME/.protoartstudio/venv-mlx/bin/python" backend/check_fast_ipadapter.py mlx
} 2>&1 | grep -v "Warning\|warn(" | tee ipcheck.log
echo
read -r -p "Done. Press Return to close this window." _
