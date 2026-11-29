#!/bin/bash
# Checks the fast engine's ControlNet against the standard engine's, with the same inputs (a few minutes).
# Close Protoart Studio first so both have the memory. Results: cncheck.log
cd "$(dirname "$0")"
echo "Checking the fast engine's ControlNet against the standard one…"
{
  echo "== standard engine (PyTorch) =="
  PYTHONNOUSERSITE=1 backend/.venv/bin/python backend/check_fast_controlnet.py torch
  echo "== fast engine (MLX) =="
  PYTHONNOUSERSITE=1 "$HOME/.protoartstudio/venv-mlx/bin/python" backend/check_fast_controlnet.py mlx
} 2>&1 | grep -v "Warning\|warn(" | tee cncheck.log
echo
read -r -p "Done. Press Return to close this window." _
