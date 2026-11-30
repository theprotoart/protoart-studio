#!/bin/bash
# Checks the fast engine's 🌾 Steppe upscaler against TensorForger's own code (a minute; downloads 0.45 GB once).
# Close Protoart Studio first. Results: steppecheck.log
cd "$(dirname "$0")"
echo "Checking the fast engine's Steppe against the original…"
{
  echo "== original (PyTorch) =="
  PYTHONNOUSERSITE=1 backend/.venv/bin/python backend/check_steppe.py torch
  echo "== fast engine (MLX) =="
  PYTHONNOUSERSITE=1 "$HOME/.protoartstudio/venv-mlx/bin/python" backend/check_steppe.py mlx
} 2>&1 | grep -v "Warning\|warn(" | tee steppecheck.log
echo
read -r -p "Done. Press Return to close this window." _
