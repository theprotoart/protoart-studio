#!/bin/bash
# 🎬 MiniMax-H3 video, step 2: times one drawing step at a few clip sizes on this Mac (about 15-30 minutes).
# Random inputs: it measures time and memory only. Quit Protoart Studio first so it has the memory to itself.
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
[ -x "$PY" ] || PY="$(dirname "$0")/backend/.venv-mlx/bin/python"
MODEL="/Volumes/ALL/TheProtoART/APPS/AAA/h3-video/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
OUT="$(dirname "$0")/h3_video_timing.json"
if [ ! -f "$MODEL" ]; then echo "The video model isn't on the external drive (ALL). Plug it in and run this again."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first (it needs the memory), then run this again."; read -n 1; exit 1; fi
caffeinate -dimsu -w $$ &
"$PY" h3_video_bench.py "$MODEL" "$OUT" 2>&1 | tee "$(dirname "$0")/h3_video_timing.log"
echo ""; echo "Done. You can close this window. Tell Claude it finished."
read -n 1
