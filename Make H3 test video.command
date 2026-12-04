#!/bin/bash
# 🎬 MiniMax-H3 video, first real clip: a 2-second 480x480 clip with sound, 8 turbo steps (about 35-45 minutes).
# Quit Protoart Studio first so the clip has the memory to itself. Stopped? Run it again: finished parts are kept.
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
A="/Volumes/ALL/TheProtoART/APPS/AAA"
OUT="$A/protoart-labs/h3-video-test"
if [ ! -d "$A/h3-video" ]; then echo "The external drive (ALL) isn't connected. Plug it in and run this again."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first (it needs the memory), then run this again."; read -n 1; exit 1; fi
caffeinate -dimsu -w $$ &
"$PY" h3_video_test.py "$OUT" \
  "$HOME/.protoartstudio/h3-image-4bit/text-4bit.safetensors" "$A/h3-image/tokenizer.json" \
  "$A/h3-video/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors" \
  "$A/h3-video/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" \
  "$A/h3-video/vae/minimax_h3_video_vae_fp16.safetensors" "$A/h3-video/vae/minimax_h3_audio_vae_fp32.safetensors" \
  2>&1 | tee "$OUT.log"
if [ -f "$OUT/video.mp4" ]; then open "$OUT"; fi
echo ""; echo "Finished. You can close this window. Tell Claude."
read -n 1
