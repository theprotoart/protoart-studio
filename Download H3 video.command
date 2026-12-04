#!/bin/bash
# 🎬 MiniMax-H3 video, step 2 test: downloads the files the video test needs (about 29 GB) to your external drive.
# Safe to close and run again: each file carries on where it stopped. Licence: MiniMax-H3 Community License
# (the same one you accepted for MiniMax-H3-Image).
DEST="/Volumes/ALL/TheProtoART/APPS/AAA/h3-video"
BASE="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main"
FILES=(
  "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
  "vae/minimax_h3_video_vae_fp16.safetensors"
  "vae/minimax_h3_audio_vae_fp32.safetensors"
  "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
)
if [ ! -d "/Volumes/ALL/TheProtoART/APPS/AAA" ]; then echo "The external drive (ALL) isn't connected. Plug it in and run this again."; read -n 1; exit 1; fi
caffeinate -dimsu -w $$ &   # keep the Mac awake while downloading
n=0
for f in "${FILES[@]}"; do
  n=$((n+1)); mkdir -p "$DEST/$(dirname "$f")"
  echo ""; echo "[$n/${#FILES[@]}] $(basename "$f")"
  until curl -L --fail --retry 20 --retry-delay 5 -C - -o "$DEST/$f" "$BASE/$f"; do
    code=$?; [ $code -eq 33 ] && break   # already complete
    echo "Connection dropped (code $code), carrying on in 10 seconds…"; sleep 10
  done
done
echo ""; echo "Done. Sizes:"; du -sh "$DEST"/*/* ; echo ""; echo "You can close this window. Tell Claude it finished."
read -n 1
