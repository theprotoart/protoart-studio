#!/bin/bash
# 🎬 MiniMax-H3 video, the speed-up: makes the 4-bit copy of the video model on this Mac's drive (12.5 GB, about
# 20-30 minutes, one time; the app uses the same copy), copies the turbo LoRA beside it, then makes the same 2-second
# 480x480 clip as before to compare the time. Quit Protoart Studio first. Stopped? Run it again: finished parts are kept.
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
A="/Volumes/ALL/TheProtoART/APPS/AAA"
FOUR="$HOME/.protoartstudio/h3-video-4bit"
OUT="$A/protoart-labs/h3-video-test-fast"
LORA="minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
if [ ! -d "$A/h3-video" ]; then echo "The external drive (ALL) isn't connected. Plug it in and run this again."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first (it needs the memory), then run this again."; read -n 1; exit 1; fi
caffeinate -dimsu -w $$ &
mkdir -p "$FOUR"
if [ ! -f "$FOUR/dit-4bit.safetensors" ]; then
  echo "Making the 4-bit copy (one time, about 20-30 minutes)…"
  "$PY" h3_worker.py convert "$A/h3-video/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors" "$FOUR/dit-4bit.safetensors" \
    | awk -F'"done": ' '/progress/ { split($2, a, ","); n++; if (n % 40 == 0) printf "   %.1f GB\n", a[1] / 1073741824; fflush() } /"done", "projections"|projections/ { print "   done"; fflush() }'
fi
if [ ! -f "$FOUR/$LORA" ]; then echo "Copying the turbo LoRA…"; cp "$A/h3-video/loras/$LORA" "$FOUR/$LORA.part" && mv "$FOUR/$LORA.part" "$FOUR/$LORA"; fi
"$PY" h3_video_test.py "$OUT" \
  "$HOME/.protoartstudio/h3-image-4bit/text-4bit.safetensors" "$A/h3-image/tokenizer.json" \
  "$FOUR/dit-4bit.safetensors" "$FOUR/$LORA" \
  "$A/h3-video/vae/minimax_h3_video_vae_fp16.safetensors" "$A/h3-video/vae/minimax_h3_audio_vae_fp32.safetensors" \
  2>&1 | tee "$OUT.log"
if [ -f "$OUT/video.mp4" ]; then open "$OUT"; fi
echo ""; echo "Finished. You can close this window. Tell Claude."
read -n 1
