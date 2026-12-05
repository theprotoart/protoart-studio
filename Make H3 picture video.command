#!/bin/bash
# 🖼 "Make my picture move" test: your picture as the first frame of the clip (MiniMax-H3's first/last-frame mode,
# the original video model with its 8-step turbo LoRA, from its 4-bit copy). Uses protoart-labs/bear.png (the bear
# asleep on the rock): he gets up and walks to a pond to drink. 5 seconds (the model's shortest real length, enough
# time for that much action), made small at 480x320 (the photo's 3:2 shape; about half the time of 672x448), 8 steps,
# seed 7, then every frame enlarged 2x to 960x640 with Real-ESRGAN x2plus (video_2x_realesrgan_x2plus.mp4).
# Run "Compare H3 original video.command" first (it makes the 4-bit copy). Quit Protoart Studio first.
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
A="/Volumes/ALL/TheProtoART/APPS/AAA"
OUT="$A/protoart-labs/h3-picture-bear"
PIC="$A/protoart-labs/bear.png"
PROMPT="The bear lifts its head from the rock, slowly gets up and walks over to a small pond nearby, lowers its head and drinks, lapping at the water; birds chirp, the water splashes softly."
if [ ! -d "$A/h3-video" ]; then echo "The external drive (ALL) isn't connected. Plug it in and run this again."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first (it needs the memory), then run this again."; read -n 1; exit 1; fi
export HF_HUB_CACHE="$A"
caffeinate -dimsu -w $$ &
FILES="$("$PY" -c 'import h3_video_engine as h
if not h.four_ready(): raise SystemExit("Run Compare H3 original video.command first (it makes the 4-bit copy).")
f = h.four_files(); print(f["dit"]); print(f["lora"])')" || { echo "$FILES"; read -n 1; exit 1; }
DIT="$(echo "$FILES" | sed -n 1p)"; LORA="$(echo "$FILES" | sed -n 2p)"
"$PY" h3_video_test.py "$OUT" \
  "$HOME/.protoartstudio/h3-image-4bit/text-4bit.safetensors" "$A/h3-image/tokenizer.json" \
  "$DIT" "$LORA" \
  "$A/h3-video/vae/minimax_h3_video_vae_fp16.safetensors" "$A/h3-video/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "$PROMPT" 480x320 5 8 7 "" "$PIC" \
  2>&1 | tee "$OUT.log"
if [ -f "$OUT/video.mp4" ] && [ ! -f "$OUT/video_2x_realesrgan_x2plus.mp4" ]; then
  echo ""; echo "[upscale] …"
  "$PY" h3_video_upscale.py "$OUT" 2 realesrgan_x2plus 2>&1 | tee -a "$OUT.log"
fi
if [ -f "$OUT/video.mp4" ]; then open "$OUT"; fi
echo ""; echo "Finished. You can close this window. Tell Claude."
read -n 1
