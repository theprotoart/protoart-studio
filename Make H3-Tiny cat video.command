#!/bin/bash
# 🐱 H3-Tiny reference test: your cat (protoart-labs/cat.jpg on the external drive) as <Picture 1>, in the same sunny
# meadow scene as the puppy test (same size, length, steps and seed), so the two clips can be compared.
# Needs "Make H3-Tiny test video.command" to have run once (the download and the 4-bit copy).
# Quit Protoart Studio first. Stopped? Run it again: finished stages are kept.
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
A="/Volumes/ALL/TheProtoART/APPS/AAA"
OUT="$A/protoart-labs/h3-tiny-cat"
PIC="$A/protoart-labs/cat.jpg"
PROMPT="The cat from <Picture 1> runs across a sunny meadow toward the camera, ears perked, tall grass swaying; birds chirp and the cat meows happily."
if [ ! -d "$A/h3-video" ]; then echo "The external drive (ALL) isn't connected. Plug it in and run this again."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first (it needs the memory), then run this again."; read -n 1; exit 1; fi
export HF_HUB_CACHE="$A"
caffeinate -dimsu -w $$ &
DIT="$("$PY" h3_tiny.py dit)" || { echo "Run Make H3-Tiny test video.command first (see above)."; read -n 1; exit 1; }
"$PY" h3_video_test.py "$OUT" \
  "$HOME/.protoartstudio/h3-image-4bit/text-4bit.safetensors" "$A/h3-image/tokenizer.json" \
  "$DIT" none \
  "$A/h3-video/vae/minimax_h3_video_vae_fp16.safetensors" "$A/h3-video/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "$PROMPT" 480x480 2 6 7 "$PIC" \
  2>&1 | tee "$OUT.log"
if [ -f "$OUT/video.mp4" ]; then open "$OUT"; fi
echo ""; echo "Finished. You can close this window. Tell Claude."
read -n 1
