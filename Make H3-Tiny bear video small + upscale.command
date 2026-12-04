#!/bin/bash
# 🐻 The bear clip again, made small and enlarged after: 5 seconds at 480x320 (half the picture area of 672x448,
# so the video model's part should take well under half the time), then every frame upscaled 2x to 960x640 with
# Real-ESRGAN general (the ⏩ Instant upscaler; it sharpens, it doesn't redraw). Same prompt, bear and seed as
# "Make H3-Tiny bear video.command", so the two can be compared. Its prompt and bear-picture stages are reused.
# Quit Protoart Studio first. Stopped? Run it again: finished stages are kept.
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
A="/Volumes/ALL/TheProtoART/APPS/AAA"
OUT="$A/protoart-labs/h3-tiny-bear-small"
FIRST="$A/protoart-labs/h3-tiny-bear"
PIC="$A/protoart-labs/bear.png"
PROMPT="The brown bear from <Picture 1> lies with its head on a mossy rock, then lifts its head, slowly gets up and walks over to a small pond nearby, lowers its head and drinks, lapping at the water; birds chirp, the water splashes softly."
if [ ! -d "$A/h3-video" ]; then echo "The external drive (ALL) isn't connected. Plug it in and run this again."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first (it needs the memory), then run this again."; read -n 1; exit 1; fi
export HF_HUB_CACHE="$A"
caffeinate -dimsu -w $$ &
DIT="$("$PY" h3_tiny.py dit)" || { echo "Run Make H3-Tiny test video.command first (see above)."; read -n 1; exit 1; }
mkdir -p "$OUT"
# the prompt and the bear picture don't depend on the video's size: reuse the first run's (saves ~7 minutes)
if [ ! -f "$OUT/request.json" ]; then
  for f in embedding.safetensors references.npz; do [ -f "$FIRST/$f" ] && cp "$FIRST/$f" "$OUT/"; done
fi
"$PY" h3_video_test.py "$OUT" \
  "$HOME/.protoartstudio/h3-image-4bit/text-4bit.safetensors" "$A/h3-image/tokenizer.json" \
  "$DIT" none \
  "$A/h3-video/vae/minimax_h3_video_vae_fp16.safetensors" "$A/h3-video/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "$PROMPT" 480x320 5 6 7 "$PIC" \
  2>&1 | tee "$OUT.log"
if [ -f "$OUT/video.mp4" ] && [ ! -f "$OUT/video_2x.mp4" ]; then
  echo ""; echo "[upscale] …"
  "$PY" h3_video_upscale.py "$OUT" 2 2>&1 | tee -a "$OUT.log"
fi
if [ -f "$OUT/video_2x.mp4" ]; then open "$OUT"; fi
echo ""; echo "Finished. You can close this window. Tell Claude."
read -n 1
