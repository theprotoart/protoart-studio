#!/bin/bash
# ⚡ H3-Tiny test: MiniMax-H3 pruned to 17B (42 blocks), its few-step version (6 steps, no LoRA). Makes the same
# 2-second 480x480 clip as the earlier tests (same prompt and seed) so the time and the look can be compared.
#   1. downloads the H3-Tiny few-step file (INT8, roughly 17 GB) to the external drive, one time, resumable
#   2. makes its 4-bit copy (one time, about 20-30 minutes)
#   3. makes the clip
# Quit Protoart Studio first. Stopped? Run it again: finished parts are kept. Licence: the MiniMax H3 Community
# License (H3-Tiny's weights are a derivative of MiniMax H3; the project isn't affiliated with MiniMax).
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
A="/Volumes/ALL/TheProtoART/APPS/AAA"
OUT="$A/protoart-labs/h3-tiny-test"
if [ ! -d "$A/h3-video" ]; then echo "The external drive (ALL) isn't connected. Plug it in and run this again."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first (it needs the memory), then run this again."; read -n 1; exit 1; fi
caffeinate -dimsu -w $$ &
export HF_HUB_CACHE="$A"   # the app's downloaded-models folder (the external drive), not this Mac's own drive

# An earlier version of this script downloaded to this Mac's own drive: move that file to the external drive and
# remove its half-made 4-bit copy (both made by this test, nothing else is touched).
OLD="$HOME/.cache/huggingface/hub/h3-tiny"
if [ -d "$OLD" ]; then
  echo "Moving the earlier H3-Tiny download to the external drive (a few minutes)…"
  mkdir -p "$A/h3-tiny"
  for f in "$OLD"/*; do
    [ -e "$f" ] || continue
    if [ -e "$A/h3-tiny/$(basename "$f")" ]; then rm -f "$f"; else mv "$f" "$A/h3-tiny/" || { echo "Couldn't move $(basename "$f") (see above). Tell Claude."; read -n 1; exit 1; }; fi
  done
  rmdir "$OLD" 2>/dev/null
  echo "   done"
fi
rm -f "$HOME/.protoartstudio/h3-tiny-4bit/dit-4bit.safetensors.part"
rmdir "$HOME/.protoartstudio/h3-tiny-4bit" 2>/dev/null
show() { awk -F'"done": ' '/"download"|"convert"/ { split($2, a, ","); n++; if (n % 20 == 0) printf "   %.1f GB\n", a[1] / 1e9; fflush() } /"file"/ { print "   done"; fflush() } !/^\{/ { print; fflush() }'; }

if ! "$PY" h3_tiny.py licence; then
  echo ""; read -r -p "Have you read it, and do you accept it? Type y and press Return (anything else stops): " ans
  if [ "$ans" != "y" ] && [ "$ans" != "Y" ]; then echo "Not accepted: nothing was downloaded."; read -n 1; exit 1; fi
  "$PY" h3_tiny.py accept || { read -n 1; exit 1; }
fi
echo "[1/3] Downloading H3-Tiny (one time; carries on where it stopped)…"
for try in 1 2 3 4 5 6; do
  "$PY" h3_tiny.py download 2>&1 | show
  [ "${PIPESTATUS[0]}" -eq 0 ] && break
  [ $try -eq 6 ] && { echo "The download keeps stopping (see above). Tell Claude."; read -n 1; exit 1; }
  echo "Stopped (see above). Trying again in 10 seconds…"; sleep 10
done
echo "[2/3] Making its 4-bit copy (one time, about 20-30 minutes)…"
"$PY" h3_tiny.py four "$PY" 2>&1 | show
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "The 4-bit copy stopped (see above). Tell Claude."; read -n 1; exit 1; fi
DIT="$("$PY" h3_tiny.py dit)" || { echo "H3-Tiny isn't ready (see above)."; read -n 1; exit 1; }
echo "[3/3] Making the test clip with $(basename "$DIT")…"
"$PY" h3_video_test.py "$OUT" \
  "$HOME/.protoartstudio/h3-image-4bit/text-4bit.safetensors" "$A/h3-image/tokenizer.json" \
  "$DIT" none \
  "$A/h3-video/vae/minimax_h3_video_vae_fp16.safetensors" "$A/h3-video/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "" 480x480 2 6 7 \
  2>&1 | tee "$OUT.log"
if [ -f "$OUT/video.mp4" ]; then open "$OUT"; fi
echo ""; echo "Finished. You can close this window. Tell Claude."
read -n 1
