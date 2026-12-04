#!/bin/bash
# 🐻 The small bear clip (protoart-labs/h3-tiny-bear-small/video.mp4) enlarged 2x again with two other upscalers,
# to compare with video_2x.mp4 (Real-ESRGAN general, which smooths fur into a painted look):
#   video_2x_nomos8ksc.mp4          4xNomos8kSC (photos, natural detail; CC BY 4.0; ~64 MB the first time)
#   video_2x_realesrgan_x2plus.mp4  Real-ESRGAN x2plus (BSD-3-Clause; ~64 MB the first time)
# No video model runs: only the upscalers (a few minutes). Quit Protoart Studio first.
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
OUT="/Volumes/ALL/TheProtoART/APPS/AAA/protoart-labs/h3-tiny-bear-small"
if [ ! -f "$OUT/video.mp4" ]; then echo "The small bear video isn't there (is the external drive connected?)."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first, then run this again."; read -n 1; exit 1; fi
caffeinate -dimsu -w $$ &
for m in nomos8ksc realesrgan_x2plus; do
  echo ""; echo "[$m] …"
  "$PY" h3_video_upscale.py "$OUT" 2 "$m" 2>&1 | tee -a "$OUT/upscalers.log"
done
open "$OUT"
echo ""; echo "Finished. You can close this window. Tell Claude."
read -n 1
