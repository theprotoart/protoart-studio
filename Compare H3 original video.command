#!/bin/bash
# 🎬 The motion comparison: the original MiniMax-H3 video model (all 50 blocks, the 8-step turbo LoRA) read the same
# way as H3-Tiny (from a 4-bit copy), making the same 2-second 480x480 puppy clip (same prompt and seed).
#   1. makes the original's 4-bit copy (one time, about 20-30 minutes; ~12.6 GB, on this Mac's drive when 8 GB
#      stay free after it, else on the external drive, which makes every step far slower), and the turbo LoRA beside it
#   2. makes the clip, reusing the H3-Tiny test's reading of the same prompt
# Quit Protoart Studio first. Stopped? Run it again: finished parts are kept.
cd "$(dirname "$0")/backend" || exit 1
PY="$HOME/.protoartstudio/venv-mlx/bin/python"
A="/Volumes/ALL/TheProtoART/APPS/AAA"
OUT="$A/protoart-labs/h3-original-4bit-test"
if [ ! -d "$A/h3-video" ]; then echo "The external drive (ALL) isn't connected. Plug it in and run this again."; read -n 1; exit 1; fi
if pgrep -f "Protoart Studio.app" >/dev/null; then echo "Protoart Studio is open: quit it first (it needs the memory), then run this again."; read -n 1; exit 1; fi
export HF_HUB_CACHE="$A"   # the app's downloaded-models folder (the external drive)
caffeinate -dimsu -w $$ &
show() { awk -F'"done": ' '/"convert"/ { split($2, a, ","); n++; if (n % 40 == 0) printf "   %.1f GB\n", a[1] / 1073741824; fflush() } !/^\{/ { print; fflush() }'; }

echo "[1/2] The original model's 4-bit copy (one time, about 20-30 minutes)…"
"$PY" - "$PY" <<'PYEOF' 2>&1 | show
import json, sys
import h3_video_engine as h
if not h.ready():
    raise SystemExit("The original video model isn't fully downloaded (run Download H3 video.command).")
print("   going to " + str(h.four_dir()), flush=True)
h.make_four(sys.argv[1], lambda ev: print(json.dumps(ev), flush=True))
print("   ready", flush=True)
PYEOF
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "The 4-bit copy stopped (see above). Tell Claude."; read -n 1; exit 1; }
FILES="$("$PY" -c 'import h3_video_engine as h; f = h.four_files(); print(f["dit"]); print(f["lora"])')"
DIT="$(echo "$FILES" | sed -n 1p)"; LORA="$(echo "$FILES" | sed -n 2p)"
echo "[2/2] Making the clip…"
case "$DIT" in /Volumes/*) echo "   (the 4-bit copy is on the external drive: this will be slow. Free space on this Mac and tell Claude.)";; esac
# the puppy prompt was already read for the H3-Tiny test (same prompt, same text reader): reuse it, saves ~7 minutes
mkdir -p "$OUT"
if [ ! -f "$OUT/request.json" ] && [ -f "$A/protoart-labs/h3-tiny-test/embedding.safetensors" ]; then
  cp "$A/protoart-labs/h3-tiny-test/embedding.safetensors" "$OUT/"
fi
"$PY" h3_video_test.py "$OUT" \
  "$HOME/.protoartstudio/h3-image-4bit/text-4bit.safetensors" "$A/h3-image/tokenizer.json" \
  "$DIT" "$LORA" \
  "$A/h3-video/vae/minimax_h3_video_vae_fp16.safetensors" "$A/h3-video/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "" 480x480 2 8 7 \
  2>&1 | tee "$OUT.log"
if [ -f "$OUT/video.mp4" ]; then open "$OUT"; fi
echo ""; echo "Finished. You can close this window. Tell Claude."
read -n 1
