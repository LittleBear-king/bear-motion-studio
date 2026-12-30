#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
GNM_PYTHON="${GNM_PYTHON:-$HOME/Work/gnm/GNM/.venv/bin/python}"
FFMPEG="${FFMPEG:-$(dirname "$GNM_PYTHON")/ffmpeg}"
BLENDER_PYTHON="${BLENDER_PYTHON:-.blender-venv/bin/python}"
TTS_PYTHON="${TTS_PYTHON:-.tts-venv/bin/python}"
GNM_HEAD="${GNM_HEAD:-$HOME/.cache/gnm/models/v4_0/gnm_head.npz}"
GNM_OPENXR="${GNM_OPENXR:-$HOME/.cache/gnm/models/v4_0/gnm_openxr_head.npz}"
GNM_SOURCE="${GNM_SOURCE:-$PWD/assets/vendor/GNM}"
CACHE="${CACHE:-assets/character-zh-cache.npz}"
CUE="${CUE:-output/kokoro}"
OUT="${OUT:-output/cinematic-zh}"
SIZE="${SIZE:-1280}"
SAMPLES="${SAMPLES:-32}"
HAIR="${HAIR:-46000}"
mkdir -p "$OUT/frames"
if [ ! -s "$CUE.json" ] || [ ! -s "$CUE.wav" ]; then
  HF_HOME="$PWD/assets/huggingface" OMP_NUM_THREADS=4 "$TTS_PYTHON" -B scripts/kokoro_cues.py --dest "$CUE"
fi
PYTHONPATH="$GNM_SOURCE" "$GNM_PYTHON" -B scripts/prepare_character.py --head "$GNM_HEAD" --openxr "$GNM_OPENXR" --cues "$CUE.json" --dest "$CACHE"
FRAMES=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["frames"])' "${CACHE%.npz}.json")
FPS=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["fps"])' "${CACHE%.npz}.json")
CUT=$((FRAMES*2/5))
# Ordered shots from the SAME character cache and speech clock. No frame overlap or gaps.
"$BLENDER_PYTHON" -B scripts/blender_character.py --cache "$CACHE" --shot body --size "$SIZE" --samples "$SAMPLES" --hair "$HAIR" --animation --start 0 --end "$CUT" --dest "$OUT/frames"
"$BLENDER_PYTHON" -B scripts/blender_character.py --cache "$CACHE" --shot portrait --widescreen --size "$SIZE" --samples "$SAMPLES" --hair "$HAIR" --animation --start "$CUT" --end "$FRAMES" --dest "$OUT/frames"
python3 - "$OUT/frames" "$FRAMES" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1]);n=int(sys.argv[2])
assert {x.name for x in p.glob("frame_*.png")}=={f"frame_{i:04d}.png" for i in range(n)}
PY
DURATION=$(python3 -c "print($FRAMES/$FPS)")
"$FFMPEG" -nostdin -loglevel error -y -framerate "$FPS" -i "$OUT/frames/frame_%04d.png" -i "$CUE.wav" -map 0:v:0 -map 1:a:0 -c:v libx264 -crf 17 -pix_fmt yuv420p -c:a aac -b:a 192k -af apad -t "$DURATION" "$OUT/film.mp4"
"$FFMPEG" -hide_banner -i "$OUT/film.mp4" -f null - 2>"$OUT/decode.log"
grep -E "frame= *$FRAMES " "$OUT/decode.log"
echo "Complete: $OUT/film.mp4"
