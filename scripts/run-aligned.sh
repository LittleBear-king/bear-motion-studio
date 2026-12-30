#!/usr/bin/env bash
# Audio and TextGrid are independent local tracks. No network calls.
set -euo pipefail
cd "$(dirname "$0")/.."
GNM_PYTHON="${GNM_PYTHON:-$HOME/Work/gnm/GNM/.venv/bin/python}"
FFMPEG="${FFMPEG:-$HOME/Work/gnm/GNM/.venv/bin/ffmpeg}"
GNM_HEAD="${GNM_HEAD:-$HOME/.cache/gnm/models/v4_0/gnm_head.npz}"
GNM_OPENXR="${GNM_OPENXR:-$HOME/.cache/gnm/models/v4_0/gnm_openxr_head.npz}"
AUDIO="${AUDIO:-output/kokoro.wav}"
GRID="${GRID:-output/mfa-result/utterance.TextGrid}"
OUT="${OUT:-output/cinematic-aligned}"
SIZE="${SIZE:-1280}"
SAMPLES="${SAMPLES:-24}"
HAIR="${HAIR:-46000}"
mkdir -p "$OUT/frames"
if compgen -G "$OUT/frames/frame_*.png" >/dev/null; then
  echo "Use a fresh OUT directory to avoid mixing renders" >&2; exit 1
fi
python3 -B scripts/textgrid_cues.py --audio "$AUDIO" --textgrid "$GRID" --dest "$OUT/cues.json"
PYTHONPATH="$PWD/assets/vendor/GNM" "$GNM_PYTHON" -B scripts/prepare_character.py --audio "$AUDIO" --cues "$OUT/cues.json" --head "$GNM_HEAD" --openxr "$GNM_OPENXR" --dest "$OUT/cache.npz"
N=$("$GNM_PYTHON" -B -c 'import numpy as np,sys;print(len(np.load(sys.argv[1])["verts"]))' "$OUT/cache.npz")
CUT=$((N*2/5))
BLENDER=.blender-venv/bin/python
opts=(--cache "$OUT/cache.npz" --size "$SIZE" --samples "$SAMPLES" --hair "$HAIR" --groom-style parted --cc0-skin --animation --widescreen --frame 0 --dest "$OUT/frames")
"$BLENDER" -B scripts/blender_character.py "${opts[@]}" --shot body --start 0 --end "$CUT" >"$OUT/body.log" 2>&1
"$BLENDER" -B scripts/blender_character.py "${opts[@]}" --shot portrait --start "$CUT" --end "$N" >"$OUT/portrait.log" 2>&1
python3 -B - "$OUT/frames" "$N" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1]);n=int(sys.argv[2])
if sorted(x.name for x in p.glob("frame_*.png")) != [f"frame_{i:04d}.png" for i in range(n)]:
    raise RuntimeError("Incomplete or inconsistent frame set")
PY
"$FFMPEG" -hide_banner -loglevel error -y -framerate 24 -i "$OUT/frames/frame_%04d.png" -i "$AUDIO" -c:v libx264 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart -shortest "$OUT/film.mp4"
"$FFMPEG" -hide_banner -i "$OUT/film.mp4" -f null - >"$OUT/decode.log" 2>&1
grep -Eq "frame= *$N([^0-9]|$)" "$OUT/decode.log"
echo "$OUT/film.mp4"
