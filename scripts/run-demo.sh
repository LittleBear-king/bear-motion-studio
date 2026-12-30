#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
GNM_PYTHON="${GNM_PYTHON:-$HOME/Work/gnm/GNM/.venv/bin/python}"
FFMPEG="${FFMPEG:-$(dirname "$GNM_PYTHON")/ffmpeg}"
MODEL="${GNM_MODEL:-$HOME/.cache/gnm/models/v4_0/gnm_head.npz}"
mkdir -p output public
test -x "$GNM_PYTHON" && test -x "$FFMPEG" && test -f "$MODEL" || { echo "Configure GNM_PYTHON, FFMPEG and GNM_MODEL first" >&2; exit 2; }
npm test
"$GNM_PYTHON" -B scripts/render_head.py --model "$MODEL" --size 720 --frames 150 --fps 30 --spp 16 --expression happy --ffmpeg "$FFMPEG"
npm run render
"$FFMPEG" -hide_banner -i output/demo.mp4 -f null - 2>output/decode.log
grep -q 'frame=  300' output/decode.log || { echo 'Expected 300 decoded frames' >&2; exit 1; }
echo "Verified: output/demo.mp4"
