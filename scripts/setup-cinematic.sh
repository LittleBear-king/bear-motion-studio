#!/usr/bin/env bash
# Reproducible project-local dependencies; does not alter system drivers.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p assets/vendor assets/models output
GNM_COMMIT=aa3c1150a8b0ab75304cd8784a840accb5a47f0c
if [ ! -d assets/vendor/GNM/.git ]; then
  git init assets/vendor/GNM
  git -C assets/vendor/GNM remote add origin https://github.com/google/GNM.git
  git -C assets/vendor/GNM fetch --depth 1 origin "$GNM_COMMIT"
  git -C assets/vendor/GNM checkout --detach FETCH_HEAD
fi
test "$(git -C assets/vendor/GNM rev-parse HEAD)" = "$GNM_COMMIT" || { echo "GNM source commit mismatch" >&2; exit 1; }
download_weight() {
  local name="$1" hash="$2" p="assets/models/$1.npz"
  if [ ! -f "$p" ]; then
    curl --fail --location --output "$p.part" "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/$name.npz"
    printf '%s  %s\n' "$hash" "$p.part" | sha256sum -c -
    mv "$p.part" "$p"
  fi
  printf '%s  %s\n' "$hash" "$p" | sha256sum -c -
}
download_weight gnm_body 262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353
download_weight gnm_head 89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44
download_weight gnm_openxr_head 92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229
# Optional existing GNM Python can be used instead (as on Tree).
if [ ! -d .gnm-venv ]; then
  uv venv --python 3.12 .gnm-venv
  uv pip install --python .gnm-venv/bin/python -e 'assets/vendor/GNM[mitsuba]' 'mitsuba==3.9.1' 'drjit==1.5.0' 'numpy==2.5.5' pillow imageio-ffmpeg
fi
if [ ! -d .blender-venv ]; then uv venv --python 3.11 .blender-venv; fi
uv pip install --python .blender-venv/bin/python 'bpy==4.5.18'
if [ ! -d .tts-venv ]; then uv venv --python 3.12 .tts-venv; fi
uv pip install --python .tts-venv/bin/python 'torch==2.16.0+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .tts-venv/bin/python 'kokoro==0.9.4' 'misaki[zh]==0.9.4' 'soundfile==0.14.0'
npm ci
printf '%s\n' 'Setup complete. Use GNM_PYTHON=.gnm-venv/bin/python and explicit FFMPEG from your PATH for a new installation.'
