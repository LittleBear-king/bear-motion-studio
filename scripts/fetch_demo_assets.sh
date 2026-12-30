#!/usr/bin/env bash
# Only the three publicly licensed example files. No large university archive.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p assets/mocap assets/skin-source
BASE=https://raw.githubusercontent.com/NVlabs/nanolize/8e7d3a89d32c5876847bc0dd93efb474f0e287f9/nano-code2video/harness
get() {
  local path="$1" dst="$2" sha="$3"
  if [ ! -f "$dst" ]; then
    curl --fail --location --max-time 120 "$BASE/$path" -o "$dst.part"
    printf '%s  %s\n' "$sha" "$dst.part" | sha256sum -c -
    mv "$dst.part" "$dst"
  fi
  printf '%s  %s\n' "$sha" "$dst" | sha256sum -c -
}
get tests/data/gfx/mocap/bvh/08_03.bvh assets/mocap/08_03.bvh 341df8c3b8d99976e8fe320ddc3e1cd764f55ecac3165e69df07ef0e439b5ca5
get kit/people/hm08/body.npz assets/skin-source/body.npz 1532b7045fb2e4cf24e48248ee395f487d245a7658bdfe56d7838dfd72851b5d
get kit/people/hm08/skin.jpg assets/skin-source/skin.jpg f1bd85f571f2b7d95f03e44ddfca8212b7b86b34c0a859dea9027ba4e8d3dfe8
