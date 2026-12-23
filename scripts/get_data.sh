#!/usr/bin/env bash
# Télécharge les données libres d'accès utilisées pour démarrer (environ 230 Mo).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/videos
get() { [ -s "$2" ] || curl -fL --retry 3 -o "$2" "$1"; }
BASE=https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master
for v in classroom fruit-and-vegetable-detection head-pose-face-detection-female \
         car-detection people-detection store-aisle-detection bottle-detection; do
  get "$BASE/$v.mp4" "data/raw/videos/$v.mp4" &
done
get https://codeload.github.com/BIDS/BSDS500/tar.gz/refs/heads/master data/raw/bsds.tgz &
wait
[ -d data/raw/bsds ] || { mkdir -p data/raw/bsds; tar -xzf data/raw/bsds.tgz -C data/raw/bsds; }
if [ ! -s data/raw/videos/bigbuckbunny.mp4 ]; then
  tmp=$(mktemp -d)
  .venv/bin/pip download -q scikit-video==1.1.11 --no-deps -d "$tmp"
  unzip -qjo "$tmp"/*.whl 'skvideo/datasets/data/bigbuckbunny.mp4' -d data/raw/videos
fi
ls data/raw/videos
