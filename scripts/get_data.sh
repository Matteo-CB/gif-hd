#!/usr/bin/env bash
# Télécharge les données libres d'accès utilisées pour démarrer (environ 1 Go).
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
# films libres de la fondation Blender (CC BY 3.0) : visages, néons, décors, animation 3D
FILM=https://storage.googleapis.com/shaka-demo-assets
get "$FILM/sintel/v-1080p-4500k-libx264.mp4" data/raw/videos/sintel.mp4 &
get "$FILM/tos/video_720p_2M.mp4" data/raw/videos/tearsofsteel.mp4 &
wait
# dessins animés vectoriels (Apache 2.0), emojis (Apache 2.0), décors de jeu (GPL et CC BY-SA, banc seulement)
part() {   # dépôt, dossier à prendre, destination
  [ -d "$3" ] && return
  tmp=$(mktemp -d)
  git -c gc.auto=0 clone -q --depth 1 --filter=blob:none --sparse "https://github.com/$1" "$tmp/x"
  git -c gc.auto=0 -C "$tmp/x" sparse-checkout set "$2"
  mkdir -p "$(dirname "$3")" && cp -r "$tmp/x/$2" "$3" && rm -rf "$tmp"
}
part airbnb/lottie-android snapshot-tests/src/main/assets/lottiefiles data/raw/lottie
part googlefonts/noto-emoji 2D/svg data/raw/emoji
part SuperTux/supertux data/images/background/forest data/raw/supertux/background/forest
for c in fatbat bouncing_snowball bag; do part SuperTux/supertux "data/images/creatures/$c" "data/raw/supertux/creatures/$c"; done
# scènes de dessin, de jeu et d'écran, dessinées par Chromium (npx playwright install chromium si besoin)
[ -d data/raw/scenes/banc ] || node scripts/scenes.mjs banc
[ -d data/raw/scenes/train ] || node scripts/scenes.mjs train
ls data/raw/videos
