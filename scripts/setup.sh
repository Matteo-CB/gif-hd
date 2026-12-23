#!/usr/bin/env bash
# Installe tout. Linux (Debian, Ubuntu) ou macOS. Options : --sans-export, --sans-web
set -euo pipefail
cd "$(dirname "$0")/.."
EXPORT=1; WEB=1
for a in "$@"; do case $a in --sans-export) EXPORT=0;; --sans-web) WEB=0;; esac; done
need() { command -v "$1" >/dev/null; }
if [ "$(uname)" = Darwin ]; then
  need brew || { echo "Installer Homebrew d'abord : https://brew.sh"; exit 1; }
  for p in ffmpeg gifsicle gifski node; do need $p || brew install $p; done
else
  miss=(); for p in ffmpeg gifsicle unzip curl; do need $p || miss+=($p); done
  if [ ${#miss[@]} -gt 0 ]; then S=""; [ "$(id -u)" = 0 ] || S=sudo; $S apt-get update -q; $S apt-get install -y -q "${miss[@]}"; fi
  if ! need gifski && [ ! -x tools/gifski ]; then
    # facultatif : sert de référence dans les mesures, l'encodeur maison le remplace
    if need cargo; then cargo install gifski --version 1.34.0 --root tools/cargo
    else echo "gifski non installé (demande Rust : https://rustup.rs). L'encodeur maison prend le relais."; fi
  fi
fi
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
if [ $EXPORT = 1 ]; then
  [ -d .venv-export ] || python3 -m venv .venv-export
  .venv-export/bin/pip install -q -r requirements-export.txt
fi
if [ $WEB = 1 ]; then need node || { echo "Installer Node 20 ou plus pour la démo web"; exit 1; }; (cd web && npm ci --silent); fi
mkdir -p logs weights data
.venv/bin/python scripts/check.py
